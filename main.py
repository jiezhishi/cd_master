import argparse
import ast
import json
import os
import pickle
import random
import time

import numpy as np
import pandas as pd
import torch

from model import NCDSem
from stat_features import (
    build_empty_stat_context,
    build_train_stat_context,
    make_online_stat_features,
)
from utils import Logger, build_history_sequence, transform

logger = Logger()


def log(text: str):
    print(text)
    logger.log(text + "\n")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_pickle_or_npy(path: str):
    if path.endswith(".npy"):
        return np.load(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def check_embedding_matrix(name: str, emb, expected_rows: int):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape={emb.shape}")
    if emb.shape[0] != expected_rows:
        raise ValueError(
            f"{name} row mismatch: expected {expected_rows}, got {emb.shape[0]}. "
            f"Please regenerate embeddings with generate_emb.py --id-key user_id/item_id --num-entities {expected_rows}."
        )
    if not np.isfinite(emb).all():
        raise ValueError(f"{name} contains NaN/Inf")
    return emb


def check_feature_matrix(name: str, features, expected_rows: int):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape={features.shape}")
    if features.shape[0] != expected_rows:
        raise ValueError(f"{name} row mismatch: expected {expected_rows}, got {features.shape[0]}")
    if not np.isfinite(features).all():
        raise ValueError(f"{name} contains NaN/Inf")
    return features


def parse_item_knowledge(df_item: pd.DataFrame):
    raw_item2knowledge = {}
    all_knowledge_codes = set()
    for _, s in df_item.iterrows():
        item_id = int(s["item_id"])
        raw = str(s["knowledge_code"])
        try:
            knowledge_codes = ast.literal_eval(raw)
            if not isinstance(knowledge_codes, list):
                knowledge_codes = [knowledge_codes]
        except Exception:
            knowledge_codes = [x.strip() for x in raw.split(",") if x.strip()]

        clean_codes = []
        seen = set()
        for k in knowledge_codes:
            try:
                kk = int(k)
            except Exception:
                kk = k
            if kk not in seen:
                seen.add(kk)
                clean_codes.append(kk)
        raw_item2knowledge[item_id] = clean_codes
        all_knowledge_codes.update(clean_codes)

    sorted_codes = sorted(all_knowledge_codes)
    knowledge_code_map = {old_code: new_idx for new_idx, old_code in enumerate(sorted_codes)}
    item2knowledge = {}
    for item_id, knowledge_codes in raw_item2knowledge.items():
        item2knowledge[item_id] = [knowledge_code_map[k] for k in knowledge_codes]
    return item2knowledge, sorted_codes


def build_train_sample_weight(train_data: pd.DataFrame, cf_weight_scale: float):
    has_external_weight = "sample_weight" in train_data.columns
    if has_external_weight:
        sample_weight = train_data["sample_weight"].astype(float).copy()
    else:
        sample_weight = pd.Series(np.ones(len(train_data), dtype=np.float32))

    cf_rows = 0
    if "is_cf" in train_data.columns:
        train_is_cf = train_data["is_cf"].astype(float)
        cf_rows = int((train_is_cf > 0.5).sum())
        if float(cf_weight_scale) != 1.0:
            sample_weight.loc[train_is_cf > 0.5] *= float(cf_weight_scale)

    return sample_weight, cf_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-ds", "--dataset", default="xes3g5m", type=str)
    parser.add_argument("--data-root", default="data", type=str)
    parser.add_argument("--train-file", default="train_cf_filtered.csv", type=str)
    parser.add_argument("-e", "--epoch", default=6, type=int)
    parser.add_argument("-lr", "--learning-rate", default=5e-4, type=float)
    parser.add_argument("-b", "--batch-size", default=512, type=int)
    parser.add_argument("-g", "--gpu", default="cuda", type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--user-emb-file", default="user_emb.pkl", type=str)
    parser.add_argument("--item-emb-file", default="item_emb.pkl", type=str)
    parser.add_argument("--semantic-hidden-dim", default=256, type=int)
    parser.add_argument("--semantic-scale", default=0.02, type=float)
    parser.add_argument("--semantic-dropout", default=0.20, type=float)
    parser.add_argument("--no-semantic-gate", action="store_true")
    parser.add_argument("--cf-weight-scale", default=1.2, type=float)
    parser.add_argument("--stat-prior-scale", default=1.0, type=float)
    parser.add_argument("--stat-smoothing", default=5.0, type=float)
    parser.add_argument("--aux-prior-weight", default=0.2, type=float)
    parser.add_argument("--aux-sem-weight", default=0.0, type=float)
    parser.add_argument("--item-struct-file", default=None, type=str)
    parser.add_argument("--item-struct-scale", default=0.05, type=float)
    parser.add_argument("--aux-item-struct-weight", default=0.0, type=float)
    parser.add_argument("--user-struct-file", default=None, type=str)
    parser.add_argument("--user-struct-scale", default=0.05, type=float)
    parser.add_argument("--aux-user-struct-weight", default=0.0, type=float)
    parser.add_argument("--rank-weight", default=0.0, type=float)
    parser.add_argument("--history-length", default=20, type=int)
    parser.add_argument("--sequence-scale", default=0.0, type=float)
    parser.add_argument("--semantic-aux-logit-scale", default=3.0, type=float)
    parser.add_argument("--eval-threshold", default=0.5, type=float)
    parser.add_argument("--weight-decay", default=0.0, type=float)
    parser.add_argument("--grad-clip", default=0.0, type=float)
    parser.add_argument("--output-root", default="runs", type=str)
    parser.add_argument("--run-name", default=None, type=str)
    parser.add_argument("--checkpoint", default=None, type=str)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(args.gpu if torch.cuda.is_available() and args.gpu != "cpu" else "cpu")
    pin_memory = device.type == "cuda"
    model_name = "sem-NCD"

    current_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    run_name = args.run_name or f"{current_time}_{model_name}_{args.dataset}"
    base_run_dir = os.path.join(args.output_root, run_name)
    run_dir = base_run_dir
    suffix = 1
    while os.path.exists(run_dir):
        run_dir = f"{base_run_dir}_r{suffix}"
        suffix += 1

    log_dir = os.path.join(run_dir, "logs")
    model_dir = os.path.join(run_dir, "model")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    log_name = os.path.join(log_dir, f"{model_name}.log")
    best_model = os.path.join(model_dir, "best_model.pt")
    load_model = args.checkpoint or best_model
    logger.set_filename(log_name)

    log(f"start training {model_name}, batchsize: {args.batch_size}, epoch: {args.epoch}, lr: {args.learning_rate}, device: {device}")
    log(f"dataset: {args.dataset}, train_file: {args.train_file}, seed: {args.seed}")
    log(f"run_dir: {run_dir}")
    log(f"log file saved in {log_name}")
    log(f"best model will be saved in {best_model}")

    dir_path = os.path.join(args.data_root, args.dataset)
    df_item = pd.read_csv(os.path.join(dir_path, "item.csv"))
    item2knowledge, sorted_codes = parse_item_knowledge(df_item)

    with open(os.path.join(dir_path, "info.json"), "r", encoding="utf-8") as f:
        info = json.load(f)
    user_n = int(info["student_cnt"])
    item_n = int(info["problem_cnt"])
    knowledge_n = len(sorted_codes)
    log(f"dst_data: user_n: {user_n}, item_n: {item_n}, knowledge_n: {knowledge_n}")

    train_path = os.path.join(dir_path, args.train_file)
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"train file not found: {train_path}")
    train_data = pd.read_csv(train_path)
    valid_data = pd.read_csv(os.path.join(dir_path, "valid.csv"))
    test_data = pd.read_csv(os.path.join(dir_path, "test.csv"))

    for split_name, df in [("train", train_data), ("valid", valid_data), ("test", test_data)]:
        pos_cnt = int((df["score"].astype(float) >= 0.5).sum())
        neg_cnt = int((df["score"].astype(float) < 0.5).sum())
        log(
            f"{split_name} stats: rows={len(df)}, pos={pos_cnt}, neg={neg_cnt}, "
            f"pos_rate={pos_cnt / max(1, len(df)):.6f}"
        )

    train_sample_weight, cf_rows = build_train_sample_weight(train_data, args.cf_weight_scale)
    log(
        f"sample_weight enabled: True, cf_rows={cf_rows}, "
        f"mean_sample_weight={float(train_sample_weight.mean()):.6f}, "
        f"cf_weight_scale={args.cf_weight_scale}"
    )

    stat_ctx = build_train_stat_context(
        train_data=train_data,
        item2knowledge=item2knowledge,
        knowledge_n=knowledge_n,
        smoothing=args.stat_smoothing,
    )
    if "is_cf" in train_data.columns and int((train_data["is_cf"].fillna(0).astype(float) > 0.5).sum()) > 0:
        log(
            "stat_prior_online: train has CF rows; CF rows receive features but do not "
            "update the online history."
        )
    train_prior = float((train_data["score"].astype(float) >= 0.5).mean()) if len(train_data) else 0.5
    empty_ctx = build_empty_stat_context(train_prior, knowledge_n, smoothing=args.stat_smoothing)
    train_update_mask = None
    if "is_cf" in train_data.columns:
        train_update_mask = train_data["is_cf"].fillna(0).astype(float).to_numpy() < 0.5
    train_extra_features = make_online_stat_features(
        train_data,
        item2knowledge,
        empty_ctx,
        update=True,
        update_mask=train_update_mask,
    )
    valid_extra_features = make_online_stat_features(valid_data, item2knowledge, stat_ctx, update=True)
    test_extra_features = make_online_stat_features(test_data, item2knowledge, stat_ctx, update=True)
    prior_feature_dim = int(train_extra_features.shape[1])
    log(
        f"online stat prior enabled: feature_dim={prior_feature_dim}, "
        f"scale={args.stat_prior_scale}, smoothing={args.stat_smoothing}"
    )

    train_history_sequence, train_history = build_history_sequence(
        train_data, args.history_length, item_n
    )
    valid_history_sequence, _ = build_history_sequence(
        valid_data, args.history_length, item_n, initial_history=train_history
    )
    test_history_sequence, _ = build_history_sequence(
        test_data, args.history_length, item_n, initial_history=train_history
    )
    log(f"history sequence enabled: length={args.history_length}, scale={args.sequence_scale}")

    train_set = transform(
        train_data["user_id"],
        train_data["item_id"],
        item2knowledge,
        train_data["score"],
        args.batch_size,
        knowledge_n,
        shuffle=True,
        pin_memory=pin_memory,
        sample_weight=train_sample_weight,
        extra_features=train_extra_features,
        history_sequence=train_history_sequence,
    )
    valid_set = transform(
        valid_data["user_id"],
        valid_data["item_id"],
        item2knowledge,
        valid_data["score"],
        args.batch_size,
        knowledge_n,
        shuffle=False,
        pin_memory=pin_memory,
        extra_features=valid_extra_features,
        history_sequence=valid_history_sequence,
    )
    test_set = transform(
        test_data["user_id"],
        test_data["item_id"],
        item2knowledge,
        test_data["score"],
        args.batch_size,
        knowledge_n,
        shuffle=False,
        pin_memory=pin_memory,
        extra_features=test_extra_features,
        history_sequence=test_history_sequence,
    )
    log("transform datasets done. train shuffle=True, valid/test shuffle=False")

    usr_emb = check_embedding_matrix("user_emb", load_pickle_or_npy(os.path.join(dir_path, args.user_emb_file)), user_n)
    itm_emb = check_embedding_matrix("item_emb", load_pickle_or_npy(os.path.join(dir_path, args.item_emb_file)), item_n)
    log(f"user_emb shape: {usr_emb.shape}, item_emb shape: {itm_emb.shape}")
    item_struct_features = None
    if args.item_struct_file:
        item_struct_path = os.path.join(dir_path, args.item_struct_file)
        item_struct_features = check_feature_matrix("item_struct_features", load_pickle_or_npy(item_struct_path), item_n)
        log(
            f"item_struct enabled: file={args.item_struct_file}, shape={item_struct_features.shape}, "
            f"scale={args.item_struct_scale}, aux_item_struct_weight={args.aux_item_struct_weight}"
        )
    else:
        log("item_struct enabled: False")
    user_struct_features = None
    if args.user_struct_file:
        user_struct_path = os.path.join(dir_path, args.user_struct_file)
        user_struct_features = check_feature_matrix(
            "user_struct_features", load_pickle_or_npy(user_struct_path), user_n
        )
        log(
            f"user_struct enabled: file={args.user_struct_file}, shape={user_struct_features.shape}, "
            f"scale={args.user_struct_scale}, aux_user_struct_weight={args.aux_user_struct_weight}"
        )
    else:
        log("user_struct enabled: False")
    log(
        f"model params: semantic_hidden_dim={args.semantic_hidden_dim}, semantic_scale={args.semantic_scale}, "
        f"semantic_dropout={args.semantic_dropout}, stat_prior_scale={args.stat_prior_scale}, "
        f"aux_prior_weight={args.aux_prior_weight}, aux_item_struct_weight={args.aux_item_struct_weight}, "
        f"aux_user_struct_weight={args.aux_user_struct_weight}"
    )

    cdm = NCDSem(
        knowledge_n,
        item_n,
        user_n,
        log_name,
        best_model,
        usr_emb,
        itm_emb,
        semantic_hidden_dim=args.semantic_hidden_dim,
        semantic_scale=args.semantic_scale,
        semantic_dropout=args.semantic_dropout,
        use_semantic_gate=not args.no_semantic_gate,
        prior_feature_dim=prior_feature_dim,
        prior_scale=args.stat_prior_scale,
        semantic_aux_logit_scale=args.semantic_aux_logit_scale,
        item_struct_features=item_struct_features,
        item_struct_scale=args.item_struct_scale,
        user_struct_features=user_struct_features,
        user_struct_scale=args.user_struct_scale,
        history_length=args.history_length,
        sequence_scale=args.sequence_scale,
    )

    if args.eval_only:
        if not args.checkpoint:
            raise ValueError("--eval-only requires --checkpoint")
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")
    else:
        cdm.train(
            train_set,
            valid_set,
            epoch=args.epoch,
            device=device,
            lr=args.learning_rate,
            eval_threshold=args.eval_threshold,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            pred_mode="final",
            aux_sem_weight=args.aux_sem_weight,
            aux_prior_weight=args.aux_prior_weight,
            aux_item_struct_weight=args.aux_item_struct_weight,
            aux_user_struct_weight=args.aux_user_struct_weight,
            rank_weight=args.rank_weight,
        )

    cdm.load(load_model, map_location=device)
    auc, accuracy, rmse = cdm.eval(
        test_set,
        device=device,
        threshold=args.eval_threshold,
        save=False,
        pred_mode="final",
    )
    log("on test data: mode=final, auc: %.6f, accuracy: %.6f, rmse: %.6f" % (auc, accuracy, rmse))


if __name__ == "__main__":
    main()
