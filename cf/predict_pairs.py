import argparse
import json
import os
from typing import List

import numpy as np
import pandas as pd
import torch

from main import check_embedding_matrix, load_pickle_or_npy, parse_item_knowledge
from model import NCD_sem
from stat_features import build_train_stat_context, make_stat_features
from utils import transform


def build_model(
    args,
    dir_path: str,
    knowledge_n: int,
    item_n: int,
    user_n: int,
    usr_emb,
    itm_emb,
    prior_feature_dim: int,
    device,
):
    """Build sem-NCD and load the trained checkpoint."""
    log_name = os.path.join(dir_path, "predict_pairs.log")
    model = NCD_sem(
        knowledge_n,
        item_n,
        user_n,
        log_name,
        args.checkpoint,
        usr_emb,
        itm_emb,
        semantic_hidden_dim=args.semantic_hidden_dim,
        semantic_scale=args.semantic_scale,
        semantic_dropout=args.semantic_dropout,
        use_semantic_gate=not args.no_semantic_gate,
        prior_feature_dim=prior_feature_dim,
        prior_scale=args.stat_prior_scale,
    )
    model.ncdm_net = model.ncdm_net.to(device)
    state = torch.load(args.checkpoint, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.ncdm_net.load_state_dict(state)
    model.ncdm_net.eval()
    return model


def predict(
    model,
    users: List[int],
    items: List[int],
    item2knowledge,
    stat_ctx,
    batch_size: int,
    knowledge_n: int,
    device,
    pred_mode: str,
) -> List[float]:
    """Predict correctness probability for a list of (user, item) pairs."""
    dummy_scores = np.zeros(len(users), dtype=np.float32)
    loader = transform(
        users,
        items,
        item2knowledge,
        dummy_scores,
        batch_size,
        knowledge_n,
        shuffle=False,
        pin_memory=device.type == "cuda",
        extra_features=make_stat_features(users, items, item2knowledge, stat_ctx),
    )

    preds = []
    with torch.no_grad():
        for batch_data in loader:
            user_id, item_id, knowledge_emb, _ = batch_data[:4]
            prior_features = None
            for extra in batch_data[4:]:
                if extra.dim() == 2:
                    prior_features = extra
            user_id = user_id.to(device, non_blocking=True)
            item_id = item_id.to(device, non_blocking=True)
            knowledge_emb = knowledge_emb.to(device, non_blocking=True)
            if prior_features is not None:
                prior_features = prior_features.to(device, non_blocking=True)
            pred = model.ncdm_net(
                user_id,
                item_id,
                knowledge_emb,
                pred_mode=pred_mode,
                prior_features=prior_features,
            )
            preds.extend(pred.detach().cpu().tolist())
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Dataset folder name under --data-root.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--input", required=True, help="Candidate CF CSV, e.g. cf_negative.csv.")
    parser.add_argument("--output", required=True, help="Output CSV with teacher predictions.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained sem-NCD best_model.pt.")
    parser.add_argument("--train-file", default="train.csv")
    parser.add_argument("--user-emb-file", default="user_emb.pkl")
    parser.add_argument("--item-emb-file", default="item_emb.pkl")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--gpu", default="cuda")
    parser.add_argument("--semantic-hidden-dim", type=int, default=256)
    parser.add_argument("--semantic-scale", type=float, default=0.05)
    parser.add_argument("--semantic-dropout", type=float, default=0.20)
    parser.add_argument("--no-semantic-gate", action="store_true")
    parser.add_argument("--stat-prior-scale", type=float, default=1.0)
    parser.add_argument("--stat-smoothing", type=float, default=5.0)
    parser.add_argument("--pred-mode", choices=["final", "match", "prior"], default="final")
    args = parser.parse_args()

    dir_path = os.path.join(args.data_root, args.dataset)
    df_item = pd.read_csv(os.path.join(dir_path, "item.csv"))
    item2knowledge, sorted_codes = parse_item_knowledge(df_item)

    with open(os.path.join(dir_path, "info.json"), "r", encoding="utf-8") as f:
        info = json.load(f)
    user_n = int(info["student_cnt"])
    item_n = int(info["problem_cnt"])
    knowledge_n = len(sorted_codes)

    usr_emb = check_embedding_matrix(
        "user_emb", load_pickle_or_npy(os.path.join(dir_path, args.user_emb_file)), user_n
    )
    itm_emb = check_embedding_matrix(
        "item_emb", load_pickle_or_npy(os.path.join(dir_path, args.item_emb_file)), item_n
    )
    train_data = pd.read_csv(os.path.join(dir_path, args.train_file))
    stat_ctx = build_train_stat_context(
        train_data=train_data,
        item2knowledge=item2knowledge,
        knowledge_n=knowledge_n,
        smoothing=args.stat_smoothing,
    )
    prior_feature_dim = int(
        make_stat_features([0], [0], item2knowledge, stat_ctx).shape[1]
    )

    device = torch.device(args.gpu if torch.cuda.is_available() and args.gpu != "cpu" else "cpu")
    model = build_model(
        args,
        dir_path,
        knowledge_n,
        item_n,
        user_n,
        usr_emb,
        itm_emb,
        prior_feature_dim,
        device,
    )

    df = pd.read_csv(args.input)
    for c in ["user_id", "item_id"]:
        if c not in df.columns:
            raise ValueError(f"input CSV missing required column: {c}")

    df["teacher_cf_pred"] = predict(
        model,
        df["user_id"].astype(int).tolist(),
        df["item_id"].astype(int).tolist(),
        item2knowledge,
        stat_ctx,
        args.batch_size,
        knowledge_n,
        device,
        args.pred_mode,
    )

    if "src_item_id" in df.columns:
        src_items = df["src_item_id"].fillna(-1).astype(int)
        valid_src = src_items >= 0
        df["teacher_src_pred"] = np.nan
        if bool(valid_src.any()):
            df.loc[valid_src, "teacher_src_pred"] = predict(
                model,
                df.loc[valid_src, "user_id"].astype(int).tolist(),
                src_items.loc[valid_src].astype(int).tolist(),
                item2knowledge,
                stat_ctx,
                args.batch_size,
                knowledge_n,
                device,
                args.pred_mode,
            )
        df["teacher_delta"] = df["teacher_src_pred"] - df["teacher_cf_pred"]

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df.to_csv(args.output, index=False)
    print("saved predictions to:", args.output)
    print("pred_mode:", args.pred_mode)


if __name__ == "__main__":
    main()
