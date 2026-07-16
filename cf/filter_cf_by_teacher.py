import argparse
import json
import os
from collections import Counter

import numpy as np
import pandas as pd

    
def resolve_dataset_output(base_dir: str, path: str, default_name: str) -> str:
    """决定输出文件路径"""
    if path is None:
        return os.path.join(base_dir, default_name)
    if os.path.isabs(path):
        return path
    if os.path.dirname(path):
        return os.path.abspath(path)
    return os.path.join(base_dir, path)


def require_columns(df: pd.DataFrame, columns, name: str) -> None:
    """检查 CSV 里有没有必要列"""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def compute_sample_weight(df: pd.DataFrame, args):
    """根据 teacher 置信度重新计算 CF 样本权重。

    注意：plausibility 已经用于过滤，不再除以 3 压低权重。
    否则 CF 的有效样本量会过小，几乎影响不到训练。
    """
    delta = df["teacher_delta"].astype(float)
    cf_pred = df["teacher_cf_pred"].astype(float)

    delta_conf = np.clip(
        (delta - args.teacher_delta_threshold) / max(1e-6, 1.0 - args.teacher_delta_threshold),
        0.0,
        1.0,
    )

    neg_conf = np.clip(
        (args.teacher_neg_threshold - cf_pred) / max(1e-6, args.teacher_neg_threshold),
        0.0,
        1.0,
    )

    confidence = np.sqrt(delta_conf * neg_conf)

    # plausibility 已经参与筛选，这里不再压缩 CF 权重。
    weight = float(args.base_cf_weight) * (0.3 + 0.7 * confidence)
    weight = np.clip(weight, 0.05, float(args.max_cf_weight))
    return confidence, weight


def apply_best_selection(df: pd.DataFrame, selection: str) -> pd.DataFrame:
    """一个原始正样本 src_item_id 可能生成多个 CF 候选时，是否只保留最强的一个"""
    if selection == "all" or df.empty:
        return df

    sort_cols = ["user_id", "src_item_id", "teacher_delta"]
    ascending = [True, True, False]
    if "plausibility" in df.columns:
        sort_cols.append("plausibility")
        ascending.append(False)

    df = df.sort_values(sort_cols, ascending=ascending)
    return df.drop_duplicates(["user_id", "src_item_id"], keep="first")


def limit_per_user(df: pd.DataFrame, max_cf_per_user: int) -> pd.DataFrame:
    """限制每个学生最多保留多少条 CF"""
    if max_cf_per_user <= 0 or df.empty:
        return df

    sort_cols = ["user_id", "teacher_delta"]
    ascending = [True, False]
    if "plausibility" in df.columns:
        sort_cols.append("plausibility")
        ascending.append(False)

    df = df.sort_values(sort_cols, ascending=ascending)
    return df.groupby("user_id", group_keys=False).head(max_cf_per_user)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--candidate-pred", required=True, help="CSV from predict_pairs_clean.py.")
    parser.add_argument("--train-file", default="train.csv")
    parser.add_argument("--output-cf", default=None)
    parser.add_argument("--output-train", default=None)
    parser.add_argument("--summary-output", default=None)

    parser.add_argument("--teacher-neg-threshold", type=float, default=0.25)
    parser.add_argument("--teacher-delta-threshold", type=float, default=0.25)
    parser.add_argument("--min-plausibility", type=float, default=1.00)
    parser.add_argument("--max-cf-per-user", type=int, default=20)
    parser.add_argument("--base-cf-weight", type=float, default=0.50)
    parser.add_argument("--max-cf-weight", type=float, default=0.80)
    parser.add_argument("--selection", choices=["all", "best_per_src"], default="best_per_src")
    args = parser.parse_args()

    dataset_dir = os.path.abspath(args.dataset_dir)
    output_cf = resolve_dataset_output(dataset_dir, args.output_cf, "cf_negative_filtered.csv")
    output_train = resolve_dataset_output(dataset_dir, args.output_train, "train_cf_filtered.csv")
    summary_output = resolve_dataset_output(dataset_dir, args.summary_output, "cf_teacher_filter_summary.json")

    df = pd.read_csv(args.candidate_pred)
    required = [
        "user_id", "item_id", "score", "is_cf", "sample_weight", "src_item_id",
        "teacher_cf_pred", "teacher_src_pred", "teacher_delta",
    ]
    require_columns(df, required, "candidate prediction CSV")

    original_count = int(len(df))
    rejection = Counter()

    cf_mask = df["is_cf"].astype(float) == 1
    rejection["not_cf"] = int((~cf_mask).sum())
    cur = df.loc[cf_mask].copy()

    mask = cur["teacher_cf_pred"].astype(float) <= args.teacher_neg_threshold
    rejection["teacher_cf_pred_above_threshold"] = int((~mask).sum())
    cur = cur.loc[mask].copy()

    mask = cur["teacher_delta"].astype(float) >= args.teacher_delta_threshold
    rejection["teacher_delta_below_threshold"] = int((~mask).sum())
    cur = cur.loc[mask].copy()

    if "plausibility" in cur.columns:
        mask = cur["plausibility"].astype(float) >= args.min_plausibility
        rejection["plausibility_below_threshold"] = int((~mask).sum())
        cur = cur.loc[mask].copy()
    else:
        rejection["plausibility_below_threshold"] = 0

    before_selection = len(cur)
    cur = apply_best_selection(cur, args.selection)
    rejection["selection_removed"] = int(before_selection - len(cur))

    before_cap = len(cur)
    cur = limit_per_user(cur, args.max_cf_per_user)
    rejection["max_cf_per_user_removed"] = int(before_cap - len(cur))

    if len(cur):
        confidence, sample_weight = compute_sample_weight(cur, args)
        cur["cf_confidence"] = confidence
        cur["sample_weight"] = sample_weight
    else:
        cur["cf_confidence"] = []

    # The cleaned sem-NCD trainer treats score as the training target, so CF rows
    # remain hard negative labels.
    cur["score"] = 0
    cur["hard_score"] = 0
    cur["target_type"] = "hard_cf"
    cur["is_cf"] = 1
    cur["teacher_filtered"] = 1

    train_path = os.path.join(dataset_dir, args.train_file)
    df_train = pd.read_csv(train_path)
    require_columns(df_train, ["user_id", "item_id", "score"], "train CSV")

    df_real = df_train.copy()
    df_real["hard_score"] = df_real["score"]
    df_real["target_type"] = "real"
    df_real["is_cf"] = 0
    df_real["sample_weight"] = 1.0
    df_real["src_item_id"] = -1
    df_real["teacher_filtered"] = 0

    df_aug = pd.concat([df_real, cur], ignore_index=True, sort=False)

    os.makedirs(os.path.dirname(output_cf), exist_ok=True)
    os.makedirs(os.path.dirname(output_train), exist_ok=True)
    cur.to_csv(output_cf, index=False)
    df_aug.to_csv(output_train, index=False)

    summary = {
        "original_candidate_count": original_count,
        "filtered_count": int(len(cur)),
        "rejection_counts": dict(rejection),
        "mean_teacher_cf_pred": float(cur["teacher_cf_pred"].mean()) if len(cur) else 0.0,
        "mean_teacher_src_pred": float(cur["teacher_src_pred"].mean()) if len(cur) else 0.0,
        "mean_teacher_delta": float(cur["teacher_delta"].mean()) if len(cur) else 0.0,
        "mean_sample_weight": float(cur["sample_weight"].mean()) if len(cur) else 0.0,
        "output_paths": {
            "output_cf": os.path.abspath(output_cf),
            "output_train": os.path.abspath(output_train),
            "summary_output": os.path.abspath(summary_output),
        },
        "params": vars(args),
    }
    with open(summary_output, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("teacher filtering done.")
    print("filtered cf rows:", len(cur))
    print("cf only ->", output_cf)
    print("augmented train ->", output_train)
    print("summary ->", summary_output)


if __name__ == "__main__":
    main()
