import argparse
import ast
import json
import math
import os
import random
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd


def parse_knowledge(x) -> List[int]:
    """把 item.csv 里的 knowledge_code 解析成整数列表"""
    if pd.isna(x):
        return []
    if isinstance(x, list):
        vals = x
    else:
        s = str(x).strip()
        if not s:
            return []
        try:
            v = ast.literal_eval(s)
            vals = v if isinstance(v, list) else [v]
        except Exception:
            vals = [p.strip() for p in s.split(",") if p.strip()]

    out, seen = [], set()
    for v in vals:
        try:
            k = int(v)
        except Exception:
            continue
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def safe_read_csv(path: str) -> pd.DataFrame:
    """安全读取 CSV"""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def resolve_dataset_output(dataset_dir: str, path: str, default_name: str) -> str:
    """处理输出路径"""
    if path is None:
        return os.path.join(dataset_dir, default_name)
    if os.path.isabs(path):
        return path
    if os.path.dirname(path):
        return os.path.abspath(path)
    return os.path.join(dataset_dir, path)


def make_pair_set(*dfs: pd.DataFrame) -> Set[Tuple[int, int]]:
    """收集所有真实出现过的 (user_id, item_id)"""
    pairs = set()
    for df in dfs:
        if df is None or df.empty:
            continue
        for u, i in zip(df["user_id"], df["item_id"]):
            pairs.add((int(u), int(i)))
    return pairs


def build_item_meta(df_item: pd.DataFrame) -> Dict[int, List[int]]:
    """Build item_id -> knowledge_code list."""
    item2kcs = {}
    for _, row in df_item.iterrows():
        item_id = int(row["item_id"])
        item2kcs[item_id] = parse_knowledge(row.get("knowledge_code", "[]"))
    return item2kcs


def compute_stats(df_train: pd.DataFrame, item2kcs: Dict[int, List[int]]):
    """统计训练集里的基础信息"""
    item_total = Counter()
    item_correct = Counter()
    user_total = Counter()
    user_correct = Counter()
    user_kc_total = defaultdict(Counter)
    user_kc_correct = defaultdict(Counter)

    for _, row in df_train.iterrows():
        u = int(row["user_id"])
        i = int(row["item_id"])
        y = 1 if float(row["score"]) >= 0.5 else 0

        item_total[i] += 1
        item_correct[i] += y
        user_total[u] += 1
        user_correct[u] += y

        for kc in item2kcs.get(i, []):
            user_kc_total[u][kc] += 1
            user_kc_correct[u][kc] += y

    item_acc = {i: item_correct[i] / item_total[i] for i in item_total}
    item_diff = {i: 1.0 - item_acc[i] for i in item_total}
    user_acc = {u: user_correct[u] / user_total[u] for u in user_total}
    return item_total, item_acc, item_diff, user_acc, user_kc_total, user_kc_correct


def user_mastery_on_item(user_id: int, item_id: int, item2kcs, user_acc, user_kc_total, user_kc_correct, min_user_kc_logs: int) -> float:
    """估计学生对某道候选题的掌握程度"""
    kcs = item2kcs.get(item_id, [])
    fallback = user_acc.get(user_id, 0.5)
    if not kcs:
        return fallback

    vals = []
    for kc in kcs:
        total = user_kc_total[user_id][kc]
        if total >= min_user_kc_logs:
            vals.append(user_kc_correct[user_id][kc] / total)
        else:
            vals.append(fallback)
    return float(np.mean(vals)) if vals else fallback


def weak_kcs_for_user(user_id: int, user_kc_total, user_kc_correct, min_user_kc_logs: int, weak_kc_threshold: float) -> Set[int]:
    """找学生薄弱知识点"""
    weak = set()
    for kc, total in user_kc_total[user_id].items():
        if total < min_user_kc_logs:
            continue
        acc = user_kc_correct[user_id][kc] / total
        if acc <= weak_kc_threshold:
            weak.add(kc)
    return weak


def generate_cf_rows(args):
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    train_path = os.path.join(args.dataset_dir, args.train_file)
    valid_path = os.path.join(args.dataset_dir, "valid.csv")
    test_path = os.path.join(args.dataset_dir, "test.csv")
    item_path = os.path.join(args.dataset_dir, "item.csv")

    df_train = safe_read_csv(train_path)
    df_valid = safe_read_csv(valid_path) if os.path.exists(valid_path) else pd.DataFrame(columns=["user_id", "item_id", "score"])
    df_test = safe_read_csv(test_path) if os.path.exists(test_path) else pd.DataFrame(columns=["user_id", "item_id", "score"])
    df_item = safe_read_csv(item_path)

    if df_train.empty or df_item.empty:
        raise ValueError("train.csv and item.csv must not be empty")

    item2kcs = build_item_meta(df_item)
    item_total, item_acc, item_diff, user_acc, user_kc_total, user_kc_correct = compute_stats(df_train, item2kcs)

    real_neg = int((df_train["score"].astype(float) < 0.5).sum())
    real_pos = int((df_train["score"].astype(float) >= 0.5).sum())
    target_cf = int(real_neg * args.cf_ratio)
    target_cf = max(0, min(target_cf, real_pos))

    all_real_pairs = make_pair_set(df_train, df_valid, df_test)
    used_pairs = set(all_real_pairs)

    valid_items = [
        i for i, c in item_total.items()
        if c >= args.min_item_logs and i in item2kcs and len(item2kcs[i]) > 0
    ]
    if not valid_items:
        raise ValueError("No valid candidate items. Try lowering --min-item-logs.")

    kc_to_items = defaultdict(list)
    for item_id in valid_items:
        for kc in item2kcs[item_id]:
            kc_to_items[kc].append(item_id)

    df_pos = df_train[df_train["score"].astype(float) >= 0.5].copy()
    rows = df_pos.to_dict("records")
    rng.shuffle(rows)
    rows.sort(key=lambda r: item_diff.get(int(r["item_id"]), 0.5), reverse=True)

    cf_rows = []
    cf_per_user = Counter()
    rejection = Counter()

    for row in rows:
        if len(cf_rows) >= target_cf:
            break

        u = int(row["user_id"])
        src_i = int(row["item_id"])

        if cf_per_user[u] >= args.max_cf_per_user:
            rejection["max_cf_per_user"] += 1
            continue

        src_kcs = set(item2kcs.get(src_i, []))
        if not src_kcs:
            rejection["src_no_kc"] += 1
            continue

        src_diff = item_diff.get(src_i, 0.5)
        weak_kcs = weak_kcs_for_user(u, user_kc_total, user_kc_correct, args.min_user_kc_logs, args.weak_kc_threshold)

        candidate_set = set()
        for kc in src_kcs:
            candidate_set.update(kc_to_items.get(kc, []))
        for kc in weak_kcs:
            candidate_set.update(kc_to_items.get(kc, []))

        scored = []
        for j in candidate_set:
            j = int(j)
            if j == src_i:
                continue
            if (u, j) in used_pairs:
                rejection["seen_pair"] += 1
                continue

            cand_kcs = set(item2kcs.get(j, []))
            if not cand_kcs:
                rejection["cand_no_kc"] += 1
                continue

            overlap = len(src_kcs & cand_kcs)
            weak_overlap = len(weak_kcs & cand_kcs)
            if overlap <= 0 and weak_overlap <= 0:
                rejection["no_overlap"] += 1
                continue

            cand_diff = item_diff.get(j, 0.5)
            mastery = user_mastery_on_item(u, j, item2kcs, user_acc, user_kc_total, user_kc_correct, args.min_user_kc_logs)
            diff_gap = cand_diff - src_diff

            if diff_gap < args.min_difficulty_gap and mastery > args.max_mastery:
                rejection["not_hard_or_weak"] += 1
                continue

            concept_drift_penalty = max(0.0, 1.0 - overlap / max(1, len(src_kcs | cand_kcs)))
            plausibility = (
                (1.0 - mastery)
                + cand_diff
                + 0.15 * min(weak_overlap, 3)
                + 0.10 * min(overlap, 3)
                + max(0.0, diff_gap)
                - 0.10 * concept_drift_penalty
            )
            if plausibility < args.min_plausibility:
                rejection["low_plausibility"] += 1
                continue

            scored.append((plausibility, j, cand_diff, mastery, overlap, weak_overlap, diff_gap))

        if not scored:
            rejection["no_scored_candidate"] += 1
            continue

        scored.sort(reverse=True, key=lambda x: x[0])
        top = scored[: max(1, args.sample_top_k)]

        if args.selection == "best":
            chosen = top[0]
        else:
            weights = np.array([max(1e-6, x[0]) for x in top], dtype=np.float64)
            weights = weights / weights.sum()
            chosen = top[int(np.random.choice(len(top), p=weights))]

        plausibility, j, cand_diff, mastery, overlap, weak_overlap, diff_gap = chosen
        if (u, int(j)) in used_pairs:
            rejection["seen_pair_after_selection"] += 1
            continue

        cf_rows.append({
            "user_id": u,
            "item_id": int(j),
            "score": 0,
            "is_cf": 1,
            "sample_weight": float(args.cf_sample_weight),
            "src_item_id": int(src_i),
            "plausibility": float(plausibility),
            "cand_diff": float(cand_diff),
            "src_diff": float(src_diff),
            "mastery": float(mastery),
            "overlap": int(overlap),
            "weak_overlap": int(weak_overlap),
            "diff_gap": float(diff_gap),
        })
        used_pairs.add((u, int(j)))
        cf_per_user[u] += 1

    cf_columns = [
        "user_id", "item_id", "score", "is_cf", "sample_weight", "src_item_id",
        "plausibility", "cand_diff", "src_diff", "mastery", "overlap", "weak_overlap", "diff_gap",
    ]
    df_cf = pd.DataFrame(cf_rows, columns=cf_columns)

    df_real = df_train[["user_id", "item_id", "score"]].copy()
    df_real["is_cf"] = 0
    df_real["sample_weight"] = 1.0
    df_real["src_item_id"] = -1
    df_aug = pd.concat([df_real, df_cf], ignore_index=True)

    summary = {
        "dataset_dir": os.path.abspath(args.dataset_dir),
        "train_file": args.train_file,
        "output_train": os.path.abspath(args.output_train),
        "output_cf": os.path.abspath(args.output_cf),
        "seed": args.seed,
        "params": vars(args),
        "original": {
            "rows": int(len(df_train)),
            "positive": real_pos,
            "negative": real_neg,
            "positive_rate": float(real_pos / max(1, len(df_train))),
            "users": int(df_train["user_id"].nunique()),
            "items": int(df_train["item_id"].nunique()),
        },
        "target_cf": target_cf,
        "generated_cf": int(len(df_cf)),
        "augmented": {
            "rows": int(len(df_aug)),
            "positive": int((df_aug["score"].astype(float) >= 0.5).sum()),
            "negative": int((df_aug["score"].astype(float) < 0.5).sum()),
            "positive_rate": float((df_aug["score"].astype(float) >= 0.5).mean()) if len(df_aug) else 0.0,
        },
        "candidate_items": int(len(valid_items)),
        "rejection_counts": dict(rejection),
        "cf_per_user": {
            "users_with_cf": int(len(cf_per_user)),
            "max": int(max(cf_per_user.values())) if cf_per_user else 0,
            "mean": float(np.mean(list(cf_per_user.values()))) if cf_per_user else 0.0,
        },
    }
    return df_cf, df_aug, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--train-file", default="train.csv")
    parser.add_argument("--output-train", default=None, help="Default: <dataset-dir>/train_cf.csv")
    parser.add_argument("--output-cf", default=None, help="Default: <dataset-dir>/cf_negative.csv")
    parser.add_argument("--summary-output", default=None, help="Default: <dataset-dir>/cf_summary.json")

    parser.add_argument("--cf-ratio", type=float, default=0.3, help="new CF negatives = real train negatives * cf_ratio")
    parser.add_argument("--max-cf-per-user", type=int, default=20)
    parser.add_argument("--min-item-logs", type=int, default=5)
    parser.add_argument("--min-user-kc-logs", type=int, default=2)
    parser.add_argument("--weak-kc-threshold", type=float, default=0.60)
    parser.add_argument("--max-mastery", type=float, default=0.55)
    parser.add_argument("--min-difficulty-gap", type=float, default=0.10)
    parser.add_argument("--min-plausibility", type=float, default=1.00)
    parser.add_argument("--sample-top-k", type=int, default=20)
    parser.add_argument("--selection", choices=["best", "weighted"], default="best")
    parser.add_argument("--cf-sample-weight", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    args.dataset_dir = os.path.abspath(args.dataset_dir)
    args.output_train = resolve_dataset_output(args.dataset_dir, args.output_train, "train_cf.csv")
    args.output_cf = resolve_dataset_output(args.dataset_dir, args.output_cf, "cf_negative.csv")
    args.summary_output = resolve_dataset_output(args.dataset_dir, args.summary_output, "cf_summary.json")

    df_cf, df_aug, summary = generate_cf_rows(args)

    os.makedirs(os.path.dirname(args.output_train), exist_ok=True)
    df_cf.to_csv(args.output_cf, index=False)
    df_aug.to_csv(args.output_train, index=False)
    with open(args.summary_output, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Counterfactual generation done.")
    print("generated cf rows:", len(df_cf))
    print("augmented train ->", args.output_train)
    print("cf only ->", args.output_cf)
    print("summary ->", args.summary_output)
    print("original positive_rate:", summary["original"]["positive_rate"])
    print("augmented positive_rate:", summary["augmented"]["positive_rate"])


if __name__ == "__main__":
    main()
