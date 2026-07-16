import os
import re
import json
import ast
import argparse
from collections import Counter, defaultdict
import numpy as np
import pandas as pd


MAX_USER_HISTORY = 100
MAX_USER_WRONG = 30
MAX_USER_CORRECT = 30
MAX_RECENT = 50
MAX_CONCEPT_STATS = 30
MAX_ITEM_HISTORY_EXAMPLES = 0
JSON_SEPARATORS = (",", ":")


def timestamp_sort_value(x):
    """把 timestamp 转成可排序的数字"""
    try:
        if x is None or pd.isna(x):
            return -1.0
    except Exception:
        pass
    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return -1.0
    try:
        return float(s)
    except Exception:
        return -1.0


def safe_str(x):
    """把任意值安全地转成干净字符串"""
    if pd.isna(x):
        return ""
    s = str(x)
    s = re.sub(r"<!--.*?-->", " ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    s = s.replace("&quot;", '"').replace("&#39;", "'")
    s = s.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return " ".join(s.split())


def clean_json_value(v):
    """递归清洗 JSON-like 数据"""
    if isinstance(v, dict):
        return {safe_str(k): clean_json_value(val) for k, val in v.items()}
    if isinstance(v, list):
        return [clean_json_value(i) for i in v]
    if isinstance(v, str):
        return safe_str(v)
    return v


def ensure_parent_dir(path):
    """确保输出文件的父目录存在"""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def normalize_profile_value(value):
    """把 profile/summarization 字段整理成可放回 prompt 的 JSON 值。"""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        try:
            return json.loads(text)
        except Exception:
            return text
    return clean_json_value(value)


def load_first_pass_profiles(path, id_key):
    """读取第一次 LLM profile，供第二轮 prompt 使用。"""
    profiles = {}
    if not path:
        return profiles
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if id_key not in obj:
                raise KeyError(f"Missing {id_key} at {path}:{line_no}")
            if "profile" in obj:
                profile = normalize_profile_value(obj["profile"])
            elif "summarization" in obj:
                profile = normalize_profile_value(obj["summarization"])
            else:
                raise KeyError(f"Missing profile/summarization at {path}:{line_no}")
            profiles[int(obj[id_key])] = profile
    return profiles


def safe_parse_knowledge(x):
    """安全解析 item.csv 里的 knowledge_code 字段"""
    if pd.isna(x):
        return []
    if isinstance(x, list):
        values = x
    else:
        s = str(x).strip()
        if not s:
            return []
        try:
            v = ast.literal_eval(s)
            values = v if isinstance(v, list) else [v]
        except Exception:
            values = [i.strip() for i in s.split(",") if i.strip()] if "," in s else [s]
    result, seen = [], set()
    for v in values:
        try:
            k = int(v)
        except Exception:
            k = v
        if k not in seen:
            seen.add(k)
            result.append(k)
    return result


def safe_parse_json_value(x):
    """安全解析 item.csv 里的 option / answer 等字段"""
    if pd.isna(x):
        return ""
    if isinstance(x, (dict, list)):
        return clean_json_value(x)
    s = safe_str(x)
    if not s:
        return ""
    try:
        return clean_json_value(json.loads(s))
    except Exception:
        pass
    try:
        return clean_json_value(ast.literal_eval(s))
    except Exception:
        return s


def load_item_meta(df_item):
    """从 item.csv 读取题目信息，整理成 item_id -> metadata 的字典"""
    item_meta = {}
    for _, row in df_item.iterrows():
        item_id = int(row["item_id"])
        concepts = safe_parse_knowledge(row["knowledge_code"]) if "knowledge_code" in df_item.columns else []
        item_meta[item_id] = {
            "content": safe_str(row.get("content", f"exercise_{item_id}")),
            "option": safe_parse_json_value(row.get("option", "")),
            "correct_answer": safe_parse_json_value(row.get("answer", "")),
            "exercise_type": safe_str(row.get("typetext", "")),
            "concepts": concepts,
        }
    return item_meta


def compact_exercise_record(row, item_meta):
    """把 train.csv 的一条交互记录压缩成适合放进 prompt 的小字典。"""
    item_id = int(row["item_id"])
    score = float(row["score"])
    meta = item_meta.get(item_id, {})
    record = {
        "item_id": item_id,
        "content": meta.get("content", f"exercise_{item_id}"),
        "option": meta.get("option", ""),
        "type": meta.get("exercise_type", ""),
        "concept": meta.get("concepts", []),
        "answer": 1 if score >= 0.5 else 0,
    }
    if "timestamp" in row.index:
        ts = safe_str(row.get("timestamp", ""))
        if ts:
            record["timestamp"] = ts
    return record


def compute_answer_stats(records):
    """统计一组答题记录的整体表现。"""
    total = len(records)
    correct = sum(int(r["answer"]) for r in records)
    wrong = total - correct
    return {
        "num_attempts": int(total),
        "correct": int(correct),
        "wrong": int(wrong),
        "correct_rate": round(correct / max(1, total), 4),
    }


def compute_user_concept_stats(records):
    """统计某个学生在各知识点上的表现。"""
    total = Counter()
    correct = Counter()
    for r in records:
        y = int(r["answer"])
        for c in r.get("concept", []):
            total[c] += 1
            correct[c] += y
    stats = []
    for c, n in total.items():
        stats.append({
            "concept": c,
            "attempts": int(n),
            "correct": int(correct[c]),
            "correct_rate": round(correct[c] / max(1, n), 4),
        })
    stats.sort(key=lambda x: (x["attempts"], abs(x["correct_rate"] - 0.5)), reverse=True)
    return stats[:MAX_CONCEPT_STATS]


def select_user_history(records):
    """为学生 prompt 选择代表性历史记录。"""
    recent = records[-MAX_RECENT:]
    wrong = [x for x in reversed(records) if x["answer"] == 0][:MAX_USER_WRONG]
    correct = [x for x in reversed(records) if x["answer"] == 1][:MAX_USER_CORRECT]
    selected = []
    used = set()

    def add_group(group):
        """按顺序加入候选记录，并用对象 id 去重。"""
        for x in group:
            if len(selected) >= MAX_USER_HISTORY:
                return
            key = id(x)
            if key in used:
                continue
            used.add(key)
            selected.append(x)

    add_group(recent)
    add_group(wrong)
    add_group(correct)
    add_group(reversed(records))
    selected_ids = {id(x) for x in selected}
    ordered = [x for x in records if id(x) in selected_ids]
    return ordered[-MAX_USER_HISTORY:]


def build_user_prompts(df_train, item_meta, out_path, first_pass_profiles=None):
    """构造学生画像 prompts"""
    first_pass_profiles = first_pass_profiles or {}
    user_records = defaultdict(list)
    for _, row in df_train.iterrows():
        user_id = int(row["user_id"])
        user_records[user_id].append(compact_exercise_record(row, item_meta))
    ensure_parent_dir(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        for user_id in sorted(user_records.keys()):
            records = user_records[user_id]
            payload = {
                "overall": compute_answer_stats(records),
                "recent_overall": compute_answer_stats(records[-MAX_RECENT:]),
                "concept_stats": compute_user_concept_stats(records),
                "representative_history": select_user_history(records),
                "history_selection": {
                    "max_user_history": MAX_USER_HISTORY,
                    "max_recent": MAX_RECENT,
                    "max_wrong": MAX_USER_WRONG,
                    "max_correct": MAX_USER_CORRECT,
                    "strategy": "full-history statistics + recent/wrong/correct representative samples",
                },
            }
            if user_id in first_pass_profiles:
                payload["first_pass_profile"] = first_pass_profiles[user_id]
                payload["second_pass_instruction"] = (
                    "Use first_pass_profile as a prior profile to check and refine. "
                    "Do not blindly copy it; raw statistics and representative_history are authoritative."
                )
            prompt = "STUDENT LEARNING DATA:\n" + json.dumps(payload, ensure_ascii=False, separators=JSON_SEPARATORS)
            f.write(json.dumps({"user_id": user_id, "prompt": prompt}, ensure_ascii=False, separators=JSON_SEPARATORS) + "\n")


def build_item_prompts(df_train, item_meta, out_path, first_pass_profiles=None):
    """构造题目画像 prompts。"""
    first_pass_profiles = first_pass_profiles or {}
    item_records = defaultdict(list)
    user_total = Counter()
    user_correct = Counter()
    for _, row in df_train.iterrows():
        u = int(row["user_id"])
        i = int(row["item_id"])
        y = 1 if float(row["score"]) >= 0.5 else 0
        item_records[i].append({"student_id": u, "answer": y})
        user_total[u] += 1
        user_correct[u] += y
    ensure_parent_dir(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        for item_id in sorted(item_records.keys()):
            meta = item_meta.get(item_id, {})
            logs = item_records[item_id]
            answers = [x["answer"] for x in logs]
            num_attempts = len(answers)
            correct_cnt = int(sum(answers))
            correct_users = [x["student_id"] for x in logs if x["answer"] == 1]
            wrong_users = [x["student_id"] for x in logs if x["answer"] == 0]

            def avg_user_rate(users):
                """计算一组学生的历史平均正确率。"""
                vals = [user_correct[u] / max(1, user_total[u]) for u in users if user_total[u] > 0]
                return round(float(np.mean(vals)), 4) if vals else None
                
            payload = {
                # basic_information 是题目本身的信息。
                "basic_information": {
                    "exercise_content": meta.get("content", f"exercise_{item_id}"),
                    "option": meta.get("option", ""),
                    "correct_answer": meta.get("correct_answer", ""),
                    "exercise_type": meta.get("exercise_type", ""),
                    "related_concept": meta.get("concepts", []),
                },
                # response_statistics 是训练集中这道题的作答统计。
                "response_statistics": {
                    "num_attempts": int(num_attempts),
                    "correct": int(correct_cnt),
                    "wrong": int(num_attempts - correct_cnt),
                    "correct_rate": round(correct_cnt / max(1, num_attempts), 4),
                    "avg_history_correct_rate_of_correct_students": avg_user_rate(correct_users),
                    "avg_history_correct_rate_of_wrong_students": avg_user_rate(wrong_users),
                },
            }
            if item_id in first_pass_profiles:
                payload["first_pass_profile"] = first_pass_profiles[item_id]
                payload["second_pass_instruction"] = (
                    "Use first_pass_profile as a prior profile to check and refine. "
                    "Do not blindly copy it; exercise content and response_statistics are authoritative."
                )

            # 默认不加入具体学生列表。如果 MAX_ITEM_HISTORY_EXAMPLES > 0，则额外保留少量样本反馈。
            if MAX_ITEM_HISTORY_EXAMPLES > 0:
                payload["sample_feedback"] = logs[:MAX_ITEM_HISTORY_EXAMPLES]
            prompt = "EXERCISE DATA:\n" + json.dumps(payload, ensure_ascii=False, separators=JSON_SEPARATORS)
            f.write(json.dumps({"item_id": item_id, "prompt": prompt}, ensure_ascii=False, separators=JSON_SEPARATORS) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--user-output", type=str, required=True)
    parser.add_argument("--item-output", type=str, required=True)
    parser.add_argument("--user-first-pass-profile", type=str, default=None)
    parser.add_argument("--item-first-pass-profile", type=str, default=None)
    args = parser.parse_args()

    train_path = os.path.join(args.dataset_dir, "train.csv")
    item_path = os.path.join(args.dataset_dir, "item.csv")
    df_train = pd.read_csv(train_path)
    if "timestamp" in df_train.columns:
        df_train["_ts_sort"] = df_train["timestamp"].map(timestamp_sort_value)
        df_train = (
            df_train.sort_values(["user_id", "_ts_sort", "item_id"], kind="mergesort")
                    .drop(columns=["_ts_sort"])
                    .reset_index(drop=True)
        )
    df_item = pd.read_csv(item_path)

    item_meta = load_item_meta(df_item)
    user_first_pass_profiles = load_first_pass_profiles(args.user_first_pass_profile, "user_id")
    item_first_pass_profiles = load_first_pass_profiles(args.item_first_pass_profile, "item_id")
    build_user_prompts(df_train, item_meta, args.user_output, first_pass_profiles=user_first_pass_profiles)
    build_item_prompts(df_train, item_meta, args.item_output, first_pass_profiles=item_first_pass_profiles)

    print("done")
    print("dataset dir ->", args.dataset_dir)
    print("user prompts ->", args.user_output)
    print("item prompts ->", args.item_output)
    print("train shape ->", df_train.shape)
    print("item shape ->", df_item.shape)
    print("item.csv columns ->", df_item.columns.tolist())
    print("MAX_USER_HISTORY ->", MAX_USER_HISTORY)
    print("MAX_USER_WRONG ->", MAX_USER_WRONG)
    print("MAX_USER_CORRECT ->", MAX_USER_CORRECT)
    print("MAX_RECENT ->", MAX_RECENT)
    print("user first pass profiles ->", len(user_first_pass_profiles))
    print("item first pass profiles ->", len(item_first_pass_profiles))


if __name__ == "__main__":
    main()
