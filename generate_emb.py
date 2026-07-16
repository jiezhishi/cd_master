import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import requests
from tqdm import tqdm


class Colors:
    GREEN = "\033[92m"
    END = "\033[0m"


def profile_value_to_text(value: Any) -> str:
    """把 profile 字段转成适合 embedding 的自然文本"""
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        try:
            inner = json.loads(text)
        except Exception:
            return text
        return profile_value_to_text(inner)
    if isinstance(value, dict):
        parts: List[str] = []
        if value.get("summarization"):
            parts.append("summarization: " + str(value["summarization"]).strip())
        if value.get("reasoning"):
            parts.append("reasoning: " + str(value["reasoning"]).strip())
        for key, val in value.items():
            if key in {"summarization", "reasoning"}:
                continue
            text = profile_value_to_text(val)
            if text:
                parts.append(f"{key}: {text}")
        if parts:
            return "\n".join(parts)
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        parts = [profile_value_to_text(v) for v in value]
        return " ".join(p for p in parts if p)
    return str(value)


def read_profile_records(input_path: str, id_key: str, profile_field: str) -> Tuple[List[int], List[str]]:
    """读取 profile JSONL，并构造每个 user/item 的 embedding 输入文本。"""
    ids: List[int] = []
    texts: List[str] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj: Dict[str, Any] = json.loads(line)
            if id_key not in obj:
                raise KeyError(
                    f"Missing id key '{id_key}' at line {line_no} in {input_path}. "
                    f"Available keys: {list(obj.keys())}"
                )
            row_id = int(obj[id_key])
            field = profile_field
            if field == "auto":
                field = "profile" if "profile" in obj else "summarization"
            if field not in obj:
                raise KeyError(
                    f"Missing profile field '{field}' at line {line_no} in {input_path}. "
                    f"Available keys: {list(obj.keys())}"
                )
            text = profile_value_to_text(obj[field])
            if not text:
                raise ValueError(f"Empty profile text at line {line_no} in {input_path}")
            ids.append(row_id)
            texts.append(text)
    return ids, texts


def embed_batch_ollama(base_url: str, model_name: str, texts: List[str], timeout: int) -> np.ndarray:
    """调用 Ollama embedding 接口，批量生成 embedding"""
    url = f"{base_url.rstrip('/')}/api/embed"
    payload = {
        "model": model_name,
        "input": texts,
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if "embeddings" in data:
        return np.asarray(data["embeddings"], dtype=np.float32)
    if "embedding" in data:
        return np.asarray([data["embedding"]], dtype=np.float32)
    raise ValueError(f"Unexpected Ollama embed response: {data}")


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """对 embedding 做 L2 归一化"""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return embeddings / norms


def align_embeddings_by_id(
    ids: List[int],
    embeddings: np.ndarray,
    num_entities: int,
    id_key: str,
) -> np.ndarray:
    """把 embedding 按 user_id/item_id 放到矩阵对应行"""
    dim = int(embeddings.shape[1])
    out = np.zeros((num_entities, dim), dtype=np.float32)
    seen = np.zeros(num_entities, dtype=bool)
    duplicate_count = 0
    for row_id, emb in zip(ids, embeddings):
        if row_id < 0 or row_id >= num_entities:
            raise ValueError(
                f"{id_key}={row_id} out of range [0, {num_entities}). "
                f"Please check --num-entities."
            )
        if seen[row_id]:
            duplicate_count += 1
        out[row_id] = emb
        seen[row_id] = True
    if duplicate_count > 0:
        print(f"[WARN] duplicate ids found: {duplicate_count}. Later records overwrite earlier ones.")
    missing = np.where(~seen)[0]
    if len(missing) > 0:
        print(f"[WARN] missing {len(missing)} ids; examples={missing[:10].tolist()}")
        print("[WARN] missing rows are filled with zero vectors.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input profile jsonl file.")
    parser.add_argument("--output", required=True, help="Output pkl path.")
    parser.add_argument(
        "--id-key",
        required=True,
        choices=["user_id", "item_id"],
        help="ID key used to align rows: user_id or item_id.",
    )
    parser.add_argument(
        "--num-entities",
        type=int,
        required=True,
        help="Output row count, e.g. student_cnt or problem_cnt.",
    )
    parser.add_argument(
        "--model-name",
        default="qwen3-embedding:4b",
        help="Ollama embedding model name.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size.",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Request timeout in seconds.",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="L2-normalize embeddings.",
    )
    parser.add_argument(
        "--profile-field",
        default="auto",
        help="Profile field to embed. Default 'auto' uses profile when present, otherwise summarization.",
    )
    args = parser.parse_args()
    ids, texts = read_profile_records(input_path=args.input, id_key=args.id_key, profile_field=args.profile_field)
    if not texts:
        raise ValueError(f"No texts found in {args.input}")
    print(Colors.GREEN + "Encoding Semantic Representations with Ollama" + Colors.END)
    print("---------------------------------------------------")
    print("ID key:", args.id_key)
    print("Number of profile records:", len(texts))
    print(Colors.GREEN + "First text used for embedding:" + Colors.END)
    print(texts[0])
    print("---------------------------------------------------")
    all_embeddings: List[np.ndarray] = []
    total = len(texts)
    for start in tqdm(range(0, total, args.batch_size), desc=f"Embedding {args.id_key}"):
        end = min(start + args.batch_size, total)
        batch_emb = embed_batch_ollama(
            base_url=args.base_url,
            model_name=args.model_name,
            texts=texts[start:end],
            timeout=args.timeout,
        )
        all_embeddings.append(batch_emb)
    embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32)
    if args.normalize:
        embeddings = normalize_embeddings(embeddings).astype(np.float32)
    embeddings = align_embeddings_by_id(
        ids=ids,
        embeddings=embeddings,
        num_entities=int(args.num_entities),
        id_key=args.id_key,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(embeddings.astype(np.float32), f)
    print(Colors.GREEN + "Encoded Semantic Representation Shape:" + Colors.END)
    print(embeddings.shape)
    print(Colors.GREEN + "Saved to:" + Colors.END, str(output_path))


if __name__ == "__main__":
    main()
