import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from tqdm import tqdm


def read_text(path: str) -> str:
    """读取普通文本文件"""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_prompts(path: str) -> List[Dict[str, Any]]:
    """读取 jsonl 格式的 prompt 文件"""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e
    return records


def ensure_parent_dir(path: str) -> None:
    """确保输出文件所在目录存在"""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def get_record_id(record: Dict[str, Any], idx: int) -> Tuple[str, Any]:
    """获取一条 prompt 记录的唯一标识"""
    if "user_id" in record:
        return "user_id", record["user_id"]
    if "item_id" in record:
        return "item_id", record["item_id"]
    if "_record_index" in record:
        return "_record_index", record["_record_index"]
    return "_record_index", idx


def load_processed_keys(output_path: str) -> set:
    """从已有输出文件中读取已经处理过的记录 key"""
    done = set()
    if not os.path.exists(output_path):
        return done
    with open(output_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if "user_id" in obj:
                done.add(("user_id", obj["user_id"]))
            elif "item_id" in obj:
                done.add(("item_id", obj["item_id"]))
            elif "_record_index" in obj:
                done.add(("_record_index", obj["_record_index"]))
            else:
                done.add(("_record_index", idx))
    return done


def extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """从模型输出文本中抽取第一个 JSON object"""
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()

    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    start = raw.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(raw)):
        ch = raw[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                span = raw[start:i + 1]
                try:
                    obj = json.loads(span)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    return None
    return None


def canonical_json_response(text: str, response_mode: str = "text") -> str:
    """把模型输出统一整理成标准 JSON 字符串"""
    obj = extract_first_json_object(text)
    if obj is None:
        fallback = {
            "summarization": text.strip(),
            "reasoning": "The model output was not valid JSON; the raw text was preserved."
        }
        return json.dumps(fallback, ensure_ascii=False)

    if response_mode == "structured":
        return json.dumps(obj, ensure_ascii=False)

    out = {
        "summarization": str(obj.get("summarization", "")),
        "reasoning": str(obj.get("reasoning", "")),
    }
    for k, v in obj.items():
        if k not in out:
            out[k] = v
    return json.dumps(out, ensure_ascii=False)


def call_ollama_chat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: int = 600,
    temperature: Optional[float] = 0.0,
    num_predict: Optional[int] = None,
) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,
    }
    # 固定使用 Ollama JSON 模式，让模型尽量直接返回 JSON。
    payload["format"] = "json"

    options: Dict[str, Any] = {}
    if temperature is not None:
        options["temperature"] = float(temperature)
    if num_predict is not None:
        options["num_predict"] = int(num_predict)
    if options:
        payload["options"] = options

    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"]


def repair_json_if_needed(
    text: str,
    base_url: str,
    model: str,
    timeout: int,
    max_retries: int,
    sleep_seconds: float,
    response_mode: str,
) -> str:
    obj = extract_first_json_object(text)
    if response_mode == "structured" and obj is not None:
        return canonical_json_response(text, response_mode=response_mode)
    if obj is not None and ("summarization" in obj or "reasoning" in obj):
        return canonical_json_response(text, response_mode=response_mode)

    repair_system = "You are a strict JSON repair tool. Return only valid JSON."
    if response_mode == "structured":
        repair_user = f"""
Convert the following text into exactly one valid JSON object. Preserve the
original structured fields whenever possible. Do not output markdown or extra text.

Text:
{text}
""".strip()
    else:
        repair_user = f"""
Convert the following text into exactly one valid JSON object with string fields
"summarization" and "reasoning". Do not output markdown or extra text.

Text:
{text}
""".strip()
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            repaired = call_ollama_chat(
                base_url=base_url,
                model=model,
                system_prompt=repair_system,
                user_prompt=repair_user,
                timeout=timeout,
                temperature=0.0,
            )
            return canonical_json_response(repaired, response_mode=response_mode)
        except Exception as e:
            last_err = e
            print(f"[WARN] JSON repair attempt {attempt}/{max_retries} failed: {e}", file=sys.stderr)
            if attempt < max_retries:
                time.sleep(sleep_seconds)

    fallback = {
        "summarization": text.strip(),
        "reasoning": f"JSON repair failed; raw output preserved. Last error: {last_err}",
    }
    return json.dumps(fallback, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system-prompt", type=str, required=True)
    parser.add_argument("--prompts", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--model", type=str, default="qwen3:4b")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--sleep-seconds", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-predict", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--response-mode",
        choices=["text", "structured"],
        default="text",
        help="Use 'structured' for arbitrary JSON profiles instead of summarization/reasoning profiles.",
    )
    args = parser.parse_args()

    system_prompt = read_text(args.system_prompt)
    records = read_prompts(args.prompts)
    if args.limit is not None:
        records = records[:args.limit]

    ensure_parent_dir(args.output)
    processed = load_processed_keys(args.output)

    print(f"Total prompts to process: {len(records)}")
    print(f"Already processed: {len(processed)}")
    print("-" * 60)

    success_count = 0
    skip_count = 0
    fail_count = 0

    with open(args.output, "a", encoding="utf-8") as fout:
        for idx, record in enumerate(tqdm(records, desc="Generating")):
            key = get_record_id(record, idx)
            if key in processed:
                skip_count += 1
                continue
            if "prompt" not in record:
                print(f"[SKIP] idx={idx}, key={key}: missing prompt", file=sys.stderr)
                fail_count += 1
                continue

            response_text = None
            last_err = None
            for attempt in range(1, args.max_retries + 1):
                try:
                    raw = call_ollama_chat(
                        base_url=args.base_url,
                        model=args.model,
                        system_prompt=system_prompt,
                        user_prompt=str(record["prompt"]),
                        timeout=args.timeout,
                        temperature=args.temperature,
                        num_predict=args.num_predict,
                    )
                    response_text = repair_json_if_needed(
                        raw,
                        base_url=args.base_url,
                        model=args.model,
                        timeout=args.timeout,
                        max_retries=args.max_retries,
                        sleep_seconds=args.sleep_seconds,
                        response_mode=args.response_mode,
                    )
                    break
                except Exception as e:
                    last_err = e
                    print(f"\n[WARN] idx={idx}, key={key}, attempt={attempt}/{args.max_retries}, error={e}", file=sys.stderr)
                    if attempt < args.max_retries:
                        time.sleep(args.sleep_seconds)

            if response_text is None:
                print(f"[SKIP] idx={idx}, key={key}, failed after {args.max_retries} retries: {last_err}", file=sys.stderr)
                fail_count += 1
                continue

            out_obj = dict(record)
            out_obj["summarization"] = response_text
            if args.response_mode == "structured":
                out_obj["profile"] = json.loads(response_text)
            if key[0] == "_record_index" and "_record_index" not in out_obj:
                out_obj["_record_index"] = idx

            fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
            fout.flush()
            os.fsync(fout.fileno())

            processed.add(key)
            success_count += 1
            if success_count == 1:
                print(f"Saved to: {args.output}")
                print("First sample done.")

    print("-" * 60)
    print(f"Finished. New success: {success_count}, skipped-existing: {skip_count}, failed: {fail_count}")
    print(f"Output file: {args.output}")


if __name__ == "__main__":
    main()
