#!/usr/bin/env python
"""Flatten numeric fields from structured profile JSONL into an aligned matrix."""

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


def flatten_numeric(value: Any, prefix: str, out: dict[str, float]) -> None:
    if isinstance(value, bool):
        out[prefix] = float(value)
    elif isinstance(value, (int, float)) and np.isfinite(float(value)):
        out[prefix] = float(value)
    elif isinstance(value, dict):
        for key, child in value.items():
            if key in {"evidence", "reasoning", "summarization", "prompt"}:
                continue
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flatten_numeric(child, child_prefix, out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--id-key", required=True, choices=["user_id", "item_id"])
    parser.add_argument("--num-entities", required=True, type=int)
    args = parser.parse_args()

    records = []
    keys = set()
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            profile = obj.get("profile", {})
            values = {}
            flatten_numeric(profile, "profile", values)
            records.append((int(obj[args.id_key]), values))
            keys.update(values)

    columns = sorted(keys)
    matrix = np.zeros((args.num_entities, len(columns)), dtype=np.float32)
    seen = set()
    for row_id, values in records:
        if row_id < 0 or row_id >= args.num_entities:
            raise ValueError(f"{args.id_key}={row_id} out of range")
        for j, key in enumerate(columns):
            if key in values:
                matrix[row_id, j] = values[key]
        seen.add(row_id)

    if len(seen) != args.num_entities:
        print(f"warning: missing {args.num_entities - len(seen)} entities")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(matrix, f)
    print(f"saved {args.output}: shape={matrix.shape}, features={len(columns)}")


if __name__ == "__main__":
    main()
