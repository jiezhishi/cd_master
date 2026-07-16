# Structured LLM Profile Experiment

This document records the structured LLM profile experiment on branch:

```text
experiment/structured-llm-profiles
```

Base branch:

```text
experiment/improvements
```

The original `master` and `experiment/improvements` snapshots are unchanged. The structured-output changes are isolated in this branch and were pushed to GitHub.

## Change Summary

Added a two-pass structured LLM profile workflow:

- First pass: generate structured numeric profiles from raw student/item prompts.
- Second pass: rebuild prompts with `first_pass_profile`, then ask the LLM to refine the profile.
- Embedding step: convert the structured `profile` object into stable text and embed it.

Changed files:

```text
build_prompt.py
generate_profile.py
generate_emb.py
prompts/exer_struct_system_prompt.txt
prompts/user_struct_system_prompt.txt
```

Important behavior:

- `generate_profile.py --response-mode structured` accepts arbitrary JSON objects instead of forcing `summarization` and `reasoning`.
- Structured outputs are stored in both:
  - `summarization`: JSON string, kept for backward compatibility.
  - `profile`: parsed JSON object, preferred by new code.
- `build_prompt.py` can add first-pass profiles into second-pass prompts with:
  - `--user-first-pass-profile`
  - `--item-first-pass-profile`
- `generate_emb.py` defaults to `--profile-field auto`, which embeds `profile` when present, otherwise falls back to `summarization`.

## Tested Smoke Run

Environment tested:

```text
chat model: qwen3:14b
embedding model: qwen3-embedding:4b
dataset: mooccubex
```

Smoke test passed:

- first-pass structured user profiles: 2 records
- first-pass structured item profiles: 2 records
- second-pass structured user profiles with `first_pass_profile`: 2 records
- second-pass structured item profiles with `first_pass_profile`: 2 records
- embedding generation from second-pass structured profiles: passed

The embedding smoke test warned about missing rows because only 2 records were generated. That is expected for a `--limit 2` test.

## Full Run Commands

Start Ollama first:

```bash
ollama serve
```

Set variables:

```bash
DATASET=mooccubex
DATA_ROOT=data
CHAT_MODEL=qwen3:14b
EMB_MODEL=qwen3-embedding:4b
```

Build first-pass prompts:

```bash
conda run -n ollama-py310 python build_prompt.py \
  --dataset-dir "${DATA_ROOT}/${DATASET}" \
  --user-output "${DATA_ROOT}/${DATASET}/user_prompts_struct_pass1.jsonl" \
  --item-output "${DATA_ROOT}/${DATASET}/item_prompts_struct_pass1.jsonl"
```

Generate first-pass user profiles:

```bash
conda run -n ollama-py310 python generate_profile.py \
  --system-prompt prompts/user_struct_system_prompt.txt \
  --prompts "${DATA_ROOT}/${DATASET}/user_prompts_struct_pass1.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/user_profiles_struct_pass1.jsonl" \
  --model "${CHAT_MODEL}" \
  --base-url http://127.0.0.1:11434 \
  --temperature 0.0 \
  --num-predict 512 \
  --timeout 600 \
  --response-mode structured
```

Generate first-pass item profiles:

```bash
conda run -n ollama-py310 python generate_profile.py \
  --system-prompt prompts/exer_struct_system_prompt.txt \
  --prompts "${DATA_ROOT}/${DATASET}/item_prompts_struct_pass1.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/item_profiles_struct_pass1.jsonl" \
  --model "${CHAT_MODEL}" \
  --base-url http://127.0.0.1:11434 \
  --temperature 0.0 \
  --num-predict 512 \
  --timeout 600 \
  --response-mode structured
```

Build second-pass prompts:

```bash
conda run -n ollama-py310 python build_prompt.py \
  --dataset-dir "${DATA_ROOT}/${DATASET}" \
  --user-output "${DATA_ROOT}/${DATASET}/user_prompts_struct_pass2.jsonl" \
  --item-output "${DATA_ROOT}/${DATASET}/item_prompts_struct_pass2.jsonl" \
  --user-first-pass-profile "${DATA_ROOT}/${DATASET}/user_profiles_struct_pass1.jsonl" \
  --item-first-pass-profile "${DATA_ROOT}/${DATASET}/item_profiles_struct_pass1.jsonl"
```

Generate second-pass user profiles:

```bash
conda run -n ollama-py310 python generate_profile.py \
  --system-prompt prompts/user_struct_system_prompt.txt \
  --prompts "${DATA_ROOT}/${DATASET}/user_prompts_struct_pass2.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/user_profiles_struct_pass2.jsonl" \
  --model "${CHAT_MODEL}" \
  --base-url http://127.0.0.1:11434 \
  --temperature 0.0 \
  --num-predict 512 \
  --timeout 600 \
  --response-mode structured
```

Generate second-pass item profiles:

```bash
conda run -n ollama-py310 python generate_profile.py \
  --system-prompt prompts/exer_struct_system_prompt.txt \
  --prompts "${DATA_ROOT}/${DATASET}/item_prompts_struct_pass2.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/item_profiles_struct_pass2.jsonl" \
  --model "${CHAT_MODEL}" \
  --base-url http://127.0.0.1:11434 \
  --temperature 0.0 \
  --num-predict 512 \
  --timeout 600 \
  --response-mode structured
```

Read entity counts:

```bash
USER_N=$(python -c "import json;print(json.load(open('${DATA_ROOT}/${DATASET}/info.json'))['student_cnt'])")
ITEM_N=$(python -c "import json;print(json.load(open('${DATA_ROOT}/${DATASET}/info.json'))['problem_cnt'])")
```

Generate structured user embeddings:

```bash
conda run -n ollama-py310 python generate_emb.py \
  --input "${DATA_ROOT}/${DATASET}/user_profiles_struct_pass2.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/user_emb_struct_pass2.pkl" \
  --id-key user_id \
  --num-entities "${USER_N}" \
  --model-name "${EMB_MODEL}" \
  --base-url http://127.0.0.1:11434 \
  --batch-size 32 \
  --normalize \
  --timeout 600
```

Generate structured item embeddings:

```bash
conda run -n ollama-py310 python generate_emb.py \
  --input "${DATA_ROOT}/${DATASET}/item_profiles_struct_pass2.jsonl" \
  --output "${DATA_ROOT}/${DATASET}/item_emb_struct_pass2.pkl" \
  --id-key item_id \
  --num-entities "${ITEM_N}" \
  --model-name "${EMB_MODEL}" \
  --base-url http://127.0.0.1:11434 \
  --batch-size 32 \
  --normalize \
  --timeout 600
```

## Notes

This branch keeps the old natural-language profile workflow usable. The new structured files use separate names:

```text
user_profiles_struct_pass1.jsonl
item_profiles_struct_pass1.jsonl
user_profiles_struct_pass2.jsonl
item_profiles_struct_pass2.jsonl
user_emb_struct_pass2.pkl
item_emb_struct_pass2.pkl
```

After full generation, train by pointing the existing training command to:

```text
--user-emb-file user_emb_struct_pass2.pkl
--item-emb-file item_emb_struct_pass2.pkl
```
