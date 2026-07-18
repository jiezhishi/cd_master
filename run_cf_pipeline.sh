#!/usr/bin/env bash
set -euo pipefail

DATASET="${DATASET:-xes3g5m}"
DATA_ROOT="${DATA_ROOT:-data}"
DATASET_DIR="${DATA_ROOT}/${DATASET}"
TEACHER_CKPT="${1:-}"
PYTHON_BIN="${PYTHON_BIN:-/home/szj/.conda/envs/ollama-py310/bin/python}"
USER_EMB_FILE="${USER_EMB_FILE:-user_emb_struct_pass2.pkl}"
ITEM_EMB_FILE="${ITEM_EMB_FILE:-item_emb_struct_pass2.pkl}"

if [[ -z "${TEACHER_CKPT}" ]]; then
  echo "Usage: bash run_cf_pipeline.sh <teacher_best_model.pt>"
  echo "Example: bash run_cf_pipeline.sh runs/sem_balance_s42/model/best_model.pt"
  exit 1
fi

[[ -x "${PYTHON_BIN}" ]] || {
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
}

"${PYTHON_BIN}" cf/generate_cf_negatives.py \
  --dataset-dir "${DATASET_DIR}" \
  --output-cf cf_candidates.csv \
  --output-train train_cf_candidates.csv \
  --summary-output cf_candidates_summary.json

PYTHONPATH=. "${PYTHON_BIN}" cf/predict_pairs.py \
  --dataset "${DATASET}" \
  --data-root "${DATA_ROOT}" \
  --input "${DATASET_DIR}/cf_candidates.csv" \
  --output "${DATASET_DIR}/cf_candidates_pred.csv" \
  --checkpoint "${TEACHER_CKPT}" \
  --train-file train.csv \
  --user-emb-file "${USER_EMB_FILE}" \
  --item-emb-file "${ITEM_EMB_FILE}" \
  --batch-size 1024 \
  --gpu cuda \
  --semantic-scale 0.02 \
  --semantic-hidden-dim 256 \
  --semantic-dropout 0.20 \
  --stat-prior-scale 1.0 \
  --stat-smoothing 5.0 \
  --pred-mode final

"${PYTHON_BIN}" cf/filter_cf_by_teacher.py \
  --dataset-dir "${DATASET_DIR}" \
  --candidate-pred "${DATASET_DIR}/cf_candidates_pred.csv" \
  --output-cf cf_negative_filtered.csv \
  --output-train train_cf_filtered.csv \
  --summary-output cf_teacher_filter_summary.json
