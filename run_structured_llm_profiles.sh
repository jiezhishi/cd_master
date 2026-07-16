#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

DATASET="${DATASET:-mooccubex}"
DATA_ROOT="${DATA_ROOT:-data}"
CONDA_ENV="${CONDA_ENV:-ollama-py310}"
CHAT_MODEL="${CHAT_MODEL:-qwen3:14b}"
EMB_MODEL="${EMB_MODEL:-qwen3-embedding:4b}"
BASE_URL="${BASE_URL:-http://127.0.0.1:11434}"
TEMPERATURE="${TEMPERATURE:-0.0}"
NUM_PREDICT="${NUM_PREDICT:-512}"
TIMEOUT="${TIMEOUT:-600}"
BATCH_SIZE="${BATCH_SIZE:-32}"
AUTO_START_OLLAMA="${AUTO_START_OLLAMA:-1}"
SMOKE_LIMIT="${SMOKE_LIMIT:-}"

DATASET_DIR="${DATA_ROOT}/${DATASET}"
RUN_SUFFIX=""
LIMIT_ARGS=()
if [[ -n "${SMOKE_LIMIT}" ]]; then
  RUN_SUFFIX="_smoke${SMOKE_LIMIT}"
  LIMIT_ARGS=(--limit "${SMOKE_LIMIT}")
fi

USER_PROMPTS_PASS1="${DATASET_DIR}/user_prompts_struct_pass1${RUN_SUFFIX}.jsonl"
ITEM_PROMPTS_PASS1="${DATASET_DIR}/item_prompts_struct_pass1${RUN_SUFFIX}.jsonl"
USER_PROFILES_PASS1="${DATASET_DIR}/user_profiles_struct_pass1${RUN_SUFFIX}.jsonl"
ITEM_PROFILES_PASS1="${DATASET_DIR}/item_profiles_struct_pass1${RUN_SUFFIX}.jsonl"
USER_PROMPTS_PASS2="${DATASET_DIR}/user_prompts_struct_pass2${RUN_SUFFIX}.jsonl"
ITEM_PROMPTS_PASS2="${DATASET_DIR}/item_prompts_struct_pass2${RUN_SUFFIX}.jsonl"
USER_PROFILES_PASS2="${DATASET_DIR}/user_profiles_struct_pass2${RUN_SUFFIX}.jsonl"
ITEM_PROFILES_PASS2="${DATASET_DIR}/item_profiles_struct_pass2${RUN_SUFFIX}.jsonl"
USER_EMB_PASS2="${DATASET_DIR}/user_emb_struct_pass2${RUN_SUFFIX}.pkl"
ITEM_EMB_PASS2="${DATASET_DIR}/item_emb_struct_pass2${RUN_SUFFIX}.pkl"

OLLAMA_PID=""
OLLAMA_LOG="${DATASET_DIR}/ollama_structured_profiles${RUN_SUFFIX}.log"
TOTAL_STEPS=8
CURRENT_STEP=0

log() {
  printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"
}

step() {
  CURRENT_STEP=$((CURRENT_STEP + 1))
  log "[${CURRENT_STEP}/${TOTAL_STEPS}] $*"
}

die() {
  printf '\n[ERROR] %s\n' "$*" >&2
  exit 1
}

cleanup() {
  if [[ -n "${OLLAMA_PID}" ]]; then
    log "Stopping Ollama started by this script: pid=${OLLAMA_PID}"
    kill "${OLLAMA_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

check_file() {
  [[ -f "$1" ]] || die "Missing required file: $1"
}

line_count() {
  if [[ -f "$1" ]]; then
    wc -l < "$1" | tr -d ' '
  else
    printf '0'
  fi
}

wait_for_ollama() {
  local tries=30
  for _ in $(seq 1 "${tries}"); do
    if curl -fsS "${BASE_URL}/api/tags" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

ensure_ollama() {
  if curl -fsS "${BASE_URL}/api/tags" >/dev/null 2>&1; then
    log "Ollama API is available: ${BASE_URL}"
    return
  fi

  if [[ "${AUTO_START_OLLAMA}" != "1" ]]; then
    die "Ollama API is not available at ${BASE_URL}. Start it with: ollama serve"
  fi

  command -v ollama >/dev/null 2>&1 || die "ollama command not found"
  mkdir -p "${DATASET_DIR}"
  log "Ollama API not available; starting ollama serve in background"
  log "Ollama log: ${OLLAMA_LOG}"
  ollama serve >"${OLLAMA_LOG}" 2>&1 &
  OLLAMA_PID="$!"

  wait_for_ollama || die "Ollama did not become ready. Check ${OLLAMA_LOG}"
  log "Ollama started: pid=${OLLAMA_PID}"
}

check_ollama_model() {
  local model="$1"
  curl -fsS "${BASE_URL}/api/tags" \
    | python -c 'import json, sys
model = sys.argv[1]
data = json.load(sys.stdin)
names = {m.get("name") for m in data.get("models", [])}
if model not in names:
    print(f"Missing Ollama model: {model}", file=sys.stderr)
    print("Available models:", ", ".join(sorted(n for n in names if n)), file=sys.stderr)
    sys.exit(1)
' "$model"
}

run_generate_profile() {
  local system_prompt="$1"
  local prompts="$2"
  local output="$3"
  local label="$4"
  local total_records
  local existing_records

  total_records="$(line_count "${prompts}")"
  existing_records="$(line_count "${output}")"
  if [[ -n "${SMOKE_LIMIT}" && "${total_records}" -gt "${SMOKE_LIMIT}" ]]; then
    total_records="${SMOKE_LIMIT}"
  fi

  log "Generating ${label}: ${output}"
  log "Progress target: ${existing_records}/${total_records} records already in output"
  conda run -n "${CONDA_ENV}" python generate_profile.py \
    --system-prompt "${system_prompt}" \
    --prompts "${prompts}" \
    --output "${output}" \
    --model "${CHAT_MODEL}" \
    --base-url "${BASE_URL}" \
    --temperature "${TEMPERATURE}" \
    --num-predict "${NUM_PREDICT}" \
    --timeout "${TIMEOUT}" \
    --response-mode structured \
    "${LIMIT_ARGS[@]}"
}

log "Structured LLM profile run"
log "DATASET=${DATASET}"
log "DATASET_DIR=${DATASET_DIR}"
log "CHAT_MODEL=${CHAT_MODEL}"
log "EMB_MODEL=${EMB_MODEL}"
if [[ -n "${SMOKE_LIMIT}" ]]; then
  log "SMOKE_LIMIT=${SMOKE_LIMIT}; outputs will use suffix ${RUN_SUFFIX}"
fi

check_file "${DATASET_DIR}/train.csv"
check_file "${DATASET_DIR}/item.csv"
check_file "${DATASET_DIR}/info.json"
check_file "prompts/user_struct_system_prompt.txt"
check_file "prompts/exer_struct_system_prompt.txt"

ensure_ollama
check_ollama_model "${CHAT_MODEL}"
check_ollama_model "${EMB_MODEL}"

step "Build first-pass prompts for users and items"
conda run -n "${CONDA_ENV}" python build_prompt.py \
  --dataset-dir "${DATASET_DIR}" \
  --user-output "${USER_PROMPTS_PASS1}" \
  --item-output "${ITEM_PROMPTS_PASS1}"

step "Generate first-pass user profiles"
run_generate_profile \
  "prompts/user_struct_system_prompt.txt" \
  "${USER_PROMPTS_PASS1}" \
  "${USER_PROFILES_PASS1}" \
  "first-pass user profiles"

step "Generate first-pass item profiles"
run_generate_profile \
  "prompts/exer_struct_system_prompt.txt" \
  "${ITEM_PROMPTS_PASS1}" \
  "${ITEM_PROFILES_PASS1}" \
  "first-pass item profiles"

step "Build second-pass prompts with first-pass profiles"
conda run -n "${CONDA_ENV}" python build_prompt.py \
  --dataset-dir "${DATASET_DIR}" \
  --user-output "${USER_PROMPTS_PASS2}" \
  --item-output "${ITEM_PROMPTS_PASS2}" \
  --user-first-pass-profile "${USER_PROFILES_PASS1}" \
  --item-first-pass-profile "${ITEM_PROFILES_PASS1}"

step "Generate second-pass user profiles"
run_generate_profile \
  "prompts/user_struct_system_prompt.txt" \
  "${USER_PROMPTS_PASS2}" \
  "${USER_PROFILES_PASS2}" \
  "second-pass user profiles"

step "Generate second-pass item profiles"
run_generate_profile \
  "prompts/exer_struct_system_prompt.txt" \
  "${ITEM_PROMPTS_PASS2}" \
  "${ITEM_PROFILES_PASS2}" \
  "second-pass item profiles"

log "Reading entity counts"
USER_N="$(python -c "import json;print(json.load(open('${DATASET_DIR}/info.json'))['student_cnt'])")"
ITEM_N="$(python -c "import json;print(json.load(open('${DATASET_DIR}/info.json'))['problem_cnt'])")"
log "USER_N=${USER_N}"
log "ITEM_N=${ITEM_N}"

step "Generate second-pass user embeddings"
conda run -n "${CONDA_ENV}" python generate_emb.py \
  --input "${USER_PROFILES_PASS2}" \
  --output "${USER_EMB_PASS2}" \
  --id-key user_id \
  --num-entities "${USER_N}" \
  --model-name "${EMB_MODEL}" \
  --base-url "${BASE_URL}" \
  --batch-size "${BATCH_SIZE}" \
  --normalize \
  --timeout "${TIMEOUT}"

step "Generate second-pass item embeddings"
conda run -n "${CONDA_ENV}" python generate_emb.py \
  --input "${ITEM_PROFILES_PASS2}" \
  --output "${ITEM_EMB_PASS2}" \
  --id-key item_id \
  --num-entities "${ITEM_N}" \
  --model-name "${EMB_MODEL}" \
  --base-url "${BASE_URL}" \
  --batch-size "${BATCH_SIZE}" \
  --normalize \
  --timeout "${TIMEOUT}"

log "Done"
cat <<EOF

Outputs:
  ${USER_PROFILES_PASS1}
  ${ITEM_PROFILES_PASS1}
  ${USER_PROFILES_PASS2}
  ${ITEM_PROFILES_PASS2}
  ${USER_EMB_PASS2}
  ${ITEM_EMB_PASS2}

Train with:
  --user-emb-file $(basename "${USER_EMB_PASS2}")
  --item-emb-file $(basename "${ITEM_EMB_PASS2}")
EOF
