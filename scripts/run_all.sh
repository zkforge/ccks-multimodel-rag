#!/usr/bin/env bash
# One-command pipeline runner for local CCKS multimodal RAG experiments.

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="configs/default.yaml"
TARGET="val"
RETRIEVAL_MODE="hybrid"
PYTHON_BIN="${PYTHON_BIN:-python}"

INSTALL_DEPS="${INSTALL_DEPS:-0}"
RUN_MINERU="${RUN_MINERU:-1}"
RUN_PREPARE="${RUN_PREPARE:-1}"
RUN_INDEX="${RUN_INDEX:-1}"
RUN_INFER="${RUN_INFER:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
RESUME="${RESUME:-1}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
PROGRESS_EVERY="${PROGRESS_EVERY:-10}"
OUTPUT_ROOT="${OUTPUT_ROOT:-work/runs}"
START_VLLM="${START_VLLM:-0}"
VLLM_SERVE_CMD="${VLLM_SERVE_CMD:-}"
VLLM_HEALTH_URL="${VLLM_HEALTH_URL:-http://127.0.0.1:8000/v1/models}"
VLLM_WAIT_SECONDS="${VLLM_WAIT_SECONDS:-300}"

usage() {
  cat <<'EOF'
Usage:
  scripts/run_all.sh [options]

Options:
  --config PATH          YAML config path. Default: configs/default.yaml
  --target TARGET        val | train | test | all. Default: val
  --retrieval-mode MODE  dense | hybrid. Default: hybrid
  --python PATH          Python executable. Default: $PYTHON_BIN or python
  --output-root DIR      Run output root. Default: work/runs
  --no-mineru            Skip MinerU parsing.
  --no-prepare           Skip page evidence/image preparation.
  --no-index             Skip chunk and retrieval index build.
  --no-infer             Skip inference.
  --no-eval              Skip validation/train evaluation.
  --no-resume            Do not resume existing predictions.
  --continue-on-error    Continue inference after single-row failures.
  --install-deps         Run dependency installation before the pipeline.
  -h, --help             Show this help.

Environment:
  VLLM_SERVE_CMD='...'   Command used to start vLLM when START_VLLM=1.
  START_VLLM=1           Start vLLM in background before inference.
  PYTHON_BIN=...         Default Python executable.
  PROGRESS_EVERY=N       Inference progress print interval. Default: 10

Examples:
  scripts/run_all.sh
  scripts/run_all.sh --target test --retrieval-mode hybrid
  START_VLLM=1 VLLM_SERVE_CMD='.venv-vllm312/bin/vllm serve ...' scripts/run_all.sh --target val
EOF
}

log() {
  printf '\n[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

run_cmd() {
  log "$*"
  "$@"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --target)
      TARGET="$2"
      shift 2
      ;;
    --retrieval-mode)
      RETRIEVAL_MODE="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --no-mineru)
      RUN_MINERU=0
      shift
      ;;
    --no-prepare)
      RUN_PREPARE=0
      shift
      ;;
    --no-index)
      RUN_INDEX=0
      shift
      ;;
    --no-infer)
      RUN_INFER=0
      shift
      ;;
    --no-eval)
      RUN_EVAL=0
      shift
      ;;
    --no-resume)
      RESUME=0
      shift
      ;;
    --continue-on-error)
      CONTINUE_ON_ERROR=1
      shift
      ;;
    --install-deps)
      INSTALL_DEPS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$TARGET" in
  val|train|test|all) ;;
  *)
    printf 'Invalid --target: %s. Expected val, train, test, or all.\n' "$TARGET" >&2
    exit 2
    ;;
esac

case "$RETRIEVAL_MODE" in
  dense|hybrid) ;;
  *)
    printf 'Invalid --retrieval-mode: %s. Expected dense or hybrid.\n' "$RETRIEVAL_MODE" >&2
    exit 2
    ;;
esac

if [[ ! -f "$CONFIG" ]]; then
  printf 'Config not found: %s\n' "$CONFIG" >&2
  exit 1
fi

if [[ "$INSTALL_DEPS" == "1" ]]; then
  if command -v uv >/dev/null 2>&1; then
    run_cmd uv sync --extra dev
  else
    run_cmd "$PYTHON_BIN" -m pip install -e '.[dev]'
  fi
fi

wait_for_vllm() {
  local waited=0
  until curl -fsS "$VLLM_HEALTH_URL" >/dev/null 2>&1; do
    if (( waited >= VLLM_WAIT_SECONDS )); then
      printf 'vLLM is not ready after %s seconds: %s\n' "$VLLM_WAIT_SECONDS" "$VLLM_HEALTH_URL" >&2
      printf 'Start it yourself, or set START_VLLM=1 and VLLM_SERVE_CMD.\n' >&2
      exit 1
    fi
    sleep 5
    waited=$((waited + 5))
  done
}

start_vllm_if_requested() {
  if [[ "$RUN_INFER" != "1" ]]; then
    return
  fi
  if curl -fsS "$VLLM_HEALTH_URL" >/dev/null 2>&1; then
    log "vLLM already reachable: $VLLM_HEALTH_URL"
    return
  fi
  if [[ "$START_VLLM" != "1" ]]; then
    wait_for_vllm
    return
  fi
  if [[ -z "$VLLM_SERVE_CMD" ]]; then
    printf 'START_VLLM=1 requires VLLM_SERVE_CMD.\n' >&2
    exit 1
  fi
  mkdir -p work/logs
  log "Starting vLLM in background"
  bash -lc "$VLLM_SERVE_CMD" > work/logs/vllm_run_all.log 2>&1 &
  echo "$!" > work/logs/vllm_run_all.pid
  wait_for_vllm
}

resume_args=()
if [[ "$RESUME" == "1" ]]; then
  resume_args+=(--resume)
fi

error_args=()
if [[ "$CONTINUE_ON_ERROR" == "1" ]]; then
  error_args+=(--continue-on-error)
fi

prepare_args=(--skip-missing-page)
infer_common_args=(--retrieval-mode "$RETRIEVAL_MODE" --progress-every "$PROGRESS_EVERY")

run_split_creation() {
  run_cmd "$PYTHON_BIN" scripts/create_split.py --config "$CONFIG"
}

run_mineru_for_split() {
  local split="$1"
  if [[ "$RUN_MINERU" == "1" ]]; then
    run_cmd "$PYTHON_BIN" scripts/run_mineru.py --config "$CONFIG" --split "$split"
  fi
}

run_prepare_for_scope() {
  local split="$1"
  local input="$2"
  local doc_list="${3:-}"
  if [[ "$RUN_PREPARE" != "1" ]]; then
    return
  fi
  local args=(scripts/prepare_data.py --config "$CONFIG" --split "$split" --input "$input" "${prepare_args[@]}")
  if [[ -n "$doc_list" ]]; then
    args+=(--doc-list "$doc_list")
  fi
  run_cmd "$PYTHON_BIN" "${args[@]}"
}

run_index_for_scope() {
  local split="$1"
  local doc_list="${2:-}"
  if [[ "$RUN_INDEX" != "1" ]]; then
    return
  fi
  local args=(scripts/build_index.py --config "$CONFIG" --split "$split" --mode "$RETRIEVAL_MODE")
  if [[ -n "$doc_list" ]]; then
    args+=(--doc-list "$doc_list")
  fi
  run_cmd "$PYTHON_BIN" "${args[@]}"
}

run_infer_for_scope() {
  local split="$1"
  local input="$2"
  local output_dir="$3"
  local doc_list="${4:-}"
  if [[ "$RUN_INFER" != "1" ]]; then
    return
  fi
  local args=(
    scripts/run_infer.py
    --config "$CONFIG"
    --input "$input"
    --doc-split "$split"
    --output-dir "$output_dir"
    "${infer_common_args[@]}"
    "${resume_args[@]}"
    "${error_args[@]}"
  )
  if [[ -n "$doc_list" ]]; then
    args+=(--doc-list "$doc_list")
  fi
  run_cmd "$PYTHON_BIN" "${args[@]}"
}

run_eval_for_scope() {
  local gold="$1"
  local output_dir="$2"
  local doc_list="${3:-}"
  if [[ "$RUN_EVAL" != "1" ]]; then
    return
  fi
  local args=(
    scripts/eval_predictions.py
    --config "$CONFIG"
    --pred "$output_dir/predictions.jsonl"
    --gold "$gold"
    --trace "$output_dir/traces.jsonl"
    --strict-ids
    --output "$output_dir/metrics.json"
  )
  if [[ -n "$doc_list" ]]; then
    args+=(--doc-list "$doc_list")
  fi
  run_cmd "$PYTHON_BIN" "${args[@]}"
}

run_submission_for_test() {
  local output_dir="$1"
  run_cmd "$PYTHON_BIN" scripts/export_submission.py \
    --input data/test/test.jsonl \
    --pred "$output_dir/predictions.jsonl" \
    --output "$output_dir/submission.jsonl"
  run_cmd "$PYTHON_BIN" scripts/validate_submission.py \
    --input data/test/test.jsonl \
    --submission "$output_dir/submission.jsonl" \
    --trace "$output_dir/traces.jsonl"
}

run_val_pipeline() {
  local output_dir="$OUTPUT_ROOT/val_${RETRIEVAL_MODE}"
  run_split_creation
  run_mineru_for_split train
  run_prepare_for_scope train data/train/train.jsonl work/splits/val_docs.txt
  run_index_for_scope train work/splits/val_docs.txt
  start_vllm_if_requested
  run_infer_for_scope train data/train/train.jsonl "$output_dir" work/splits/val_docs.txt
  run_eval_for_scope data/train/train.jsonl "$output_dir" work/splits/val_docs.txt
}

run_train_pipeline() {
  local output_dir="$OUTPUT_ROOT/train_${RETRIEVAL_MODE}"
  run_split_creation
  run_mineru_for_split train
  run_prepare_for_scope train data/train/train.jsonl work/splits/train_docs.txt
  run_index_for_scope train work/splits/train_docs.txt
  start_vllm_if_requested
  run_infer_for_scope train data/train/train.jsonl "$output_dir" work/splits/train_docs.txt
  run_eval_for_scope data/train/train.jsonl "$output_dir" work/splits/train_docs.txt
}

run_test_pipeline() {
  local output_dir="$OUTPUT_ROOT/test_${RETRIEVAL_MODE}"
  run_mineru_for_split test
  run_prepare_for_scope test data/test/test.jsonl
  run_index_for_scope test
  start_vllm_if_requested
  run_infer_for_scope test data/test/test.jsonl "$output_dir"
  if [[ "$RUN_INFER" == "1" ]]; then
    run_submission_for_test "$output_dir"
  fi
}

log "config=$CONFIG target=$TARGET retrieval=$RETRIEVAL_MODE python=$PYTHON_BIN"

case "$TARGET" in
  val)
    run_val_pipeline
    ;;
  train)
    run_train_pipeline
    ;;
  test)
    run_test_pipeline
    ;;
  all)
    run_val_pipeline
    run_train_pipeline
    run_test_pipeline
    ;;
esac

log "done"
