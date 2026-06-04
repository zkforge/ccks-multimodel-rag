#!/usr/bin/env bash
# Minimal end-to-end smoke runner with per-step logs.

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="configs/default.yaml"
SPLIT="train"
INPUT=""
DOCUMENT=""
RETRIEVAL_MODE="hybrid"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
RUN_MINERU="${RUN_MINERU:-0}"
RUN_PREPARE="${RUN_PREPARE:-1}"
RUN_INDEX="${RUN_INDEX:-1}"
RUN_INFER="${RUN_INFER:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
RESUME="${RESUME:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"
PROGRESS_EVERY="${PROGRESS_EVERY:-1}"
ROUTE_FILTER="${ROUTE_FILTER:-}"
OUTPUT_DIR=""
START_VLLM="${START_VLLM:-0}"
VLLM_SERVE_CMD="${VLLM_SERVE_CMD:-}"
VLLM_HEALTH_URL="${VLLM_HEALTH_URL:-http://127.0.0.1:8000/v1/models}"
VLLM_WAIT_SECONDS="${VLLM_WAIT_SECONDS:-180}"

usage() {
  cat <<'EOF'
Usage:
  scripts/smoke_test.sh [options]

Options:
  --config PATH          YAML config path. Default: configs/default.yaml
  --split SPLIT          train | test. Default: train
  --input PATH           Question JSONL. Default follows --split.
  --document NAME        Smoke-test one document. Default: first document in input.
  --retrieval-mode MODE  dense | hybrid. Default: hybrid
  --python PATH          Python executable. Default: .venv/bin/python
  --output-dir DIR       Smoke output dir. Default: work/smoke/<timestamp>
  --route-filter LIST    Optional comma-separated routes, e.g. text_qa,page_spatial
  --run-mineru           Run MinerU with --limit-docs 1. Default: off
  --no-prepare           Skip page evidence/image preparation.
  --no-index             Skip chunk/index build.
  --no-infer             Skip vLLM inference.
  --no-eval              Skip evaluation on train smoke.
  --resume               Resume existing predictions in output dir.
  --fail-fast            Do not continue on single-row inference errors.
  -h, --help             Show this help.

Environment:
  START_VLLM=1           Start vLLM in background if not reachable.
  VLLM_SERVE_CMD='...'   Command used when START_VLLM=1.
  ROUTE_FILTER=...       Same as --route-filter.
  PROGRESS_EVERY=N       Inference progress interval. Default: 1

Examples:
  scripts/smoke_test.sh
  scripts/smoke_test.sh --document CN114347086A.pdf --route-filter page_spatial,page_component
  START_VLLM=1 VLLM_SERVE_CMD='.venv-vllm312/bin/vllm serve ...' scripts/smoke_test.sh
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --split)
      SPLIT="$2"
      shift 2
      ;;
    --input)
      INPUT="$2"
      shift 2
      ;;
    --document)
      DOCUMENT="$2"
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
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --route-filter)
      ROUTE_FILTER="$2"
      shift 2
      ;;
    --run-mineru)
      RUN_MINERU=1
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
    --resume)
      RESUME=1
      shift
      ;;
    --fail-fast)
      CONTINUE_ON_ERROR=0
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

case "$SPLIT" in
  train|test) ;;
  *)
    printf 'Invalid --split: %s. Expected train or test.\n' "$SPLIT" >&2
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

if [[ -z "$INPUT" ]]; then
  if [[ "$SPLIT" == "train" ]]; then
    INPUT="data/train/train.jsonl"
  else
    INPUT="data/test/test.jsonl"
  fi
fi

if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="work/smoke/$(date '+%Y%m%d_%H%M%S')"
fi

LOG_DIR="$OUTPUT_DIR/logs"
DOC_LIST="$OUTPUT_DIR/smoke_docs.txt"
RUN_DIR="$OUTPUT_DIR/run"
mkdir -p "$LOG_DIR" "$RUN_DIR"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

run_step() {
  local name="$1"
  shift
  log "step=$name command=$*"
  set +e
  "$@" 2>&1 | tee "$LOG_DIR/${name}.log"
  local status=${PIPESTATUS[0]}
  set -e
  if [[ "$status" != "0" ]]; then
    log "step=$name failed status=$status log=$LOG_DIR/${name}.log"
    exit "$status"
  fi
}

pick_document() {
  "$PYTHON_BIN" - "$INPUT" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue
        row = json.loads(line)
        document = row.get("document")
        if document:
            print(document)
            raise SystemExit(0)
raise SystemExit("input has no document field")
PY
}

wait_for_vllm() {
  local waited=0
  until curl -fsS "$VLLM_HEALTH_URL" >/dev/null 2>&1; do
    if (( waited >= VLLM_WAIT_SECONDS )); then
      printf 'vLLM is not ready after %s seconds: %s\n' "$VLLM_WAIT_SECONDS" "$VLLM_HEALTH_URL" >&2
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
  log "starting vLLM in background"
  bash -lc "$VLLM_SERVE_CMD" > "$LOG_DIR/vllm.log" 2>&1 &
  echo "$!" > "$OUTPUT_DIR/vllm.pid"
  wait_for_vllm
}

if [[ -z "$DOCUMENT" ]]; then
  DOCUMENT="$(pick_document)"
fi
printf '%s\n' "$DOCUMENT" > "$DOC_LIST"

{
  echo "config: $CONFIG"
  echo "split: $SPLIT"
  echo "input: $INPUT"
  echo "document: $DOCUMENT"
  echo "retrieval_mode: $RETRIEVAL_MODE"
  echo "python: $PYTHON_BIN"
  echo "route_filter: ${ROUTE_FILTER:-<none>}"
  echo "run_dir: $RUN_DIR"
  echo "logs: $LOG_DIR"
} | tee "$OUTPUT_DIR/summary.txt"

if [[ "$RUN_MINERU" == "1" ]]; then
  run_step mineru "$PYTHON_BIN" scripts/run_mineru.py \
    --config "$CONFIG" \
    --split "$SPLIT" \
    --limit-docs 1
fi

if [[ "$RUN_PREPARE" == "1" ]]; then
  run_step prepare "$PYTHON_BIN" scripts/prepare_data.py \
    --config "$CONFIG" \
    --split "$SPLIT" \
    --input "$INPUT" \
    --doc-list "$DOC_LIST" \
    --skip-missing-page
fi

if [[ "$RUN_INDEX" == "1" ]]; then
  run_step build_index "$PYTHON_BIN" scripts/build_index.py \
    --config "$CONFIG" \
    --split "$SPLIT" \
    --doc-list "$DOC_LIST" \
    --mode "$RETRIEVAL_MODE"
fi

start_vllm_if_requested

if [[ "$RUN_INFER" == "1" ]]; then
  infer_args=(
    scripts/run_infer.py
    --config "$CONFIG"
    --input "$INPUT"
    --doc-split "$SPLIT"
    --doc-list "$DOC_LIST"
    --retrieval-mode "$RETRIEVAL_MODE"
    --progress-every "$PROGRESS_EVERY"
    --output-dir "$RUN_DIR"
  )
  if [[ "$RESUME" == "1" ]]; then
    infer_args+=(--resume)
  fi
  if [[ "$CONTINUE_ON_ERROR" == "1" ]]; then
    infer_args+=(--continue-on-error)
  fi
  if [[ -n "$ROUTE_FILTER" ]]; then
    infer_args+=(--route-filter "$ROUTE_FILTER")
  fi
  run_step infer "$PYTHON_BIN" "${infer_args[@]}"
fi

if [[ "$SPLIT" == "train" && "$RUN_EVAL" == "1" && "$RUN_INFER" == "1" ]]; then
  run_step eval "$PYTHON_BIN" scripts/eval_predictions.py \
    --config "$CONFIG" \
    --pred "$RUN_DIR/predictions.jsonl" \
    --gold "$INPUT" \
    --trace "$RUN_DIR/traces.jsonl" \
    --doc-list "$DOC_LIST" \
    --strict-ids \
    --output "$RUN_DIR/metrics.json"
fi

if [[ "$SPLIT" == "test" && "$RUN_INFER" == "1" ]]; then
  run_step export_submission "$PYTHON_BIN" scripts/export_submission.py \
    --input "$INPUT" \
    --pred "$RUN_DIR/predictions.jsonl" \
    --output "$RUN_DIR/submission.jsonl"
  run_step validate_submission "$PYTHON_BIN" scripts/validate_submission.py \
    --input "$INPUT" \
    --submission "$RUN_DIR/submission.jsonl" \
    --trace "$RUN_DIR/traces.jsonl"
fi

log "smoke test done: $OUTPUT_DIR"
