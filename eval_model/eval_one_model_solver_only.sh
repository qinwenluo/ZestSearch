#!/bin/bash
set -uo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Edit these two lines when you want to run one model directly.
MODEL_PATH_IN_SCRIPT=""
VAL_FILE_IN_SCRIPT=""

usage() {
    cat <<'EOF'
Usage:
  bash eval_model/eval_one_model_solver_only.sh
  bash eval_model/eval_one_model_solver_only.sh /path/to/model [val_file]

Config:
  Set MODEL_PATH_IN_SCRIPT near the top of this script to run without CLI args.

Environment:
  VALIDATE_SCRIPT   Path to solver-only validate script. Default: <repo_root>/eval_model/validate_solver_only.sh
  OUTPUT_ROOT       Output root. Default: <repo_root>/eval_results_solver_only
  LOCAL_OUTPUT_ROOT Local runtime log root. Default: /tmp-data/<user>/ago_eval_results_solver_only when available, else /tmp/ago_eval_results_solver_only
  MODEL_NAME        Override the auto-generated model name.
  RETRIEVER_PORT    Retriever port passed through to validation.

Outputs:
  eval_results_solver_only/<model_name>/<model_name>.log
  eval_results_solver_only/<model_name>/<model_name>.tsv
  eval_results_solver_only/<model_name>/test_logs/validate.txt
EOF
}

if [ "$#" -gt 0 ]; then
    MODEL_PATH="${1%/}"
    VAL_FILE_ARG="${2:-}"
else
    MODEL_PATH="${MODEL_PATH_IN_SCRIPT%/}"
    VAL_FILE_ARG="$VAL_FILE_IN_SCRIPT"
fi

if [ -z "$MODEL_PATH" ]; then
    usage
    echo
    echo "MODEL_PATH_IN_SCRIPT is empty. Edit it in eval_model/eval_one_model_solver_only.sh, or pass a model path as the first argument." >&2
    exit 1
fi

VALIDATE_SCRIPT="${VALIDATE_SCRIPT:-$REPO_ROOT/eval_model/validate_solver_only.sh}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/eval_results_solver_only}"

if [ ! -f "$VALIDATE_SCRIPT" ]; then
    echo "validate script not found: $VALIDATE_SCRIPT" >&2
    exit 1
fi

# Dry runs and worker ranks never write or summarize head-node metrics.
if [[ "${DRY_RUN:-0}" == 1 || "${DRY_RUN:-0}" == true || "${DISTRIBUTED_NODE_RANK:-0}" != 0 ]]; then
    exec bash "$VALIDATE_SCRIPT" "$MODEL_PATH" "$VAL_FILE_ARG" "${@:3}"
fi
bash -n "$VALIDATE_SCRIPT"

path_base="$(basename "$MODEL_PATH")"
path_parent="$(basename "$(dirname "$MODEL_PATH")")"
path_grandparent="$(basename "$(dirname "$(dirname "$MODEL_PATH")")")"

if [ -n "${MODEL_NAME:-}" ]; then
    raw_model_name="$MODEL_NAME"
elif [ "$path_grandparent" = "models" ]; then
    raw_model_name="${path_parent}_${path_base}"
else
    raw_model_name="${path_grandparent}_${path_parent}_${path_base}"
fi

model_name="$(printf '%s' "$raw_model_name" | tr -c 'A-Za-z0-9._-' '_' | sed 's/^_*//; s/_*$//')"
if [ -z "$model_name" ]; then
    echo "failed to derive model name from: $MODEL_PATH" >&2
    exit 1
fi

if [ -z "${LOCAL_OUTPUT_ROOT:-}" ]; then
    if [ -d /tmp-data ] && [ -w /tmp-data ]; then
        LOCAL_OUTPUT_ROOT="/tmp-data/${USER:-user}/ago_eval_results_solver_only"
    else
        LOCAL_OUTPUT_ROOT="${TMPDIR:-/tmp}/ago_eval_results_solver_only"
    fi
fi

FINAL_OUTPUT_DIR="$OUTPUT_ROOT/$model_name"
FINAL_TEST_LOG_DIR="$FINAL_OUTPUT_DIR/test_logs"
FINAL_RUN_LOG="$FINAL_OUTPUT_DIR/${model_name}.log"
FINAL_RESULT_FILE="$FINAL_OUTPUT_DIR/${model_name}.tsv"

OUTPUT_DIR="$LOCAL_OUTPUT_ROOT/$model_name"
TEST_LOG_DIR="$OUTPUT_DIR/test_logs"
RUN_LOG="$OUTPUT_DIR/${model_name}.log"
RESULT_FILE="$OUTPUT_DIR/${model_name}.tsv"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-validate-solver-only-${model_name}}"

mkdir -p "$OUTPUT_DIR" "$TEST_LOG_DIR"
rm -f "$RUN_LOG" "$RESULT_FILE" "$TEST_LOG_DIR/validate.txt" "$TEST_LOG_DIR/retriever.log"

echo "Model path:      $MODEL_PATH"
echo "Model name:      $model_name"
echo "Local run log:   $RUN_LOG"
echo "Local result TSV:$RESULT_FILE"
echo "Local test logs: $TEST_LOG_DIR"
echo "Final run log:   $FINAL_RUN_LOG"
echo "Final result TSV:$FINAL_RESULT_FILE"
echo "Final test logs: $FINAL_TEST_LOG_DIR"
echo "Experiment name: $EXPERIMENT_NAME"
echo "Retriever port:  ${RETRIEVER_PORT:-28711}"

EXPERIMENT_NAME="$EXPERIMENT_NAME" TEST_LOG_DIR="$TEST_LOG_DIR" \
    bash "$VALIDATE_SCRIPT" "$MODEL_PATH" "$VAL_FILE_ARG" "${@:3}" 2>&1 | tee "$RUN_LOG"
exit_code=${PIPESTATUS[0]}

if [ "$exit_code" -eq 0 ]; then
    status="success"
else
    status="failed"
fi

VAL_FILE_FOR_SUMMARY="${VAL_FILE_ARG:-${VAL_FILE:-${DATA_DIR:-$REPO_ROOT/data}/test.parquet}}"

python3 "$SCRIPT_DIR/summarize_results.py" "$RUN_LOG" "$RESULT_FILE" "$model_name" "$MODEL_PATH" \
    "$status" "$exit_code" "$VAL_FILE_FOR_SUMMARY" "$FINAL_RUN_LOG" "$FINAL_TEST_LOG_DIR"
summary_exit=$?
if [ "$exit_code" -eq 0 ] && [ "$summary_exit" -ne 0 ]; then
    exit_code="$summary_exit"
fi

echo "Wrote result: $RESULT_FILE"

mkdir -p "$FINAL_OUTPUT_DIR" "$FINAL_TEST_LOG_DIR" || exit_code=1
cp -f "$RUN_LOG" "$FINAL_RUN_LOG" || { echo "Failed to copy run log to $FINAL_RUN_LOG" >&2; exit_code=1; }
cp -f "$RESULT_FILE" "$FINAL_RESULT_FILE" || { echo "Failed to copy result TSV to $FINAL_RESULT_FILE" >&2; exit_code=1; }
for detail_log in validate.txt retriever.log; do
    if [ -f "$TEST_LOG_DIR/$detail_log" ]; then
        cp -f "$TEST_LOG_DIR/$detail_log" "$FINAL_TEST_LOG_DIR/$detail_log" || { echo "Failed to copy detail log to $FINAL_TEST_LOG_DIR/$detail_log" >&2; exit_code=1; }
    fi
done

echo "Final result: $FINAL_RESULT_FILE"
exit "$exit_code"
