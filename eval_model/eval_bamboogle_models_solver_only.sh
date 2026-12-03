#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo "Usage: bash eval_model/eval_bamboogle_models_solver_only.sh <model_dir> [...]"; exit 0
fi
(( $# )) || { echo "Pass one or more model directories." >&2; exit 2; }
dataset="${BAMBOOGLE_VAL_FILE:-$here/../bamboogle_test.parquet}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$here/../eval_results_solver_only_bamboogle}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.7}"
export RETRIEVER_PORT="${RETRIEVER_PORT:-18218}"
first_head_port="${RAY_HEAD_PORT:-21218}"
first_dashboard_port="${RAY_DASHBOARD_PORT:-19218}"

status=0
index=0
for model in "$@"; do
    (
        unset MODEL_NAME EXPERIMENT_NAME TEST_LOG_DIR SOLVER_BASE_MODEL SOLVER_TOKENIZER_PATH
        export RAY_HEAD_PORT=$((first_head_port + 2 * index)) RAY_DASHBOARD_PORT=$((first_dashboard_port + index))
        bash "${EVAL_ONE_SCRIPT:-$here/eval_one_model_solver_only.sh}" "$model" "$dataset"
    ) || status=1
    index=$((index + 1))
done
exit "$status"
