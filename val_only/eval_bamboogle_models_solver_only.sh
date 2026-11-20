#!/bin/bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
EVAL_ONE_SCRIPT="${EVAL_ONE_SCRIPT:-$SCRIPT_DIR/eval_one_model_solver_only.sh}"
BAMBOOGLE_VAL_FILE="${BAMBOOGLE_VAL_FILE:-$REPO_ROOT/bamboogle_test.parquet}"

# Add one absolute model path per line, then run this script without arguments.
MODEL_PATHS=(
    # "/nfs/ofs-llab-hdd/users/luoqinwen/AGO/experiment/global_step_300/solver_actor_merged_hf"
    # "/nfs/ofs-llab-hdd/users/luoqinwen/AGO/experiment/global_step_400/solver_actor_merged_hf"
)

usage() {
    cat <<'EOF'
Usage:
  bash val_only/eval_bamboogle_models_solver_only.sh

Edit MODEL_PATHS near the top of this script before running it. Add one
absolute model path per line; the listed models are evaluated in array order.
Models are evaluated sequentially. A failed model is recorded and the next
model still runs; the script exits nonzero after the batch if any model failed.

Fixed evaluation settings:
  Dataset:                <repo_root>/bamboogle_test.parquet
  Nodes:                  1
  GPUs per node:          8
  GPU memory utilization: 0.7

Environment overrides:
  BAMBOOGLE_VAL_FILE              Bamboogle parquet path.
  CUDA_VISIBLE_DEVICES            Exactly 8 visible GPUs. Default: 0,1,2,3,4,5,6,7
  TENSOR_MODEL_PARALLEL_SIZE      Tensor parallel size. Default: 4
  VAL_BATCH_SIZE                  Validation batch size. Default: 128
  ROLLOUT_N                       Solver rollout count. Default: 1
  ROLLOUT_MAX_NUM_BATCHED_TOKENS  Default: 16384
  ROLLOUT_MAX_NUM_SEQS            Default: 256
  RETRIEVER_PORT                  Default: 18218
  OUTPUT_ROOT                     Final result root.
  LOCAL_OUTPUT_ROOT               Runtime log root.
  DRY_RUN                         Print the resolved batch without running. Default: false

Outputs:
  eval_results_solver_only_bamboogle/<model_name>/
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
    exit 0
fi

if [ "$#" -gt 0 ]; then
    usage
    echo >&2
    echo "This script reads model paths only from MODEL_PATHS; command-line model paths are not accepted." >&2
    exit 1
fi

models=("${MODEL_PATHS[@]}")

if [ "${#models[@]}" -eq 0 ]; then
    usage
    echo >&2
    echo "MODEL_PATHS is empty. Add model paths near the top of this script." >&2
    exit 1
fi

if [ ! -f "$EVAL_ONE_SCRIPT" ]; then
    echo "Single-model evaluation script not found: $EVAL_ONE_SCRIPT" >&2
    exit 1
fi

if [ ! -f "$BAMBOOGLE_VAL_FILE" ]; then
    echo "Bamboogle validation file not found: $BAMBOOGLE_VAL_FILE" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
visible_devices="${CUDA_VISIBLE_DEVICES// /}"
if [ "$visible_devices" = "all" ]; then
    if ! command -v nvidia-smi >/dev/null; then
        echo "CUDA_VISIBLE_DEVICES=all requires nvidia-smi to verify the GPU count." >&2
        exit 1
    fi
    visible_gpu_count="$(nvidia-smi -L | wc -l | tr -d ' ')"
elif [ -z "$visible_devices" ] || [ "$visible_devices" = "-1" ] || [ "$visible_devices" = "none" ] || [ "$visible_devices" = "void" ]; then
    visible_gpu_count=0
else
    visible_gpu_count="$(awk -F',' '{print NF}' <<<"$visible_devices")"
fi

if [ "$visible_gpu_count" -ne 8 ]; then
    echo "This script requires exactly 8 visible GPUs; got $visible_gpu_count from CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
    exit 1
fi

export TRAINER_N_GPUS_PER_NODE=8
export TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-4}"
if ! [[ "$TENSOR_MODEL_PARALLEL_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "TENSOR_MODEL_PARALLEL_SIZE must be a positive integer: $TENSOR_MODEL_PARALLEL_SIZE" >&2
    exit 1
fi
if (( TRAINER_N_GPUS_PER_NODE % TENSOR_MODEL_PARALLEL_SIZE != 0 )); then
    echo "8 GPUs must be divisible by TENSOR_MODEL_PARALLEL_SIZE=$TENSOR_MODEL_PARALLEL_SIZE" >&2
    exit 1
fi

export ROLLOUT_GPU_MEMORY_UTILIZATION=0.7
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-128}"
export ROLLOUT_N="${ROLLOUT_N:-1}"
export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-256}"
export RETRIEVER_USE_FAISS_GPU="${RETRIEVER_USE_FAISS_GPU:-true}"
export RETRIEVER_PORT="${RETRIEVER_PORT:-18218}"
export RAY_HEAD_PORT="${RAY_HEAD_PORT:-21218}"
export RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-19218}"
export VALIDATE_SCRIPT="${VALIDATE_SCRIPT:-$SCRIPT_DIR/validate_solver_only.sh}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/eval_results_solver_only_bamboogle}"

if [ -z "${LOCAL_OUTPUT_ROOT:-}" ]; then
    if [ -d /tmp-data ] && [ -w /tmp-data ]; then
        LOCAL_OUTPUT_ROOT="/tmp-data/${USER:-user}/ago_eval_results_solver_only_bamboogle"
    else
        LOCAL_OUTPUT_ROOT="${TMPDIR:-/tmp}/ago_eval_results_solver_only_bamboogle"
    fi
fi
export LOCAL_OUTPUT_ROOT

DRY_RUN="${DRY_RUN:-false}"

echo "Sequential Bamboogle solver-only evaluation."
echo "Repo root:              $REPO_ROOT"
echo "Dataset:                $BAMBOOGLE_VAL_FILE"
echo "Models:                 ${#models[@]}"
echo "Nodes:                  1"
echo "CUDA_VISIBLE_DEVICES:   $CUDA_VISIBLE_DEVICES"
echo "GPUs per node:          $TRAINER_N_GPUS_PER_NODE"
echo "Tensor parallel size:   $TENSOR_MODEL_PARALLEL_SIZE"
echo "GPU memory utilization: $ROLLOUT_GPU_MEMORY_UTILIZATION"
echo "Val batch size:         $VAL_BATCH_SIZE"
echo "Rollout N:              $ROLLOUT_N"
echo "Output root:            $OUTPUT_ROOT"
echo "Local output root:      $LOCAL_OUTPUT_ROOT"
echo "Dry run:                $DRY_RUN"

succeeded=0
failed=0
skipped=0

for index in "${!models[@]}"; do
    model_path="${models[$index]%/}"
    ordinal=$((index + 1))

    echo
    echo "[$ordinal/${#models[@]}] Model: $model_path"

    if [ -z "$model_path" ]; then
        echo "Empty model path, skip." >&2
        skipped=$((skipped + 1))
        continue
    fi

    if [ "$DRY_RUN" = "true" ]; then
        printf 'Command:'
        printf ' %q' bash "$EVAL_ONE_SCRIPT" "$model_path" "$BAMBOOGLE_VAL_FILE"
        printf '\n'
        skipped=$((skipped + 1))
        continue
    fi

    if [ ! -d "$model_path" ]; then
        echo "Model path not found or not a directory: $model_path" >&2
        failed=$((failed + 1))
        continue
    fi

    if (
        unset MODEL_NAME EXPERIMENT_NAME TEST_LOG_DIR SOLVER_BASE_MODEL SOLVER_TOKENIZER_PATH
        bash "$EVAL_ONE_SCRIPT" "$model_path" "$BAMBOOGLE_VAL_FILE"
    ); then
        succeeded=$((succeeded + 1))
    else
        exit_code=$?
        echo "Evaluation failed with exit code $exit_code: $model_path" >&2
        failed=$((failed + 1))
    fi
done

echo
echo "Sequential Bamboogle evaluation summary:"
echo "  Succeeded: $succeeded"
echo "  Failed:    $failed"
echo "  Skipped:   $skipped"

if [ "$failed" -gt 0 ]; then
    exit 1
fi

