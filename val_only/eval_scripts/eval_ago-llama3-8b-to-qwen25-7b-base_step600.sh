#!/bin/bash
set -euo pipefail

# Standalone step600 evaluation with four GPUs, TP=1 and batch=512.
# Usage: bash this_script.sh [val_file]
# DRY_RUN=true prints the configuration without starting evaluation services.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VAL_ONLY_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$VAL_ONLY_DIR/.." && pwd)"
MODEL_ROOT="${MODEL_ROOT:-/nfs/ofs-llm-ssd/users/luoqinwen/AGO_review}"

if [[ "$#" -gt 1 ]]; then
    echo "Usage: bash $0 [val_file]" >&2
    exit 2
fi
VAL_ARGS=()
if [[ -n "${1:-}" ]]; then
    VAL_PATH="$1"
    [[ "$VAL_PATH" = /* ]] || VAL_PATH="$PWD/$VAL_PATH"
    VAL_ARGS=("$VAL_PATH")
fi

export SOLVER_BASE_MODEL="$MODEL_ROOT/ago-llama3-8b-to-qwen25-7b-base/global_step_600/solver_actor_merged_hf"
export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B}"
export MODEL_NAME="${MODEL_NAME:-ago-llama3-8b-to-qwen25-7b-base_step600_gpu}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export TRAINER_N_GPUS_PER_NODE="${TRAINER_N_GPUS_PER_NODE:-4}"
export TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-1}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-512}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.7}"
export ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-false}"

# Enable only after fixing the OmegaConf ListConfig -> vLLM stop conversion.
# Disabling early stop avoids the known SamplingParams assertion in older code.
export VAL_STOP_AT_SEARCH="${VAL_STOP_AT_SEARCH:-false}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
export ROLLOUT_N="${ROLLOUT_N:-1}"
export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-256}"
export RETRIEVER_USE_FAISS_GPU="${RETRIEVER_USE_FAISS_GPU:-true}"
export RETRIEVER_PORT="${EVAL_RETRIEVER_PORT:-18500}"
export RETRIEVER_AUTO_PORT="${RETRIEVER_AUTO_PORT:-true}"
export RAY_HEAD_PORT="${EVAL_RAY_HEAD_PORT:-21500}"
export RAY_DASHBOARD_PORT="${EVAL_RAY_DASHBOARD_PORT:-19500}"
export VALIDATE_SCRIPT="${VALIDATE_SCRIPT:-$VAL_ONLY_DIR/validate_solver_only.sh}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/eval_results_solver_only}"

echo "Step600 model: $SOLVER_BASE_MODEL"
echo "GPU IDs: $CUDA_VISIBLE_DEVICES; workers=$TRAINER_N_GPUS_PER_NODE; TP=$TENSOR_MODEL_PARALLEL_SIZE; batch=$VAL_BATCH_SIZE; gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTILIZATION"
echo "Generation: enforce_eager=$ROLLOUT_ENFORCE_EAGER; search_stop=$VAL_STOP_AT_SEARCH; V1=$VLLM_USE_V1; attention=$VLLM_ATTENTION_BACKEND"
echo "Output: $OUTPUT_ROOT/$MODEL_NAME"
if [[ "${DRY_RUN:-false}" == "true" || "${DRY_RUN:-0}" == "1" ]]; then
    printf 'Command: bash %q %q' "$VAL_ONLY_DIR/eval_one_model_solver_only.sh" "$SOLVER_BASE_MODEL"
    if [[ "${#VAL_ARGS[@]}" -gt 0 ]]; then printf ' %q' "${VAL_ARGS[@]}"; fi
    printf '\n'
    exit 0
fi

if [[ "${#VAL_ARGS[@]}" -gt 0 ]]; then
    exec bash "$VAL_ONLY_DIR/eval_one_model_solver_only.sh" "$SOLVER_BASE_MODEL" "${VAL_ARGS[@]}"
fi
exec bash "$VAL_ONLY_DIR/eval_one_model_solver_only.sh" "$SOLVER_BASE_MODEL"
