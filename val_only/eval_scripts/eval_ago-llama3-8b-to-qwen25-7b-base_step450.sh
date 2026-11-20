#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VAL_ONLY_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$VAL_ONLY_DIR/.." && pwd)"
MODEL_ROOT="${MODEL_ROOT:-/nfs/ofs-llm-ssd/users/luoqinwen/AGO_review}"

export SOLVER_BASE_MODEL="$MODEL_ROOT/ago-llama3-8b-to-qwen25-7b-base/global_step_450/solver_actor_merged_hf"
export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B}"

export MODEL_NAME="${MODEL_NAME:-ago-llama3-8b-to-qwen25-7b-base_step450}"
export RETRIEVER_PORT="${EVAL_RETRIEVER_PORT:-18450}"
export TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-4}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-128}"
export ROLLOUT_N="${ROLLOUT_N:-1}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}"
export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-256}"
export RETRIEVER_USE_FAISS_GPU="${RETRIEVER_USE_FAISS_GPU:-true}"
export RAY_HEAD_PORT="${EVAL_RAY_HEAD_PORT:-21450}"
export RAY_DASHBOARD_PORT="${EVAL_RAY_DASHBOARD_PORT:-19450}"
export VALIDATE_SCRIPT="${VALIDATE_SCRIPT:-$VAL_ONLY_DIR/validate_solver_only.sh}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/eval_results_solver_only}"

bash "$VAL_ONLY_DIR/eval_one_model_solver_only.sh" \
    "$SOLVER_BASE_MODEL" "$@"
