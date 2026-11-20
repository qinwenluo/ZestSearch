#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VAL_ONLY_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$VAL_ONLY_DIR/.." && pwd)"
MODEL_PATH="/nfs/ofs-llm-ssd/users/luoqinwen/AGO_review/ago-qwen2.5-7b-answer-retrieval-20261026-023118/global_step_600/solver_actor_merged_hf"

# Use the merged Solver weights and tokenizer from this checkpoint.
export SOLVER_BASE_MODEL="$MODEL_PATH"
export SOLVER_TOKENIZER_PATH="$MODEL_PATH"
export MODEL_NAME="${MODEL_NAME:-ago-qwen2.5-7b-answer-retrieval-20261026-023118_step600}"
export RETRIEVER_PORT="${EVAL_RETRIEVER_PORT:-${RETRIEVER_PORT:-18225}}"
export TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-4}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-128}"
export ROLLOUT_N="${ROLLOUT_N:-1}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}"
export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-256}"
export RETRIEVER_USE_FAISS_GPU="${RETRIEVER_USE_FAISS_GPU:-true}"
export RAY_HEAD_PORT="${EVAL_RAY_HEAD_PORT:-21225}"
export RAY_DASHBOARD_PORT="${EVAL_RAY_DASHBOARD_PORT:-19225}"
export VALIDATE_SCRIPT="${VALIDATE_SCRIPT:-$VAL_ONLY_DIR/validate_solver_only.sh}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/eval_results_solver_only}"

# Optional first argument: validation parquet; otherwise use the default test set.
bash "$VAL_ONLY_DIR/eval_one_model_solver_only.sh" "$MODEL_PATH" "$@"
