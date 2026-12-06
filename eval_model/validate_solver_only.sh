#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_ROOT/scripts/launch_common.sh"
[[ $# -ge 1 ]] || fail "Usage: bash eval_model/validate_solver_only.sh MODEL [VAL_PARQUET] [HYDRA_OVERRIDE ...]"
MODEL_PATH="$1"
[[ "$MODEL_PATH" == /* ]] || MODEL_PATH="$PWD/$MODEL_PATH"
shift
if (( $# )) && [[ ! "$1" =~ ^[+~]*[a-zA-Z_][a-zA-Z0-9_.]*= || -f "$1" ]]; then
    VAL_FILE="${1:-${VAL_FILE:-}}"
    shift
fi
[[ -n "${VAL_FILE:-}" ]] || fail "Supply the test Parquet as the second argument or set VAL_FILE."
[[ "$VAL_FILE" == /* ]] || VAL_FILE="$PWD/$VAL_FILE"
for override in "$@"; do
    case "$override" in
        data.val_files=*|+data.val_files=*|++data.val_files=*|~data.val_files*)
            fail "Pass the test Parquet as the second argument or via VAL_FILE instead of a data.val_files override." ;;
    esac
done
SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-$MODEL_PATH}"
export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-$SOLVER_BASE_MODEL}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-validate-solver-only-$(basename "$MODEL_PATH")}"
export TEST_LOG_DIR="${TEST_LOG_DIR:-$REPO_ROOT/test_log/$EXPERIMENT_NAME}"
[[ "$TEST_LOG_DIR" == /* ]] || TEST_LOG_DIR="$PWD/$TEST_LOG_DIR"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
# The FSDP/vLLM bridge uses the V0 model-runner interface.
export VLLM_USE_V1="${VLLM_USE_V1:-0}"

TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-2}"
RAY_HEAD_PORT="${RAY_HEAD_PORT:-28717}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-28723}"
RETRIEVER_PORT="${RETRIEVER_PORT:-28711}"
RETRIEVER_BATCH_SIZE="${RETRIEVER_BATCH_SIZE:-512}"
configure_topology 1
configure_retriever
if ! dry_run && (( DISTRIBUTED_NODE_RANK == 0 )); then
    [[ -d "$MODEL_PATH" ]] || fail "Missing model directory: $MODEL_PATH"
    [[ -f "$VAL_FILE" ]] || fail "Missing validation file: $VAL_FILE"
    mkdir -p "$TEST_LOG_DIR"
    start_retriever "$TEST_LOG_DIR"
fi
eval_args=(
    +experiment=zest_eval
    "data.val_batch_size=${VAL_BATCH_SIZE:-512}"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${TENSOR_MODEL_PARALLEL_SIZE}"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}"
    "actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-32768}"
    "actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-1024}"
    "actor_rollout_ref.rollout.enforce_eager=${ROLLOUT_ENFORCE_EAGER:-true}"
    "trainer.n_gpus_per_node=${NP}"
    "trainer.nnodes=$DISTRIBUTED_NODE_COUNT"
    "trainer.test_freq=${TEST_FREQ:-50}"
    "++trainer.val_keep_engine_active=${VAL_KEEP_ENGINE_ACTIVE:-true}"
    "++trainer.val_rollout_only=${VAL_ROLLOUT_ONLY:-true}"
    "++trainer.val_observation_cache_size=${VAL_OBSERVATION_CACHE_SIZE:-1024}"
    "++trainer.val_disable_logprobs=${VAL_DISABLE_LOGPROBS:-true}"
    "++trainer.val_fast_padding=${VAL_FAST_PADDING:-true}"
    "++trainer.val_precompute_raw_prompt_ids=${VAL_PRECOMPUTE_RAW_PROMPT_IDS:-true}"
    "++trainer.val_response_only=${VAL_RESPONSE_ONLY:-true}"
    "++trainer.val_stop_at_search=${VAL_STOP_AT_SEARCH:-false}"
    "trainer.project_name=${WAND_PROJECT:-ZEST}"
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.test_log_dir=$TEST_LOG_DIR"
    "tool_reward.enable=${TOOL_REWARD_ENABLE:-true}"
    "tool_reward.penalty_coef=${TOOL_REWARD_PENALTY_COEF:-0.1}"
    "tool_reward.warmup_steps=${TOOL_REWARD_WARMUP_STEPS:-20}"
    "tool_reward.invalid_information_penalty=${TOOL_REWARD_INVALID_INFORMATION_PENALTY:--0.5}"
    "solver_actor_rollout_ref.model.path=$SOLVER_BASE_MODEL"
    "solver_actor_rollout_ref.model.tokenizer_path=$SOLVER_TOKENIZER_PATH"
    "solver_actor_rollout_ref.rollout.n=${ROLLOUT_N:-5}"
    "retriever.url=$RETRIEVER_URL"
    "++retriever.search_cache_size=${VAL_SEARCH_CACHE_SIZE:-4096}"
)
run_on_cluster python3 -m eval_model.main_solver_val "${eval_args[@]}" "$@" "data.val_files=$VAL_FILE"
