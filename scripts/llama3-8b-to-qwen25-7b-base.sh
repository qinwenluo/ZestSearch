sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llm-data /nfs/ofs-llm-ssd  b00b083f426245d1a6abbc2f0164124a nmgmlmodeltrain

sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llab-volume /nfs/ofs-llab-hdd b1e837d84f284c3392c4e16065fad32e nmgllab


#!/bin/bash
# Standalone cross-family training: LLaMA3-8B-Instruct proposer -> Qwen2.5-7B-Base solver.
# Usage: DRY_RUN=1 bash scripts/llama3-8b-to-qwen25-7b-base.sh
#        bash scripts/llama3-8b-to-qwen25-7b-base.sh
set -eo pipefail

# Prepare server mount aliases once; dry runs do not change the host.
if [[ "${DRY_RUN:-false}" != "true" && "${DRY_RUN:-0}" != "1" ]]; then
    if [ ! -e /nfs/ofs-llm-ssd ] && [ ! -L /nfs/ofs-llm-ssd ]; then
        sudo ln -sT /nfs/dataset-ofs-llm-ssd /nfs/ofs-llm-ssd || exit 1
    fi
    if [ ! -e /nfs/ofs-llab-hdd ] && [ ! -L /nfs/ofs-llab-hdd ]; then
        sudo ln -sT /nfs/dataset-ofs-llab-hdd /nfs/ofs-llab-hdd || exit 1
    fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
# A previous step-0 experiment must not override the training entrypoint.
unset STEP0_RAY_PATCH_EXPECTED
unset -f ray 2>/dev/null || true
export PYTHONPATH="$REPO_ROOT"
export JOB_PYTHONPATH="$REPO_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HYDRA_FULL_ERROR=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export SWANLAB_MODE=offline

# Same scheduler variables and head/worker roles as scripts/7B.sh.
export DISTRIBUTED_NODE_COUNT="${DISTRIBUTED_NODE_COUNT:-1}"
export DISTRIBUTED_NODE_RANK="${DISTRIBUTED_NODE_RANK:-0}"
export DISTRIBUTED_MASTER_HOSTS="${DISTRIBUTED_MASTER_HOSTS:-localhost}"
MASTER_HOST="${DISTRIBUTED_MASTER_HOSTS%%,*}"
MASTER_HOST="${MASTER_HOST%% *}"
if ! [[ "$DISTRIBUTED_NODE_COUNT" =~ ^[1-9][0-9]*$ && "$DISTRIBUTED_NODE_RANK" =~ ^[0-9]+$ ]] || (( DISTRIBUTED_NODE_RANK >= DISTRIBUTED_NODE_COUNT )); then
    echo "Invalid scheduler node count/rank." >&2
    exit 2
fi
if (( DISTRIBUTED_NODE_COUNT > 1 )) && [[ "$MASTER_HOST" == "localhost" || "$MASTER_HOST" == "127.0.0.1" || -z "$MASTER_HOST" ]]; then
    echo "Multi-node jobs require the platform's DISTRIBUTED_MASTER_HOSTS." >&2
    exit 2
fi
visible_devices="${CUDA_VISIBLE_DEVICES// /}"
if ! [[ "$visible_devices" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "CUDA_VISIBLE_DEVICES must list numeric GPU IDs." >&2
    exit 2
fi
IFS=',' read -r -a gpu_ids <<< "$visible_devices"
NP="${RESOURCE_NUM_GPU:-${#gpu_ids[@]}}"
if ! [[ "$NP" =~ ^[1-9][0-9]*$ ]] || (( NP > ${#gpu_ids[@]} )); then
    echo "RESOURCE_NUM_GPU must fit the visible GPU list." >&2
    exit 2
fi
if (( NP % 4 != 0 )); then
    echo "Each role needs a GPU count divisible by TP=2; use 4 or 8 visible GPUs." >&2
    exit 2
fi
export PET_MASTER_PORT="${PET_MASTER_PORT:-30271}"
export MASTER_PORT="${MASTER_PORT:-30253}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-30241}"
RETRIEVER_PORT="${RETRIEVER_PORT:-30223}"
RETRIEVER_URL="${RETRIEVER_URL:-http://${MASTER_HOST}:${RETRIEVER_PORT}/retrieve}"
RUN_STAMP="$(date +%Y%m%d-%H%M%S)"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-ago-llama3-8b-to-qwen25-7b-base-${RUN_STAMP}}"
WAND_PROJECT="${WAND_PROJECT:-AGO}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/nfs/ofs-llm-ssd/users/luoqinwen/AGO_review/$EXPERIMENT_NAME}"
RUN_LOG_DIR="${RUN_LOG_DIR:-$REPO_ROOT/training_logs/$EXPERIMENT_NAME}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-600}"
RESUME_MODE="${RESUME_MODE:-disable}"
SAVE_FREQ="${SAVE_FREQ:-100}"
TEST_FREQ="${TEST_FREQ:-50}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}"

DATA_DIR="${DATA_DIR:-/nfs/ofs-llm-ssd/user/luoqinwen/dataset/data}"
TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train.parquet}"
VAL_FILE="${VAL_FILE:-$DATA_DIR/nq_test.parquet}"
QA_BUFFER_PATH="${QA_BUFFER_PATH:-$DATA_DIR/train.json}"
PROPOSER_BASE_MODEL="${PROPOSER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/opensource/Meta-Llama-3-8B-Instruct}"
SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B}"
PROPOSER_TOKENIZER_PATH="${PROPOSER_TOKENIZER_PATH:-$PROPOSER_BASE_MODEL}"
SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-$SOLVER_BASE_MODEL}"
PROPOSER_RESPONSE_LENGTH="${PROPOSER_RESPONSE_LENGTH:-1024}"
# Llama 3 has an 8192-token context; reserve room for the generated response.
PROPOSER_PROMPT_LENGTH="${PROPOSER_PROMPT_LENGTH:-$((8192 - PROPOSER_RESPONSE_LENGTH))}"
if (( PROPOSER_PROMPT_LENGTH <= 0 || PROPOSER_RESPONSE_LENGTH <= 0 || PROPOSER_PROMPT_LENGTH + PROPOSER_RESPONSE_LENGTH > 8192 )); then
    echo "LLaMA3 proposer prompt + response must fit within 8192 tokens." >&2
    exit 2
fi
RETRIEVER_CACHE_DIR="${RETRIEVER_CACHE_DIR:-/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/scripts/peterjin/debug_cache}"
RETRIEVER_MODEL_PATH="${RETRIEVER_MODEL_PATH:-/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/models/retriever/intfloat/e5-base-v2}"
RETRIEVER_BATCH_SIZE="${RETRIEVER_BATCH_SIZE:-64}"
if ! [[ "$RETRIEVER_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "RETRIEVER_BATCH_SIZE must be a positive integer." >&2
    exit 2
fi
CONDA_INIT_FILE="${CONDA_INIT_FILE:-/home/luban/.bashrc}"
FLASH_ATTN_WHEEL="${FLASH_ATTN_WHEEL:-/nfs/ofs-llm-ssd/user/luoqinwen/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl}"

# Keep the existing 7B.sh optimization, sampling, rewards, and warm-up defaults.
TOOL_REWARD_ENABLE="${TOOL_REWARD_ENABLE:-true}"
TOOL_REWARD_PENALTY_COEF="${TOOL_REWARD_PENALTY_COEF:-0.1}"
TOOL_REWARD_WARMUP_STEPS="${TOOL_REWARD_WARMUP_STEPS:-20}"
TOOL_REWARD_INVALID_INFORMATION_PENALTY="${TOOL_REWARD_INVALID_INFORMATION_PENALTY:--1.0}"
APO_PROPOSER_REWARD_TYPE="${APO_PROPOSER_REWARD_TYPE:-intermediate_difficulty}"
APO_PROPOSER_LEFT="${APO_PROPOSER_LEFT:-0.0}"
APO_PROPOSER_RIGHT="${APO_PROPOSER_RIGHT:-1.0}"
APO_PROPOSER_SEARCH_BETA="${APO_PROPOSER_SEARCH_BETA:-0.1}"
APO_DYNAMIC_MIN_VALID_RATIO="${APO_DYNAMIC_MIN_VALID_RATIO:-0.8}"
APO_DYNAMIC_MAX_RETRY="${APO_DYNAMIC_MAX_RETRY:-3}"
APO_REWARD_DYNAMIC_MAX_BATCHES="${APO_REWARD_DYNAMIC_MAX_BATCHES:-8}"
APO_REWARD_DYNAMIC_MAX_MIXED_GROUP_BATCHES="${APO_REWARD_DYNAMIC_MAX_MIXED_GROUP_BATCHES:-1}"
APO_REWARD_DYNAMIC_MIN_MIXED_GROUPS="${APO_REWARD_DYNAMIC_MIN_MIXED_GROUPS:-8}"
APO_REWARD_DYNAMIC_PAD_TO_MULTIPLE="${APO_REWARD_DYNAMIC_PAD_TO_MULTIPLE:-true}"
APO_MINI_EPOCHS="${APO_MINI_EPOCHS:-1}"
APO_SOLVER_WARM_UP_STEPS="${APO_SOLVER_WARM_UP_STEPS:-5}"
APO_FORMAT_PENALTY="${APO_FORMAT_PENALTY:--0.5}"
APO_REUSE_SUCCESS_RATE_THRESHOLD="${APO_REUSE_SUCCESS_RATE_THRESHOLD:-0.5}"
APO_POOL_MIN_SUCCESS_RATE="${APO_POOL_MIN_SUCCESS_RATE:-0.4}"
APO_POOL_CLEAR_INTERVAL="${APO_POOL_CLEAR_INTERVAL:-50}"
APO_POOL_KEEP_RATIO="${APO_POOL_KEEP_RATIO:-0.5}"

TRAIN_ARGS=(
    "data.train_files=$TRAIN_FILE"
    "data.val_files=$VAL_FILE"
    "data.train_data_num=null"
    "data.val_data_num=null"
    "data.train_batch_size=128"
    "data.val_batch_size=256"
    "data.max_prompt_length=4096"
    "data.max_response_length=1024"
    "proposer_actor_rollout_ref.rollout.response_length=$PROPOSER_RESPONSE_LENGTH"
    "proposer_actor_rollout_ref.rollout.prompt_length=$PROPOSER_PROMPT_LENGTH"
    "data.max_start_length=2048"
    "data.max_obs_length=1024"
    "data.shuffle=True"
    "data.return_raw_chat=True"
    "actor_rollout_ref.actor.optim.lr=3e-7"
    "actor_rollout_ref.model.enable_gradient_checkpointing=true"
    "actor_rollout_ref.model.use_remove_padding=True"
    "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285"
    "actor_rollout_ref.actor.ppo_mini_batch_size=64"
    "actor_rollout_ref.actor.ppo_micro_batch_size=16"
    "actor_rollout_ref.actor.fsdp_config.param_offload=False"
    "actor_rollout_ref.actor.fsdp_config.grad_offload=False"
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False"
    "actor_rollout_ref.rollout.log_prob_micro_batch_size=32"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=2"
    "actor_rollout_ref.rollout.name=vllm"
    "actor_rollout_ref.rollout.gpu_memory_utilization=0.75"
    "+proposer_actor_rollout_ref.rollout.gpu_memory_utilization=0.65"
    "actor_rollout_ref.ref.log_prob_micro_batch_size=32"
    "actor_rollout_ref.ref.fsdp_config.param_offload=False"
    "actor_rollout_ref.rollout.temperature=1"
    "actor_rollout_ref.actor.state_masking=true"
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=18384"
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=18384"
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=18384"
    "actor_rollout_ref.rollout.max_num_batched_tokens=18384"
    "trainer.critic_warmup=0"
    "trainer.logger=['console','swanlab']"
    "trainer.default_hdfs_dir=null"
    "trainer.n_gpus_per_node=${NP}"
    "trainer.nnodes=${DISTRIBUTED_NODE_COUNT}"
    "trainer.save_freq=$SAVE_FREQ"
    "trainer.test_freq=$TEST_FREQ"
    "trainer.val_before_train=$VAL_BEFORE_TRAIN"
    "trainer.project_name=$WAND_PROJECT"
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.total_epochs=100"
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS"
    "trainer.default_hdfs_dir=null"
    "trainer.default_local_dir=$CHECKPOINT_DIR"
    "max_turns=3"
    "do_search=true"
    "tool_reward.enable=$TOOL_REWARD_ENABLE"
    "tool_reward.penalty_coef=$TOOL_REWARD_PENALTY_COEF"
    "tool_reward.warmup_steps=$TOOL_REWARD_WARMUP_STEPS"
    "tool_reward.invalid_information_penalty=$TOOL_REWARD_INVALID_INFORMATION_PENALTY"
    "proposer_actor_rollout_ref.model.path=$PROPOSER_BASE_MODEL"
    "proposer_actor_rollout_ref.model.tokenizer_path=$PROPOSER_TOKENIZER_PATH"
    "solver_actor_rollout_ref.model.path=$SOLVER_BASE_MODEL"
    "solver_actor_rollout_ref.model.tokenizer_path=$SOLVER_TOKENIZER_PATH"
    "solver_actor_rollout_ref.rollout.n=5"
    "qa_buffer.dataset_path=$QA_BUFFER_PATH"
    "retriever.url=$RETRIEVER_URL"
    "retriever.topk=3"
    "apo_compat.enable=true"
    "apo_compat.question_validation.min_chars=10"
    "apo_compat.question_validation.max_chars=200"
    "apo_compat.question_validation.min_words=3"
    "apo_compat.question_validation.require_supporting_info=true"
    "apo_compat.question_validation.disallow_answer_in_question=true"
    "apo_compat.extraction_failure.strategy=reuse"
    "apo_compat.extraction_failure.reuse_success_rate_threshold=$APO_REUSE_SUCCESS_RATE_THRESHOLD"
    "apo_compat.extraction_failure.pool_min_success_rate=$APO_POOL_MIN_SUCCESS_RATE"
    "apo_compat.extraction_failure.pool_clear_interval=$APO_POOL_CLEAR_INTERVAL"
    "apo_compat.extraction_failure.keep_ratio=$APO_POOL_KEEP_RATIO"
    "apo_compat.extraction_failure.format_penalty=$APO_FORMAT_PENALTY"
    "apo_compat.proposer_reward.type=$APO_PROPOSER_REWARD_TYPE"
    "apo_compat.proposer_reward.left=$APO_PROPOSER_LEFT"
    "apo_compat.proposer_reward.right=$APO_PROPOSER_RIGHT"
    "apo_compat.proposer_reward.search_bonus_beta=$APO_PROPOSER_SEARCH_BETA"
    "apo_compat.dynamic_sampling.enable=true"
    "apo_compat.dynamic_sampling.max_retry_attempts=$APO_DYNAMIC_MAX_RETRY"
    "apo_compat.dynamic_sampling.min_valid_ratio=$APO_DYNAMIC_MIN_VALID_RATIO"
    "apo_compat.reward_dynamic_sampling.enable=true"
    "apo_compat.reward_dynamic_sampling.max_num_gen_batches=$APO_REWARD_DYNAMIC_MAX_BATCHES"
    "apo_compat.reward_dynamic_sampling.max_mixed_group_batches=$APO_REWARD_DYNAMIC_MAX_MIXED_GROUP_BATCHES"
    "apo_compat.reward_dynamic_sampling.min_mixed_groups=$APO_REWARD_DYNAMIC_MIN_MIXED_GROUPS"
    "apo_compat.reward_dynamic_sampling.pad_to_multiple=$APO_REWARD_DYNAMIC_PAD_TO_MULTIPLE"
    "apo_compat.schedule.mini_epochs=$APO_MINI_EPOCHS"
    "apo_compat.schedule.solver_warm_up_steps=$APO_SOLVER_WARM_UP_STEPS"
    "proposer_multihop.question_paths_per_answer=1"
    "qa_generation_only.enable=false"
    "question_generate=generate"
    "trainer.val_only=false"
    "trainer.resume_mode=$RESUME_MODE"
    "trainer.test_log_dir=$RUN_LOG_DIR/test_logs"
    "trainer.solver_audit.enable=true"
    "trainer.solver_audit.save_freq=${SOLVER_AUDIT_SAVE_FREQ:-1}"
    "trainer.solver_audit.output_dir=$RUN_LOG_DIR/solver_audit"
    "apo_compat.question_validation.require_outer_entity=false"
    "hydra.run.dir=$RUN_LOG_DIR/hydra"
)

printf 'Project: %s\nMode: LLaMA3 proposer / Qwen2.5 Base solver\nProposer: %s\nSolver: %s\n' "$REPO_ROOT" "$PROPOSER_BASE_MODEL" "$SOLVER_BASE_MODEL"
printf 'GPUs: %s (%s per node)\nSteps: %s\nCheckpoints: %s\nLogs: %s\n' "$CUDA_VISIBLE_DEVICES" "$NP" "$TOTAL_TRAINING_STEPS" "$CHECKPOINT_DIR" "$RUN_LOG_DIR"
printf 'Nodes: %s; rank: %s; master host: %s; GPUs per node: %s\n' "$DISTRIBUTED_NODE_COUNT" "$DISTRIBUTED_NODE_RANK" "$MASTER_HOST" "$NP"
printf 'Ports: Ray head=%s dashboard=%s retriever=%s master=%s\n' "$PET_MASTER_PORT" "$RAY_DASHBOARD_PORT" "$RETRIEVER_PORT" "$MASTER_PORT"
printf 'Retriever encoder/FAISS batch limit: %s\n' "$RETRIEVER_BATCH_SIZE"
if [[ "${DRY_RUN:-0}" == "1" || "${DRY_RUN:-0}" == "true" ]]; then
    if [ "$DISTRIBUTED_NODE_RANK" -eq 0 ]; then
        printf 'ray start --head --port=%q --include-dashboard=true --dashboard-port=%q\n' "$PET_MASTER_PORT" "$RAY_DASHBOARD_PORT"
        echo "Wait for $DISTRIBUTED_NODE_COUNT ALIVE nodes, then submit main_ago once."
        printf 'ray job submit --address=%q -- env PYTHONPATH=%q SWANLAB_MODE=%q python3 -m main_ago' "http://127.0.0.1:$RAY_DASHBOARD_PORT" "$JOB_PYTHONPATH" "$SWANLAB_MODE"
        printf ' %q' "${TRAIN_ARGS[@]}"
        printf '\n'
    else
        echo "Wait for the Ray head GCS port before starting this worker."
        printf 'ray start --address=%q\nsleep infinity\n' "$MASTER_HOST:$PET_MASTER_PORT"
    fi
    exit 0
fi

RETRIEVER_PID=""
cleanup() {
    if [ -n "$RETRIEVER_PID" ]; then
        kill "$RETRIEVER_PID" 2>/dev/null || true
        wait "$RETRIEVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Cluster paths are mounted already. Opt in with SKIP_OFS_MOUNT=0 if needed.
if [ "${SKIP_OFS_MOUNT:-1}" != "1" ]; then
    sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llm-data /nfs/ofs-llm-ssd b00b083f426245d1a6abbc2f0164124a nmgmlmodeltrain
    sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llab-volume /nfs/ofs-llab-hdd b1e837d84f284c3392c4e16065fad32e nmgllab
fi
source "$CONDA_INIT_FILE"
# Some .bashrc files return early in noninteractive shells.
if ! declare -F conda >/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi
# Keep this checkout first even if shell initialization exports another path.
export PYTHONPATH="$REPO_ROOT"
unset STEP0_RAY_PATCH_EXPECTED
unset -f ray 2>/dev/null || true

if [ "$DISTRIBUTED_NODE_RANK" -eq 0 ]; then
    mkdir -p "$RUN_LOG_DIR"
    exec > >(tee -a "$RUN_LOG_DIR/launcher.log") 2>&1
    for required_file in "$TRAIN_FILE" "$VAL_FILE" "$QA_BUFFER_PATH"; do
        if [ ! -f "$required_file" ]; then
            echo "Missing input file: $required_file" >&2
            exit 1
        fi
    done
    for model_dir in "$PROPOSER_BASE_MODEL" "$SOLVER_BASE_MODEL"; do
        if [ ! -d "$model_dir" ]; then
            echo "Missing model directory: $model_dir" >&2
            exit 1
        fi
    done
    if [ "$RESUME_MODE" = "disable" ] && [ -d "$CHECKPOINT_DIR" ] && [ -n "$(ls -A "$CHECKPOINT_DIR")" ]; then
        echo "Checkpoint directory is not empty: $CHECKPOINT_DIR; choose a new EXPERIMENT_NAME or set RESUME_MODE=auto to resume this run." >&2
        exit 1
    fi

    # Workers can join while FAISS/corpus initialization is still in progress.
    conda activate ago
    unset RAY_ADDRESS
    ray stop || true
    echo "[RANK0] Starting Ray head before retriever initialization."
    ray start --head --port="${PET_MASTER_PORT}" --include-dashboard=true --dashboard-port="${RAY_DASHBOARD_PORT}"

    conda activate retriever
    source "$SCRIPT_DIR/retriever_health.sh"
    if retriever_health_check "$RETRIEVER_URL"; then
        echo "Using healthy retriever: $RETRIEVER_URL"
        echo "Existing retriever is reused; RETRIEVER_BATCH_SIZE applies only when a new service starts."
    else
        for retriever_input in "$RETRIEVER_CACHE_DIR/e5_Flat.index" "$RETRIEVER_CACHE_DIR/wiki-18.jsonl"; do
            test -f "$retriever_input" || { echo "Missing retriever input: $retriever_input" >&2; exit 1; }
        done
        RETRIEVER_STARTUP_DIAGNOSTICS="${RETRIEVER_STARTUP_DIAGNOSTICS:-1}" python -u tools/search/retrieval_server.py \
            --index_path "$RETRIEVER_CACHE_DIR/e5_Flat.index" \
            --corpus_path "$RETRIEVER_CACHE_DIR/wiki-18.jsonl" \
            --topk 3 --retriever_name e5 \
            --retriever_model "$RETRIEVER_MODEL_PATH" \
            --retrieval-batch-size "$RETRIEVER_BATCH_SIZE" \
            --host 0.0.0.0 --port "$RETRIEVER_PORT" --faiss_gpu \
            > "$RUN_LOG_DIR/retriever.log" 2>&1 &
        RETRIEVER_PID=$!
        wait_for_retriever "$RETRIEVER_URL" "$RETRIEVER_PID" "$RUN_LOG_DIR/retriever.log"
    fi
fi

conda activate ago
if [ "${INSTALL_FLASH_ATTN:-0}" = "1" ]; then
    pip install "$FLASH_ATTN_WHEEL"
fi
swanlab offline
export SWANLAB_MODE=offline
python3 - "$PROPOSER_BASE_MODEL" "$PROPOSER_PROMPT_LENGTH" "$PROPOSER_RESPONSE_LENGTH" <<'CHECK_TRAINING'
import json, sys
from pathlib import Path
model_config = json.loads((Path(sys.argv[1]) / "config.json").read_text())
budget = int(sys.argv[2]) + int(sys.argv[3])
limit = int(model_config.get("max_position_embeddings", 8192))
if budget > limit:
    raise SystemExit(f"Proposer context budget {budget} exceeds model config limit {limit}")
from trainer.ago_ray_trainer import AgoRayPPOTrainer
assert not getattr(AgoRayPPOTrainer, "_step0_paired_patch_installed", False), "Step-0 patch is active; training would stop after question generation"
print("Training entrypoint checked: main_ago; separate proposer/solver tokenizers; PPO active.")
CHECK_TRAINING

# The head is already running; restarting it here would disconnect joined workers.
unset RAY_ADDRESS
if [ "$DISTRIBUTED_NODE_RANK" -eq 0 ]; then
    TARGET_NODES="${DISTRIBUTED_NODE_COUNT}"
    while true; do
        CURRENT_NODES=$(ray list nodes | grep "ALIVE" | wc -l)
        echo "[RANK0] ALIVE nodes: $CURRENT_NODES; target: $TARGET_NODES"
        if [ "$CURRENT_NODES" -ge "$TARGET_NODES" ]; then
            break
        fi
        sleep 10
    done
    PYTHONUNBUFFERED=1 ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
        -- env PYTHONPATH="${JOB_PYTHONPATH}" SWANLAB_MODE="${SWANLAB_MODE}" python3 -m main_ago "${TRAIN_ARGS[@]}"
else
    RAY_ADDRESS="${MASTER_HOST}:${PET_MASTER_PORT}"
    ray stop || true
    python3 - "$MASTER_HOST" "$PET_MASTER_PORT" "${RAY_HEAD_WAIT_TIMEOUT:-${RETRIEVER_HEALTH_TIMEOUT:-1800}}" "${RETRIEVER_HEALTH_INTERVAL:-20}" <<'WAIT_RAY_HEAD'
import math, socket, sys, time

host, port = sys.argv[1], int(sys.argv[2])
timeout, interval = map(float, sys.argv[3:])
if not all(math.isfinite(value) and value > 0 for value in (timeout, interval)):
    raise SystemExit("Ray head wait timeout and interval must be positive finite seconds.")
deadline = time.monotonic() + timeout
last_error = "connection not attempted"
print(f"[RAY] Waiting for head GCS at {host}:{port}; timeout={timeout:g}s, interval={interval:g}s.", flush=True)
while True:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SystemExit(f"[RAY] Head GCS port not reachable after {timeout:g}s: {host}:{port}; last error: {last_error}")
    try:
        with socket.create_connection((host, port), timeout=min(5.0, remaining)):
            pass
    except OSError as exc:
        last_error = str(exc)
        delay = min(interval, max(0.0, deadline - time.monotonic()))
        print(f"[RAY] Head GCS not ready: {last_error}; retrying in {delay:g}s.", flush=True)
        time.sleep(delay)
    else:
        print(f"[RAY] Head GCS TCP port is reachable: {host}:{port}; starting Ray worker.", flush=True)
        break
WAIT_RAY_HEAD
    ray start --address="${RAY_ADDRESS}"
    echo "[RANK${DISTRIBUTED_NODE_RANK}] Ray worker joined ${RAY_ADDRESS}"
    sleep infinity
fi
