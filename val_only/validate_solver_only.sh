#!/bin/bash
set -xeo pipefail

# Mount the real storage directories before creating compatibility aliases.
# Each allocated node mounts once; child launchers on the same host reuse it.
if [[ "${DRY_RUN:-false}" != "true" && "${DRY_RUN:-0}" != "1" ]]; then
    if [[ "${SKIP_OFS_MOUNT:-0}" != "1" && "${MOUNT_OFS:-true}" != "false" ]]; then
        AGS_CURRENT_MOUNT_HOST="$(hostname)"
        if [[ "${AGS_OFS_MOUNT_HOST:-}" != "$AGS_CURRENT_MOUNT_HOST" ]]; then
            sudo mkdir -p /nfs/dataset-ofs-llm-ssd /nfs/dataset-ofs-llab-hdd || exit 1
            sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llm-data /nfs/dataset-ofs-llm-ssd b00b083f426245d1a6abbc2f0164124a nmgmlmodeltrain || exit 1
            sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llab-volume /nfs/dataset-ofs-llab-hdd b1e837d84f284c3392c4e16065fad32e nmgllab || exit 1
            export AGS_OFS_MOUNT_HOST="$AGS_CURRENT_MOUNT_HOST"
        fi
    fi
    if [ ! -e /nfs/ofs-llm-ssd ] && [ ! -L /nfs/ofs-llm-ssd ]; then
        sudo ln -sT /nfs/dataset-ofs-llm-ssd /nfs/ofs-llm-ssd || exit 1
    fi
    if [ ! -e /nfs/ofs-llab-hdd ] && [ ! -L /nfs/ofs-llab-hdd ]; then
        sudo ln -sT /nfs/dataset-ofs-llab-hdd /nfs/ofs-llab-hdd || exit 1
    fi
fi

if [ "${VALIDATE_SOLVER_ONLY_SYNTAX_CHECKED:-0}" != "1" ]; then
    VALIDATE_SOLVER_ONLY_SYNTAX_CHECKED=1 bash -n "$0"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

if [ "$#" -lt 1 ]; then
    echo "Usage: bash $0 /path/to/model [val_file]"
    exit 1
fi

MODEL_PATH="${1%/}"


infer_cuda_visible_devices() {
    local count="${RESOURCE_NUM_GPU:-}"
    if command -v nvidia-smi >/dev/null; then
        count="$(nvidia-smi -L | wc -l | tr -d ' ')"
    fi
    if [ -z "$count" ] || [ "$count" -eq 0 ]; then
        count=2
    fi

    local devices=""
    local i
    for ((i = 0; i < count; i++)); do
        devices="${devices}${devices:+,}${i}"
    done
    printf '%s\n' "$devices"
}

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(infer_cuda_visible_devices)}"
export DATA_DIR="${DATA_DIR:-/nfs/ofs-llm-ssd/user/luoqinwen/dataset/data}"
export QA_BUFFER_PATH="${QA_BUFFER_PATH:-$DATA_DIR/train.json}"
export JOB_PYTHONPATH="$REPO_ROOT"
unset STEP0_RAY_PATCH_EXPECTED
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

WAND_PROJECT="${WAND_PROJECT:-AGOnew}"
export SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-$MODEL_PATH}"
infer_solver_tokenizer_path() {
    local model_path_lower
    model_path_lower="$(printf '%s' "$MODEL_PATH" | tr '[:upper:]' '[:lower:]')"
    local candidates=()
    if [[ "$model_path_lower" == *"qwen2.5-3b"* ]]; then
        candidates=(
            "/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-3B-Instruct"
            "/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-3B"
        )
    elif [[ "$model_path_lower" == *"qwen2.5-7b"* ]]; then
        candidates=(
            "/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B-Instruct"
            "/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B"
        )
    fi

    local candidate
    for candidate in "${candidates[@]}"; do
        if [ -d "$candidate" ]; then
            printf '%s\n' "$candidate"
            return
        fi
    done
    printf '%s\n' "$SOLVER_BASE_MODEL"
}
export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-$(infer_solver_tokenizer_path)}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-validate-solver-only-$(basename "$MODEL_PATH")}"
export TEST_LOG_DIR="${TEST_LOG_DIR:-test_log/$EXPERIMENT_NAME}"
export TOOL_REWARD_ENABLE="${TOOL_REWARD_ENABLE:-true}"
export TOOL_REWARD_PENALTY_COEF="${TOOL_REWARD_PENALTY_COEF:-0.1}"
export TOOL_REWARD_WARMUP_STEPS="${TOOL_REWARD_WARMUP_STEPS:-20}"
export TOOL_REWARD_INVALID_INFORMATION_PENALTY="${TOOL_REWARD_INVALID_INFORMATION_PENALTY:--0.5}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
# The FSDP/vLLM bridge uses the V0 model-runner interface.
export VLLM_USE_V1="${VLLM_USE_V1:-0}"

TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-2}"
ROLLOUT_N="${ROLLOUT_N:-5}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-512}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-32768}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-1024}"
VAL_KEEP_ENGINE_ACTIVE="${VAL_KEEP_ENGINE_ACTIVE:-true}"
VAL_ROLLOUT_ONLY="${VAL_ROLLOUT_ONLY:-true}"
VAL_SEARCH_CACHE_SIZE="${VAL_SEARCH_CACHE_SIZE:-4096}"
VAL_OBSERVATION_CACHE_SIZE="${VAL_OBSERVATION_CACHE_SIZE:-1024}"
VAL_DISABLE_LOGPROBS="${VAL_DISABLE_LOGPROBS:-true}"
VAL_FAST_PADDING="${VAL_FAST_PADDING:-true}"
VAL_PRECOMPUTE_RAW_PROMPT_IDS="${VAL_PRECOMPUTE_RAW_PROMPT_IDS:-true}"
VAL_RESPONSE_ONLY="${VAL_RESPONSE_ONLY:-true}"
VAL_STOP_AT_SEARCH="${VAL_STOP_AT_SEARCH:-false}"
# CUDA graphs are opt-in because retriever and rollout may share GPUs.
ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-true}"

RETRIEVER_PORT="${RETRIEVER_PORT:-28711}"
export RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-28723}"
export MASTER_PORT="${MASTER_PORT:-28739}"
RETRIEVER_URL_IS_DEFAULT=true
if [ -n "${RETRIEVER_URL:-}" ]; then RETRIEVER_URL_IS_DEFAULT=false; fi
RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:${RETRIEVER_PORT}/retrieve}"
source "$REPO_ROOT/scripts/retriever_health.sh"
RETRIEVER_HEALTH_STRICT=true
RETRIEVER_AUTO_PORT="${RETRIEVER_AUTO_PORT:-false}"
START_RETRIEVER="${START_RETRIEVER:-true}"
RETRIEVER_USE_FAISS_GPU="${RETRIEVER_USE_FAISS_GPU:-true}"
RETRIEVER_BATCH_SIZE="${RETRIEVER_BATCH_SIZE:-512}"
KEEP_RETRIEVER_AFTER_RUN="${KEEP_RETRIEVER_AFTER_RUN:-false}"

file_path="${RETRIEVER_FILE_PATH:-/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/scripts/peterjin/debug_cache}"
index_file="${RETRIEVER_INDEX_FILE:-$file_path/e5_Flat.index}"
corpus_file="${RETRIEVER_CORPUS_FILE:-$file_path/wiki-18.jsonl}"
retriever_name="${RETRIEVER_NAME:-e5}"
retriever_path="${RETRIEVER_MODEL_PATH:-/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/models/retriever/intfloat/e5-base-v2}"

TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train.parquet}"
VAL_FILE="${2:-${VAL_FILE:-$DATA_DIR/test.parquet}}"
TEST_FREQ="${TEST_FREQ:-50}"


APO_PROPOSER_REWARD_TYPE="${APO_PROPOSER_REWARD_TYPE:-1-acc-search}"
APO_PROPOSER_LEFT="${APO_PROPOSER_LEFT:-0.0}"
APO_PROPOSER_RIGHT="${APO_PROPOSER_RIGHT:-1.0}"
APO_PROPOSER_SEARCH_BETA="${APO_PROPOSER_SEARCH_BETA:-0.1}"
APO_DYNAMIC_MIN_VALID_RATIO="${APO_DYNAMIC_MIN_VALID_RATIO:-0.8}"
APO_DYNAMIC_MAX_RETRY="${APO_DYNAMIC_MAX_RETRY:-3}"
APO_REWARD_DYNAMIC_MAX_BATCHES="${APO_REWARD_DYNAMIC_MAX_BATCHES:-8}"
APO_SOLVER_WARM_UP_STEPS="${APO_SOLVER_WARM_UP_STEPS:-5}"
APO_FORMAT_PENALTY="${APO_FORMAT_PENALTY:--1.0}"
APO_REUSE_SUCCESS_RATE_THRESHOLD="${APO_REUSE_SUCCESS_RATE_THRESHOLD:-0.5}"
APO_POOL_MIN_SUCCESS_RATE="${APO_POOL_MIN_SUCCESS_RATE:-0.4}"
APO_POOL_CLEAR_INTERVAL="${APO_POOL_CLEAR_INTERVAL:-50}"
APO_POOL_KEEP_RATIO="${APO_POOL_KEEP_RATIO:-0.5}"

echo "Run solver-only validation in single-node mode."
NNODES=1

export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"

count_visible_gpus() {
    local visible="${CUDA_VISIBLE_DEVICES:-}"
    visible="${visible// /}"
    if [ -z "$visible" ] || [ "$visible" = "all" ]; then
        nvidia-smi -L | wc -l
        return
    fi
    if [ "$visible" = "-1" ] || [ "$visible" = "none" ] || [ "$visible" = "void" ]; then
        echo 0
        return
    fi
    awk -F',' '{print NF}' <<<"$visible"
}

VISIBLE_GPU_COUNT="$(count_visible_gpus)"
NP="${TRAINER_N_GPUS_PER_NODE:-$VISIBLE_GPU_COUNT}"
if [ -n "${RESOURCE_NUM_GPU:-}" ]; then
    echo "RESOURCE_NUM_GPU is set to ${RESOURCE_NUM_GPU}, but trainer.n_gpus_per_node uses visible GPUs."
fi
echo "Visible GPU count:        $VISIBLE_GPU_COUNT"
echo "NP is set by visible GPUs or TRAINER_N_GPUS_PER_NODE: $NP"

if [ -z "${NP}" ] || [ "${NP}" -eq 0 ]; then
    echo "No GPU found"
    exit 1
fi

if [ "${NP}" -lt "${TENSOR_MODEL_PARALLEL_SIZE}" ]; then
    echo "NP (${NP}) must be >= TENSOR_MODEL_PARALLEL_SIZE (${TENSOR_MODEL_PARALLEL_SIZE})"
    exit 1
fi

echo "NNODES:                   $NNODES"
echo "CUDA_VISIBLE_DEVICES:     $CUDA_VISIBLE_DEVICES"
echo "NP (gpus per node):       $NP"
echo "TP size:                  $TENSOR_MODEL_PARALLEL_SIZE"
echo "Val batch size:           $VAL_BATCH_SIZE"
echo "Rollout GPU memory util:  $ROLLOUT_GPU_MEMORY_UTILIZATION"
echo "Rollout max batch tokens: $ROLLOUT_MAX_NUM_BATCHED_TOKENS"
echo "Rollout max num seqs:     $ROLLOUT_MAX_NUM_SEQS"
echo "Keep engine across eval: $VAL_KEEP_ENGINE_ACTIVE"
echo "Rollout-only worker:     $VAL_ROLLOUT_ONLY"
echo "Search cache entries:    $VAL_SEARCH_CACHE_SIZE"
echo "Observation cache:       $VAL_OBSERVATION_CACHE_SIZE"
echo "Disable unused logprobs: $VAL_DISABLE_LOGPROBS"
echo "Fast padding:            $VAL_FAST_PADDING"
echo "CPU prompt preparation:  $VAL_PRECOMPUTE_RAW_PROMPT_IDS"
echo "Response-only transfer:  $VAL_RESPONSE_ONLY"
echo "Enforce eager:           $ROLLOUT_ENFORCE_EAGER"
echo "Stop at search closing:  $VAL_STOP_AT_SEARCH"
echo "vLLM backend / V1:       $VLLM_ATTENTION_BACKEND / $VLLM_USE_V1"
echo "MODEL_PATH:               $MODEL_PATH"
echo "SOLVER_TOKENIZER_PATH:    $SOLVER_TOKENIZER_PATH"
echo "VAL_FILE:                 $VAL_FILE"
echo "EXPERIMENT_NAME:          $EXPERIMENT_NAME"
echo "TEST_LOG_DIR:             $TEST_LOG_DIR"
echo "RETRIEVER_URL:            $RETRIEVER_URL"

if [ ! -d "$MODEL_PATH" ]; then
    echo "Model path not found or not a directory: $MODEL_PATH"
    exit 1
fi

if [ ! -f "$VAL_FILE" ]; then
    echo "Validation file not found: $VAL_FILE"
    exit 1
fi

port_is_listening() {
    local port="$1"
    if command -v ss >/dev/null; then
        ss -ltn | awk '{print $4}' | grep -Eq "(:|\\])${port}$"
    elif command -v lsof >/dev/null; then
        lsof -nP -iTCP:"${port}" -sTCP:LISTEN >/dev/null
    else
        return 1
    fi
}

select_free_retriever_port() {
    python3 - "$RETRIEVER_PORT" <<'PY'
import socket
import sys

preferred = int(sys.argv[1])
if not 1 <= preferred <= 65535:
    raise SystemExit(f"Invalid retriever port: {preferred}")
for candidate in range(preferred + 1, min(preferred + 101, 65536)):
    with socket.socket() as listener:
        try:
            listener.bind(("0.0.0.0", candidate))
        except OSError:
            continue
        print(candidate)
        break
else:
    raise SystemExit("No free retriever port found; set EVAL_RETRIEVER_PORT to a free port")
PY
}

configure_retriever_no_proxy() {
    local bypass="${NO_PROXY:-},${no_proxy:-}" host
    for host in 127.0.0.1 localhost ::1; do
        case ",$bypass," in
            *",$host,"*) ;;
            *) bypass="${bypass:+$bypass,}$host" ;;
        esac
    done
    export NO_PROXY="$bypass"
    export no_proxy="$bypass"
}

RETRIEVER_PID=""
cleanup() {
    if [ -n "${RETRIEVER_PID:-}" ] && [ "$KEEP_RETRIEVER_AFTER_RUN" != "true" ]; then
        echo "Stopping retriever process ${RETRIEVER_PID}"
        kill "$RETRIEVER_PID" 2>/dev/null || true
        wait "$RETRIEVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Current conda env: ${CONDA_DEFAULT_ENV:-}"
source "${CONDA_INIT_SCRIPT:-/home/luban/.bashrc}"
if ! declare -F conda >/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi
unset STEP0_RAY_PATCH_EXPECTED

if [ "$START_RETRIEVER" = "true" ]; then
    conda activate retriever
    configure_retriever_no_proxy
    echo "[RANK0] conda env for retriever: $CONDA_DEFAULT_ENV"

    RETRIEVER_READY=false
    NEED_START_RETRIEVER=false
    if retriever_health_check "$RETRIEVER_URL"; then
        RETRIEVER_READY=true
        echo "[RANK0] Reusing verified retriever: $RETRIEVER_URL"
    else
        if [ "$RETRIEVER_HEALTH_FATAL_ERROR" = "true" ]; then
            if [ "$RETRIEVER_AUTO_PORT" = "true" ] && [ "$RETRIEVER_URL_IS_DEFAULT" = "true" ]; then
                echo "[RANK0] Existing endpoint is not a compatible retriever: $RETRIEVER_HEALTH_LAST_ERROR"
                OLD_RETRIEVER_PORT="$RETRIEVER_PORT"
                RETRIEVER_PORT="$(select_free_retriever_port)"
                RETRIEVER_URL="http://127.0.0.1:${RETRIEVER_PORT}/retrieve"
                export RETRIEVER_PORT RETRIEVER_URL
                echo "[RANK0] Switching retriever port $OLD_RETRIEVER_PORT -> $RETRIEVER_PORT; leaving the existing service running."
                NEED_START_RETRIEVER=true
            else
                echo "[RANK0] Retriever endpoint is incompatible: $RETRIEVER_HEALTH_LAST_ERROR" >&2
                echo "Set EVAL_RETRIEVER_PORT to a free port, or correct RETRIEVER_URL for an external service." >&2
                exit 1
            fi
        elif [ "$RETRIEVER_URL_IS_DEFAULT" = "true" ] && ! port_is_listening "$RETRIEVER_PORT"; then
            NEED_START_RETRIEVER=true
        else
            echo "[RANK0] Waiting for the existing retriever endpoint: $RETRIEVER_URL"
        fi
    fi

    if [ "$NEED_START_RETRIEVER" = "true" ]; then
        retriever_args=(--index_path "$index_file" --corpus_path "$corpus_file"
            --topk 3 --retriever_name "$retriever_name" --retriever_model "$retriever_path"
            --host 0.0.0.0 --port "$RETRIEVER_PORT"
            --retrieval-batch-size "$RETRIEVER_BATCH_SIZE")
        if [ "$RETRIEVER_USE_FAISS_GPU" = "true" ]; then
            retriever_args+=(--faiss_gpu)
        fi

        RETRIEVER_LOG_FILE="${RETRIEVER_LOG_FILE:-$TEST_LOG_DIR/retriever.log}"
        mkdir -p "$(dirname "$RETRIEVER_LOG_FILE")"
        echo "[RANK0] Starting retriever at ${RETRIEVER_URL}."
        echo "[RANK0] Retriever startup log: $RETRIEVER_LOG_FILE"
        env CUDA_VISIBLE_DEVICES="${RETRIEVER_CUDA_VISIBLE_DEVICES:-$CUDA_VISIBLE_DEVICES}" \
            python -u tools/search/retrieval_server.py "${retriever_args[@]}" \
                > "$RETRIEVER_LOG_FILE" 2>&1 &
        RETRIEVER_PID=$!
    fi

    if [ "$RETRIEVER_READY" != "true" ]; then
        wait_for_retriever "$RETRIEVER_URL" "$RETRIEVER_PID" "${RETRIEVER_PID:+$RETRIEVER_LOG_FILE}"
    fi
fi

conda activate ago
configure_retriever_no_proxy
echo "Current conda env for validation: $CONDA_DEFAULT_ENV"

if [ "${INSTALL_FLASH_ATTN:-false}" = "true" ]; then
    pip install /nfs/ofs-llm-ssd/user/luoqinwen/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
fi

unset RAY_ADDRESS
mkdir -p "$TEST_LOG_DIR"
PYTHONUNBUFFERED=1 \
PYTHONPATH="${JOB_PYTHONPATH}" \
SWANLAB_MODE="${SWANLAB_MODE:-offline}" \
python3 -m val_only.main_solver_val \
        "data.train_files=$TRAIN_FILE" \
        "data.val_files=$VAL_FILE" \
        "data.train_data_num=null" \
        "data.val_data_num=null" \
        "data.train_batch_size=128" \
        "data.val_batch_size=${VAL_BATCH_SIZE}" \
        "data.max_prompt_length=4096" \
        "data.max_response_length=1024" \
        "data.max_start_length=2048" \
        "data.max_obs_length=800" \
        "data.shuffle=True" \
        "data.return_raw_chat=True" \
        "solver_algorithm.adv_estimator=grpo" \
        "actor_rollout_ref.actor.optim.lr=3e-7" \
        "actor_rollout_ref.model.enable_gradient_checkpointing=true" \
        "actor_rollout_ref.model.use_remove_padding=True" \
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285" \
        "actor_rollout_ref.actor.ppo_mini_batch_size=64" \
        "actor_rollout_ref.actor.ppo_micro_batch_size=16" \
        "actor_rollout_ref.actor.fsdp_config.param_offload=False" \
        "actor_rollout_ref.actor.fsdp_config.grad_offload=False" \
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False" \
        "actor_rollout_ref.rollout.log_prob_micro_batch_size=32" \
        "actor_rollout_ref.rollout.tensor_model_parallel_size=${TENSOR_MODEL_PARALLEL_SIZE}" \
        "actor_rollout_ref.rollout.name=vllm" \
        "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
        "actor_rollout_ref.ref.log_prob_micro_batch_size=32" \
        "actor_rollout_ref.ref.fsdp_config.param_offload=False" \
        "actor_rollout_ref.rollout.temperature=1" \
        "actor_rollout_ref.actor.state_masking=true" \
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=18384" \
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=18384" \
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=18384" \
        "actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" \
        "actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS}" \
        "actor_rollout_ref.rollout.enforce_eager=${ROLLOUT_ENFORCE_EAGER}" \
        "trainer.critic_warmup=0" \
        "trainer.logger=['console']" \
        "trainer.default_hdfs_dir=null" \
        "trainer.n_gpus_per_node=${NP}" \
        "trainer.nnodes=${NNODES}" \
        "trainer.save_freq=-1" \
        "trainer.test_freq=$TEST_FREQ" \
        "trainer.val_before_train=true" \
        "trainer.val_only=true" \
        "++trainer.val_keep_engine_active=${VAL_KEEP_ENGINE_ACTIVE}" \
        "++trainer.val_rollout_only=${VAL_ROLLOUT_ONLY}" \
        "++trainer.val_observation_cache_size=${VAL_OBSERVATION_CACHE_SIZE}" \
        "++trainer.val_disable_logprobs=${VAL_DISABLE_LOGPROBS}" \
        "++trainer.val_fast_padding=${VAL_FAST_PADDING}" \
        "++trainer.val_precompute_raw_prompt_ids=${VAL_PRECOMPUTE_RAW_PROMPT_IDS}" \
        "++trainer.val_response_only=${VAL_RESPONSE_ONLY}" \
        "++trainer.val_stop_at_search=${VAL_STOP_AT_SEARCH}" \
        "trainer.resume_mode=disable" \
        "trainer.project_name=$WAND_PROJECT" \
        "trainer.experiment_name=$EXPERIMENT_NAME" \
        "trainer.test_log_dir=$TEST_LOG_DIR" \
        "trainer.total_epochs=1" \
        "trainer.total_training_steps=1" \
        "trainer.default_local_dir=/nfs/ofs-llab-hdd/users/luoqinwen/AGOtool/verl_checkpoints/$EXPERIMENT_NAME" \
        "max_turns=3" \
        "do_search=true" \
        "tool_reward.enable=$TOOL_REWARD_ENABLE" \
        "tool_reward.penalty_coef=$TOOL_REWARD_PENALTY_COEF" \
        "tool_reward.warmup_steps=$TOOL_REWARD_WARMUP_STEPS" \
        "tool_reward.invalid_information_penalty=$TOOL_REWARD_INVALID_INFORMATION_PENALTY" \
        "solver_actor_rollout_ref.model.path=$SOLVER_BASE_MODEL" \
        "solver_actor_rollout_ref.model.tokenizer_path=$SOLVER_TOKENIZER_PATH" \
        "solver_actor_rollout_ref.rollout.n=${ROLLOUT_N}" \
        "qa_buffer.dataset_path=$QA_BUFFER_PATH" \
        "retriever.url=$RETRIEVER_URL" \
        "retriever.topk=3" \
        "++retriever.search_cache_size=${VAL_SEARCH_CACHE_SIZE}" \
        "apo_compat.enable=true" \
        "apo_compat.question_validation.min_chars=10" \
        "apo_compat.question_validation.max_chars=200" \
        "apo_compat.question_validation.min_words=3" \
        "apo_compat.question_validation.require_supporting_info=true" \
        "apo_compat.question_validation.disallow_answer_in_question=true" \
        "apo_compat.extraction_failure.strategy=reuse" \
        "apo_compat.extraction_failure.reuse_success_rate_threshold=$APO_REUSE_SUCCESS_RATE_THRESHOLD" \
        "apo_compat.extraction_failure.pool_min_success_rate=$APO_POOL_MIN_SUCCESS_RATE" \
        "apo_compat.extraction_failure.pool_clear_interval=$APO_POOL_CLEAR_INTERVAL" \
        "apo_compat.extraction_failure.keep_ratio=$APO_POOL_KEEP_RATIO" \
        "apo_compat.extraction_failure.format_penalty=$APO_FORMAT_PENALTY" \
        "apo_compat.proposer_reward.type=$APO_PROPOSER_REWARD_TYPE" \
        "apo_compat.proposer_reward.left=$APO_PROPOSER_LEFT" \
        "apo_compat.proposer_reward.right=$APO_PROPOSER_RIGHT" \
        "apo_compat.proposer_reward.search_bonus_beta=$APO_PROPOSER_SEARCH_BETA" \
        "apo_compat.dynamic_sampling.enable=true" \
        "apo_compat.dynamic_sampling.max_retry_attempts=$APO_DYNAMIC_MAX_RETRY" \
        "apo_compat.dynamic_sampling.min_valid_ratio=$APO_DYNAMIC_MIN_VALID_RATIO" \
        "apo_compat.reward_dynamic_sampling.enable=true" \
        "apo_compat.reward_dynamic_sampling.max_num_gen_batches=$APO_REWARD_DYNAMIC_MAX_BATCHES" \
        "apo_compat.schedule.solver_warm_up_steps=$APO_SOLVER_WARM_UP_STEPS"
