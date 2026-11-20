#!/bin/bash
set -xeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

########################################
# 1. 挂载 OFS
########################################
sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llm-data /nfs/ofs-llm-ssd b00b083f426245d1a6abbc2f0164124a nmgmlmodeltrain
sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llab-volume /nfs/ofs-llab-hdd b1e837d84f284c3392c4e16065fad32e nmgllab

########################################
# 2. 基础环境变量
########################################
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DATA_DIR="${DATA_DIR:-/nfs/ofs-llm-ssd/user/luoqinwen/dataset/data}"
export QA_BUFFER_PATH="${QA_BUFFER_PATH:-$DATA_DIR/train.json}"
export JOB_PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

WAND_PROJECT="${WAND_PROJECT:-AGO}"
export PROPOSER_BASE_MODEL="${PROPOSER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-3B-Instruct}"
export SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-3B}"
export PROPOSER_TOKENIZER_PATH="${PROPOSER_TOKENIZER_PATH:-$PROPOSER_BASE_MODEL}"
export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-$SOLVER_BASE_MODEL}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-ago-qwen2.5-3b}"
export DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-/nfs/ofs-llab-hdd/users/luoqinwen/AGO/$EXPERIMENT_NAME}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}"
export VAL_ONLY="${VAL_ONLY:-false}"
case "$VAL_ONLY" in
    true|True|TRUE|1|yes|Yes|YES|on|On|ON)
        export VAL_BEFORE_TRAIN=true
        ;;
esac
export SAVE_FREQ="${SAVE_FREQ:-100}"
export TEST_FREQ="${TEST_FREQ:-25}"
export TOOL_REWARD_ENABLE="${TOOL_REWARD_ENABLE:-true}"
export TOOL_REWARD_PENALTY_COEF="${TOOL_REWARD_PENALTY_COEF:-0.1}"
export TOOL_REWARD_WARMUP_STEPS="${TOOL_REWARD_WARMUP_STEPS:-20}"
export TOOL_REWARD_INVALID_INFORMATION_PENALTY="${TOOL_REWARD_INVALID_INFORMATION_PENALTY:--0.5}"
export SWANLAB_MODE="${SWANLAB_MODE:-offline}"
export RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
export PROPOSER_ROLLOUT_GPU_MEMORY_UTILIZATION="${PROPOSER_ROLLOUT_GPU_MEMORY_UTILIZATION:-0.7}"
export PROPOSER_ROLLOUT_MAX_NUM_BATCHED_TOKENS="${PROPOSER_ROLLOUT_MAX_NUM_BATCHED_TOKENS:-18384}"
export SOLVER_ROLLOUT_GPU_MEMORY_UTILIZATION="${SOLVER_ROLLOUT_GPU_MEMORY_UTILIZATION:-0.7}"
export SOLVER_ROLLOUT_MAX_NUM_BATCHED_TOKENS="${SOLVER_ROLLOUT_MAX_NUM_BATCHED_TOKENS:-18384}"
export ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU="${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU:-18384}"

export VLLM_ATTENTION_BACKEND=XFORMERS

file_path=/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/scripts/peterjin/debug_cache
index_file=$file_path/e5_Flat.index
corpus_file=$file_path/wiki-18.jsonl
retriever_name=e5
retriever_path=/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/models/retriever/intfloat/e5-base-v2
RETRIEVER_PORT="${RETRIEVER_PORT:-8013}"
RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:${RETRIEVER_PORT}/retrieve}"
source "$SCRIPT_DIR/retriever_health.sh"


TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train.parquet}"
VAL_FILE="${VAL_FILE:-$DATA_DIR/nq_test.parquet}"


########################################
# 3. SSP/apo_compat 风格功能开关
########################################
APO_PROPOSER_REWARD_TYPE="${APO_PROPOSER_REWARD_TYPE:-intermediate_difficulty}"
APO_PROPOSER_LEFT="${APO_PROPOSER_LEFT:-0.0}"
APO_PROPOSER_RIGHT="${APO_PROPOSER_RIGHT:-1.0}"
APO_PROPOSER_SEARCH_BETA="${APO_PROPOSER_SEARCH_BETA:-0.1}"
APO_TERMINAL_PROPOSER_POLICY="${APO_TERMINAL_PROPOSER_POLICY:-legacy}"
APO_TERMINAL_GROUP_PENALTY="${APO_TERMINAL_GROUP_PENALTY:--0.5}"
APO_DYNAMIC_MIN_VALID_RATIO="${APO_DYNAMIC_MIN_VALID_RATIO:-0.8}"
APO_DYNAMIC_MAX_RETRY="${APO_DYNAMIC_MAX_RETRY:-3}"
APO_REWARD_DYNAMIC_MAX_BATCHES="${APO_REWARD_DYNAMIC_MAX_BATCHES:-8}"
APO_REWARD_DYNAMIC_MAX_MIXED_GROUP_BATCHES="${APO_REWARD_DYNAMIC_MAX_MIXED_GROUP_BATCHES:-1}"
APO_REWARD_DYNAMIC_MIN_MIXED_GROUPS="${APO_REWARD_DYNAMIC_MIN_MIXED_GROUPS:-0}"
APO_REWARD_DYNAMIC_PAD_TO_MULTIPLE="${APO_REWARD_DYNAMIC_PAD_TO_MULTIPLE:-true}"
APO_MINI_EPOCHS="${APO_MINI_EPOCHS:-1}"
APO_SOLVER_WARM_UP_STEPS="${APO_SOLVER_WARM_UP_STEPS:-5}"
APO_FREEZE_PROPOSER_STEPS="${APO_FREEZE_PROPOSER_STEPS:-0}"
APO_FORMAT_PENALTY="${APO_FORMAT_PENALTY:--0.5}"
PROPOSER_RESPONSE_LENGTH="${PROPOSER_RESPONSE_LENGTH:-1024}"
APO_REUSE_SUCCESS_RATE_THRESHOLD="${APO_REUSE_SUCCESS_RATE_THRESHOLD:-0.5}"
APO_POOL_MIN_SUCCESS_RATE="${APO_POOL_MIN_SUCCESS_RATE:-0.4}"
APO_POOL_CLEAR_INTERVAL="${APO_POOL_CLEAR_INTERVAL:-50}"
APO_POOL_KEEP_RATIO="${APO_POOL_KEEP_RATIO:-0.5}"

########################################
# 4. 分布式相关环境（NCCL + 节点信息）
########################################
if [ -z "${DISTRIBUTED_NODE_RANK}" ]; then
    echo "DISTRIBUTED_NODE_RANK is not set, run as single node"
    export DISTRIBUTED_NODE_COUNT=1
    export DISTRIBUTED_NODE_RANK=0
    export DISTRIBUTED_MASTER_HOSTS=localhost
fi

export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME=eth0
export GLOO_SOCKET_IFNAME=eth0

if [ -z "${PET_MASTER_PORT}" ]; then
    PET_MASTER_PORT=21000
fi

if [ -n "${RESOURCE_NUM_GPU}" ]; then
    NP=${RESOURCE_NUM_GPU}
    echo "NP is set to resource num gpu: $NP"
else
    echo "NP is set by nvidia-smi"
    NP=$(nvidia-smi -L | wc -l)
fi

if [ -z "${NP}" ] || [ "${NP}" -eq 0 ]; then
    echo "No GPU found"
    exit 1
fi

echo "DISTRIBUTED_NODE_COUNT: $DISTRIBUTED_NODE_COUNT"
echo "DISTRIBUTED_NODE_RANK:  $DISTRIBUTED_NODE_RANK"
echo "DISTRIBUTED_MASTER_HOSTS: $DISTRIBUTED_MASTER_HOSTS"
echo "PET_MASTER_PORT:        $PET_MASTER_PORT"
echo "RAY_DASHBOARD_PORT:     $RAY_DASHBOARD_PORT"
echo "PROPOSER_ROLLOUT_GPU_MEMORY_UTILIZATION: $PROPOSER_ROLLOUT_GPU_MEMORY_UTILIZATION"
echo "PROPOSER_ROLLOUT_MAX_NUM_BATCHED_TOKENS: $PROPOSER_ROLLOUT_MAX_NUM_BATCHED_TOKENS"
echo "NP (gpus per node):     $NP"
echo "SWANLAB_MODE:           $SWANLAB_MODE"

if [ "${DISTRIBUTED_NODE_RANK}" -eq 0 ]; then
    if [ ! -f "$TRAIN_FILE" ]; then
        echo "Training file not found: $TRAIN_FILE"
        exit 1
    fi

    if [ ! -f "$VAL_FILE" ]; then
        echo "Validation file not found: $VAL_FILE"
        exit 1
    fi

    if [ ! -f "$QA_BUFFER_PATH" ]; then
        echo "QA buffer file not found: $QA_BUFFER_PATH"
        exit 1
    fi
fi

########################################
# 5. conda & 依赖（需要所有节点都执行）
########################################
echo "Current conda env: $CONDA_DEFAULT_ENV"
source /home/luban/.bashrc
conda init

if [ "${DISTRIBUTED_NODE_RANK}" -eq 0 ]; then
    conda activate retriever
    echo "[RANK0] conda env for retriever: $CONDA_DEFAULT_ENV"

    if command -v ss >/dev/null && ss -ltn | awk '{print $4}' | grep -Eq "(:|\\])${RETRIEVER_PORT}$"; then
        echo "[RANK0] Port ${RETRIEVER_PORT} is already listening, skip starting retriever."
    else
        if pgrep -f "tools/search/retrieval_server.py" >/dev/null; then
            echo "[RANK0] Retriever process exists, but port ${RETRIEVER_PORT} is not listening; starting one for this port."
        fi
        echo "[RANK0] Starting retriever at ${RETRIEVER_URL}."
        python tools/search/retrieval_server.py --index_path $index_file \
                                                --corpus_path $corpus_file \
                                                --topk 3 \
                                                --retriever_name $retriever_name \
                                                --retriever_model $retriever_path \
                                                --host 0.0.0.0 \
                                                --port ${RETRIEVER_PORT} \
                                                --faiss_gpu &
    fi

    wait_for_retriever "$RETRIEVER_URL"
fi

conda activate ago
echo "Current conda env for training: $CONDA_DEFAULT_ENV"

pip install /nfs/ofs-llm-ssd/user/luoqinwen/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

swanlab offline

export SWANLAB_MODE=offline


########################################
# 6. Ray 集群启动 & 提交 main_ago
########################################
if [ "${DISTRIBUTED_NODE_RANK}" -eq 0 ]; then
    ray stop || true
    ray start --head --port=${PET_MASTER_PORT} --include-dashboard=true --dashboard-port=${RAY_DASHBOARD_PORT}
    echo "[RANK0] Ray head started at port ${PET_MASTER_PORT}"

    TARGET_NODES=${DISTRIBUTED_NODE_COUNT}
    while true; do
        CURRENT_NODES=$(ray list nodes | grep "ALIVE" | wc -l)
        echo "[RANK0] 当前节点数: $CURRENT_NODES, 目标节点数: $TARGET_NODES"
        if [ "$CURRENT_NODES" -ge "$TARGET_NODES" ]; then
            echo "[RANK0] 已达到目标节点数，开始提交 Ray 任务..."
            break
        fi
        sleep 10
    done

    PYTHONUNBUFFERED=1 ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
        -- env PYTHONPATH=${JOB_PYTHONPATH} SWANLAB_MODE=${SWANLAB_MODE} python3 -m main_ago \
	data.train_files=$TRAIN_FILE \
        data.val_files=$VAL_FILE \
        data.train_data_num=null \
        data.val_data_num=null \
        data.train_batch_size=128 \
        data.val_batch_size=256 \
        data.max_prompt_length=4096 \
        data.max_response_length=1024 \
        proposer_actor_rollout_ref.rollout.response_length=$PROPOSER_RESPONSE_LENGTH \
        data.max_start_length=2048 \
        data.max_obs_length=1024 \
        data.shuffle=True \
        data.return_raw_chat=True \
        actor_rollout_ref.actor.optim.lr=3e-7 \
        actor_rollout_ref.model.enable_gradient_checkpointing=true \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
        actor_rollout_ref.actor.ppo_mini_batch_size=64 \
        actor_rollout_ref.actor.ppo_micro_batch_size=16 \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.grad_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size=32 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=$SOLVER_ROLLOUT_GPU_MEMORY_UTILIZATION \
        actor_rollout_ref.ref.log_prob_micro_batch_size=32 \
        actor_rollout_ref.ref.fsdp_config.param_offload=False \
        actor_rollout_ref.rollout.temperature=1 \
        actor_rollout_ref.actor.state_masking=true \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU \
actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU \
actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU \
actor_rollout_ref.rollout.max_num_batched_tokens=$SOLVER_ROLLOUT_MAX_NUM_BATCHED_TOKENS \
        +proposer_actor_rollout_ref.rollout.gpu_memory_utilization=$PROPOSER_ROLLOUT_GPU_MEMORY_UTILIZATION \
        +proposer_actor_rollout_ref.rollout.max_num_batched_tokens=$PROPOSER_ROLLOUT_MAX_NUM_BATCHED_TOKENS \
	    trainer.critic_warmup=0 \
        trainer.logger=['console','swanlab'] \
        trainer.default_hdfs_dir=null \
        trainer.n_gpus_per_node=${NP} \
        trainer.nnodes=${DISTRIBUTED_NODE_COUNT} \
        trainer.save_freq=$SAVE_FREQ \
        trainer.test_freq=$TEST_FREQ \
        trainer.val_before_train=$VAL_BEFORE_TRAIN \
        trainer.val_only=$VAL_ONLY \
        trainer.project_name=$WAND_PROJECT \
        trainer.experiment_name=$EXPERIMENT_NAME \
        trainer.total_epochs=100 \
        trainer.total_training_steps=2000 \
        trainer.default_hdfs_dir=null \
        trainer.default_local_dir=$DEFAULT_LOCAL_DIR \
	max_turns=3 \
        do_search=true \
        tool_reward.enable=$TOOL_REWARD_ENABLE \
        tool_reward.penalty_coef=$TOOL_REWARD_PENALTY_COEF \
        tool_reward.warmup_steps=$TOOL_REWARD_WARMUP_STEPS \
        tool_reward.invalid_information_penalty=$TOOL_REWARD_INVALID_INFORMATION_PENALTY \
        proposer_actor_rollout_ref.model.path=$PROPOSER_BASE_MODEL \
        proposer_actor_rollout_ref.model.tokenizer_path=$PROPOSER_TOKENIZER_PATH \
        solver_actor_rollout_ref.model.path=$SOLVER_BASE_MODEL \
        solver_actor_rollout_ref.model.tokenizer_path=$SOLVER_TOKENIZER_PATH \
        solver_actor_rollout_ref.rollout.n=5 \
        qa_buffer.dataset_path=$QA_BUFFER_PATH \
        retriever.url=$RETRIEVER_URL \
        retriever.topk=3 \
        apo_compat.enable=true \
        apo_compat.question_validation.min_chars=10 \
        apo_compat.question_validation.max_chars=200 \
        apo_compat.question_validation.min_words=3 \
        apo_compat.question_validation.require_supporting_info=true \
        apo_compat.question_validation.disallow_answer_in_question=true \
        apo_compat.extraction_failure.strategy=reuse \
        apo_compat.extraction_failure.reuse_success_rate_threshold=$APO_REUSE_SUCCESS_RATE_THRESHOLD \
        apo_compat.extraction_failure.pool_min_success_rate=$APO_POOL_MIN_SUCCESS_RATE \
        apo_compat.extraction_failure.pool_clear_interval=$APO_POOL_CLEAR_INTERVAL \
        apo_compat.extraction_failure.keep_ratio=$APO_POOL_KEEP_RATIO \
        apo_compat.extraction_failure.format_penalty=$APO_FORMAT_PENALTY \
        apo_compat.proposer_reward.type=$APO_PROPOSER_REWARD_TYPE \
        apo_compat.proposer_reward.left=$APO_PROPOSER_LEFT \
        apo_compat.proposer_reward.right=$APO_PROPOSER_RIGHT \
        apo_compat.proposer_reward.search_bonus_beta=$APO_PROPOSER_SEARCH_BETA \
        apo_compat.proposer_reward.terminal_policy=$APO_TERMINAL_PROPOSER_POLICY \
        apo_compat.proposer_reward.terminal_group_penalty=$APO_TERMINAL_GROUP_PENALTY \
        apo_compat.dynamic_sampling.enable=true \
        apo_compat.dynamic_sampling.max_retry_attempts=$APO_DYNAMIC_MAX_RETRY \
        apo_compat.dynamic_sampling.min_valid_ratio=$APO_DYNAMIC_MIN_VALID_RATIO \
        apo_compat.reward_dynamic_sampling.enable=true \
        apo_compat.reward_dynamic_sampling.max_num_gen_batches=$APO_REWARD_DYNAMIC_MAX_BATCHES \
        apo_compat.reward_dynamic_sampling.max_mixed_group_batches=$APO_REWARD_DYNAMIC_MAX_MIXED_GROUP_BATCHES \
        apo_compat.reward_dynamic_sampling.min_mixed_groups=$APO_REWARD_DYNAMIC_MIN_MIXED_GROUPS \
        apo_compat.reward_dynamic_sampling.pad_to_multiple=$APO_REWARD_DYNAMIC_PAD_TO_MULTIPLE \
        apo_compat.schedule.mini_epochs=$APO_MINI_EPOCHS \
        apo_compat.schedule.solver_warm_up_steps=$APO_SOLVER_WARM_UP_STEPS \
        apo_compat.schedule.freeze_proposer_steps=$APO_FREEZE_PROPOSER_STEPS

else
    RAY_ADDRESS="${DISTRIBUTED_MASTER_HOSTS}:${PET_MASTER_PORT}"
    ray stop || true
    ray start --address="${RAY_ADDRESS}"
    echo "[RANK${DISTRIBUTED_NODE_RANK}] Ray worker joined ${RAY_ADDRESS}"
    sleep infinity
fi
