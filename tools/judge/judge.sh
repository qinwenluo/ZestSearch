#!/usr/bin/env bash
# Single node by default. For a multi-node run, start this script on every node
# with the same MASTER_ADDR and NNODES and a unique zero-based NODE_RANK.
set -euo pipefail

nnodes=${NNODES:-1}
rank=${NODE_RANK:-0}
gpus=${GPUS_PER_NODE:-8}
ray_port=${RAY_PORT:-6379}
model=${JUDGE_MODEL_PATH:-${MODEL_PATH:-${BASE_MODEL:-}}}
: "${model:?Set JUDGE_MODEL_PATH to a local checkpoint or a Hugging Face model ID}"

extra=()
if (( nnodes > 1 )); then
    : "${MASTER_ADDR:?Set MASTER_ADDR to the head node address}"
    if (( rank != 0 )); then
        exec ray start --address="$MASTER_ADDR:$ray_port" --num-gpus="$gpus" --block
    fi
    ray start --head --node-ip-address="$MASTER_ADDR" --port="$ray_port" --num-gpus="$gpus"
    export RAY_ADDRESS="$MASTER_ADDR:$ray_port"
    extra+=(--distributed-executor-backend ray)
fi

# Tensor parallelism is within a node; use pipeline parallelism across nodes.
exec "${PYTHON_BIN:-python3}" -m vllm.entrypoints.openai.api_server \
    --model "$model" --served-model-name "${JUDGE_MODEL_NAME:-zest-judge}" \
    --host "${JUDGE_HOST:-127.0.0.1}" --port "${JUDGE_PORT:-5000}" \
    --tensor-parallel-size "${JUDGE_TP:-$gpus}" --pipeline-parallel-size "${JUDGE_PP:-$nnodes}" \
    --gpu-memory-utilization "${JUDGE_GPU_MEMORY_UTILIZATION:-0.8}" \
    ${extra[@]+"${extra[@]}"} "$@"
