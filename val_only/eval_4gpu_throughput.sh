#!/bin/bash
set -euo pipefail

# Four-GPU resource comparison for the existing per-model launchers.
# All profiles use the same evaluation limits; GPU options are explicit.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: EVAL_4GPU_PROFILE=throughput|baseline|gpu bash $0 [eval_script] [val_file]"
    echo "throughput: TP=2, batch=256; baseline: TP=4, batch=128. Environment overrides supported."
    echo "gpu: TP=2, batch=256, CUDA Graph, search-only early stop; vLLM V0 / XFORMERS."
    echo "Default script: eval_scripts/eval_ago-llama3-8b-to-qwen25-7b-base_step450.sh"
    echo "DRY_RUN=true prints the command without starting any services."
    exit 0
fi
if [[ "$#" -gt 2 ]]; then
    echo "Expected at most eval_script and val_file; use --help for usage" >&2
    exit 2
fi
EVAL_SCRIPT="${1:-$SCRIPT_DIR/eval_scripts/eval_ago-llama3-8b-to-qwen25-7b-base_step450.sh}"
[[ "$EVAL_SCRIPT" = /* ]] || EVAL_SCRIPT="$PWD/$EVAL_SCRIPT"
[[ -f "$EVAL_SCRIPT" ]] || { echo "Evaluation script not found: $EVAL_SCRIPT" >&2; exit 2; }
VAL_ARGS=()
if [[ -n "${2:-}" ]]; then
    VAL_PATH="$2"
    [[ "$VAL_PATH" = /* ]] || VAL_PATH="$PWD/$VAL_PATH"
    VAL_ARGS=("$VAL_PATH")
fi

EVAL_4GPU_PROFILE="${EVAL_4GPU_PROFILE:-throughput}"
DEFAULT_EAGER=true
DEFAULT_SEARCH_STOP=false
case "$EVAL_4GPU_PROFILE" in
    throughput) DEFAULT_TP=2; DEFAULT_BATCH=256 ;;
    baseline) DEFAULT_TP=4; DEFAULT_BATCH=128 ;;
    gpu) DEFAULT_TP=2; DEFAULT_BATCH=256; DEFAULT_EAGER=false; DEFAULT_SEARCH_STOP=true ;;
    *) echo "Unknown EVAL_4GPU_PROFILE: $EVAL_4GPU_PROFILE" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
VISIBLE="${CUDA_VISIBLE_DEVICES// /}"
IFS=',' read -r -a DEVICES <<< "$VISIBLE"
if [[ "${#DEVICES[@]}" != "4" ]]; then
    echo "This entry requires four explicit visible GPU IDs; got: $CUDA_VISIBLE_DEVICES" >&2
    exit 2
fi
SEEN_DEVICES=","
for DEVICE in "${DEVICES[@]}"; do
    if [[ -z "$DEVICE" || "$SEEN_DEVICES" == *",$DEVICE,"* ]]; then
        echo "Visible GPU IDs must be nonempty and distinct: $CUDA_VISIBLE_DEVICES" >&2
        exit 2
    fi
    SEEN_DEVICES="$SEEN_DEVICES$DEVICE,"
done
export CUDA_VISIBLE_DEVICES="$VISIBLE"
export TRAINER_N_GPUS_PER_NODE=4
export TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-$DEFAULT_TP}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-$DEFAULT_BATCH}"
export ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-$DEFAULT_EAGER}"
export VAL_STOP_AT_SEARCH="${VAL_STOP_AT_SEARCH:-$DEFAULT_SEARCH_STOP}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
case "$TENSOR_MODEL_PARALLEL_SIZE" in
    1|2|4) ;;
    *) echo "TP must be 1, 2 or 4 for four GPUs" >&2; exit 2 ;;
esac
if [[ ! "$VAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "VAL_BATCH_SIZE must be a positive integer" >&2
    exit 2
fi
TARGET_NAME="$(basename "$EVAL_SCRIPT" .sh)"
export MODEL_NAME="${MODEL_NAME:-${TARGET_NAME#eval_}_${EVAL_4GPU_PROFILE}_tp${TENSOR_MODEL_PARALLEL_SIZE}_b${VAL_BATCH_SIZE}_$(date +%Y%m%d_%H%M%S)_$$}"
echo "Four-GPU profile: $EVAL_4GPU_PROFILE; TP=$TENSOR_MODEL_PARALLEL_SIZE; replicas=$((4 / TENSOR_MODEL_PARALLEL_SIZE)); batch=$VAL_BATCH_SIZE"
echo "Generation: enforce_eager=$ROLLOUT_ENFORCE_EAGER; search_stop=$VAL_STOP_AT_SEARCH; V1=$VLLM_USE_V1; attention=$VLLM_ATTENTION_BACKEND"
echo "Output model name: $MODEL_NAME"
if [[ "${DRY_RUN:-false}" == "true" || "${DRY_RUN:-0}" == "1" ]]; then
    printf 'env CUDA_VISIBLE_DEVICES=%q TRAINER_N_GPUS_PER_NODE=4 TENSOR_MODEL_PARALLEL_SIZE=%q VAL_BATCH_SIZE=%q ROLLOUT_ENFORCE_EAGER=%q VAL_STOP_AT_SEARCH=%q VLLM_USE_V1=%q VLLM_ATTENTION_BACKEND=%q MODEL_NAME=%q bash %q' \
        "$CUDA_VISIBLE_DEVICES" "$TENSOR_MODEL_PARALLEL_SIZE" "$VAL_BATCH_SIZE" \
        "$ROLLOUT_ENFORCE_EAGER" "$VAL_STOP_AT_SEARCH" "$VLLM_USE_V1" "$VLLM_ATTENTION_BACKEND" "$MODEL_NAME" "$EVAL_SCRIPT"
    if [[ "${#VAL_ARGS[@]}" -gt 0 ]]; then printf ' %q' "${VAL_ARGS[@]}"; fi
    printf '\n'
    exit 0
fi
exec bash "$EVAL_SCRIPT" "${VAL_ARGS[@]}"
