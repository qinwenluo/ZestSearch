#!/usr/bin/env bash
# Evaluate one published checkpoint preset, or invoke its legacy eval_scripts link.
set -euo pipefail
entry=${BASH_SOURCE[0]}
script_dir="$(cd "$(dirname "$entry")" && pwd)"
if [[ "${entry##*/}" == eval_checkpoint.sh ]]; then
    val_dir="$script_dir"
    preset=${1:-}
    if [[ "$preset" == --list ]]; then
        tail -n +2 "$val_dir/checkpoint_presets.tsv" | cut -f1
        exit 0
    fi
    if [[ "$preset" == --help || -z "$preset" ]]; then
        echo "Usage: bash $0 PRESET [val_file]  (use --list for presets)"
        if [[ "$preset" == --help ]]; then exit 0; fi
        exit 2
    fi
    shift
else
    val_dir="$(cd "$script_dir/.." && pwd)"
    name=${entry##*/}
    if [[ "$name" == .sh ]]; then name=eval_ago-qwen2.5-7b-hop4_step700.sh; fi
    preset=${name%.sh}
    preset=${preset#eval_}
fi

row=$(awk -F '\t' -v key="$preset" 'NR > 1 && $1 == key { print; exit }' "$val_dir/checkpoint_presets.tsv")
if [[ -z "$row" ]]; then
    echo "Unknown checkpoint preset '$preset'. Run eval_checkpoint.sh --list." >&2
    exit 2
fi
IFS=$'\t' read -r _ root relative_path name port memory tp batch tokenizer four_gpu_search_stop <<< "$row"
case "$root" in
    training) model_root=${MODEL_ROOT:-/nfs/ofs-llab-hdd/users/luoqinwen/AGO} ;;
    review) model_root=${MODEL_ROOT:-/nfs/ofs-llm-ssd/users/luoqinwen/AGO_review} ;;
    base) model_root=${BASE_MODEL_ROOT:-/nfs/ofs-llm-ssd/models} ;;
    baselines) model_root=${BASELINE_MODEL_ROOT:-/nfs/dataset-ofs-llm-ssd/user/luoqinwen/models} ;;
esac
default_port=$port
model_path=${CHECKPOINT_PATH:-$model_root/$relative_path}
case "$tokenizer" in
    checkpoint)
        export SOLVER_BASE_MODEL="$model_path" SOLVER_TOKENIZER_PATH="$model_path"
        port=${RETRIEVER_PORT:-$port}
        ;;
    qwen-base)
        export SOLVER_BASE_MODEL="$model_path"
        export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-${BASE_MODEL_ROOT:-/nfs/ofs-llm-ssd/models}/Qwen/Qwen2.5-7B}"
        ;;
esac

# All historical presets use offsets of 1000 and 3000 for the two Ray ports.
# Keep port overrides independent (changing the retrieval port alone must not move Ray).
export RETRIEVER_PORT="${EVAL_RETRIEVER_PORT:-$port}"
export RAY_HEAD_PORT="${EVAL_RAY_HEAD_PORT:-$((default_port + 3000))}"
export RAY_DASHBOARD_PORT="${EVAL_RAY_DASHBOARD_PORT:-$((default_port + 1000))}"
export MODEL_NAME="${MODEL_NAME:-$name}"
export TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-$tp}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-$batch}"
export ROLLOUT_N="${ROLLOUT_N:-1}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-$memory}"
export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-256}"
export RETRIEVER_USE_FAISS_GPU="${RETRIEVER_USE_FAISS_GPU:-true}"
export VALIDATE_SCRIPT="${VALIDATE_SCRIPT:-$val_dir/validate_solver_only.sh}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$(dirname "$val_dir")/eval_results_solver_only}"

# These three presets were measured with four GPUs and explicit generation settings.
if [[ "$four_gpu_search_stop" != default ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    export TRAINER_N_GPUS_PER_NODE="${TRAINER_N_GPUS_PER_NODE:-4}"
    export ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-false}"
    export VAL_STOP_AT_SEARCH="${VAL_STOP_AT_SEARCH:-$four_gpu_search_stop}"
    export VLLM_USE_V1="${VLLM_USE_V1:-0}"
    export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
    export RETRIEVER_AUTO_PORT="${RETRIEVER_AUTO_PORT:-true}"
    if (( $# > 1 )); then echo "Expected at most one validation file" >&2; exit 2; fi
    if [[ -z "${1:-}" ]]; then set --; elif [[ "$1" != /* ]]; then set -- "$PWD/$1"; fi
fi
if [[ "${DRY_RUN:-false}" == true || "${DRY_RUN:-0}" == 1 ]]; then
    echo "Preset $preset, TP=$TENSOR_MODEL_PARALLEL_SIZE, batch=$VAL_BATCH_SIZE, retriever=$RETRIEVER_PORT"
    if [[ "$four_gpu_search_stop" != default ]]; then
        echo "GPU IDs=$CUDA_VISIBLE_DEVICES; workers=$TRAINER_N_GPUS_PER_NODE; memory=$ROLLOUT_GPU_MEMORY_UTILIZATION"
        echo "Generation: enforce_eager=$ROLLOUT_ENFORCE_EAGER; search_stop=$VAL_STOP_AT_SEARCH; V1=$VLLM_USE_V1; attention=$VLLM_ATTENTION_BACKEND"
    fi
    echo "Output: $OUTPUT_ROOT/$MODEL_NAME"
    printf 'Command: bash %q %q' "$val_dir/eval_one_model_solver_only.sh" "$model_path"
    if (( $# )); then printf ' %q' "$@"; fi
    printf '\n'
    exit 0
fi
exec bash "$val_dir/eval_one_model_solver_only.sh" "$model_path" "$@"
