#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 || "$1" == "--help" || "$1" == "-h" ]]; then
    echo "Usage: bash $0 MODEL_PATH [TEST_PARQUET] [evaluate.py options...]"
    echo "Defaults: existing AGS test.parquet; retriever http://127.0.0.1:28711/retrieve"
    echo "Env: CUDA_VISIBLE_DEVICES, TP_SIZE, CONDA_SH, CONDA_ENV, VAL_FILE, RETRIEVER_URL, OUTPUT_DIR, DRY_RUN"
    exit 0
fi
MODEL_PATH="$1"
shift
DATA_FILE="${VAL_FILE:-/nfs/ofs-llm-ssd/user/luoqinwen/dataset/data/test.parquet}"
if [[ $# -gt 0 && "$1" != --* ]]; then
    DATA_FILE="$1"
    shift
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
PYTHON_BIN="${PYTHON_BIN:-python3}"
args=(
    "$PYTHON_BIN" "$SCRIPT_DIR/evaluate.py"
    --model "$MODEL_PATH" --data "$DATA_FILE"
    --retriever-url "${RETRIEVER_URL:-http://127.0.0.1:28711/retrieve}"
    --tensor-parallel-size "${TP_SIZE:-1}"
    --batch-size "${BATCH_SIZE:-256}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.7}"
    --temperature "${TEMPERATURE:-1.0}" --top-p "${TOP_P:-0.95}"
    --seed "${SEED:-42}"
)
[[ -z "${TOKENIZER_PATH:-}" ]] || args+=(--tokenizer "$TOKENIZER_PATH")
[[ -z "${OUTPUT_DIR:-}" ]] || args+=(--output-dir "$OUTPUT_DIR")
[[ "${DRY_RUN:-0}" != 1 ]] || args+=(--dry-run)
args+=("$@")

if [[ -n "${CONDA_ENV:-}" ]]; then
    [[ -f "${CONDA_SH:-}" ]] || { echo "Set CONDA_SH to your conda.sh when using CONDA_ENV" >&2; exit 2; }
    source "$CONDA_SH"
    conda activate "$CONDA_ENV"
fi
printf 'CUDA_VISIBLE_DEVICES=%q\n' "$CUDA_VISIBLE_DEVICES"
printf '%q ' "${args[@]}"
printf '\n'
exec "${args[@]}"
