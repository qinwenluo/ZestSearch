#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo "Usage: bash $0 [retrieval_server.py options...]"
    echo "Env: RETRIEVER_CUDA_VISIBLE_DEVICES, RETRIEVER_PORT, RETRIEVER_INDEX_FILE, RETRIEVER_CORPUS_FILE, RETRIEVER_MODEL_PATH"
    echo "Optional: CONDA_SH + RETRIEVER_CONDA_ENV; RETRIEVER_USE_FAISS_GPU=1"
    exit 0
fi
if [[ -n "${RETRIEVER_CONDA_ENV:-}" ]]; then
    [[ -f "${CONDA_SH:-}" ]] || { echo "Set CONDA_SH when using RETRIEVER_CONDA_ENV" >&2; exit 2; }
    source "$CONDA_SH"
    conda activate "$RETRIEVER_CONDA_ENV"
fi
export CUDA_VISIBLE_DEVICES="${RETRIEVER_CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
RETRIEVER_ROOT="${RETRIEVER_ROOT:-/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever}"
args=(
    "${RETRIEVER_PYTHON_BIN:-python3}" "$SCRIPT_DIR/retrieval_server.py"
    --index-path "${RETRIEVER_INDEX_FILE:-$RETRIEVER_ROOT/scripts/peterjin/debug_cache/e5_Flat.index}"
    --corpus-path "${RETRIEVER_CORPUS_FILE:-$RETRIEVER_ROOT/scripts/peterjin/debug_cache/wiki-18.jsonl}"
    --retriever-model "${RETRIEVER_MODEL_PATH:-$RETRIEVER_ROOT/models/retriever/intfloat/e5-base-v2}"
    --host "${RETRIEVER_HOST:-127.0.0.1}" --port "${RETRIEVER_PORT:-28711}"
)
[[ "${RETRIEVER_USE_FAISS_GPU:-0}" != 1 ]] || args+=(--faiss-gpu)
args+=("$@")
printf 'CUDA_VISIBLE_DEVICES=%q\n' "$CUDA_VISIBLE_DEVICES"
printf '%q ' "${args[@]}"
printf '\n'
exec "${args[@]}"
