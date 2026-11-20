#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export EXPERIMENT_NAME="${EXPERIMENT_NAME:-ago-qwen2.5-7b-base-to-qwen2.5-7b-base}"

export PROPOSER_BASE_MODEL="${PROPOSER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B}"
export PROPOSER_TOKENIZER_PATH="${PROPOSER_TOKENIZER_PATH:-$PROPOSER_BASE_MODEL}"

export SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B}"
export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-$SOLVER_BASE_MODEL}"

exec bash "$SCRIPT_DIR/7B.sh" "$@"
