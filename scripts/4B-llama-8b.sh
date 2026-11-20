#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export EXPERIMENT_NAME="${EXPERIMENT_NAME:-ago-qwen3-4b-llama3.1-8b-instruct}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}"
export VAL_ONLY="${VAL_ONLY:-false}"
export SAVE_FREQ="${SAVE_FREQ:-100}"
export TEST_FREQ="${TEST_FREQ:-25}"
export APO_FREEZE_PROPOSER_STEPS="${APO_FREEZE_PROPOSER_STEPS:-0}"

export PROPOSER_BASE_MODEL="${PROPOSER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/opensource/Qwen3-4B-Instruct-2507}"
export PROPOSER_TOKENIZER_PATH="${PROPOSER_TOKENIZER_PATH:-$PROPOSER_BASE_MODEL}"
export PROPOSER_RESPONSE_LENGTH="${PROPOSER_RESPONSE_LENGTH:-2048}"

export SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/opensource/Meta-Llama-3.1-8B-Instruct}"
export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-$SOLVER_BASE_MODEL}"

exec bash "$SCRIPT_DIR/3B.sh" "$@"
