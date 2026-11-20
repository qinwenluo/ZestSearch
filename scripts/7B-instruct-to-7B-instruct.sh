#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export EXPERIMENT_NAME="${EXPERIMENT_NAME:-ago-qwen2.5-7b-instruct-to-qwen2.5-7b-instruct}"

export PROPOSER_BASE_MODEL="${PROPOSER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B-Instruct}"
export PROPOSER_TOKENIZER_PATH="${PROPOSER_TOKENIZER_PATH:-$PROPOSER_BASE_MODEL}"

export SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B-Instruct}"
export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-$SOLVER_BASE_MODEL}"
export TEST_FREQ="${TEST_FREQ:-100}"
export SAVE_FREQ="${SAVE_FREQ:-100}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-600}"


exec bash "$SCRIPT_DIR/7B.sh" "$@"
