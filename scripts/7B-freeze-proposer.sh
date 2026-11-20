#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export EXPERIMENT_NAME="${EXPERIMENT_NAME:-ago-qwen2.5-7b-base-to-qwen2.5-7b-base}"

export PROPOSER_BASE_MODEL="${PROPOSER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B-Instruct}"
export PROPOSER_TOKENIZER_PATH="${PROPOSER_TOKENIZER_PATH:-$PROPOSER_BASE_MODEL}"

export SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B}"
export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-$SOLVER_BASE_MODEL}"

export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-400}"
export APO_FREEZE_PROPOSER_STEPS="$TOTAL_TRAINING_STEPS"
export APO_SOLVER_WARM_UP_STEPS=0

export SAVE_FREQ=200
export TEST_FREQ=100

exec bash "$SCRIPT_DIR/7B.sh" "$@"
