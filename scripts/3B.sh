#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PROPOSER_BASE_MODEL="${PROPOSER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-3B-Instruct}"
export SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-3B}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-ago-qwen2.5-3b}"
export TEST_FREQ="${TEST_FREQ:-25}"
export TOOL_REWARD_INVALID_INFORMATION_PENALTY="${TOOL_REWARD_INVALID_INFORMATION_PENALTY:--0.5}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-2000}"
exec bash "$SCRIPT_DIR/train.sh" "$@"
