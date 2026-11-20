#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export EXPERIMENT_NAME="${EXPERIMENT_NAME:-ago-qwen2.5-7b-solver-tool-reward0}"
export TOOL_REWARD_PENALTY_COEF="${TOOL_REWARD_PENALTY_COEF:-0.0}"

exec bash "$SCRIPT_DIR/7B.sh" "$@"
