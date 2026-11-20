#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export EXPERIMENT_NAME="${EXPERIMENT_NAME:-ago-qwen2.5-7b-1-acc}"
export APO_PROPOSER_REWARD_TYPE="${APO_PROPOSER_REWARD_TYPE:-1-acc}"

exec bash "$SCRIPT_DIR/7B.sh" "$@"
