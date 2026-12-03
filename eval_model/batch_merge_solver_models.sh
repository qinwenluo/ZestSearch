#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then exec bash "$here/merge_checkpoints.sh" --help; fi
if (( $# == 0 )); then set -- "${MODEL_ROOT:-$here/../checkpoints}/ago-llama3-8b-to-qwen25-7b-base/global_step_450"; fi
exec bash "$here/merge_checkpoints.sh" solver "$@"
