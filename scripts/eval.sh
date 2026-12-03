#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    -h|--help) echo "Usage: bash scripts/eval.sh MODEL_DIR [VAL_PARQUET] [HYDRA_OVERRIDE ...]"; exit 0 ;;
    '') echo "Pass the solver checkpoint directory as the first argument." >&2; exit 2 ;;
esac
# This entry selects the model from its positional argument.
unset SOLVER_BASE_MODEL
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$repo_root/eval_model/eval_one_model_solver_only.sh" "$@"
