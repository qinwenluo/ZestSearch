#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash scripts/eval.sh MODEL_DIR [VAL_PARQUET] [HYDRA_OVERRIDE ...]"
    echo "Supply the test Parquet as VAL_PARQUET or set VAL_FILE."
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    '') usage >&2; exit 2 ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
validator="${VALIDATE_SCRIPT:-$repo_root/eval_model/validate_solver_only.sh}"
model="${1%/}"
[[ -n "$model" ]] || { usage >&2; exit 2; }
shift
dataset="${VAL_FILE:-}"
if (( $# )) && [[ ! "$1" =~ ^[+~]*[a-zA-Z_][a-zA-Z0-9_.]*= || -f "$1" ]]; then
    dataset="${1:-$dataset}"
    shift
fi
[[ -n "$dataset" ]] || { usage >&2; exit 2; }
[[ "$dataset" == /* ]] || dataset="$PWD/$dataset"
set -- "$model" "$dataset" "$@"
[[ -f "$validator" ]] || { echo "Validation script missing: $validator" >&2; exit 1; }
# Select the model from the checkpoint argument, including after a training run.
unset SOLVER_BASE_MODEL

# Worker ranks join the cluster. Only the head writes evaluation artifacts.
if [[ "${DRY_RUN:-0}" == 1 || "${DRY_RUN:-0}" == true || "${DISTRIBUTED_NODE_RANK:-0}" != 0 ]]; then
    exec bash "$validator" "$@"
fi

parent="$(dirname "$model")"
grandparent="$(basename "$(dirname "$parent")")"
name="${MODEL_NAME:-}"
if [[ -z "$name" ]]; then
    name="$(basename "$parent")_$(basename "$model")"
    if [[ "$grandparent" != models ]]; then name="${grandparent}_${name}"; fi
fi
name="$(printf '%s' "$name" | tr -c 'A-Za-z0-9._-' '_' | sed 's/^_*//; s/_*$//')"
case "$name" in ''|.|..) echo "Invalid model name for checkpoint $model" >&2; exit 2 ;; esac

if [[ -z "${LOCAL_OUTPUT_ROOT:-}" ]]; then
    if [[ -d /tmp-data && -w /tmp-data ]]; then
        LOCAL_OUTPUT_ROOT="/tmp-data/${USER:-user}/ago_eval_results_solver_only"
    else
        LOCAL_OUTPUT_ROOT="${TMPDIR:-/tmp}/ago_eval_results_solver_only"
    fi
fi
run_dir="$LOCAL_OUTPUT_ROOT/$name"
out_dir="${OUTPUT_ROOT:-$repo_root/eval_results_solver_only}/$name"
export TEST_LOG_DIR="$run_dir/test_logs"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-validate-solver-only-$name}"
mkdir -p "$TEST_LOG_DIR" "$out_dir/test_logs"
rm -f "$run_dir/$name.tsv" "$TEST_LOG_DIR/validate.txt" "$TEST_LOG_DIR/retriever.log"

# Validation produces a driver log; summarize_results extracts its final metrics.
echo "Evaluating $model on $dataset"
code=0
if bash "$validator" "$@" 2>&1 | tee "$run_dir/$name.log"; then
    result=success
else
    codes=("${PIPESTATUS[@]}")
    code=${codes[0]}
    if (( code == 0 )); then code=${codes[1]}; fi
    result=failed
fi
summary_code=0
python3 "$repo_root/eval_model/summarize_results.py" "$run_dir/$name.log" "$run_dir/$name.tsv" \
    "$name" "$model" "$result" "$code" "$dataset" "$out_dir/$name.log" "$out_dir/test_logs" || summary_code=$?
if (( code == 0 )); then code=$summary_code; fi

if [[ ! "$run_dir" -ef "$out_dir" ]]; then
    cp "$run_dir/$name.log" "$run_dir/$name.tsv" "$out_dir/"
    for file in validate.txt retriever.log; do
        if [[ -f "$TEST_LOG_DIR/$file" ]]; then cp "$TEST_LOG_DIR/$file" "$out_dir/test_logs/"; fi
    done
fi
echo "Evaluation results: $out_dir/$name.tsv"
exit "$code"
