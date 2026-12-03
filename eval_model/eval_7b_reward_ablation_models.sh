#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo "Usage: MODEL_ROOT=/path/to/checkpoints bash eval_model/eval_7b_reward_ablation_models.sh [test.parquet]"; exit 0
fi
(( $# <= 1 )) || { echo "Expected at most one validation file." >&2; exit 2; }
models=(ago-qwen2.5-7b-1-acc ago-qwen2.5-7b-solver-tool-reward0.2 ago-qwen2.5-7b-solver-tool-reward0.5)
dashboard_ports=(28657 28927 29153)
master_ports=(28669 28939 29167)
dataset="${1:-${VAL_FILE:-${DATA_DIR:-$here/../data}/test.parquet}}"
[[ "$dataset" == /* ]] || dataset="$PWD/$dataset"
root="${MODEL_ROOT:-$here/../checkpoints}"
offset="${PORT_OFFSET:-0}"
first_head_port="${RAY_HEAD_PORT:-$((28630 + offset))}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$here/../eval_results_solver_only_7b_reward_ablation/$(date +%Y%m%d_%H%M%S)_$$}"
export RETRIEVER_PORT="${RETRIEVER_PORT:-$((28643 + offset))}"
entry="${EVAL_ONE_SCRIPT:-$here/eval_one_model_solver_only.sh}"
dry=false
case "${DRY_RUN:-0}" in true|1) dry=true ;; false|0) ;; *) echo 'DRY_RUN must be true, false, 1, or 0.' >&2; exit 2 ;; esac
rank="${DISTRIBUTED_NODE_RANK:-0}"
echo "Dataset: $dataset"

dataset_hash() {
    python3 - "$dataset" <<'PY'
import hashlib
import sys
with open(sys.argv[1], 'rb') as stream:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b''):
        digest.update(block)
print(digest.hexdigest())
PY
}

if [[ "$rank" == 0 && "$dry" == false ]]; then
    expected="$(dataset_hash)"
    mkdir -p "$(dirname "$OUTPUT_ROOT")"
    mkdir "$OUTPUT_ROOT"
    printf '%s  %s\n' "$expected" "$dataset" > "$OUTPUT_ROOT/dataset.sha256"
    printf 'model_name\tstatus\texit_code\tmodel_path\n' > "$OUTPUT_ROOT/batch_status.tsv"
fi

status=0
for i in "${!models[@]}"; do
    export MODEL_NAME="${models[i]}"
    export RAY_HEAD_PORT=$((first_head_port + 2 * i))
    export RAY_DASHBOARD_PORT=$((dashboard_ports[i] + offset)) MASTER_PORT=$((master_ports[i] + offset))
    model="$root/$MODEL_NAME/model"
    printf 'RAY_DASHBOARD_PORT=%q MASTER_PORT=%q bash %q %q %q\n' "$RAY_DASHBOARD_PORT" "$MASTER_PORT" "$entry" "$model" "$dataset"
    [[ "$dry" == false ]] || continue
    code=0
    ( unset TEST_LOG_DIR EXPERIMENT_NAME; SOLVER_BASE_MODEL="$model" bash "$entry" "$model" "$dataset" ) || code=$?
    if [[ "$rank" == 0 ]]; then
        result=success
        if (( code )); then result=failed; fi
        if [[ "$(dataset_hash)" != "$expected" ]]; then result=data_changed; code=1; fi
        printf '%s\t%s\t%s\t%s\n' "$MODEL_NAME" "$result" "$code" "$model" >> "$OUTPUT_ROOT/batch_status.tsv"
    fi
    if (( code )); then status=1; fi
done
exit "$status"
