#!/usr/bin/env bash
sudo ln -sT /nfs/dataset-ofs-llm-ssd /nfs/ofs-llm-ssd
sudo ln -sT /nfs/dataset-ofs-llab-hdd /nfs/ofs-llab-hdd

set -euo pipefail

# 直接向集群提交：bash /path/to/search_r1_eval/eval_two_models.sh
# 顺序固定为 Search-R1 -> AGO；两个模型均使用 Search-R1 评测设置。
MODEL_NAMES=("search-R1" "ago-qwen2.5-7b")
MODEL_PATHS=(
    "/nfs/dataset-ofs-llm-ssd/user/luoqinwen/models/search-R1"
    "/nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/ago-qwen2.5-7b/model"
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-$SCRIPT_DIR/outputs}"
if [[ $# -ne 0 ]]; then
    echo "提交命令：bash $SCRIPT_DIR/eval_two_models.sh（无需参数）"
    [[ $# -eq 1 && "$1" == --help ]] && exit 0
    exit 2
fi
[[ -f "$SCRIPT_DIR/eval_cluster.sh" ]] || { echo "缺少同目录的 eval_cluster.sh" >&2; exit 1; }
mkdir -p "$OUTPUT_ROOT"
OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd)"
BATCH_DIR="$(mktemp -d "$OUTPUT_ROOT/two_models_$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")"
exec > >(tee -a "$BATCH_DIR/batch.log") 2>&1

STATUSES=("pending" "pending")
EXIT_CODES=("" "")
METRICS_FILES=("" "")
ACTIVE_PID=""
ACTIVE_INDEX=-1
FINAL_RESULT=0

write_summary() {
    local index
    printf 'model\tstatus\texit_code\tmetrics_file\trun_dir\tmodel_path\n' > "$BATCH_DIR/summary.tsv.tmp"
    for index in "${!MODEL_NAMES[@]}"; do
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
            "${MODEL_NAMES[$index]}" "${STATUSES[$index]}" "${EXIT_CODES[$index]}" \
            "${METRICS_FILES[$index]}" "$BATCH_DIR/${MODEL_NAMES[$index]}" "${MODEL_PATHS[$index]}" \
            >> "$BATCH_DIR/summary.tsv.tmp"
    done
    mv "$BATCH_DIR/summary.tsv.tmp" "$BATCH_DIR/summary.tsv"
}
cleanup() {
    local result=$?
    trap - EXIT
    trap '' INT TERM
    set +e
    if [[ -n "$ACTIVE_PID" ]]; then
        # Let the single-model launcher finish its own bounded worker cleanup.
        kill -TERM "$ACTIVE_PID" 2>/dev/null || true
        wait "$ACTIVE_PID" 2>/dev/null || true
    fi
    if (( ACTIVE_INDEX >= 0 )); then
        STATUSES[$ACTIVE_INDEX]=failed
        if [[ "$result" == 130 || "$result" == 143 ]]; then
            STATUSES[$ACTIVE_INDEX]=interrupted
        fi
        EXIT_CODES[$ACTIVE_INDEX]="$result"
    fi
    write_summary
    printf 'exit_code=%s\nfinished_utc=%s\n' "$result" "$(date -u +%FT%TZ)" > "$BATCH_DIR/batch_status.txt"
    echo "两模型评测结束：exit_code=${result}，结果目录：$BATCH_DIR"
    exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
write_summary
echo "顺序评测两个模型；本次输出：$BATCH_DIR"

for index in "${!MODEL_NAMES[@]}"; do
    name="${MODEL_NAMES[$index]}"
    model="${MODEL_PATHS[$index]}"
    model_run_dir="$BATCH_DIR/$name"
    ACTIVE_INDEX="$index"
    STATUSES[$index]=running
    write_summary
    echo "[$((index + 1))/${#MODEL_NAMES[@]}] 开始 ${name}：$model"

    # Each child owns and cleans its retriever and model workers before wait returns.
    SEARCH_R1_MODEL_PATH="$model" SEARCH_R1_RUN_DIR="$model_run_dir" \
        bash "$SCRIPT_DIR/eval_cluster.sh" > >(tee "$BATCH_DIR/$name.log") 2>&1 &
    ACTIVE_PID=$!
    if wait "$ACTIVE_PID"; then
        model_result=0
    else
        model_result=$?
    fi
    ACTIVE_PID=""

    if [[ "$model_result" == 0 ]]; then
        metrics="$model_run_dir/evaluation/metrics.json"
        if [[ -s "$metrics" ]] && cp "$metrics" "$BATCH_DIR/$name.metrics.json"; then
            STATUSES[$index]=completed
            METRICS_FILES[$index]="$BATCH_DIR/$name.metrics.json"
            echo "${name} 分数：${METRICS_FILES[$index]}"
        else
            echo "ERROR: ${name} 未产生可保存的 metrics.json。" >&2
            model_result=1
        fi
    fi
    if [[ "$model_result" != 0 ]]; then
        STATUSES[$index]=failed
        [[ "$FINAL_RESULT" != 0 ]] || FINAL_RESULT="$model_result"
        echo "${name} 评测失败，exit_code=${model_result}，日志：$BATCH_DIR/$name.log"
    fi
    EXIT_CODES[$index]="$model_result"
    write_summary
    # A cancellation stops the whole sequence; an ordinary model failure does not.
    if [[ "$model_result" == 130 || "$model_result" == 143 ]]; then
        exit "$model_result"
    fi
    ACTIVE_INDEX=-1
done
exit "$FINAL_RESULT"
