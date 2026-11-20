#!/bin/bash
set -uo pipefail

# Mount the real storage directories before creating compatibility aliases.
# Each allocated node mounts once; child launchers on the same host reuse it.
if [[ "${DRY_RUN:-false}" != "true" && "${DRY_RUN:-0}" != "1" ]]; then
    if [[ "${SKIP_OFS_MOUNT:-0}" != "1" && "${MOUNT_OFS:-true}" != "false" ]]; then
        AGS_CURRENT_MOUNT_HOST="$(hostname)"
        if [[ "${AGS_OFS_MOUNT_HOST:-}" != "$AGS_CURRENT_MOUNT_HOST" ]]; then
            sudo mkdir -p /nfs/dataset-ofs-llm-ssd /nfs/dataset-ofs-llab-hdd || exit 1
            sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llm-data /nfs/dataset-ofs-llm-ssd b00b083f426245d1a6abbc2f0164124a nmgmlmodeltrain || exit 1
            sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llab-volume /nfs/dataset-ofs-llab-hdd b1e837d84f284c3392c4e16065fad32e nmgllab || exit 1
            export AGS_OFS_MOUNT_HOST="$AGS_CURRENT_MOUNT_HOST"
        fi
    fi
    if [ ! -e /nfs/ofs-llm-ssd ] && [ ! -L /nfs/ofs-llm-ssd ]; then
        sudo ln -sT /nfs/dataset-ofs-llm-ssd /nfs/ofs-llm-ssd || exit 1
    fi
    if [ ! -e /nfs/ofs-llab-hdd ] && [ ! -L /nfs/ofs-llab-hdd ]; then
        sudo ln -sT /nfs/dataset-ofs-llab-hdd /nfs/ofs-llab-hdd || exit 1
    fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

# Edit these two lines when you want to run one model directly.
MODEL_PATH_IN_SCRIPT=""
VAL_FILE_IN_SCRIPT=""

usage() {
    cat <<'EOF'
Usage:
  bash val_only/eval_one_model_solver_only.sh
  bash val_only/eval_one_model_solver_only.sh /path/to/model [val_file]

Config:
  Set MODEL_PATH_IN_SCRIPT near the top of this script to run without CLI args.

Environment:
  VALIDATE_SCRIPT   Path to solver-only validate script. Default: <repo_root>/val_only/validate_solver_only.sh
  OUTPUT_ROOT       Output root. Default: <repo_root>/eval_results_solver_only
  LOCAL_OUTPUT_ROOT Local runtime log root. Default: /tmp-data/<user>/ago_eval_results_solver_only when available, else /tmp/ago_eval_results_solver_only
  MODEL_NAME        Override the auto-generated model name.
  RETRIEVER_PORT    Retriever port passed through to validation.

Outputs:
  eval_results_solver_only/<model_name>/<model_name>.log
  eval_results_solver_only/<model_name>/<model_name>.tsv
  eval_results_solver_only/<model_name>/test_logs/validate.txt
EOF
}

if [ "$#" -gt 0 ]; then
    MODEL_PATH="${1%/}"
    VAL_FILE_ARG="${2:-}"
else
    MODEL_PATH="${MODEL_PATH_IN_SCRIPT%/}"
    VAL_FILE_ARG="$VAL_FILE_IN_SCRIPT"
fi

if [ -z "$MODEL_PATH" ]; then
    usage
    echo
    echo "MODEL_PATH_IN_SCRIPT is empty. Edit it in val_only/eval_one_model_solver_only.sh, or pass a model path as the first argument." >&2
    exit 1
fi

VALIDATE_SCRIPT="${VALIDATE_SCRIPT:-$REPO_ROOT/val_only/validate_solver_only.sh}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/eval_results_solver_only}"

if [ ! -f "$VALIDATE_SCRIPT" ]; then
    echo "validate script not found: $VALIDATE_SCRIPT" >&2
    exit 1
fi

bash -n "$VALIDATE_SCRIPT"

path_base="$(basename "$MODEL_PATH")"
path_parent="$(basename "$(dirname "$MODEL_PATH")")"
path_grandparent="$(basename "$(dirname "$(dirname "$MODEL_PATH")")")"

if [ -n "${MODEL_NAME:-}" ]; then
    raw_model_name="$MODEL_NAME"
elif [ "$path_grandparent" = "models" ]; then
    raw_model_name="${path_parent}_${path_base}"
else
    raw_model_name="${path_grandparent}_${path_parent}_${path_base}"
fi

model_name="$(printf '%s' "$raw_model_name" | tr -c 'A-Za-z0-9._-' '_' | sed 's/^_*//; s/_*$//')"
if [ -z "$model_name" ]; then
    echo "failed to derive model name from: $MODEL_PATH" >&2
    exit 1
fi

if [ -z "${LOCAL_OUTPUT_ROOT:-}" ]; then
    if [ -d /tmp-data ] && [ -w /tmp-data ]; then
        LOCAL_OUTPUT_ROOT="/tmp-data/${USER:-user}/ago_eval_results_solver_only"
    else
        LOCAL_OUTPUT_ROOT="${TMPDIR:-/tmp}/ago_eval_results_solver_only"
    fi
fi

FINAL_OUTPUT_DIR="$OUTPUT_ROOT/$model_name"
FINAL_TEST_LOG_DIR="$FINAL_OUTPUT_DIR/test_logs"
FINAL_RUN_LOG="$FINAL_OUTPUT_DIR/${model_name}.log"
FINAL_RESULT_FILE="$FINAL_OUTPUT_DIR/${model_name}.tsv"

OUTPUT_DIR="$LOCAL_OUTPUT_ROOT/$model_name"
TEST_LOG_DIR="$OUTPUT_DIR/test_logs"
RUN_LOG="$OUTPUT_DIR/${model_name}.log"
RESULT_FILE="$OUTPUT_DIR/${model_name}.tsv"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-validate-solver-only-${model_name}}"

mkdir -p "$OUTPUT_DIR" "$TEST_LOG_DIR"
rm -f "$RUN_LOG" "$RESULT_FILE" "$TEST_LOG_DIR/validate.txt" "$TEST_LOG_DIR/retriever.log"

echo "Model path:      $MODEL_PATH"
echo "Model name:      $model_name"
echo "Local run log:   $RUN_LOG"
echo "Local result TSV:$RESULT_FILE"
echo "Local test logs: $TEST_LOG_DIR"
echo "Final run log:   $FINAL_RUN_LOG"
echo "Final result TSV:$FINAL_RESULT_FILE"
echo "Final test logs: $FINAL_TEST_LOG_DIR"
echo "Experiment name: $EXPERIMENT_NAME"
echo "Retriever port:  ${RETRIEVER_PORT:-28711}"

if [ -n "$VAL_FILE_ARG" ]; then
    EXPERIMENT_NAME="$EXPERIMENT_NAME" TEST_LOG_DIR="$TEST_LOG_DIR" \
        bash "$VALIDATE_SCRIPT" "$MODEL_PATH" "$VAL_FILE_ARG" 2>&1 | tee "$RUN_LOG"
    exit_code=${PIPESTATUS[0]}
else
    EXPERIMENT_NAME="$EXPERIMENT_NAME" TEST_LOG_DIR="$TEST_LOG_DIR" \
        bash "$VALIDATE_SCRIPT" "$MODEL_PATH" 2>&1 | tee "$RUN_LOG"
    exit_code=${PIPESTATUS[0]}
fi

if [ "$exit_code" -eq 0 ]; then
    status="success"
else
    status="failed"
fi

VAL_FILE_FOR_SUMMARY="${VAL_FILE_ARG:-${VAL_FILE:-/nfs/ofs-llm-ssd/user/luoqinwen/dataset/data/test.parquet}}"

python3 - "$RUN_LOG" "$RESULT_FILE" "$model_name" "$MODEL_PATH" "$status" "$exit_code" "$VAL_FILE_FOR_SUMMARY" "$TEST_LOG_DIR" "$FINAL_RUN_LOG" "$FINAL_TEST_LOG_DIR" <<'PY'
import re
import sys
import math
from pathlib import Path

(
    run_log,
    result_file,
    model_name,
    model_path,
    status,
    exit_code,
    val_file,
    test_log_dir,
    final_run_log,
    final_test_log_dir,
) = sys.argv[1:]
text = Path(run_log).read_text(errors="replace")

score_names = [
    "nq",
    "triviaqa",
    "popqa",
    "hotpotqa",
    "2wikimultihopqa",
    "musique",
    "bamboogle",
]

metrics = {}
search_metrics = {}
performance_names = [
    "val_wall_timing_s", "val_worker_init_timing_s", "val_score_timing_s", "val_search_timing_s", "val_step_timing_s",
    "val_samples_per_s", "val_num_samples", "val_num_batches",
    "val_search_cache_hits", "val_search_cache_misses",
    "val_weight_sync_count", "val_weight_sync_skipped", "val_engine_session_reuse",
    "val_rollout_rpc_s", "val_prompt_prepare_s", "val_response_postprocess_s",
    "val_environment_s", "val_observation_s", "val_state_update_s",
    "val_rollout_calls", "val_rollout_active_requests", "val_rollout_padding_requests",
    "val_gpu_count", "val_tensor_parallel_size", "val_rollout_replicas", "val_batch_size",
    "val_worker_generate_s", "val_worker_generate_calls",
    "val_decoded_response_chars", "val_search_tail_chars", "val_search_tail_responses",
    "val_enforce_eager", "val_stop_at_search",
]
performance_metrics = {}
step_lines = [line for line in text.splitlines() if "step:0 - val/test_score/" in line]
if step_lines:
    line = step_lines[-1]
    for name, value in re.findall(r"val/test_score/([^:\s]+):\s*(?:np\.float64\()?([-+0-9.eE]+)", line):
        metrics[name] = float(value)
    for metric_name, source, value in re.findall(
        r"val/(search_nums_total|search_nums_mean|search_rate|raw_correctness|protocol_valid_correctness|invalid_information_rate)/([^:\s]+):\s*(?:np\.float64\()?([-+0-9.eE]+)",
        line,
    ):
        search_metrics[(metric_name, source)] = float(value)
    timing = re.search(r"val_gen_timing_s:([-+0-9.eE]+)", line)
    val_gen_timing_s = float(timing.group(1)) if timing else ""
    for name in performance_names:
        match = re.search(r"(?:^|\s)" + re.escape(name) + r":\s*([-+0-9.eE]+)", line)
        if match:
            performance_metrics[name] = float(match.group(1))
else:
    val_gen_timing_s = ""

counts = {}
try:
    import pandas as pd

    df = pd.read_parquet(val_file, columns=["data_source"])
    counts = df["data_source"].value_counts().to_dict()
except Exception:
    counts = {}

# A clean process exit without usable scores must not become a successful row.
missing_sources = set(counts) - set(metrics)
invalid_metrics = not metrics or missing_sources or not all(math.isfinite(v) for v in metrics.values())
if invalid_metrics:
    status = "failed"
    exit_code = exit_code if int(exit_code) else "2"
# Keep extra dataset sources instead of silently excluding them from averages.
score_names.extend(sorted(set(metrics) - set(score_names)))

macro_scores = [metrics[name] for name in score_names if name in metrics]
macro_avg = sum(macro_scores) / len(macro_scores) if macro_scores else ""

weighted_terms = [
    (metrics[name], int(counts[name]))
    for name in score_names
    if name in metrics and name in counts
]
if weighted_terms:
    total = sum(count for _, count in weighted_terms)
    weighted_avg = sum(score * count for score, count in weighted_terms) / total
else:
    weighted_avg = ""

search_metric_names = ["search_nums_total", "search_nums_mean", "search_rate", "raw_correctness", "protocol_valid_correctness", "invalid_information_rate"]
search_sources = [
    source
    for source in ["all", *score_names]
    if any((metric_name, source) in search_metrics for metric_name in search_metric_names)
]
extra_search_sources = sorted(
    {
        source
        for _, source in search_metrics
        if source not in set(search_sources)
    }
)
search_sources.extend(extra_search_sources)
search_columns = [
    f"{metric_name}_{source.replace('/', '_')}"
    for source in search_sources
    for metric_name in search_metric_names
]

columns = [
    "model_name",
    "status",
    "exit_code",
    "model_path",
    "weighted_avg",
    "macro_avg",
    *score_names,
    *search_columns,
    "val_gen_timing_s",
    *performance_names,
    "log_file",
    "test_log_dir",
]

row = {
    "model_name": model_name,
    "status": status,
    "exit_code": exit_code,
    "model_path": model_path,
    "weighted_avg": weighted_avg,
    "macro_avg": macro_avg,
    "val_gen_timing_s": val_gen_timing_s,
    "log_file": final_run_log,
    "test_log_dir": final_test_log_dir,
}
row.update(metrics)
row.update(performance_metrics)
for source in search_sources:
    for metric_name in search_metric_names:
        row[f"{metric_name}_{source.replace('/', '_')}"] = search_metrics.get((metric_name, source), "")

def fmt(value):
    if value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value).replace("\t", " ")

Path(result_file).write_text(
    "\t".join(columns) + "\n" + "\t".join(fmt(row.get(col, "")) for col in columns) + "\n"
)

if invalid_metrics:
    print(f"error: unusable or incomplete scores; missing sources: {sorted(missing_sources)}", file=sys.stderr)
    raise SystemExit(2)
elif not search_metrics:
    print("warning: no val/search_nums metrics found in log", file=sys.stderr)
PY
summary_exit=$?
if [ "$exit_code" -eq 0 ] && [ "$summary_exit" -ne 0 ]; then
    exit_code="$summary_exit"
fi

echo "Wrote result: $RESULT_FILE"

mkdir -p "$FINAL_OUTPUT_DIR" "$FINAL_TEST_LOG_DIR" || exit_code=1
cp -f "$RUN_LOG" "$FINAL_RUN_LOG" || { echo "Failed to copy run log to $FINAL_RUN_LOG" >&2; exit_code=1; }
cp -f "$RESULT_FILE" "$FINAL_RESULT_FILE" || { echo "Failed to copy result TSV to $FINAL_RESULT_FILE" >&2; exit_code=1; }
for detail_log in validate.txt retriever.log; do
    if [ -f "$TEST_LOG_DIR/$detail_log" ]; then
        cp -f "$TEST_LOG_DIR/$detail_log" "$FINAL_TEST_LOG_DIR/$detail_log" || { echo "Failed to copy detail log to $FINAL_TEST_LOG_DIR/$detail_log" >&2; exit_code=1; }
    fi
done

echo "Final result: $FINAL_RESULT_FILE"
exit "$exit_code"
