#!/bin/bash
set -euo pipefail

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
EVAL_ONE_SCRIPT="$SCRIPT_DIR/eval_one_model_solver_only.sh"

# 按数组顺序串行评测，路径保持为指定的 dataset-ofs 挂载路径。
MODEL_PATHS=(
    "/nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/ago-qwen2.5-7b-1-acc/model"
    "/nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/ago-qwen2.5-7b-solver-tool-reward0.2/model"
    "/nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/ago-qwen2.5-7b-solver-tool-reward0.5/model"
)
RAY_DASHBOARD_PORTS=(28657 28927 29153)
MASTER_PORTS=(28669 28939 29167)

usage() {
    cat <<'EOF'
Usage:
  bash val_only/eval_7b_reward_ablation_models.sh [val_file]
  DRY_RUN=true bash val_only/eval_7b_reward_ablation_models.sh

Default dataset: /nfs/ofs-llm-ssd/user/luoqinwen/dataset/data/test.parquet
Override with the first argument, VAL_FILE, or DATA_DIR.

Defaults (environment overrides supported):
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  TENSOR_MODEL_PARALLEL_SIZE=4
  VAL_BATCH_SIZE=128
  ROLLOUT_N=1
  ROLLOUT_GPU_MEMORY_UTILIZATION=0.6
  RETRIEVER_PORT=28643
  PORT_OFFSET=0     Added to this launcher's retriever, dashboard and master ports

OUTPUT_ROOT and LOCAL_OUTPUT_ROOT override result and runtime-log directories.
Each default output directory includes a unique run ID to preserve older runs.
The existing validate_solver_only.sh activates the retriever and ago Conda envs.
A failed model is recorded; later models still run. Any failure returns exit 1.
DRY_RUN=true only prints settings and commands; it does not access model files.
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
    exit 0
fi
if [ "$#" -gt 1 ]; then
    usage >&2
    exit 1
fi

DRY_RUN="${DRY_RUN:-false}"
case "$DRY_RUN" in
    true|false) ;;
    *) echo "DRY_RUN must be true or false: $DRY_RUN" >&2; exit 1 ;;
esac

VAL_FILE="${1:-${VAL_FILE:-${DATA_DIR:-/nfs/ofs-llm-ssd/user/luoqinwen/dataset/data}/test.parquet}}"
[[ "$VAL_FILE" = /* ]] || VAL_FILE="$PWD/$VAL_FILE"
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"

# 与现有 7B 单模型评测脚本使用相同的 rollout 配置。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-4}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-128}"
export ROLLOUT_N="${ROLLOUT_N:-1}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}"
export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-256}"
export RETRIEVER_USE_FAISS_GPU="${RETRIEVER_USE_FAISS_GPU:-true}"
PORT_OFFSET="${PORT_OFFSET:-0}"
export RETRIEVER_PORT="${RETRIEVER_PORT:-$((28643 + PORT_OFFSET))}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/eval_results_solver_only_7b_reward_ablation/$RUN_ID}"
if [ -z "${LOCAL_OUTPUT_ROOT:-}" ]; then
    if [ -d /tmp-data ] && [ -w /tmp-data ]; then
        LOCAL_OUTPUT_ROOT="/tmp-data/${USER:-user}/ago_eval_7b_reward_ablation/$RUN_ID"
    else
        LOCAL_OUTPUT_ROOT="${TMPDIR:-/tmp}/ago_eval_7b_reward_ablation/$RUN_ID"
    fi
fi
[[ "$OUTPUT_ROOT" = /* ]] || OUTPUT_ROOT="$PWD/$OUTPUT_ROOT"
[[ "$LOCAL_OUTPUT_ROOT" = /* ]] || LOCAL_OUTPUT_ROOT="$PWD/$LOCAL_OUTPUT_ROOT"
export LOCAL_OUTPUT_ROOT

bash -n "$EVAL_ONE_SCRIPT"
bash -n "${VALIDATE_SCRIPT:-$SCRIPT_DIR/validate_solver_only.sh}"

echo "Sequential solver-only evaluation: ${#MODEL_PATHS[@]} models"
echo "Dataset:           $VAL_FILE"
echo "GPUs:              $CUDA_VISIBLE_DEVICES"
echo "Tensor parallel:   $TENSOR_MODEL_PARALLEL_SIZE"
echo "Val batch size:    $VAL_BATCH_SIZE"
echo "Rollout N:         $ROLLOUT_N"
echo "GPU memory util:   $ROLLOUT_GPU_MEMORY_UTILIZATION"
echo "Retriever port:    $RETRIEVER_PORT"
echo "Output root:       $OUTPUT_ROOT"
echo "Local output root: $LOCAL_OUTPUT_ROOT"
echo "Dry run:           $DRY_RUN"

STATUS_FILE="$OUTPUT_ROOT/batch_status.tsv"
if [ "$DRY_RUN" = "false" ]; then
    # Verify the allocated job node can actually read the mounted dataset.
    python3 - "$VAL_FILE" <<'CHECK_EVAL_DATA'
import os, socket, sys
from pathlib import Path
path = Path(sys.argv[1])
print(f"Evaluation node: {socket.gethostname()}", flush=True)
print(f"Dataset requested: {path}", flush=True)
print(f"Dataset resolved: {os.path.realpath(path)}", flush=True)
try:
    with path.open('rb') as stream:
        stream.read(16)
    print(f"Dataset readable: {path.stat().st_size} bytes", flush=True)
except OSError as error:
    print(f"Dataset is not readable on this job node: {error}", file=sys.stderr)
    print("Check this node's OFS mounts and the configured VAL_FILE; the login container may use different mounts.", file=sys.stderr)
    raise SystemExit(2)
CHECK_EVAL_DATA
    if [ -e "$OUTPUT_ROOT" ]; then
        echo "Choose a fresh OUTPUT_ROOT; refusing to mix runs: $OUTPUT_ROOT" >&2
        exit 1
    fi
    mkdir -p "$OUTPUT_ROOT"
    printf 'model_name\tstatus\texit_code\tmodel_path\n' > "$STATUS_FILE"
    # All three runs must read exactly the same file bytes.
    python3 - "$VAL_FILE" "$OUTPUT_ROOT/dataset.sha256" <<'PY'
import hashlib, sys
from pathlib import Path
path = Path(sys.argv[1])
digest = hashlib.sha256()
with path.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
Path(sys.argv[2]).write_text(digest.hexdigest() + '  ' + str(path) + '\n')
PY
fi

succeeded=0
failed=0
for index in "${!MODEL_PATHS[@]}"; do
    model_path="${MODEL_PATHS[$index]}"
    model_name="$(basename "$(dirname "$model_path")")"
    export RAY_DASHBOARD_PORT="$((RAY_DASHBOARD_PORTS[index] + PORT_OFFSET))"
    export MASTER_PORT="$((MASTER_PORTS[index] + PORT_OFFSET))"
    printf '\n[%s/%s] %s\n' "$((index + 1))" "${#MODEL_PATHS[@]}" "$model_name"
    printf 'Command: RAY_DASHBOARD_PORT=%q MASTER_PORT=%q MODEL_NAME=%q SOLVER_BASE_MODEL=%q' "$RAY_DASHBOARD_PORT" "$MASTER_PORT" "$model_name" "$model_path"
    printf ' %q' bash "$EVAL_ONE_SCRIPT" "$model_path" "$VAL_FILE"
    printf '\n'

    if [ "$DRY_RUN" = "true" ]; then
        continue
    fi

    exit_code=0
    if [ ! -d "$model_path" ]; then
        echo "Model directory not found: $model_path" >&2
        exit_code=1
    elif (
        # 避免继承上一次实验的名称或模型路径。
        unset EXPERIMENT_NAME TEST_LOG_DIR
        MODEL_NAME="$model_name" SOLVER_BASE_MODEL="$model_path" \
            bash "$EVAL_ONE_SCRIPT" "$model_path" "$VAL_FILE"
    ); then
        exit_code=0
    else
        exit_code=$?
    fi

    if ! sha256sum --check "$OUTPUT_ROOT/dataset.sha256"; then
        echo "Dataset changed or became unreadable; this batch is not comparable." >&2
        printf '%s\tdata_changed\t1\t%s\n' "$model_name" "$model_path" >> "$STATUS_FILE"
        exit 1
    fi

    if [ "$exit_code" -eq 0 ]; then
        result_status=success
        succeeded=$((succeeded + 1))
    else
        result_status=failed
        failed=$((failed + 1))
        echo "Evaluation failed (exit $exit_code): $model_name" >&2
    fi
    printf '%s\t%s\t%s\t%s\n' "$model_name" "$result_status" "$exit_code" "$model_path" >> "$STATUS_FILE"
done

if [ "$DRY_RUN" = "true" ]; then
    echo "Dry run complete; no evaluations started or output directories created."
else
    echo "Finished. Succeeded: $succeeded; failed: $failed"
    echo "Batch status: $STATUS_FILE"
    echo "Per-model results: $OUTPUT_ROOT/<model_name>/<model_name>.tsv"
fi

if [ "$failed" -gt 0 ]; then
    exit 1
fi
