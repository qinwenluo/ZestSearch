#!/bin/bash
set -euo pipefail

pip install /nfs/ofs-llm-ssd/user/luoqinwen/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
TARGET_SUFFIX="${TARGET_SUFFIX:-merged_hf}"
MERGE_LOG_DIR="${MERGE_LOG_DIR:-$REPO_ROOT/eval_results_solver_only/merge_logs}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
FORCE_MERGE="${FORCE_MERGE:-false}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-false}"
DRY_RUN="${DRY_RUN:-false}"
MOUNT_OFS="${MOUNT_OFS:-true}"

MODEL_ROOT="${MODEL_ROOT:-/nfs/ofs-llm-ssd/users/luoqinwen/AGO_review}"
MODEL_SPECS=(
    "ago-llama3-8b-to-qwen25-7b-base_step450|ago-llama3-8b-to-qwen25-7b-base/global_step_450"
)

usage() {
    cat <<'EOF'
Usage:
  bash val_only/batch_merge_solver_models.sh

Environment:
  PYTHON_BIN         Python executable. Default: python
  TARGET_SUFFIX     Output suffix. Default: merged_hf
  SKIP_EXISTING     Skip target dirs that already look complete. Default: true
  FORCE_MERGE       Remove target dir before merging. Default: false
  TRUST_REMOTE_CODE Add --trust-remote-code. Default: false
  DRY_RUN           Print commands only. Default: false
  MOUNT_OFS         Try to mount OFS before merging. Default: true
  MODEL_ROOT        Checkpoint root prefix. Default: /nfs/ofs-llm-ssd/users/luoqinwen/AGO_review

Outputs:
  Each /path/to/solver_actor is merged into /path/to/solver_actor_merged_hf
  Merge logs are written under eval_results_solver_only/merge_logs by default.
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
    exit 0
fi

mount_ofs_if_available() {
    local mount_script="/mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh"
    if [ "$MOUNT_OFS" != "true" ] || [ ! -f "$mount_script" ]; then
        return
    fi

    sudo bash "$mount_script" ofs-llm-data /nfs/ofs-llm-ssd b00b083f426245d1a6abbc2f0164124a nmgmlmodeltrain || true
    sudo bash "$mount_script" ofs-llab-volume /nfs/ofs-llab-hdd b1e837d84f284c3392c4e16065fad32e nmgllab || true
}

looks_like_hf_model_dir() {
    local dir="$1"
    [ -f "$dir/config.json" ] || return 1
    compgen -G "$dir/model*.safetensors" >/dev/null && return 0
    compgen -G "$dir/pytorch_model*.bin" >/dev/null && return 0
    [ -f "$dir/model.safetensors.index.json" ] && return 0
    [ -f "$dir/pytorch_model.bin.index.json" ] && return 0
    return 1
}

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$MERGE_LOG_DIR"
mount_ofs_if_available

echo "Batch merge solver checkpoints."
echo "Repo root:       $REPO_ROOT"
echo "Model root:      $MODEL_ROOT"
echo "Python:          $PYTHON_BIN"
echo "Target suffix:   $TARGET_SUFFIX"
echo "Merge log dir:   $MERGE_LOG_DIR"
echo "Skip existing:   $SKIP_EXISTING"
echo "Force merge:     $FORCE_MERGE"
echo "Trust remote:    $TRUST_REMOTE_CODE"
echo "Dry run:         $DRY_RUN"
echo

failed=0
merged=0
skipped=0

for spec in "${MODEL_SPECS[@]}"; do
    IFS='|' read -r model_name checkpoint_rel <<<"$spec"
    checkpoint_rel="${checkpoint_rel#/}"
    checkpoint_rel="${checkpoint_rel%/}"
    local_dir="$MODEL_ROOT/$checkpoint_rel/solver_actor"
    target_dir="${local_dir}_${TARGET_SUFFIX}"
    log_file="$MERGE_LOG_DIR/${model_name}.merge.log"

    echo "============================================================"
    echo "Model:      $model_name"
    echo "Local dir:  $local_dir"
    echo "Target dir: $target_dir"
    echo "Log file:   $log_file"

    if [ ! -d "$local_dir" ]; then
        echo "Missing checkpoint dir: $local_dir" | tee "$log_file"
        failed=$((failed + 1))
        continue
    fi

    if [ ! -f "$local_dir/fsdp_config.json" ]; then
        echo "Missing fsdp_config.json in: $local_dir" | tee "$log_file"
        failed=$((failed + 1))
        continue
    fi

    if ! compgen -G "$local_dir/model_world_size_*_rank_0.pt" >/dev/null; then
        echo "Missing model_world_size_*_rank_0.pt in: $local_dir" | tee "$log_file"
        failed=$((failed + 1))
        continue
    fi

    if [ "$SKIP_EXISTING" = "true" ] && looks_like_hf_model_dir "$target_dir"; then
        echo "Target already looks like a merged HF model, skip."
        skipped=$((skipped + 1))
        continue
    fi

    if [ "$FORCE_MERGE" = "true" ] && [ -e "$target_dir" ]; then
        if [ -z "$target_dir" ] || [ "$target_dir" = "/" ]; then
            echo "Refusing to remove unsafe target dir: $target_dir" | tee "$log_file"
            failed=$((failed + 1))
            continue
        fi
        rm -rf "$target_dir"
    fi

    cmd=(
        "$PYTHON_BIN" -m verl.model_merger merge
        --backend fsdp
        --local_dir "$local_dir"
        --target_dir "$target_dir"
    )
    if [ "$TRUST_REMOTE_CODE" = "true" ]; then
        cmd+=(--trust-remote-code)
    fi

    printf 'Command:'
    printf ' %q' "${cmd[@]}"
    printf '\n'

    if [ "$DRY_RUN" = "true" ]; then
        skipped=$((skipped + 1))
        continue
    fi

    if "${cmd[@]}" 2>&1 | tee "$log_file"; then
        if looks_like_hf_model_dir "$target_dir"; then
            echo "Merged OK: $target_dir"
            merged=$((merged + 1))
        else
            echo "Merge command finished, but target does not look complete: $target_dir" | tee -a "$log_file"
            failed=$((failed + 1))
        fi
    else
        echo "Merge failed: $model_name" | tee -a "$log_file"
        failed=$((failed + 1))
    fi
done

echo "============================================================"
echo "Merged:  $merged"
echo "Skipped: $skipped"
echo "Failed:  $failed"

if [ "$failed" -gt 0 ]; then
    exit 1
fi
