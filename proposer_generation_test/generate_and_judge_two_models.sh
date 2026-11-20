#!/usr/bin/env bash
# Cluster entry: generate proposer_7B, then judge its exported QA.
# Submit with: bash /absolute/path/AGS1024/proposer_generation_test/generate_and_judge_two_models.sh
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

if [ "$#" -ne 0 ]; then
    echo "This cluster entrypoint takes no arguments." >&2
    exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# All defaults are inside the job; no submit-time variables are required.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PORT_OFFSET="${PORT_OFFSET:-1109}"
export MOUNT_OFS="${MOUNT_OFS:-true}"
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/proposer_quality/$RUN_ID}"
[[ "$OUTPUT_ROOT" = /* ]] || OUTPUT_ROOT="$REPO_ROOT/$OUTPUT_ROOT"

# Reuse two GPUs from this job's allocated visible devices for the judge stage.
visible_devices="${CUDA_VISIBLE_DEVICES// /}"
IFS=',' read -r -a gpu_ids <<< "$visible_devices"
if [ "${#gpu_ids[@]}" -lt 2 ]; then
    echo "This pipeline needs at least two visible GPUs; generation checks its TP requirements." >&2
    exit 2
fi
export JUDGE_CUDA_VISIBLE_DEVICES="${JUDGE_CUDA_VISIBLE_DEVICES:-${gpu_ids[0]},${gpu_ids[1]}}"
export JUDGE_TP="${JUDGE_TP:-2}"
case "${DRY_RUN:-false}" in
    true|1) export DRY_RUN=true ;;
    false|0) export DRY_RUN=false ;;
    *) echo "DRY_RUN must be true/false or 1/0" >&2; exit 2 ;;
esac

echo "QA output: $OUTPUT_ROOT"
echo "Generation -> independent judge; port offset: $PORT_OFFSET"
bash "$SCRIPT_DIR/generate_two_models_qa.sh"
# set -e prevents judging when either generation/export failed.
bash "$REPO_ROOT/server_tasks/judge_final_questions.sh" "$OUTPUT_ROOT"
echo "Quality summary: $OUTPUT_ROOT/quality/quality_summary.json"
