#!/usr/bin/env bash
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
cd "$REPO_ROOT"
unset STEP0_RAY_PATCH_EXPECTED
export PYTHONPATH="$REPO_ROOT"

# Uses the existing working AGS environment; no package installation or ray stop.
if [[ "${DRY_RUN:-0}" == "1" || "${DRY_RUN:-0}" == "true" ]]; then
    exec "${PYTHON_BIN:-python3}" -m server_tasks.question_quality  --dry-run "$@"
fi
set +u
if [[ -n "${CONDA_SH:-}" ]]; then
    source "$CONDA_SH"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
elif [[ -f "${CONDA_INIT_SCRIPT:-/home/luban/.bashrc}" ]]; then
    source "${CONDA_INIT_SCRIPT:-/home/luban/.bashrc}"
else
    echo "Set CONDA_SH=/absolute/path/etc/profile.d/conda.sh or activate the ago environment." >&2
    exit 2
fi
conda activate "${CONDA_ENV:-ago}"
set -u
export PYTHONUNBUFFERED=1
exec "${PYTHON_BIN:-python3}" -m server_tasks.question_quality  "$@"
