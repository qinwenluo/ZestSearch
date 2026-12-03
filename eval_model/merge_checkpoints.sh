#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash eval_model/merge_checkpoints.sh {solver|proposer} <global_step_dir> [...]"
}
case "${1:-}" in solver|proposer) role=$1 ;; -h|--help) usage; exit 0 ;; *) usage >&2; exit 2 ;; esac
shift
(( $# )) || { usage >&2; exit 2; }
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
logs="${MERGE_LOG_DIR:-$root/eval_results_${role}_only/merge_logs}"
suffix="${TARGET_SUFFIX:-merged_hf}"
[[ "$suffix" != */* ]] || { echo 'TARGET_SUFFIX must be a filename suffix.' >&2; exit 2; }

has_weights() {
    [[ -f "$1/config.json" ]] &&
        { compgen -G "$1/model*.safetensors" >/dev/null || compgen -G "$1/pytorch_model*.bin" >/dev/null; }
}

merge_one() (
    local step_dir="${1%/}" source target log tmp
    local -a cmd
    source="$step_dir/${role}_actor"
    target="${source}_${suffix}"
    log="$logs/$(basename "$(dirname "$step_dir")")_$(basename "$step_dir").merge.log"
    cmd=("${PYTHON_BIN:-python}" -m verl.model_merger merge --backend fsdp --local_dir "$source")
    if [[ "${TRUST_REMOTE_CODE:-false}" == true ]]; then cmd+=(--trust-remote-code); fi
    if [[ "${DRY_RUN:-false}" == true || "${DRY_RUN:-0}" == 1 ]]; then
        printf '%q ' "${cmd[@]}" --target_dir "$target"; printf '\n'; exit 0
    fi
    if [[ "${SKIP_EXISTING:-true}" == true && "${FORCE_MERGE:-false}" != true ]] && has_weights "$target"; then
        echo "Already merged: $target"; exit 0
    fi
    [[ -f "$source/fsdp_config.json" ]] && compgen -G "$source/model_world_size_*_rank_0.pt" >/dev/null ||
        { echo "Missing FSDP checkpoint: $source" >&2; exit 1; }
    mkdir -p "$logs" || exit 1
    tmp="$(mktemp -d "$step_dir/.merge-${role}.XXXXXX")" || exit 1
    trap 'rm -rf -- "$tmp"' EXIT
    "${cmd[@]}" --target_dir "$tmp/hf" 2>&1 | tee "$log" || exit 1
    has_weights "$tmp/hf" || { echo "No merged weights for $source" >&2; exit 1; }
    if [[ -e "$target" ]]; then mv "$target" "$tmp/previous" || exit 1; fi
    if ! mv "$tmp/hf" "$target"; then
        if [[ -e "$tmp/previous" ]]; then mv "$tmp/previous" "$target" || { trap - EXIT; echo "Previous model saved at $tmp/previous" >&2; }; fi
        exit 1
    fi
    echo "Merged $target"
)
status=0
for step_dir in "$@"; do merge_one "$step_dir" || status=1; done
exit "$status"
