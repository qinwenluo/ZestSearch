#!/bin/bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$EXPERIMENT_DIR/.." && pwd)"
BASE_LAUNCHER="$REPO_ROOT/scripts/7B.sh"

if [ ! -f "$BASE_LAUNCHER" ]; then
    echo "Missing AGScopy base launcher: $BASE_LAUNCHER" >&2
    exit 1
fi

# sitecustomize.py must be visible in every Ray Python process.  It replaces
# only the generation-only method at runtime; no file outside this folder is edited.
export PYTHONPATH="$EXPERIMENT_DIR${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export RESOURCE_NUM_GPU="${RESOURCE_NUM_GPU:-8}"

export STEP0_REFERENCE_COUNT="${STEP0_REFERENCE_COUNT:-500}"
export STEP0_REFERENCE_SEED="${STEP0_REFERENCE_SEED:-42}"
export STEP0_GENERATION_BATCH_SIZE="${STEP0_GENERATION_BATCH_SIZE:-64}"

RUN_STAMP="$(date +%Y%m%d-%H%M%S)"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen2.5-7b-step0-paired-500-${RUN_STAMP}}"
export STEP0_OUTPUT_DIR="${STEP0_OUTPUT_DIR:-/nfs/ofs-llab-hdd/users/luoqinwen/evidence_path_qa_experiment/${EXPERIMENT_NAME}}"

echo "Step-0 paired experiment"
echo "  train parquet: ${TRAIN_FILE:-/nfs/ofs-llm-ssd/user/luoqinwen/dataset/data/train.parquet}"
echo "  references:    $STEP0_REFERENCE_COUNT"
echo "  seed:          $STEP0_REFERENCE_SEED"
echo "  output:        $STEP0_OUTPUT_DIR"
echo "  GPUs:          $CUDA_VISIBLE_DEVICES"

# Fail closed: append the native generation-only switch to the Ray job itself.
# If the isolated patch somehow does not load in TaskRunner, AGS runs its own
# generation-only routine and returns; it can never fall through to PPO updates.
ray() {
    if [ "${1:-}" = "job" ] && [ "${2:-}" = "submit" ]; then
        local rewritten=("$@")
        local index
        local replaced=0
        for index in "${!rewritten[@]}"; do
            if [ "${rewritten[$index]}" = "main_ago" ]; then
                rewritten[$index]="proposer_step0_paired_experiment.main_step0"
                replaced=1
                break
            fi
        done
        if [ "$replaced" -ne 1 ]; then
            echo "Could not replace the main_ago Ray entrypoint; refusing to submit." >&2
            return 2
        fi
        command ray "${rewritten[@]}" \
            qa_generation_only.enable=true \
            qa_generation_only.max_steps=1 \
            qa_generation_only.allow_fallback=false \
            qa_generation_only.output_dir="$STEP0_OUTPUT_DIR" \
            proposer_algorithm.use_kl_in_reward=false \
            ++proposer_actor_rollout_ref.actor.use_kl_loss=false \
            solver_algorithm.use_kl_in_reward=false \
            ++solver_actor_rollout_ref.actor.use_kl_loss=false \
            +qa_generation_only.reference_count="$STEP0_REFERENCE_COUNT" \
            +qa_generation_only.reference_seed="$STEP0_REFERENCE_SEED" \
            +qa_generation_only.generation_batch_size="$STEP0_GENERATION_BATCH_SIZE"
    else
        command ray "$@"
    fi
}
export -f ray

bash "$BASE_LAUNCHER"

# A safe fallback run is not a successful paired experiment. Require the
# experiment-specific marker before reporting success.
python3 - "$STEP0_OUTPUT_DIR/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
if not summary_path.is_file():
    raise SystemExit(f"paired summary missing: {summary_path}")
summary = json.loads(summary_path.read_text(encoding="utf-8"))
if summary.get("mode") != "step0_paired_proposer_only":
    raise SystemExit(
        "isolated TaskRunner patch did not run; native generation-only fallback "
        "stopped safely without training, but paired output was not produced"
    )
print(f"Paired step-0 run verified: {summary_path}")
PY
