#!/bin/bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$EXPERIMENT_DIR/.." && pwd)"
cd "$REPO_ROOT"

test -f "$REPO_ROOT/config/ago_trainer.yaml"
python3 -m py_compile proposer_step0_paired_experiment/*.py
python3 -m unittest proposer_step0_paired_experiment.test_experiment -v
STEP0_RAY_PATCH_EXPECTED=1 \
PYTHONPATH="$EXPERIMENT_DIR:$REPO_ROOT${PYTHONPATH:+:${PYTHONPATH}}" \
python3 -c 'import sys; assert "torch" not in sys.modules; assert "trainer.ago_ray_trainer" not in sys.modules'

if rg -n "construct_qa_pairs|role=['\"]solver['\"]|update_actor\\(" \
    proposer_step0_paired_experiment/step0_runner.py; then
    echo "Forbidden solver/update call found in isolated runner" >&2
    exit 1
fi

rg -q 'qa_generation_only.enable=true' proposer_step0_paired_experiment/run_8gpu.sh
rg -q 'step0_paired_proposer_only' proposer_step0_paired_experiment/run_8gpu.sh
rg -q 'proposer_step0_paired_experiment.main_step0' proposer_step0_paired_experiment/run_8gpu.sh
rg -q 'config_path="../config"' proposer_step0_paired_experiment/main_step0.py
rg -Fq '++proposer_actor_rollout_ref.actor.use_kl_loss=false' proposer_step0_paired_experiment/run_8gpu.sh
rg -Fq '++solver_actor_rollout_ref.actor.use_kl_loss=false' proposer_step0_paired_experiment/run_8gpu.sh

echo "Static checks passed: no solver/update call, and launcher has generation-only fail-closed guards."
