#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
source "$SCRIPT_DIR/launch_common.sh"

# One proposer and one solver pool share each node; each role uses TP=2 by default.
TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-2}"
configure_topology 2
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"
TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train.parquet}"
VAL_FILE="${VAL_FILE:-$DATA_DIR/nq_test.parquet}"
QA_BUFFER_PATH="${QA_BUFFER_PATH:-$DATA_DIR/train.json}"
PROPOSER_BASE_MODEL="${PROPOSER_BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-Qwen/Qwen2.5-3B}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-zest-search}"
RUN_LOG_DIR="${RUN_LOG_DIR:-$REPO_ROOT/training_logs/$EXPERIMENT_NAME}"
RETRIEVER_PORT="${RETRIEVER_PORT:-8013}"
configure_retriever
VAL_ONLY="${VAL_ONLY:-false}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}"
case "$VAL_ONLY" in true|True|TRUE|1|yes|Yes|YES|on|On|ON) VAL_BEFORE_TRAIN=true ;; esac

# The recipe holds algorithm defaults. CLI overrides supplied by the caller go last.
train_args=(
    +experiment=zest_train
    "data.train_files=$TRAIN_FILE"
    "data.val_files=$VAL_FILE"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$TENSOR_MODEL_PARALLEL_SIZE"
    "trainer.n_gpus_per_node=${NP}"
    "trainer.nnodes=${DISTRIBUTED_NODE_COUNT}"
    "trainer.val_before_train=$VAL_BEFORE_TRAIN"
    "trainer.val_only=$VAL_ONLY"
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.default_local_dir=${CHECKPOINT_DIR:-${DEFAULT_LOCAL_DIR:-$REPO_ROOT/checkpoints/$EXPERIMENT_NAME}}"
    "proposer_actor_rollout_ref.model.path=$PROPOSER_BASE_MODEL"
    "proposer_actor_rollout_ref.model.tokenizer_path=${PROPOSER_TOKENIZER_PATH:-$PROPOSER_BASE_MODEL}"
    "solver_actor_rollout_ref.model.path=$SOLVER_BASE_MODEL"
    "solver_actor_rollout_ref.model.tokenizer_path=${SOLVER_TOKENIZER_PATH:-$SOLVER_BASE_MODEL}"
    "qa_buffer.dataset_path=$QA_BUFFER_PATH"
    "trainer.test_log_dir=$RUN_LOG_DIR/test_logs"
)
# Compatibility for existing experiment scripts and previously exported knobs.
source "$SCRIPT_DIR/train_overrides.sh"
if [[ -n "${RESUME_MODE:-}" ]]; then train_args+=("trainer.resume_mode=$RESUME_MODE"); fi
if [[ -n "${PROPOSER_PROMPT_LENGTH:-}" ]]; then train_args+=("proposer_actor_rollout_ref.rollout.prompt_length=$PROPOSER_PROMPT_LENGTH"); fi
if [[ -n "${SOLVER_AUDIT_SAVE_FREQ:-}" ]]; then
    train_args+=("trainer.solver_audit.save_freq=$SOLVER_AUDIT_SAVE_FREQ" "trainer.solver_audit.output_dir=$RUN_LOG_DIR/solver_audit")
fi
if ! dry_run && (( DISTRIBUTED_NODE_RANK == 0 )); then
    for file in "$TRAIN_FILE" "$VAL_FILE" "$QA_BUFFER_PATH"; do
        [[ -f "$file" ]] || fail "Missing input file: $file"
    done
    mkdir -p "$RUN_LOG_DIR"
    exec > >(tee -a "$RUN_LOG_DIR/launcher.log") 2>&1
    if [[ "${RESUME_MODE:-}" == disable && -n "${CHECKPOINT_DIR:-}" && -d "$CHECKPOINT_DIR" && -n "$(ls -A "$CHECKPOINT_DIR")" ]]; then
        fail "Checkpoint directory is not empty: $CHECKPOINT_DIR"
    fi
    start_retriever "$RUN_LOG_DIR"
    # An auto-selected port must reach the trainer as well as the health check.
fi
run_on_cluster python3 -m main_ago "${train_args[@]}" "retriever.url=$RETRIEVER_URL" "$@"
