#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/launch_common.sh"

# Split each node's GPUs across the proposer and solver.
TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-2}"
RETRIEVER_PORT="${RETRIEVER_PORT:-8013}"
configure_topology 2
configure_retriever

DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"
val_files="${VAL_FILE:-}"
for option in "$@"; do
    case "$option" in data.val_files=*|++data.val_files=*) val_files="${option#*=}" ;; esac
done
case "$val_files" in ''|null|'[]'|'???') fail "Set VAL_FILE or pass data.val_files=/path/to/validation.parquet for training validation." ;; esac
EXPERIMENT_NAME="${EXPERIMENT_NAME:-zest-qwen2.5-7b}"
RUN_LOG_DIR="${RUN_LOG_DIR:-$REPO_ROOT/training_logs/$EXPERIMENT_NAME}"
args=(
    +experiment=zest_train
    "data.train_files=${TRAIN_FILE:-$DATA_DIR/train.parquet}"
    "qa_buffer.dataset_path=${QA_BUFFER_PATH:-$DATA_DIR/train.json}"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$TENSOR_MODEL_PARALLEL_SIZE"
    "trainer.n_gpus_per_node=$NP" "trainer.nnodes=$DISTRIBUTED_NODE_COUNT"
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.default_local_dir=${CHECKPOINT_DIR:-$REPO_ROOT/checkpoints/$EXPERIMENT_NAME}"
    "trainer.test_log_dir=$RUN_LOG_DIR/test_logs"
)
if [[ -n "${VAL_FILE:-}" ]]; then args+=("data.val_files=$VAL_FILE"); fi
# Local checkpoints and tokenizers can override the two model IDs in the recipe.
if [[ -n "${PROPOSER_BASE_MODEL:-}" ]]; then args+=("proposer_actor_rollout_ref.model.path=$PROPOSER_BASE_MODEL"); fi
if [[ -n "${SOLVER_BASE_MODEL:-}" ]]; then args+=("solver_actor_rollout_ref.model.path=$SOLVER_BASE_MODEL"); fi
if [[ -n "${PROPOSER_TOKENIZER_PATH:-}" ]]; then args+=("proposer_actor_rollout_ref.model.tokenizer_path=$PROPOSER_TOKENIZER_PATH"); fi
if [[ -n "${SOLVER_TOKENIZER_PATH:-}" ]]; then args+=("solver_actor_rollout_ref.model.tokenizer_path=$SOLVER_TOKENIZER_PATH"); fi

if ! dry_run && (( DISTRIBUTED_NODE_RANK == 0 )); then
    mkdir -p "$RUN_LOG_DIR"
    exec > >(tee -a "$RUN_LOG_DIR/launcher.log") 2>&1
    start_retriever "$RUN_LOG_DIR"
fi
run_on_cluster python3 -m main_ago "${args[@]}" "retriever.url=$RETRIEVER_URL" "$@"
