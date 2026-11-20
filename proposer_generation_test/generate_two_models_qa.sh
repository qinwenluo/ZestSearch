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

# Keep this existing filename for submitted jobs; only one proposer is tested.
MODEL_NAMES=("proposer_7B")
MODEL_PATHS=(
    "/nfs/dataset-ofs-llm-ssd/user/luoqinwen/models/proposer_7B"
)
RAY_DASHBOARD_PORTS=(29423)
MASTER_PORTS=(29437)

usage() {
    cat <<'EOF'
Usage (from the project root):
  bash proposer_generation_test/generate_two_models_qa.sh
  DRY_RUN=true bash proposer_generation_test/generate_two_models_qa.sh
  STEP0_REFERENCE_COUNT=1000 bash proposer_generation_test/generate_two_models_qa.sh

Generate with the specified proposer_7B, using the existing step-0 paired flow.
The model proposes answers and questions from sampled references.
Both answer_retrieval and path_guided records retain their condition field.
Only valid QA pairs are exported; 500 references does not guarantee 500 pairs.

Defaults / environment overrides:
  STEP0_REFERENCE_COUNT=500          Unique reference questions per model
  STEP0_REFERENCE_SEED=42            Reference sampling seed
  STEP0_GENERATION_BATCH_SIZE=64     Proposer inference batch size
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  TENSOR_MODEL_PARALLEL_SIZE=2       Per role; GPUs are split between two roles
  RETRIEVER_PORT=29411
  PORT_OFFSET=0                    Added to all default ports in this launcher
  START_RETRIEVER=true              false uses RETRIEVER_URL directly
  RETRIEVER_USE_FAISS_GPU=true
  CONDA_INIT_SCRIPT=/home/luban/.bashrc
  MOUNT_OFS=true                   Mount real storage before checking data
  INSTALL_FLASH_ATTN=false          Use the existing ago environment by default
  PROPOSER_TOKENIZER_PATH           Tokenizer; defaults to Qwen2.5-7B-Instruct
  SOLVER_BASE_MODEL                 Initialized for compatibility, never generates
  TRAIN_FILE / VAL_FILE / DATA_DIR  Dataset locations
  OUTPUT_ROOT                      Fresh output directory; existing dirs are refused

Default output root:
  /nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/proposer_qa_exports/<timestamp_pid>/

Main reusable files:
  proposer_7B.qa_pairs.jsonl
  <model_name>/valid_questions/{answer_retrieval,path_guided,combined}.jsonl
  <model_name>/summary.json, run.log, export_manifest.json
  reference_manifest.jsonl, batch_status.tsv

No solver rollout or parameter update is run. The existing main_ago still
initializes both roles. A failed generation/export returns a nonzero status.
EOF
}

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    usage
    exit 0
fi
if [ "$#" -ne 0 ]; then
    usage >&2
    exit 1
fi

DRY_RUN="${DRY_RUN:-false}"
case "$DRY_RUN" in true|false) ;; *) echo "DRY_RUN must be true or false" >&2; exit 1 ;; esac
export STEP0_REFERENCE_COUNT="${STEP0_REFERENCE_COUNT:-500}"
export STEP0_REFERENCE_SEED="${STEP0_REFERENCE_SEED:-42}"
export STEP0_GENERATION_BATCH_SIZE="${STEP0_GENERATION_BATCH_SIZE:-64}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-2}"
for count_value in "$STEP0_REFERENCE_COUNT" "$STEP0_GENERATION_BATCH_SIZE" "$TENSOR_MODEL_PARALLEL_SIZE"; do
    if ! [[ "$count_value" =~ ^[1-9][0-9]*$ ]]; then
        echo "Counts, batch size and tensor parallel size must be positive integers: $count_value" >&2
        exit 1
    fi
done
visible_devices="${CUDA_VISIBLE_DEVICES// /}"
if ! [[ "$visible_devices" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "CUDA_VISIBLE_DEVICES must list numeric GPU IDs separated by commas." >&2
    exit 1
fi
IFS=',' read -r -a gpu_ids <<< "$visible_devices"
NP="${#gpu_ids[@]}"
if (( NP % 2 != 0 || (NP / 2) % TENSOR_MODEL_PARALLEL_SIZE != 0 )); then
    echo "Each role gets half of $NP GPUs; that count must be divisible by TP=$TENSOR_MODEL_PARALLEL_SIZE." >&2
    exit 1
fi

DATA_DIR="${DATA_DIR:-/nfs/ofs-llm-ssd/user/luoqinwen/dataset/data}"
TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train.parquet}"
VAL_FILE="${VAL_FILE:-$DATA_DIR/nq_test.parquet}"
QA_BUFFER_PATH="${QA_BUFFER_PATH:-$DATA_DIR/train.json}"
PROPOSER_TOKENIZER_PATH="${PROPOSER_TOKENIZER_PATH:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B-Instruct}"
SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B}"
SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-$SOLVER_BASE_MODEL}"
PORT_OFFSET="${PORT_OFFSET:-0}"
RETRIEVER_PORT="${RETRIEVER_PORT:-$((29411 + PORT_OFFSET))}"
RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:$RETRIEVER_PORT/retrieve}"
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
OUTPUT_ROOT="${OUTPUT_ROOT:-/nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/proposer_qa_exports/$RUN_ID}"
[[ "$OUTPUT_ROOT" = /* ]] || OUTPUT_ROOT="$PWD/$OUTPUT_ROOT"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export SWANLAB_MODE="${SWANLAB_MODE:-offline}"
unset STEP0_RAY_PATCH_EXPECTED
export PYTHONPATH="$REPO_ROOT"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
cd "$REPO_ROOT"

for required_file in proposer_step0_paired_experiment/main_step0.py proposer_step0_paired_experiment/step0_runner.py scripts/retriever_health.sh; do
    if [ ! -f "$required_file" ]; then
        echo "Missing project file: $REPO_ROOT/$required_file" >&2
        exit 1
    fi
done

# 直接调用已有 Python 生成入口，不调用训练启动 shell。
common_args=(
    "data.train_files=$TRAIN_FILE" "data.val_files=$VAL_FILE"
    "data.train_data_num=null" "data.val_data_num=null"
    "data.train_batch_size=128" "data.val_batch_size=256"
    "data.max_prompt_length=4096" "data.max_response_length=1024"
    "data.max_start_length=2048" "data.max_obs_length=800"
    "data.shuffle=True" "data.return_raw_chat=True"
    "actor_rollout_ref.model.enable_gradient_checkpointing=true"
    "actor_rollout_ref.model.use_remove_padding=True"
    "actor_rollout_ref.actor.ppo_mini_batch_size=64"
    "actor_rollout_ref.actor.ppo_micro_batch_size=16"
    "actor_rollout_ref.actor.use_kl_loss=false"
    "actor_rollout_ref.actor.state_masking=true"
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=18384"
    "actor_rollout_ref.rollout.name=vllm"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$TENSOR_MODEL_PARALLEL_SIZE"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.65}"
    "actor_rollout_ref.rollout.temperature=1"
    "actor_rollout_ref.rollout.max_num_batched_tokens=18384"
    "actor_rollout_ref.rollout.max_num_seqs=256"
    "actor_rollout_ref.rollout.log_prob_micro_batch_size=32"
    "actor_rollout_ref.ref.log_prob_micro_batch_size=32"
    "proposer_algorithm.use_kl_in_reward=false"
    "solver_algorithm.use_kl_in_reward=false"
    "++proposer_actor_rollout_ref.actor.use_kl_loss=false"
    "++solver_actor_rollout_ref.actor.use_kl_loss=false"
    "++proposer_actor_rollout_ref.rollout.n=1"
    "proposer_actor_rollout_ref.model.tokenizer_path=$PROPOSER_TOKENIZER_PATH"
    "solver_actor_rollout_ref.model.path=$SOLVER_BASE_MODEL"
    "solver_actor_rollout_ref.model.tokenizer_path=$SOLVER_TOKENIZER_PATH"
    "solver_actor_rollout_ref.rollout.n=1"
    "trainer.logger=['console']" "trainer.project_name=proposer-qa-export"
    "trainer.n_gpus_per_node=$NP" "trainer.nnodes=1"
    "trainer.save_freq=-1" "trainer.test_freq=-1"
    "trainer.val_before_train=false" "trainer.resume_mode=disable"
    "trainer.total_epochs=1" "trainer.total_training_steps=1"
    "trainer.default_hdfs_dir=null"
    "qa_generation_only.enable=true" "qa_generation_only.max_steps=1"
    "qa_generation_only.allow_fallback=false"
    "+qa_generation_only.reference_count=$STEP0_REFERENCE_COUNT"
    "+qa_generation_only.reference_seed=$STEP0_REFERENCE_SEED"
    "+qa_generation_only.generation_batch_size=$STEP0_GENERATION_BATCH_SIZE"
    "qa_buffer.dataset_path=$QA_BUFFER_PATH"
    "max_turns=3" "do_search=true"
    "retriever.url=$RETRIEVER_URL" "retriever.topk=3"
    "proposer_multihop.target_hops=3"
    "apo_compat.enable=true"
    "apo_compat.question_validation.min_chars=10"
    "apo_compat.question_validation.max_chars=200"
    "apo_compat.question_validation.min_words=3"
    "apo_compat.question_validation.require_supporting_info=true"
    "apo_compat.question_validation.disallow_answer_in_question=true"
    "apo_compat.dynamic_sampling.enable=false"
    "apo_compat.reward_dynamic_sampling.enable=false"
)

echo "Output root:       $OUTPUT_ROOT"
echo "Reference count:   $STEP0_REFERENCE_COUNT (seed $STEP0_REFERENCE_SEED)"
echo "Generation batch:  $STEP0_GENERATION_BATCH_SIZE"
echo "GPUs:              $CUDA_VISIBLE_DEVICES; TP per role: $TENSOR_MODEL_PARALLEL_SIZE"
echo "Proposer tokenizer:$PROPOSER_TOKENIZER_PATH"
echo "Retriever:         $RETRIEVER_URL"
echo "Conditions:        answer_retrieval, path_guided (target_hops=3)"
echo "The solver is initialized for compatibility; only proposer generation runs."

if [ "$DRY_RUN" = "true" ]; then
    for index in "${!MODEL_PATHS[@]}"; do
        echo "[$((index + 1))/${#MODEL_PATHS[@]}] ${MODEL_PATHS[$index]}"
        echo "  QA file: $OUTPUT_ROOT/${MODEL_NAMES[$index]}.qa_pairs.jsonl"
        printf '  Command: MASTER_PORT=%q' "$((MASTER_PORTS[index] + PORT_OFFSET))"
        printf ' %q' python3 -m server_tasks.ray_entry --module proposer_step0_paired_experiment.main_step0 \
            --dashboard-port "$((RAY_DASHBOARD_PORTS[index] + PORT_OFFSET))" --run-dir "$OUTPUT_ROOT/${MODEL_NAMES[$index]}" -- "${common_args[@]}" \
            "proposer_actor_rollout_ref.model.path=${MODEL_PATHS[$index]}" \
            "qa_generation_only.output_dir=$OUTPUT_ROOT/${MODEL_NAMES[$index]}" \
            "trainer.experiment_name=qa-export-${MODEL_NAMES[$index]}-$RUN_ID" \
            "trainer.default_local_dir=$OUTPUT_ROOT/${MODEL_NAMES[$index]}/runtime"
        printf '\n'
    done
    echo "Dry run complete; no services started or output files created."
    exit 0
fi

for data_file in "$TRAIN_FILE" "$VAL_FILE"; do
    if [ ! -f "$data_file" ]; then
        echo "Dataset not found: $data_file" >&2
        exit 1
    fi
done
if [ -e "$OUTPUT_ROOT" ]; then
    echo "Output directory already exists; choose a fresh OUTPUT_ROOT: $OUTPUT_ROOT" >&2
    exit 1
fi
mkdir -p "$(dirname "$OUTPUT_ROOT")"
mkdir "$OUTPUT_ROOT"
printf 'model_name\tstatus\texit_code\tmodel_path\tqa_file\n' > "$OUTPUT_ROOT/batch_status.tsv"

set +u
source "${CONDA_INIT_SCRIPT:-/home/luban/.bashrc}"
if ! declare -F conda >/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi
set -u
export PYTHONPATH="$REPO_ROOT"
unset STEP0_RAY_PATCH_EXPECTED
activate_env() {
    set +u
    conda activate "$1"
    set -u
}

RETRIEVER_PID=""
cleanup() {
    if [ -n "$RETRIEVER_PID" ]; then
        kill "$RETRIEVER_PID" 2>/dev/null || true
        wait "$RETRIEVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
source "$REPO_ROOT/scripts/retriever_health.sh"
if [ "${START_RETRIEVER:-true}" = "true" ]; then
    activate_env retriever
    if ! retriever_health_check "$RETRIEVER_URL"; then
        retriever_root="${RETRIEVER_FILE_PATH:-/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/scripts/peterjin/debug_cache}"
        retriever_gpu_args=()
        if [ "${RETRIEVER_USE_FAISS_GPU:-true}" = "true" ]; then
            retriever_gpu_args=(--faiss_gpu)
        fi
        env CUDA_VISIBLE_DEVICES="${RETRIEVER_CUDA_VISIBLE_DEVICES:-$CUDA_VISIBLE_DEVICES}" \
            python tools/search/retrieval_server.py \
            --index_path "${RETRIEVER_INDEX_FILE:-$retriever_root/e5_Flat.index}" \
            --corpus_path "${RETRIEVER_CORPUS_FILE:-$retriever_root/wiki-18.jsonl}" \
            --topk 3 --retriever_name e5 \
            --retriever_model "${RETRIEVER_MODEL_PATH:-/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/models/retriever/intfloat/e5-base-v2}" \
            --host 0.0.0.0 --port "$RETRIEVER_PORT" "${retriever_gpu_args[@]}" \
            > "$OUTPUT_ROOT/retriever.log" 2>&1 &
        RETRIEVER_PID=$!
    fi
fi
wait_for_retriever "$RETRIEVER_URL"
activate_env ago
if [ "${INSTALL_FLASH_ATTN:-false}" = "true" ]; then
    pip install /nfs/ofs-llm-ssd/user/luoqinwen/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
fi

export_qa_file() {
    python3 - "$1" "$2" "$3" "$OUTPUT_ROOT" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

run_dir, model_name, model_path, output_root = sys.argv[1:]
run_dir, output_root = Path(run_dir), Path(output_root)
summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
if summary.get("mode") != "step0_paired_proposer_only":
    raise SystemExit("The paired generation entrypoint did not run; refusing to export.")
if summary.get("proposer_model") != model_path:
    raise SystemExit("Generated records came from an unexpected model.")
for key in ("solver_rollout_called", "solver_update_called", "proposer_update_called"):
    if summary.get(key) is not False:
        raise SystemExit(f"Unexpected run mode: {key}={summary.get(key)!r}")

def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

references = read_jsonl(run_dir / "reference_manifest.jsonl")
if len(references) != summary["reference_count"]:
    raise SystemExit("Reference count differs from summary.")
shared_references = output_root / "reference_manifest.jsonl"
if shared_references.exists():
    if read_jsonl(shared_references) != references:
        raise SystemExit("Reference manifests differ; refusing to mix runs.")
else:
    shared_references.write_bytes((run_dir / "reference_manifest.jsonl").read_bytes())

rows = []
counts = {}
for condition in ("answer_retrieval", "path_guided"):
    source_rows = read_jsonl(run_dir / "valid_questions" / f"{condition}.jsonl")
    counts[condition] = len(source_rows)
    if counts[condition] != summary["conditions"][condition]["valid_question_count"]:
        raise SystemExit(f"QA count differs from summary: {condition}")
    for row in source_rows:
        if (row.get("condition") != condition or row.get("validation_status") != "valid"
                or not str(row.get("question", "")).strip()
                or not str(row.get("target_answer", "")).strip()):
            raise SystemExit(f"Invalid QA record in {condition}")
        rows.append({
            **row,
            "id": f"{model_name}:{condition}:{row['reference_id']}",
            "model_name": model_name,
            "model_path": model_path,
            "answer": row["target_answer"],
        })
if len({row["id"] for row in rows}) != len(rows):
    raise SystemExit("Duplicate QA IDs found.")

qa_file = output_root / f"{model_name}.qa_pairs.jsonl"
if qa_file.exists():
    raise SystemExit(f"Refusing to overwrite {qa_file}")
fd, temporary = tempfile.mkstemp(prefix=f".{model_name}.", dir=output_root)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, qa_file)
finally:
    if os.path.exists(temporary):
        os.unlink(temporary)
manifest = {
    "model_name": model_name,
    "model_path": model_path,
    "qa_file": str(qa_file),
    "qa_count": len(rows),
    "counts_by_condition": counts,
    "sha256": hashlib.sha256(qa_file.read_bytes()).hexdigest(),
    "reference_count": len(references),
    "reference_seed": summary["reference_seed"],
    "note": "Legality-filtered proposer QA pairs; no solver correctness verification.",
}
(run_dir / "export_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False, indent=2))
if not rows:
    raise SystemExit("No valid QA pairs generated; see the model summary for rejection counts.")
PY
}

succeeded=0
failed=0
for index in "${!MODEL_PATHS[@]}"; do
    model_name="${MODEL_NAMES[$index]}"
    model_path="${MODEL_PATHS[$index]}"
    run_dir="$OUTPUT_ROOT/$model_name"
    qa_file="$OUTPUT_ROOT/$model_name.qa_pairs.jsonl"
    mkdir "$run_dir"
    printf '\n[%s/%s] Model: %s\n' "$((index + 1))" "${#MODEL_PATHS[@]}" "$model_path"
    echo "QA output: $qa_file"
    exit_code=0
    if [ ! -d "$model_path" ]; then
        echo "Model directory not found: $model_path" | tee "$run_dir/run.log"
        exit_code=1
    else
        set +e
        (
            unset RAY_ADDRESS STEP0_RAY_PATCH_EXPECTED
            export STEP0_OUTPUT_DIR="$run_dir"
            export MASTER_PORT="$((MASTER_PORTS[index] + PORT_OFFSET))"
            python3 -m server_tasks.ray_entry --module proposer_step0_paired_experiment.main_step0 \
                --dashboard-port "$((RAY_DASHBOARD_PORTS[index] + PORT_OFFSET))" --run-dir "$run_dir" -- "${common_args[@]}" \
                "proposer_actor_rollout_ref.model.path=$model_path" \
                "qa_generation_only.output_dir=$run_dir" \
                "trainer.experiment_name=qa-export-$model_name-$RUN_ID" \
                "trainer.default_local_dir=$run_dir/runtime"
        ) 2>&1 | tee "$run_dir/run.log"
        pipeline_codes=("${PIPESTATUS[@]}")
        set -e
        exit_code="${pipeline_codes[0]}"
        if [ "$exit_code" -eq 0 ]; then
            exit_code="${pipeline_codes[1]}"
        fi
        if [ "$exit_code" -eq 0 ]; then
            if export_qa_file "$run_dir" "$model_name" "$model_path" > "$run_dir/export.log" 2>&1; then
                cat "$run_dir/export.log"
            else
                exit_code=$?
                cat "$run_dir/export.log" >&2
            fi
        fi
    fi
    if [ "$exit_code" -eq 0 ]; then
        result_status=success
        succeeded=$((succeeded + 1))
    else
        result_status=failed
        failed=$((failed + 1))
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$model_name" "$result_status" "$exit_code" "$model_path" "$qa_file" >> "$OUTPUT_ROOT/batch_status.tsv"
done

echo "Finished. Succeeded: $succeeded; failed: $failed"
echo "QA files and batch status: $OUTPUT_ROOT"
if [ "$failed" -gt 0 ]; then
    exit 1
fi
