#!/usr/bin/env bash
sudo ln -sT /nfs/dataset-ofs-llm-ssd /nfs/ofs-llm-ssd
sudo ln -sT /nfs/dataset-ofs-llab-hdd /nfs/ofs-llab-hdd

set -euo pipefail

# 服务器单模型入口：Search-R1 Qwen2.5-7B Base / EM-GRPO v0.3。
# 模型路径已填好；集群提交：bash /path/to/search_r1_eval/eval_search_r1.sh
MODEL_PATH_IN_SCRIPT="/nfs/dataset-ofs-llm-ssd/user/luoqinwen/models/search-R1"

# 以下已按 val_only 配好；正常提交无需传参数或提前启动 retriever。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARED_ROOT="/nfs/dataset-ofs-llm-ssd/user/luoqinwen"
if [[ ! -d "$SHARED_ROOT" && -d /nfs/ofs-llm-ssd/user/luoqinwen ]]; then
    SHARED_ROOT="/nfs/ofs-llm-ssd/user/luoqinwen"
fi
VAL_FILE="${VAL_FILE:-$SHARED_ROOT/dataset/data/test.parquet}"
RETRIEVER_ROOT="${RETRIEVER_ROOT:-$SHARED_ROOT/AGO_retriever}"
RETRIEVER_INDEX_FILE="${RETRIEVER_INDEX_FILE:-$RETRIEVER_ROOT/scripts/peterjin/debug_cache/e5_Flat.index}"
RETRIEVER_CORPUS_FILE="${RETRIEVER_CORPUS_FILE:-$RETRIEVER_ROOT/scripts/peterjin/debug_cache/wiki-18.jsonl}"
RETRIEVER_MODEL_PATH="${RETRIEVER_MODEL_PATH:-$RETRIEVER_ROOT/models/retriever/intfloat/e5-base-v2}"
CONDA_INIT_SCRIPT="${CONDA_INIT_SCRIPT:-/home/luban/.bashrc}"
EVAL_CONDA_ENV="${EVAL_CONDA_ENV:-ago}"
RETRIEVER_CONDA_ENV="${RETRIEVER_CONDA_ENV:-retriever}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$SCRIPT_DIR/outputs/search-R1}"

# 与 val_only 相同：检索索引在任务分配的 GPU 上分片，与推理共享 GPU。
# TP 自动从 4/2/1 中选择不超过可见卡数、且兼容模型注意力头数的值。
TP_SIZE="${TP_SIZE:-auto}"
BATCH_SIZE="${BATCH_SIZE:-128}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
RETRIEVER_USE_FAISS_GPU="${RETRIEVER_USE_FAISS_GPU:-true}"
RETRIEVER_STARTUP_TIMEOUT="${RETRIEVER_STARTUP_TIMEOUT:-900}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}" # 空值表示使用模型自身 tokenizer。
PROMPT_MODE="${PROMPT_MODE:-search-r1}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
SEED="${SEED:-42}"
EVAL_LIMIT="${EVAL_LIMIT:-}" # 空值评测全部数据；可在这里填 32 做小样本试跑。

die() { echo "ERROR: $*" >&2; exit 1; }
if [[ $# -ne 0 ]]; then
    echo "提交命令：bash $SCRIPT_DIR/eval_search_r1.sh（只评测 Search-R1 GRPO v0.3，无需参数）"
    [[ $# -eq 1 && "$1" == --help ]] && exit 0
    exit 2
fi
MODEL_PATH="$MODEL_PATH_IN_SCRIPT"
[[ -n "$MODEL_PATH" ]] || die "请先填写 $SCRIPT_DIR/eval_search_r1.sh 顶部的 MODEL_PATH_IN_SCRIPT。"
[[ -f "$MODEL_PATH/config.json" ]] || die "缺少 $MODEL_PATH/config.json；请指定合并后的 HF 模型目录。"
for resource in "$VAL_FILE" "$RETRIEVER_INDEX_FILE" "$RETRIEVER_CORPUS_FILE"; do
    [[ -r "$resource" && -f "$resource" ]] || die "资源文件不可读：$resource"
done
[[ -d "$RETRIEVER_MODEL_PATH" ]] || die "检索模型目录不存在：$RETRIEVER_MODEL_PATH"
[[ -z "$TOKENIZER_PATH" || -d "$TOKENIZER_PATH" ]] || die "Tokenizer 目录不存在：$TOKENIZER_PATH"
[[ "$RETRIEVER_STARTUP_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || die "RETRIEVER_STARTUP_TIMEOUT 必须是正整数秒数。"
case "$RETRIEVER_USE_FAISS_GPU" in
    true|1) FAISS_GPU=true ;;
    false|0) FAISS_GPU=false ;;
    *) die "RETRIEVER_USE_FAISS_GPU 必须是 true/false 或 1/0。" ;;
esac

# Each run owns its output directory, port, and process groups.
MODEL_NAME="$(basename "$(dirname "$MODEL_PATH")")_$(basename "$MODEL_PATH")"
MODEL_NAME="$(printf '%s' "$MODEL_NAME" | tr -c '[:alnum:]_.-' '_' | cut -c1-100)"
mkdir -p "$OUTPUT_ROOT"
OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd)"
RUN_DIR="$(mktemp -d "$OUTPUT_ROOT/${MODEL_NAME}_$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")"
exec > >(tee -a "$RUN_DIR/launcher.log") 2>&1
RETRIEVER_PID=""
EVAL_PID=""
STAGE=setup

stop_group() {
    local pid="$1" attempt
    [[ -n "$pid" ]] || return 0
    # Python calls setsid before exec, so this group contains only this run.
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for attempt in {1..10}; do
        if ! kill -0 -- "-$pid" 2>/dev/null && ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
cleanup() {
    local result=$?
    trap - EXIT
    trap '' INT TERM
    set +e
    stop_group "$EVAL_PID"
    stop_group "$RETRIEVER_PID"
    printf 'exit_code=%s\nstage=%s\nfinished_utc=%s\n' "$result" "$STAGE" "$(date -u +%FT%TZ)" > "$RUN_DIR/job_status.txt"
    echo "任务结束：exit_code=${result}，结果目录：$RUN_DIR"
    exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "模型：$MODEL_PATH"
echo "数据：$VAL_FILE"
echo "日志与结果：$RUN_DIR"

# Preserve the scheduler's GPU mask even if .bashrc changes it.
ALLOCATED_CUDA_SET="${CUDA_VISIBLE_DEVICES+x}"
ALLOCATED_CUDA="${CUDA_VISIBLE_DEVICES-}"
set +u
if [[ -n "${CONDA_SH:-}" ]]; then
    source "$CONDA_SH"
elif [[ -f "$CONDA_INIT_SCRIPT" ]]; then
    source "$CONDA_INIT_SCRIPT"
fi
if ! declare -F conda >/dev/null; then
    CONDA_COMMAND="${CONDA_EXE:-conda}"
    CONDA_BASE="$("$CONDA_COMMAND" info --base)" || die "无法初始化 conda；请检查脚本中的 CONDA_INIT_SCRIPT。"
    source "$CONDA_BASE/etc/profile.d/conda.sh"
fi
set -euo pipefail
if [[ "$ALLOCATED_CUDA_SET" == x ]]; then
    export CUDA_VISIBLE_DEVICES="$ALLOCATED_CUDA"
else
    unset CUDA_VISIBLE_DEVICES
fi
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
cd "$SCRIPT_DIR"

activate_env() {
    set +u
    conda activate "$1"
    set -euo pipefail
}
activate_env "$EVAL_CONDA_ENV"
if [[ "$ALLOCATED_CUDA_SET" == x ]]; then
    export CUDA_VISIBLE_DEVICES="$ALLOCATED_CUDA"
else
    unset CUDA_VISIBLE_DEVICES
fi
EVAL_PYTHON="$(command -v python)"
"$EVAL_PYTHON" - <<'PY'
import importlib.util
required = ['vllm', 'torch', 'transformers', 'pyarrow', 'requests']
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('ago 评测环境缺少依赖：' + ', '.join(missing) + '；请参考 requirements.txt。')
PY

# Pin the actual GRPO v0.3 weights; this check needs no Internet access.
STAGE=model_integrity
"$EVAL_PYTHON" - "$MODEL_PATH" "$RUN_DIR/model_integrity.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
# BEGIN PINNED MODEL HASHES
expected = {
    "model-00001-of-00007.safetensors": "7ff4a228e6815c1aab1a49de55aa18c72d69f8a8066baa1a9c3a6ab228c40360",
    "model-00002-of-00007.safetensors": "a9f878b9502213078356f84732f4146400305838f2bf2624b46d58747dd83803",
    "model-00003-of-00007.safetensors": "63e828fd7046cb16a64107253006efbf3b52a131ecff8016f0d8379ccecffdd1",
    "model-00004-of-00007.safetensors": "89da7cf187dfdc575147609cc582856b999fb4a81448250681f07f5826cce70b",
    "model-00005-of-00007.safetensors": "a8df63a2601a1655b18788a0d916645a13b87fc8cdef27f830eeb4bd94b00072",
    "model-00006-of-00007.safetensors": "e2720fc9adeb07ec17ddeccbeeac91c2e00dcc063ff910168fa43d063b97d6fa",
    "model-00007-of-00007.safetensors": "a783c6b612b83c45a9ec0ca5d3497d324be0b002554bc24bbd174cf01c16a075"
}
# END PINNED MODEL HASHES
root = Path(sys.argv[1])
report = {
    'status': 'verified', 'model_path': str(root),
    'official_repository': 'PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-grpo-v0.3',
    'official_revision': '395b18f1fecee52f1b51fb22f898c220f0a08ec3',
    'files': [],
}
actual_names = {path.name for path in root.glob('*.safetensors')}
report['unexpected_shards'] = sorted(actual_names - set(expected))
if report['unexpected_shards']:
    report['status'] = 'failed'
print('开始校验服务器上的 Search-R1 GRPO v0.3 权重（7 个分片）', flush=True)
for name, wanted in expected.items():
    path = root / name
    digest = hashlib.sha256()
    if path.is_file():
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(16 * 1024 * 1024), b''):
                digest.update(block)
        actual = digest.hexdigest()
    else:
        actual = None
    matched = actual == wanted
    report['files'].append({'file': name, 'expected_sha256': wanted, 'actual_sha256': actual, 'match': matched})
    print(('SHA256 OK: ' if matched else 'SHA256 FAILED: ') + name, flush=True)
    if not matched:
        report['status'] = 'failed'
Path(sys.argv[2]).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
if report['status'] != 'verified':
    raise SystemExit('服务器模型未通过 GRPO v0.3 校验；请将刚下载并校验的整个 search-R1 目录放到 MODEL_PATH_IN_SCRIPT 指定的位置。详见 model_integrity.json。')
print('全部 7 个分片校验通过，开始准备评测。', flush=True)
PY

# Inspect actual CUDA visibility; never use all physical GPUs from nvidia-smi.
"$EVAL_PYTHON" - "$MODEL_PATH/config.json" "$TP_SIZE" > "$RUN_DIR/gpu_config.txt" <<'PY'
import json, os, sys
import torch
count = torch.cuda.device_count()
if count < 1:
    raise SystemExit('当前任务没有可见 CUDA GPU，请使用 GPU 集群任务。')
mask = os.environ.get('CUDA_VISIBLE_DEVICES')
if mask is None:
    allocated = os.environ.get('RESOURCE_NUM_GPU', '')
    if allocated.isdigit():
        count = min(count, int(allocated))
    if count < 1:
        raise SystemExit('RESOURCE_NUM_GPU 未分配 GPU。')
    mask = ','.join(map(str, range(count)))
with open(sys.argv[1], encoding='utf-8') as handle:
    config = json.load(handle)
text = config.get('text_config') or config
heads = text.get('num_attention_heads', text.get('n_head'))
if sys.argv[2] == 'auto':
    tp = next((n for n in (4, 2, 1) if n <= count and (heads is not None and heads % n == 0)), 1)
else:
    tp = int(sys.argv[2])
if tp < 1 or tp > count or (heads is not None and heads % tp):
    raise SystemExit(f'TP_SIZE={tp} 与可见 GPU 数 {count} / 注意力头数 {heads} 不兼容。')
print(mask)
print(tp)
print(count)
PY
{ IFS= read -r CUDA_VISIBLE_DEVICES; IFS= read -r TP_SIZE; IFS= read -r GPU_COUNT; } < "$RUN_DIR/gpu_config.txt"
export CUDA_VISIBLE_DEVICES
JOB_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}；可见 GPU=${GPU_COUNT}；TP=${TP_SIZE}；vLLM 显存比例=$GPU_MEMORY_UTILIZATION"

activate_env "$RETRIEVER_CONDA_ENV"
export CUDA_VISIBLE_DEVICES="$JOB_CUDA_VISIBLE_DEVICES"
RETRIEVER_PYTHON="$(command -v python)"
"$RETRIEVER_PYTHON" - "$FAISS_GPU" <<'PY'
import importlib.util, sys
required = ['torch', 'faiss', 'transformers', 'datasets', 'fastapi', 'uvicorn', 'numpy', 'tqdm']
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('retriever 环境缺少依赖：' + ', '.join(missing) + '；请参考 requirements-retriever.txt。')
if sys.argv[1] == 'true':
    import faiss
    if not hasattr(faiss, 'GpuMultipleClonerOptions') or not hasattr(faiss, 'index_cpu_to_all_gpus'):
        raise SystemExit('当前 retriever 环境没有 GPU FAISS；请使用 val_only 的 GPU FAISS 环境，或显式设 RETRIEVER_USE_FAISS_GPU=false。')
PY

RETRIEVER_ARGS=("$SCRIPT_DIR/retrieval_server.py"
    --index-path "$RETRIEVER_INDEX_FILE" --corpus-path "$RETRIEVER_CORPUS_FILE"
    --retriever-model "$RETRIEVER_MODEL_PATH" --topk 3
    --host 127.0.0.1 --port 0 --port-file "$RUN_DIR/retriever.port")
[[ "$FAISS_GPU" != true ]] || RETRIEVER_ARGS+=(--faiss-gpu)
SESSION_EXEC='import os, sys; os.setsid(); os.execv(sys.executable, [sys.executable, "-u", *sys.argv[1:]])'
STAGE=retriever_startup
"$RETRIEVER_PYTHON" -u -c "$SESSION_EXEC" "${RETRIEVER_ARGS[@]}" > "$RUN_DIR/retriever.log" 2>&1 &
RETRIEVER_PID=$!
printf '%s\n' "$RETRIEVER_PID" > "$RUN_DIR/retriever.pid"
echo "已启动 retriever：PID=${RETRIEVER_PID}；FAISS_GPU=${FAISS_GPU}；日志 $RUN_DIR/retriever.log"

activate_env "$EVAL_CONDA_ENV"
export CUDA_VISIBLE_DEVICES="$JOB_CUDA_VISIBLE_DEVICES"
READY=0
START_SECONDS=$SECONDS
NEXT_PROGRESS=0
while (( SECONDS - START_SECONDS < RETRIEVER_STARTUP_TIMEOUT )); do
    if ! kill -0 "$RETRIEVER_PID" 2>/dev/null; then
        tail -n 60 "$RUN_DIR/retriever.log"
        die "检索服务启动失败。"
    fi
    if [[ -s "$RUN_DIR/retriever.port" ]]; then
        RETRIEVER_PORT="$(< "$RUN_DIR/retriever.port")"
        [[ "$RETRIEVER_PORT" =~ ^[0-9]+$ ]] || die "检索服务返回了无效端口。"
        RETRIEVER_URL="http://127.0.0.1:$RETRIEVER_PORT/retrieve"
        if "$EVAL_PYTHON" - "$RETRIEVER_URL" >> "$RUN_DIR/health.log" 2>&1 <<'PY'
import json, sys, urllib.request
payload = json.dumps({'queries': ['health check'], 'topk': 1, 'return_scores': True}).encode()
try:
    request = urllib.request.Request(sys.argv[1], data=payload, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=5) as response:
        result = json.load(response)['result']
    if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], list) or not result[0]:
        raise ValueError('检索健康检查没有返回文档')
    for item in result[0]:
        if not isinstance(item['document']['contents'], str):
            raise ValueError('检索返回的 document.contents 不是文本')
except Exception as exc:
    print(f'Health check: {exc}', file=sys.stderr)
    sys.exit(1)
PY
        then
            READY=1
            break
        fi
    fi
    ELAPSED=$((SECONDS - START_SECONDS))
    if (( ELAPSED >= NEXT_PROGRESS )); then
        echo "等待 retriever 就绪，已用 $ELAPSED 秒……"
        NEXT_PROGRESS=$((ELAPSED + 15))
    fi
    sleep 1
done
if [[ "$READY" != 1 ]]; then
    tail -n 60 "$RUN_DIR/retriever.log"
    die "等待 retriever 超时（${RETRIEVER_STARTUP_TIMEOUT}s），详见 retriever.log / health.log。"
fi
echo "检索健康检查通过：$RETRIEVER_URL"

EVAL_ARGS=("$SCRIPT_DIR/evaluate.py" --model "$MODEL_PATH" --data "$VAL_FILE"
    --retriever-url "$RETRIEVER_URL"
    --retriever-label "index=$RETRIEVER_INDEX_FILE; corpus=$RETRIEVER_CORPUS_FILE; model=$RETRIEVER_MODEL_PATH; faiss_gpu=$FAISS_GPU"
    --output-dir "$RUN_DIR/evaluation" --prompt-mode "$PROMPT_MODE"
    --tensor-parallel-size "$TP_SIZE" --batch-size "$BATCH_SIZE"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --dtype bfloat16
    --temperature "$TEMPERATURE" --top-p "$TOP_P" --seed "$SEED"
    --max-turns 4 --max-prompt-length 4096 --max-start-length 2048
    --max-response-length 500 --max-obs-length 500 --topk 3)
[[ -z "$TOKENIZER_PATH" ]] || EVAL_ARGS+=(--tokenizer "$TOKENIZER_PATH")
[[ -z "$EVAL_LIMIT" ]] || EVAL_ARGS+=(--limit "$EVAL_LIMIT")
printf '%q ' "$EVAL_PYTHON" "${EVAL_ARGS[@]}" > "$RUN_DIR/command.sh"
printf '\n' >> "$RUN_DIR/command.sh"
echo "开始 Search-R1 评测：prompt=${PROMPT_MODE}，temperature=${TEMPERATURE}，top_p=${TOP_P}，batch=$BATCH_SIZE"
STAGE=evaluation
"$EVAL_PYTHON" -u -c "$SESSION_EXEC" "${EVAL_ARGS[@]}" > >(tee "$RUN_DIR/eval.log") 2>&1 &
EVAL_PID=$!
printf '%s\n' "$EVAL_PID" > "$RUN_DIR/eval.pid"
if wait "$EVAL_PID"; then
    cp "$RUN_DIR/evaluation/metrics.json" "$RUN_DIR/search-R1.metrics.json"
    STAGE=completed
    echo "评测完成：$RUN_DIR/search-R1.metrics.json"
else
    RESULT=$?
    echo "评测失败（exit_code=${RESULT}），详见 $RUN_DIR/eval.log"
    exit "$RESULT"
fi
