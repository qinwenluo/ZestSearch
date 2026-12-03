# Shared by the training and solver-only launchers. Caller enables strict shell mode.
fail() { echo "$*" >&2; exit 2; }
dry_run() { [[ "${DRY_RUN:-0}" == 1 || "${DRY_RUN:-0}" == true ]]; }

configure_topology() {
    local roles="$1" visible device seen=,
    local -a gpu_ids
    export DISTRIBUTED_NODE_COUNT="${DISTRIBUTED_NODE_COUNT:-1}"
    export DISTRIBUTED_NODE_RANK="${DISTRIBUTED_NODE_RANK:-0}"
    [[ "$DISTRIBUTED_NODE_COUNT" =~ ^[1-9][0-9]*$ && "$DISTRIBUTED_NODE_RANK" =~ ^(0|[1-9][0-9]*)$ ]] &&
        (( DISTRIBUTED_NODE_RANK < DISTRIBUTED_NODE_COUNT )) || fail "Invalid scheduler node count/rank"
    MASTER_HOST="${DISTRIBUTED_MASTER_HOSTS:-127.0.0.1}"
    export MASTER_HOST="${MASTER_HOST%%[ ,]*}"
    if (( DISTRIBUTED_NODE_COUNT > 1 )); then
        [[ -n "$MASTER_HOST" && "$MASTER_HOST" != localhost && "$MASTER_HOST" != 127.* && "$MASTER_HOST" != ::1 ]] ||
            fail "Set DISTRIBUTED_MASTER_HOSTS to the reachable head host on every node."
    fi
    if [[ "${CUDA_VISIBLE_DEVICES+x}" == x ]]; then
        [[ -n "$CUDA_VISIBLE_DEVICES" && "$CUDA_VISIBLE_DEVICES" != *, ]] || fail "Empty CUDA_VISIBLE_DEVICES entry"
        IFS=',' read -r -a gpu_ids <<<"$CUDA_VISIBLE_DEVICES"
        for device in "${gpu_ids[@]}"; do
            [[ "$device" =~ ^([0-9]+|GPU-[0-9a-zA-Z-]+|MIG-[0-9a-zA-Z/-]+)$ && "$seen" != *",$device,"* ]] ||
                fail "Invalid or duplicate CUDA_VISIBLE_DEVICES entry: $device"
            seen+="$device,"
        done
        visible="${#gpu_ids[@]}"
    elif command -v nvidia-smi >/dev/null; then
        visible="$(nvidia-smi -L | wc -l | tr -d ' ')"
    else
        visible="${RESOURCE_NUM_GPU:-${TRAINER_N_GPUS_PER_NODE:-0}}"
        if [[ "$visible" == 0 ]] && dry_run; then visible=8; fi
    fi
    export NP="${TRAINER_N_GPUS_PER_NODE:-${RESOURCE_NUM_GPU:-$visible}}"
    [[ "$NP" =~ ^[1-9][0-9]*$ && "$TENSOR_MODEL_PARALLEL_SIZE" =~ ^[1-9][0-9]*$ ]] &&
        (( NP <= visible && NP % roles == 0 && (NP / roles * DISTRIBUTED_NODE_COUNT) % TENSOR_MODEL_PARALLEL_SIZE == 0 )) ||
        fail "Invalid GPU layout: $NP requested per node ($visible visible), $roles role pools, $DISTRIBUTED_NODE_COUNT nodes, TP=$TENSOR_MODEL_PARALLEL_SIZE."
    export RAY_HEAD_PORT="${RAY_HEAD_PORT:-${PET_MASTER_PORT:-21000}}"
    export RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
    [[ "$RAY_HEAD_PORT" =~ ^[1-9][0-9]{0,4}$ && "$RAY_DASHBOARD_PORT" =~ ^[1-9][0-9]{0,4}$ ]] ||
        fail "Ray ports must be positive integers"
    export ZEST_SYNC_PORT="${ZEST_SYNC_PORT:-$((RAY_HEAD_PORT + 1))}"
    [[ "$ZEST_SYNC_PORT" =~ ^[1-9][0-9]{0,4}$ ]] &&
        (( RAY_HEAD_PORT <= 65535 && RAY_DASHBOARD_PORT <= 65535 && ZEST_SYNC_PORT <= 65535 )) ||
        fail "Ray and synchronization ports must be in 1..65535"
    if (( DISTRIBUTED_NODE_COUNT > 1 )); then
        (( RAY_HEAD_PORT != RAY_DASHBOARD_PORT && RAY_HEAD_PORT != ZEST_SYNC_PORT && RAY_DASHBOARD_PORT != ZEST_SYNC_PORT )) ||
            fail "Ray head, dashboard and synchronization ports must be distinct"
    fi
    export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    export SWANLAB_MODE="${SWANLAB_MODE:-offline}"
    export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
    export PYTHONUNBUFFERED=1
}

configure_retriever() {
    source "$REPO_ROOT/scripts/retriever_health.sh"
    RETRIEVER_URL_IS_DEFAULT=true
    if [[ -n "${RETRIEVER_URL:-}" ]]; then RETRIEVER_URL_IS_DEFAULT=false; fi
    RETRIEVER_URL="${RETRIEVER_URL:-http://$MASTER_HOST:$RETRIEVER_PORT/retrieve}"
    if (( DISTRIBUTED_NODE_COUNT > 1 )) && [[ "$RETRIEVER_URL" =~ ^https?://(127\.|localhost[:/]|\[::1\]) ]]; then
        fail "RETRIEVER_URL must be reachable from workers: $RETRIEVER_URL"
    fi
    RETRIEVER_HEALTH_STRICT=true
    RETRIEVER_AUTO_PORT="${RETRIEVER_AUTO_PORT:-false}"
    START_RETRIEVER="${START_RETRIEVER:-true}"
    KEEP_RETRIEVER_AFTER_RUN="${KEEP_RETRIEVER_AFTER_RUN:-false}"
    RETRIEVER_USE_FAISS_GPU="${RETRIEVER_USE_FAISS_GPU:-true}"
    configure_retriever_no_proxy
}

run_on_cluster() {
    if dry_run; then
        printf 'Nodes=%s rank=%s GPUs/node=%s retriever=%s\n' "$DISTRIBUTED_NODE_COUNT" "$DISTRIBUTED_NODE_RANK" "$NP" "$RETRIEVER_URL"
        if (( DISTRIBUTED_NODE_COUNT > 1 )); then
            if (( DISTRIBUTED_NODE_RANK > 0 )); then
                printf 'ray start --address=%q --num-gpus=%q --min-worker-port=0 --max-worker-port=0 --block\n' "$MASTER_HOST:$RAY_HEAD_PORT" "$NP"
                return
            fi
            printf 'ray start --head --port=%q --dashboard-port=%q --num-gpus=%q --min-worker-port=0 --max-worker-port=0 --block\n' "$RAY_HEAD_PORT" "$RAY_DASHBOARD_PORT" "$NP"
        fi
        printf '%q ' "$@"; printf '\n'
        return
    fi

    # Waiting via the shell builtin lets scheduler signals interrupt a long-running driver.
    if (( DISTRIBUTED_NODE_COUNT == 1 )); then
        "$@" &
    else
        python3 "$REPO_ROOT/scripts/ray_cluster.py" "$@" &
    fi
    LAUNCH_PID=$!
    local status=0
    wait "$LAUNCH_PID" || status=$?
    LAUNCH_PID=""
    return "$status"
}

port_is_listening() {
    local port="$1"
    python3 - "$port" <<'PYTHON'
import socket
import sys

with socket.socket() as sock:
    sock.settimeout(1)
    sys.exit(sock.connect_ex(("127.0.0.1", int(sys.argv[1]))) != 0)
PYTHON
}

select_free_retriever_port() {
    python3 - "$RETRIEVER_PORT" <<'PY'
import socket
import sys

preferred = int(sys.argv[1])
if not 1 <= preferred <= 65535:
    raise SystemExit(f"Invalid retriever port: {preferred}")
for candidate in range(preferred + 1, min(preferred + 101, 65536)):
    with socket.socket() as listener:
        try:
            listener.bind(("0.0.0.0", candidate))
        except OSError:
            continue
        print(candidate)
        break
else:
    raise SystemExit("No free retriever port found; set EVAL_RETRIEVER_PORT to a free port")
PY
}

configure_retriever_no_proxy() {
    local bypass="${NO_PROXY:-},${no_proxy:-}" host
    for host in 127.0.0.1 localhost ::1 "$MASTER_HOST"; do
        case ",$bypass," in
            *",$host,"*) ;;
            *) bypass="${bypass:+$bypass,}$host" ;;
        esac
    done
    export NO_PROXY="$bypass"
    export no_proxy="$bypass"
}

RETRIEVER_PID=""
cleanup() {
    if [[ -n "${LAUNCH_PID:-}" ]]; then
        kill "$LAUNCH_PID" 2>/dev/null || true
        wait "$LAUNCH_PID" 2>/dev/null || true
    fi
    if [ -n "${RETRIEVER_PID:-}" ] && [ "$KEEP_RETRIEVER_AFTER_RUN" != "true" ]; then
        echo "Stopping retriever process ${RETRIEVER_PID}"
        kill "$RETRIEVER_PID" 2>/dev/null || true
        wait "$RETRIEVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_retriever() {
    local log_dir="$1" cache="${RETRIEVER_CACHE_DIR:-${RETRIEVER_FILE_PATH:-$REPO_ROOT/data/retriever}}"
    local index_file="${RETRIEVER_INDEX_FILE:-$cache/e5_Flat.index}" corpus_file="${RETRIEVER_CORPUS_FILE:-$cache/wiki-18.jsonl}"
    local retriever_name="${RETRIEVER_NAME:-e5}" retriever_path="${RETRIEVER_MODEL_PATH:-intfloat/e5-base-v2}"
    local RETRIEVER_BATCH_SIZE="${RETRIEVER_BATCH_SIZE:-64}"
    local -a retriever_env=(env RETRIEVER_STARTUP_DIAGNOSTICS="${RETRIEVER_STARTUP_DIAGNOSTICS:-1}")
    if [[ -n "${RETRIEVER_CUDA_VISIBLE_DEVICES:-}" ]]; then retriever_env+=("CUDA_VISIBLE_DEVICES=$RETRIEVER_CUDA_VISIBLE_DEVICES"); fi
    if [[ "$START_RETRIEVER" != true ]]; then
        # An explicitly supplied endpoint is externally owned. Verify it before allocating workers.
        if [[ "$RETRIEVER_URL_IS_DEFAULT" == false ]]; then wait_for_retriever "$RETRIEVER_URL"; fi
        return
    fi
    if retriever_health_check "$RETRIEVER_URL"; then
        echo "Reusing verified retriever: $RETRIEVER_URL"
        return
    fi
    if [[ "$RETRIEVER_HEALTH_FATAL_ERROR" == true ]]; then
        if [[ "$RETRIEVER_AUTO_PORT" != true || "$RETRIEVER_URL_IS_DEFAULT" != true ]]; then
            fail "Retriever endpoint is incompatible: $RETRIEVER_HEALTH_LAST_ERROR"
        fi
        local old_port="$RETRIEVER_PORT"
        RETRIEVER_PORT="$(select_free_retriever_port)"
        RETRIEVER_URL="http://$MASTER_HOST:$RETRIEVER_PORT/retrieve"
        echo "Switching retriever port $old_port -> $RETRIEVER_PORT"
    elif [[ "$RETRIEVER_URL_IS_DEFAULT" != true ]] || port_is_listening "$RETRIEVER_PORT"; then
        wait_for_retriever "$RETRIEVER_URL"
        return
    fi

    local -a retriever_args=(--index_path "$index_file" --corpus_path "$corpus_file"
        --topk 3 --retriever_name "$retriever_name" --retriever_model "$retriever_path"
        --host 0.0.0.0 --port "$RETRIEVER_PORT" --retrieval-batch-size "$RETRIEVER_BATCH_SIZE")
    if [[ "$RETRIEVER_USE_FAISS_GPU" == true ]]; then retriever_args+=(--faiss_gpu); fi
    local log_file="${RETRIEVER_LOG_FILE:-$log_dir/retriever.log}"
    mkdir -p "$(dirname "$log_file")"
    echo "Starting retriever at $RETRIEVER_URL (log: $log_file)"
    "${retriever_env[@]}" "${RETRIEVER_PYTHON:-python}" -u "$REPO_ROOT/tools/search/retrieval_server.py" \
        "${retriever_args[@]}" >"$log_file" 2>&1 &
    RETRIEVER_PID=$!
    wait_for_retriever "$RETRIEVER_URL" "$RETRIEVER_PID" "$log_file"
}
