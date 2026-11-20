#!/bin/bash

retriever_health_check() {
    local url="${1:-${RETRIEVER_URL:-}}"
    local request_timeout="${RETRIEVER_HEALTH_REQUEST_TIMEOUT:-10}"
    local request_error status
    RETRIEVER_HEALTH_LAST_ERROR=""
    RETRIEVER_HEALTH_FATAL_ERROR=false

    if [ -z "$url" ]; then
        RETRIEVER_HEALTH_LAST_ERROR="RETRIEVER_URL is empty; cannot check retriever health."
        echo "$RETRIEVER_HEALTH_LAST_ERROR" >&2
        return 1
    fi

    # Evaluation opts into protocol validation. A listening HTTP port (or even
    # a 200 HTML page) is not evidence that this is our retrieval service.
    # Leave the legacy probe available for existing training launchers.
    if [ "${RETRIEVER_HEALTH_STRICT:-false}" = "true" ]; then
        if request_error=$(python3 - "$url" "$request_timeout" 2>&1 <<'PY'
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

url, timeout = sys.argv[1], float(sys.argv[2])
payload = json.dumps({"queries": ["health check"], "topk": 1, "return_scores": True}).encode()
request = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
# Health requests to the same machine must not go through HTTP_PROXY.
handlers = [urllib.request.ProxyHandler({})] if urllib.parse.urlsplit(url).hostname in {"localhost", "127.0.0.1", "::1"} else []
try:
    with urllib.request.build_opener(*handlers).open(request, timeout=timeout) as response:
        raw = response.read()
except urllib.error.HTTPError as error:
    print(f"HTTP {error.code} {error.reason}: {url}")
    sys.exit(42 if error.code in {400, 401, 403, 404, 405, 410, 422} else 1)
except (urllib.error.URLError, TimeoutError, OSError) as error:
    print(f"Retriever connection error: {error}")
    sys.exit(1)
try:
    body = json.loads(raw)
    result = body.get("result") if isinstance(body, dict) else None
    if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], list):
        raise ValueError("expected JSON result containing one list for the health query")
except (ValueError, UnicodeError) as error:
    print(f"Invalid retriever response from {url}: {error}")
    sys.exit(42)
PY
        ); then
            return 0
        else
            status=$?
            RETRIEVER_HEALTH_LAST_ERROR="$request_error"
            if [ "$status" -eq 42 ]; then RETRIEVER_HEALTH_FATAL_ERROR=true; fi
            return "$status"
        fi
    fi

    if command -v curl >/dev/null; then
        if request_error=$(curl -fsS --max-time "$request_timeout" \
            -H "Content-Type: application/json" \
            -d '{"queries":["health check"],"topk":1,"return_scores":true}' \
            "$url" 2>&1 >/dev/null); then
            return 0
        else
            status=$?
            RETRIEVER_HEALTH_LAST_ERROR="curl exit=$status: $request_error"
            return "$status"
        fi
    fi

    if request_error=$(python3 - "$url" "$request_timeout" 2>&1 <<'PY'
import json
import sys
import urllib.request

url = sys.argv[1]
timeout = float(sys.argv[2])
payload = json.dumps({
    "queries": ["health check"],
    "topk": 1,
    "return_scores": True,
}).encode("utf-8")
request = urllib.request.Request(
    url,
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(request, timeout=timeout) as response:
    body = json.loads(response.read().decode("utf-8"))
if "result" not in body:
    raise RuntimeError(f"Invalid retriever response keys: {list(body.keys())}")
PY
    ); then
        return 0
    else
        status=$?
        RETRIEVER_HEALTH_LAST_ERROR="python exit=$status: $request_error"
        return "$status"
    fi
}

retriever_failure_details() {
    local log_file="${1:-}"
    printf 'Last health-check error: %s\n' "${RETRIEVER_HEALTH_LAST_ERROR:-not recorded}" >&2
    if [ -n "$log_file" ]; then
        printf 'Retriever log: %s\n' "$log_file" >&2
        if [ -s "$log_file" ]; then
            tail -n 120 "$log_file" >&2 || true
        else
            echo "Retriever log is empty or missing; no Python traceback was recorded." >&2
        fi
    fi
}

wait_for_retriever() {
    local url="${1:-${RETRIEVER_URL:-}}"
    local timeout="${RETRIEVER_HEALTH_TIMEOUT:-600}"
    local interval="${RETRIEVER_HEALTH_INTERVAL:-5}"
    # Optional child PID and log path enable diagnostics for launchers that own a process.
    # The child is only observed here; it is never terminated by this helper.
    local retriever_pid="${2:-}"
    local retriever_log_file="${3:-}"
    local process_status
    local start_ts
    local now_ts
    local elapsed

    start_ts="$(date +%s)"
    echo "Waiting for retriever health at ${url}."
    while true; do
        if retriever_health_check "$url"; then
            now_ts="$(date +%s)"
            elapsed=$((now_ts - start_ts))
            echo "Retriever is healthy after ${elapsed}s."
            return 0
        fi

        if [ -n "$retriever_pid" ] && ! kill -0 "$retriever_pid" 2>/dev/null; then
            if wait "$retriever_pid"; then
                process_status=0
            else
                process_status=$?
            fi
            echo "Retriever process exited before becoming healthy: PID=$retriever_pid exit=$process_status URL=$url" >&2
            retriever_failure_details "$retriever_log_file"
            if [ "$process_status" -eq 0 ]; then
                return 1
            fi
            return "$process_status"
        fi

        if [ "${RETRIEVER_HEALTH_FATAL_ERROR:-false}" = "true" ]; then
            echo "Retriever endpoint is incompatible; check the URL or port instead of waiting for startup: $url" >&2
            retriever_failure_details "$retriever_log_file"
            return 1
        fi

        now_ts="$(date +%s)"
        elapsed=$((now_ts - start_ts))
        if [ "$elapsed" -ge "$timeout" ]; then
            echo "Retriever health check timed out after ${timeout}s: ${url}" >&2
            retriever_failure_details "$retriever_log_file"
            return 1
        fi

        echo "Retriever is not healthy yet (${elapsed}s/${timeout}s); retrying in ${interval}s."
        sleep "$interval"
    done
}
