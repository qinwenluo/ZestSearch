#!/usr/bin/env bash
# Start an OpenAI-compatible judge using the active environment's vLLM installation.
set -euo pipefail
exec bash "$(dirname "$0")/start_server_multinode.sh" "$@"
