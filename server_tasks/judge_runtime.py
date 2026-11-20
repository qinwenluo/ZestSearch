"""Small standard-library helpers for the independent question judge."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request


def env(name, default):
    return os.environ.get(name, str(default))


def flag(name, default=True):
    value = env(name, "true" if default else "false").lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"{name} must be true/false or 1/0")
    return value in {"true", "1"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def check_ports(ports):
    held = []
    try:
        for port in ports:
            sock = socket.socket()
            held.append(sock)
            sock.bind(("127.0.0.1", int(port)))
    finally:
        for sock in held:
            sock.close()


@contextmanager
def owned_process(command, log, process_env=None):
    with Path(log).open("xb") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   env=process_env, start_new_session=True)
        try:
            yield process
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def wait_service(url, process=None):
    deadline = time.monotonic() + int(env("SERVICE_START_TIMEOUT", 900))
    last_error = "not checked"
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Judge exited with {process.returncode}; inspect judge_server.log")
        try:
            request = urllib.request.Request(url, headers={"Authorization": "Bearer " + env("JUDGE_API_KEY", "EMPTY")})
            with urllib.request.urlopen(request, timeout=10) as response:
                payload = json.load(response)
            if not isinstance(payload.get("data"), list):
                raise ValueError("Invalid model-list response")
            return payload
        except Exception as exc:
            last_error = str(exc)
            time.sleep(2)
    raise RuntimeError(f"Judge readiness timeout: {url}: {last_error}")
