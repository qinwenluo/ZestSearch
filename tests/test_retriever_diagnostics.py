"""Exercise failure reporting with local HTTP and stubbed model dependencies."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest


ROOT = Path(__file__).resolve().parents[1]
HEALTH = ROOT / "scripts/retriever_health.sh"
LAUNCHER = ROOT / "scripts/llama3-8b-to-qwen25-7b-base.sh"
SERVER = ROOT / "tools/search/retrieval_server.py"


@contextmanager
def local_http(status, body=b'{"result": []}'):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/retrieve"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class HealthDiagnosticsTests(unittest.TestCase):
    def run_health(self, url, command='wait_for_retriever "$TEST_URL"', **extra_env):
        env = {**os.environ, "TEST_URL": url, "TEST_HEALTH": str(HEALTH),
               "RETRIEVER_HEALTH_TIMEOUT": "0", "RETRIEVER_HEALTH_REQUEST_TIMEOUT": "1",
               "no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1", **extra_env}
        return subprocess.run(["/bin/bash", "-c", 'source "$TEST_HEALTH"\n' + command],
                              env=env, text=True, capture_output=True, timeout=5)

    def test_http_status_and_connection_failure_are_retained(self):
        with local_http(503) as url:
            result = self.run_health(url)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Last health-check error: curl exit=22", result.stderr)
        self.assertIn("503", result.stderr)
        with socket.socket() as reserved_port:
            # An unavailable listener can produce refusal or a timeout depending on the OS.
            reserved_port.bind(("127.0.0.1", 0))
            result = self.run_health(f"http://127.0.0.1:{reserved_port.getsockname()[1]}/retrieve")
        self.assertEqual(result.returncode, 1)
        self.assertRegex(result.stderr, r"Last health-check error: curl exit=(7|28): curl: \((7|28)\)")

    def test_success_still_uses_original_health_request(self):
        with local_http(200) as url:
            result = self.run_health(url)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Retriever is healthy", result.stdout)
        self.assertEqual(result.stderr, "")

    def test_python_fallback_preserves_traceback(self):
        with tempfile.TemporaryDirectory() as directory, local_http(503) as url:
            binaries = Path(directory)
            (binaries / "python3").symlink_to(sys.executable)
            (binaries / "date").symlink_to(shutil.which("date"))
            result = self.run_health(url, PATH=str(binaries))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Last health-check error: python exit=1", result.stderr)
        self.assertIn("Traceback", result.stderr)
        self.assertIn("HTTP Error 503", result.stderr)

    def test_exited_child_reports_exit_code_and_original_log_without_waiting_600s(self):
        with tempfile.TemporaryDirectory() as directory, local_http(503) as url:
            log_file = Path(directory) / "retriever.log"
            command = '''
(echo 'Traceback: retrieval_server.py line 240: injected index failure'; exit 23) > "$TEST_LOG" 2>&1 &
child=$!
sleep 0.05
wait_for_retriever "$TEST_URL" "$child" "$TEST_LOG"
'''
            result = self.run_health(url, command, TEST_LOG=str(log_file), RETRIEVER_HEALTH_TIMEOUT="600")
        self.assertEqual(result.returncode, 23)
        self.assertIn("Retriever process exited before becoming healthy", result.stderr)
        self.assertIn("exit=23", result.stderr)
        self.assertIn("injected index failure", result.stderr)

    def test_timeout_does_not_terminate_running_child(self):
        with local_http(503) as url:
            command = '''
sleep 30 >/dev/null 2>&1 &
child=$!
trap 'kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true' EXIT
if wait_for_retriever "$TEST_URL" "$child"; then exit 99; else status=$?; fi
kill -0 "$child" || exit 98
echo 'child remains alive'
exit "$status"
'''
            result = self.run_health(url, command)
        self.assertEqual(result.returncode, 1)
        self.assertIn("child remains alive", result.stdout)
        self.assertIn("health check timed out", result.stderr)


    def test_strict_probe_rejects_404_and_non_retriever_200_without_waiting(self):
        for status, body, message in ((404, b'{}', 'HTTP 404'),
                                      (200, b'<html>another service</html>', 'Invalid retriever response'),
                                      (200, b'{"result": "not-a-batch"}', 'Invalid retriever response')):
            with self.subTest(status=status, body=body), local_http(status, body) as url:
                result = self.run_health(url, RETRIEVER_HEALTH_STRICT='true', RETRIEVER_HEALTH_TIMEOUT='600')
            self.assertEqual(result.returncode, 1)
            self.assertIn('endpoint is incompatible', result.stderr)
            self.assertIn(message, result.stderr)
            self.assertNotIn('retrying', result.stdout)

    def test_strict_probe_bypasses_loopback_proxy_and_accepts_retrieval_json(self):
        with local_http(200, b'{"result": [[]]}') as url:
            result = self.run_health(url, RETRIEVER_HEALTH_STRICT='true', no_proxy='', NO_PROXY='',
                                     http_proxy='http://127.0.0.1:1', HTTP_PROXY='http://127.0.0.1:1')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_strict_probe_allows_transient_503_to_wait(self):
        with local_http(503) as url:
            result = self.run_health(url, RETRIEVER_HEALTH_STRICT='true')
        self.assertEqual(result.returncode, 1)
        self.assertIn('health check timed out', result.stderr)
        self.assertIn('HTTP 503', result.stderr)
        self.assertNotIn('endpoint is incompatible', result.stderr)


class LauncherDiagnosticsTests(unittest.TestCase):
    def test_error_in_sourced_file_reports_original_file_line_and_command(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binaries = root / "bin"
            binaries.mkdir()
            sudo = binaries / "sudo"
            sudo.write_text("#!/bin/bash\nexit 0\n")
            sudo.chmod(0o755)
            init = root / "broken_conda.sh"
            init.write_text("# injected source failure\nfalse\n")
            env = {**os.environ, "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
                   "SKIP_OFS_MOUNT": "1", "DRY_RUN": "0", "DISTRIBUTED_NODE_COUNT": "1",
                   "DISTRIBUTED_NODE_RANK": "0", "RESOURCE_NUM_GPU": "8",
                   "CONDA_INIT_FILE": str(init), "RUN_LOG_DIR": str(root / "logs")}
            result = subprocess.run(["bash", str(LAUNCHER)], env=env, text=True,
                                    capture_output=True, timeout=5)
            logs = (root / "logs/launcher.log").read_text()
            self.assertEqual(result.returncode, 1)
            self.assertIn(f"[ERROR] {init}:2: exit=1", logs)
            self.assertIn("[ERROR] command: false", logs)
            self.assertIn(f"called from {LAUNCHER}:", logs)

    def test_validation_failure_has_location(self):
        env = {**os.environ, "DRY_RUN": "1", "DISTRIBUTED_NODE_COUNT": "0",
               "DISTRIBUTED_NODE_RANK": "0"}
        result = subprocess.run(["bash", str(LAUNCHER)], env=env, text=True,
                                capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 2)
        self.assertIn(f"[ERROR] {LAUNCHER}:", result.stderr)
        self.assertIn("validation: Invalid scheduler node count/rank", result.stderr)


class RetrieverStartupDiagnosticsTests(unittest.TestCase):
    def test_import_hang_prints_current_stack_before_http_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "faiss.py").write_text("import time\ntime.sleep(0.2)\n")
            (root / "torch.py").write_text("raise RuntimeError('injected import failure')\n")
            env = {**os.environ, "PYTHONPATH": str(root), "RETRIEVER_STARTUP_DIAGNOSTICS": "1",
                   "RETRIEVER_STARTUP_STACK_INTERVAL": "0.05"}
            result = subprocess.run([sys.executable, "-u", str(SERVER)], env=env,
                                    text=True, capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Process started:", result.stderr)
            self.assertIn("Loading dependency: faiss", result.stderr)
            self.assertIn(f'File "{root / "faiss.py"}", line 2', result.stderr)
            self.assertIn("injected import failure", result.stderr)

    def test_index_failure_and_successful_initialization(self):
        # Import stubs provide only the startup API; no FAISS, CUDA or model work runs.
        bootstrap = r'''
import os, runpy, sys, time, types
def module(name, **attrs):
    item = types.ModuleType(name)
    item.__dict__.update(attrs)
    sys.modules[name] = item
    return item
def read_index(path):
    if os.environ['TEST_SCENARIO'] == 'failure':
        raise RuntimeError('injected index read failure')
    return object()
class Model:
    def eval(self): return self
    def cuda(self): return self
    def half(self): return self
    @classmethod
    def from_pretrained(cls, *args, **kwargs): return cls()
class App:
    def post(self, *args, **kwargs): return lambda fn: fn
module('faiss', read_index=read_index)
module('torch', no_grad=lambda: (lambda fn: fn))
module('numpy', ndarray=object)
module('transformers', AutoConfig=Model, AutoModel=Model, AutoTokenizer=Model)
module('datasets', load_dataset=lambda *args, **kwargs: [])
module('uvicorn', run=lambda *args, **kwargs: time.sleep(0.2))
module('fastapi', FastAPI=App)
module('pydantic', BaseModel=object)
sys.argv = [os.environ['TEST_SERVER'], '--index_path', '/fixture/e5_Flat.index',
            '--corpus_path', '/fixture/wiki-18.jsonl', '--retriever_model', '/fixture/e5']
runpy.run_path(sys.argv[0], run_name='__main__')
'''
        for scenario in ("failure", "success"):
            with self.subTest(scenario=scenario):
                env = {**os.environ, "TEST_SERVER": str(SERVER), "TEST_SCENARIO": scenario,
                       "RETRIEVER_STARTUP_DIAGNOSTICS": "1", "RETRIEVER_STARTUP_STACK_INTERVAL": "0.05"}
                result = subprocess.run([sys.executable, "-u", "-c", bootstrap], env=env,
                                        text=True, capture_output=True, timeout=5)
                self.assertIn("Reading FAISS index: /fixture/e5_Flat.index", result.stderr)
                if scenario == "failure":
                    self.assertEqual(result.returncode, 1)
                    self.assertIn(f'File "{SERVER}", line ', result.stderr)
                    self.assertIn("injected index read failure", result.stderr)
                    self.assertNotIn("Corpus loaded", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Encoder and tokenizer loaded", result.stderr)
                    self.assertIn("Initialization complete; starting HTTP server", result.stderr)
                    serving_logs = result.stderr.split("Initialization complete; starting HTTP server", 1)[1]
                    self.assertNotIn("Timeout", serving_logs)


if __name__ == "__main__":
    unittest.main()
