"""Real HTTP/launcher checks; the retriever model and GPU evaluation are stubbed."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

from test_retriever_diagnostics import local_http

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def launch_environment(port, **overrides):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        binary = root / 'bin'
        binary.mkdir()
        capture = root / 'eval.json'
        child_trace = root / 'retriever.json'
        # Run the real stdlib health/port checks, intercept only the GPU task.
        (binary / 'python3').write_text(f'#!{sys.executable}\n' + '''
import json, os, sys
from pathlib import Path
if sys.argv[1:3] == ['-m', 'val_only.main_solver_val']:
    Path(os.environ['TEST_EVAL_CAPTURE']).write_text(json.dumps({'args': sys.argv[1:], 'no_proxy': os.environ.get('no_proxy', '')}))
    sys.exit(0)
os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
''')
        (binary / 'python').write_text(f'#!{sys.executable}\n' + '''
from http.server import BaseHTTPRequestHandler, HTTPServer
import json, os, sys
from pathlib import Path
if os.environ.get('TEST_CHILD_FAILURE') == 'true':
    print('Traceback: injected retriever index-loading failure', flush=True)
    sys.exit(23)
port = int(sys.argv[sys.argv.index('--port') + 1])
batch_size = int(sys.argv[sys.argv.index('--retrieval-batch-size') + 1])
class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert body == {'queries': ['health check'], 'topk': 1, 'return_scores': True}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"result": [[]]}')
    def log_message(self, *args): pass
server = HTTPServer(('127.0.0.1', port), Handler)
Path(os.environ['TEST_CHILD_TRACE']).write_text(json.dumps({'pid': os.getpid(), 'port': port, 'batch_size': batch_size}))
server.serve_forever()
''')
        for command in binary.iterdir():
            command.chmod(0o755)
        model, val = root / 'model', root / 'val.parquet'
        model.mkdir()
        val.touch()
        init = root / 'conda.sh'
        init.write_text('conda() { export CONDA_DEFAULT_ENV="$2"; }\n')
        env = {key: value for key, value in os.environ.items()
               if key not in {'RETRIEVER_URL', 'RETRIEVER_PID', 'RETRIEVER_LOG_FILE',
                              'RETRIEVER_HEALTH_STRICT', 'RETRIEVER_BATCH_SIZE'}}
        env.update(PATH=str(binary) + os.pathsep + os.environ['PATH'], DRY_RUN='true',
                   TEST_EVAL_CAPTURE=str(capture), TEST_CHILD_TRACE=str(child_trace),
                   CONDA_INIT_SCRIPT=str(init), TEST_LOG_DIR=str(root / 'logs'),
                   CUDA_VISIBLE_DEVICES='0,1,2,3', TRAINER_N_GPUS_PER_NODE='4',
                   START_RETRIEVER='true', RETRIEVER_PORT=str(port), RETRIEVER_AUTO_PORT='true',
                   RETRIEVER_HEALTH_REQUEST_TIMEOUT='1', RETRIEVER_HEALTH_INTERVAL='0.05',
                   RETRIEVER_HEALTH_TIMEOUT='5', KEEP_RETRIEVER_AFTER_RUN='false')
        env.update(overrides)
        def run():
            return subprocess.run(['/bin/bash', str(ROOT / 'val_only/validate_solver_only.sh'), str(model), str(val)],
                                  cwd=ROOT, env=env, capture_output=True, text=True, timeout=15)
        try:
            yield run, capture, child_trace, root
        finally:
            if child_trace.exists():
                # Only the fixture-owned fake retriever can appear in this file.
                try:
                    os.kill(json.loads(child_trace.read_text())['pid'], signal.SIGTERM)
                except ProcessLookupError:
                    pass


class ValRetrieverStartupTests(unittest.TestCase):
    def test_404_port_is_replaced_and_selected_url_reaches_evaluation(self):
        with local_http(404) as wrong_url:
            port = int(wrong_url.split(':')[2].split('/')[0])
            with launch_environment(port) as (run, capture, child_trace, root):
                result = run()
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                child = json.loads(child_trace.read_text())
                self.assertNotEqual(child['port'], port)
                self.assertEqual(child['batch_size'], 512)
                args = json.loads(capture.read_text())['args']
                self.assertIn(f'retriever.url=http://127.0.0.1:{child["port"]}/retrieve', args)
                self.assertIn(f'Switching retriever port {port} -> {child["port"]}', result.stdout)
                self.assertTrue((root / 'logs/retriever.log').is_file())
                with self.assertRaises(ProcessLookupError):
                    os.kill(child['pid'], 0)
                # The incompatible service still runs; the launcher did not kill it.
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                        urllib.request.Request(wrong_url, data=b'{}'), timeout=1)
                self.assertEqual(error.exception.code, 404)

    def test_new_retriever_accepts_evaluation_batch_size_override(self):
        with socket.socket() as reserved:
            reserved.bind(('127.0.0.1', 0))
            port = reserved.getsockname()[1]
        with launch_environment(port, RETRIEVER_BATCH_SIZE='256') as (run, _, child_trace, _):
            result = run()
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertEqual(json.loads(child_trace.read_text())['batch_size'], 256)

    def test_healthy_service_is_reused_without_starting_or_stopping_it(self):
        with local_http(200, b'{"result": [[]]}') as url:
            port = int(url.split(':')[2].split('/')[0])
            with launch_environment(port) as (run, capture, child_trace, _):
                result = run()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(child_trace.exists())
                saved = json.loads(capture.read_text())
                self.assertIn('retriever.url=' + url, saved['args'])
                self.assertIn('127.0.0.1', saved['no_proxy'].split(','))
                self.assertIn('Reusing verified retriever', result.stdout)

    def test_explicit_url_and_disabled_auto_port_fail_without_rewriting_endpoint(self):
        with local_http(404) as url:
            port = int(url.split(':')[2].split('/')[0])
            for overrides in ({'RETRIEVER_URL': url}, {'RETRIEVER_AUTO_PORT': 'false'}):
                with self.subTest(overrides=overrides), launch_environment(port, **overrides) as (run, capture, child_trace, _):
                    result = run()
                    self.assertEqual(result.returncode, 1)
                    self.assertFalse(capture.exists())
                    self.assertFalse(child_trace.exists())
                    self.assertIn('HTTP 404', result.stderr)
                    self.assertNotIn('retrying', result.stdout)

    def test_new_retriever_failure_is_reported_before_gpu_evaluation(self):
        with socket.socket() as reserved:
            reserved.bind(('127.0.0.1', 0))
            port = reserved.getsockname()[1]
        with launch_environment(port, TEST_CHILD_FAILURE='true', RETRIEVER_HEALTH_TIMEOUT='600') as (run, capture, _, root):
            result = run()
            self.assertEqual(result.returncode, 23, result.stderr + result.stdout)
            self.assertFalse(capture.exists())
            self.assertIn('exited before becoming healthy', result.stderr)
            self.assertIn('injected retriever index-loading failure', result.stderr)
            self.assertIn('injected retriever index-loading failure', (root / 'logs/retriever.log').read_text())


if __name__ == '__main__':
    unittest.main()
