"""CPU launcher integration tests with fake Conda/CUDA/model and real local HTTP."""

import csv
import hashlib
import json
import os
import re
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import Mock
import urllib.request

if __package__:
    from .retrieval_server import serve
else:
    from retrieval_server import serve


FAKE_RETRIEVER = r'''
import argparse, json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--port', type=int)
p.add_argument('--port-file')
args, _ = p.parse_known_args()
root = Path(args.port_file).parent
(root / 'retriever_invocation.json').write_text(json.dumps({
    'args': sys.argv[1:], 'env': os.environ['CONDA_DEFAULT_ENV'],
    'cuda': os.environ['CUDA_VISIBLE_DEVICES'], 'pid': os.getpid(),
}))
if os.environ.get('FAKE_RETRIEVER_FAIL'):
    print('fake index load failed', flush=True)
    sys.exit(9)
if os.environ.get('FAKE_RETRIEVER_HANG'):
    time.sleep(60)
class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        with (root / 'requests.jsonl').open('a') as handle:
            handle.write(json.dumps(body) + '\n')
        result = {'result': [[{'document': {'contents': 'Title\nPassage'}, 'score': 1.0}]]}
        if os.environ.get('FAKE_BAD_HEALTH'):
            result = {'result': [[]]}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())
server = HTTPServer(('127.0.0.1', args.port), Handler)
Path(args.port_file).write_text(str(server.server_port) + '\n')
server.serve_forever()
'''

FAKE_EVALUATOR = r'''
import argparse, json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path
p = argparse.ArgumentParser()
for name in ['model', 'data', 'output-dir', 'retriever-url', 'tensor-parallel-size']:
    p.add_argument('--' + name)
args, _ = p.parse_known_args()
output = Path(args.output_dir)
output.mkdir(exist_ok=False)
(output / 'invocation.json').write_text(json.dumps({
    'args': sys.argv[1:], 'env': os.environ['CONDA_DEFAULT_ENV'],
    'cuda': os.environ['CUDA_VISIBLE_DEVICES'], 'pid': os.getpid(),
}))
request = urllib.request.Request(args.retriever_url,
    data=json.dumps({'queries': ['evaluation'], 'topk': 3, 'return_scores': True}).encode(),
    headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(request, timeout=2) as response:
    assert json.load(response)['result'][0][0]['document']['contents']
if os.environ.get('FAKE_EVAL_WAIT'):
    # A vLLM-like worker: inherits the group; parent reaps it on cancellation.
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    (output / 'child.pid').write_text(str(child.pid))
    def stop(sig, frame):
        child.wait(timeout=5)
        sys.exit(128 + sig)
    signal.signal(signal.SIGTERM, stop)
    (output / 'ready').touch()
    time.sleep(60)
(output / 'metrics.json').write_text(json.dumps({'fake': True, 'model': args.model}))
sys.exit(int(os.environ.get('FAKE_EVAL_EXIT', '0')))
'''


class ClusterLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='search r1 cluster ')
        self.root = Path(self.temp.name)
        self.package = self.root / 'standalone folder'
        self.package.mkdir()
        model = self.root / 'my model'
        model.mkdir()
        (model / 'config.json').write_text(json.dumps({'num_attention_heads': 32}))
        source = Path(__file__).with_name('eval_cluster.sh').read_text()
        source = source.replace('MODEL_PATH_IN_SCRIPT=""', 'MODEL_PATH_IN_SCRIPT=' + shlex.quote(str(model)), 1)
        self.script = self.package / 'eval_cluster.sh'
        self.script.write_text(source)
        (self.package / 'retrieval_server.py').write_text(FAKE_RETRIEVER)
        (self.package / 'evaluate.py').write_text(FAKE_EVALUATOR)
        modules = self.root / 'fake modules'
        modules.mkdir()
        for name in ['vllm', 'transformers', 'pyarrow', 'requests', 'datasets', 'fastapi', 'uvicorn', 'numpy', 'tqdm']:
            (modules / (name + '.py')).touch()
        (modules / 'torch.py').write_text('import types\ncuda = types.SimpleNamespace(device_count=lambda: 2)\n')
        (modules / 'faiss.py').write_text('GpuMultipleClonerOptions = object\nindex_cpu_to_all_gpus = None\n')
        binary = self.root / 'bin'
        binary.mkdir()
        (binary / 'python').symlink_to(sys.executable)
        # Mount setup is part of server entry points; never run real sudo here.
        fake_sudo = binary / 'sudo'
        fake_sudo.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$FAKE_SUDO_LOG"\n')
        fake_sudo.chmod(0o755)
        init = self.root / 'conda init.sh'
        init.write_text('''
export CUDA_VISIBLE_DEVICES=99
conda() {
    [[ "$1" == activate ]] || return 2
    export CONDA_DEFAULT_ENV="$2"
    export PATH="$FAKE_BIN:$PATH"
    export CUDA_VISIBLE_DEVICES=98
}
''')
        data = self.root / 'data.jsonl'
        data.write_text('{}\n')
        index = self.root / 'e5.index'
        index.touch()
        corpus = self.root / 'corpus.jsonl'
        corpus.touch()
        ret_model = self.root / 'e5 model'
        ret_model.mkdir()
        self.output = self.root / 'results'
        self.env = {key: value for key, value in os.environ.items() if not key.startswith((
            'RETRIEVER_', 'EVAL_', 'CONDA_', 'FAKE_', 'VLLM_', 'TOKENIZER_', 'SEARCH_R1_',
        ))}
        self.env.update({
            'FAKE_BIN': str(binary), 'PYTHONPATH': str(modules),
            'PATH': str(binary) + os.pathsep + os.environ['PATH'],
            'FAKE_SUDO_LOG': str(self.root / 'sudo.log'),
            'CONDA_INIT_SCRIPT': str(init), 'CUDA_VISIBLE_DEVICES': '3,5',
            'VAL_FILE': str(data), 'RETRIEVER_INDEX_FILE': str(index),
            'RETRIEVER_CORPUS_FILE': str(corpus), 'RETRIEVER_MODEL_PATH': str(ret_model),
            'OUTPUT_ROOT': str(self.output), 'TP_SIZE': 'auto', 'BATCH_SIZE': '128',
            'RETRIEVER_STARTUP_TIMEOUT': '10', 'RETRIEVER_USE_FAISS_GPU': 'true',
        })
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        self.temp.cleanup()

    def start(self):
        handle = (self.root / 'console.log').open('w')
        try:
            process = subprocess.Popen(['bash', str(self.script)], env=self.env, stdout=handle, stderr=subprocess.STDOUT)
        finally:
            handle.close()
        self.processes.append(process)
        return process

    def finish(self, process):
        result = process.wait(timeout=35)
        console = (self.root / 'console.log').read_text()
        runs = list(self.output.iterdir()) if self.output.exists() else []
        return result, console, runs[0] if runs else None

    def assert_stopped(self, run):
        for name in ['retriever.pid', 'eval.pid', 'evaluation/child.pid']:
            path = run / name
            if path.exists():
                pid = int(path.read_text())
                with self.assertRaises(ProcessLookupError, msg=f'{name}: PID {pid} leaked'):
                    os.kill(pid, 0)

    def test_no_arguments_automatic_retriever_and_scheduler_mask(self):
        # An unrelated bound socket must survive launcher cleanup.
        with socket.socket() as unrelated:
            unrelated.bind(('127.0.0.1', 0))
            unrelated.listen()
            result, console, run = self.finish(self.start())
            self.assertEqual(result, 0, console)
            self.assertGreater(unrelated.fileno(), -1)
        ret = json.loads((run / 'retriever_invocation.json').read_text())
        evaluation = json.loads((run / 'evaluation/invocation.json').read_text())
        self.assertEqual((ret['env'], evaluation['env']), ('retriever', 'ago'))
        self.assertEqual((ret['cuda'], evaluation['cuda']), ('3,5', '3,5'))
        self.assertEqual(evaluation['args'][evaluation['args'].index('--tensor-parallel-size') + 1], '2')
        self.assertIn('--faiss-gpu', ret['args'])
        self.assertEqual(ret['args'][ret['args'].index('--port') + 1], '0')
        queries = [json.loads(line)['queries'][0] for line in (run / 'requests.jsonl').read_text().splitlines()]
        self.assertEqual(queries, ['health check', 'evaluation'])
        self.assertIn('stage=completed', (run / 'job_status.txt').read_text())
        for name in ['launcher.log', 'eval.log', 'retriever.log', 'command.sh']:
            self.assertTrue((run / name).exists(), name)
        self.assert_stopped(run)

    def test_model_failure_propagates_and_stops_retriever(self):
        self.env['FAKE_EVAL_EXIT'] = '7'
        result, console, run = self.finish(self.start())
        self.assertEqual(result, 7, console)
        self.assertIn('exit_code=7', (run / 'job_status.txt').read_text())
        self.assert_stopped(run)

    def test_retriever_failure_stops_before_model_load(self):
        self.env['FAKE_RETRIEVER_FAIL'] = '1'
        result, console, run = self.finish(self.start())
        self.assertNotEqual(result, 0)
        self.assertIn('fake index load failed', console)
        self.assertFalse((run / 'evaluation').exists())
        self.assert_stopped(run)

    def test_invalid_health_response_is_not_ready(self):
        self.env.update(FAKE_BAD_HEALTH='1', RETRIEVER_STARTUP_TIMEOUT='2')
        result, console, run = self.finish(self.start())
        self.assertNotEqual(result, 0)
        self.assertIn('超时', console)
        self.assertFalse((run / 'evaluation').exists())
        self.assert_stopped(run)

    def test_loading_timeout_cleans_process(self):
        self.env.update(FAKE_RETRIEVER_HANG='1', RETRIEVER_STARTUP_TIMEOUT='2')
        result, console, run = self.finish(self.start())
        self.assertNotEqual(result, 0)
        self.assertIn('超时', console)
        self.assertFalse((run / 'evaluation').exists())
        self.assert_stopped(run)

    def test_sigterm_stops_model_workers_and_retriever(self):
        self.env['FAKE_EVAL_WAIT'] = '1'
        process = self.start()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and process.poll() is None:
            if list(self.output.glob('*/evaluation/ready')):
                break
            time.sleep(0.05)
        else:
            self.fail('Fake model did not start: ' + (self.root / 'console.log').read_text())
        process.send_signal(signal.SIGTERM)
        result, console, run = self.finish(process)
        self.assertEqual(result, 143, console)
        self.assert_stopped(run)

    def test_missing_model_is_actionable_and_starts_nothing(self):
        self.script.write_text(Path(__file__).with_name('eval_cluster.sh').read_text())
        result, console, run = self.finish(self.start())
        self.assertNotEqual(result, 0)
        self.assertIn('MODEL_PATH_IN_SCRIPT', console)
        self.assertIsNone(run)

    def configure_two_models(self):
        source = Path(__file__).with_name('eval_two_models.sh').read_text()
        originals = [
            '/nfs/dataset-ofs-llm-ssd/user/luoqinwen/models/search-R1',
            '/nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/ago-qwen2.5-7b/model',
        ]
        self.batch_models = []
        for index, original in enumerate(originals):
            model = self.root / f'batch model {index}'
            model.mkdir()
            (model / 'config.json').write_text(json.dumps({'num_attention_heads': 32}))
            self.batch_models.append(str(model))
            self.assertIn(original, source)
            source = source.replace(original, str(model))
        # Leave the single-model entry's editable path empty: only child-scoped
        # overrides may select a model in this workflow.
        self.script.write_text(Path(__file__).with_name('eval_cluster.sh').read_text())
        self.script = self.package / 'eval_two_models.sh'
        self.script.write_text(source)
        # The next retriever must not start while previous GPU processes live.
        no_overlap = '''
if root.name == 'ago-qwen2.5-7b':
    previous = root.parent / 'search-R1'
    assert (previous / 'job_status.txt').exists(), 'Previous cleanup did not finish'
    for name in ['retriever.pid', 'eval.pid']:
        try:
            os.kill(int((previous / name).read_text()), 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError('Previous process is still running: ' + name)
'''
        retriever = FAKE_RETRIEVER.replace('root = Path(args.port_file).parent', 'root = Path(args.port_file).parent\n' + no_overlap)
        (self.package / 'retrieval_server.py').write_text(retriever)

    @staticmethod
    def summary_rows(run):
        with (run / 'summary.tsv').open() as handle:
            return list(csv.DictReader(handle, delimiter='\t'))

    def test_two_models_run_sequentially_with_distinct_results(self):
        self.configure_two_models()
        result, console, run = self.finish(self.start())
        self.assertEqual(result, 0, console)
        rows = self.summary_rows(run)
        self.assertEqual([row['model'] for row in rows], ['search-R1', 'ago-qwen2.5-7b'])
        self.assertEqual([row['status'] for row in rows], ['completed', 'completed'])
        for row, model in zip(rows, self.batch_models):
            name = row['model']
            metrics = json.loads((run / f'{name}.metrics.json').read_text())
            self.assertEqual(metrics['model'], model)
            self.assertTrue((run / f'{name}.log').is_file())
            self.assertEqual(row['exit_code'], '0')
            self.assertEqual(row['model_path'], model)
            self.assertEqual(row['metrics_file'], str(run / f'{name}.metrics.json'))
            self.assertEqual(row['run_dir'], str(run / name))
            self.assert_stopped(run / name)

    def test_two_models_continue_after_first_failure(self):
        self.configure_two_models()
        source = FAKE_EVALUATOR.replace(
            "sys.exit(int(os.environ.get('FAKE_EVAL_EXIT', '0')))",
            "sys.exit(7 if Path(args.model).name == 'batch model 0' else 0)",
        )
        (self.package / 'evaluate.py').write_text(source)
        result, console, run = self.finish(self.start())
        self.assertEqual(result, 7, console)
        rows = self.summary_rows(run)
        self.assertEqual([row['status'] for row in rows], ['failed', 'completed'])
        self.assertEqual([row['exit_code'] for row in rows], ['7', '0'])
        self.assertEqual(rows[0]['metrics_file'], '')
        self.assertFalse((run / 'search-R1.metrics.json').exists())
        self.assertTrue((run / 'ago-qwen2.5-7b.metrics.json').exists())
        self.assert_stopped(run / 'search-R1')
        self.assert_stopped(run / 'ago-qwen2.5-7b')

    def test_two_models_cancellation_cleans_current_and_skips_next(self):
        self.configure_two_models()
        self.env['FAKE_EVAL_WAIT'] = '1'
        process = self.start()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and process.poll() is None:
            if list(self.output.glob('*/search-R1/evaluation/ready')):
                break
            time.sleep(0.05)
        else:
            self.fail('First model did not start: ' + (self.root / 'console.log').read_text())
        process.send_signal(signal.SIGTERM)
        result, console, run = self.finish(process)
        self.assertEqual(result, 143, console)
        rows = self.summary_rows(run)
        self.assertEqual([row['status'] for row in rows], ['interrupted', 'pending'])
        self.assertFalse((run / 'ago-qwen2.5-7b').exists())
        self.assert_stopped(run / 'search-R1')

    def test_explicit_run_directory_never_overwrites_existing_output(self):
        existing = self.root / 'existing run'
        existing.mkdir()
        (existing / 'metrics.json').write_text('preserve me')
        self.env['SEARCH_R1_RUN_DIR'] = str(existing)
        result, console, _ = self.finish(self.start())
        self.assertNotEqual(result, 0, console)
        self.assertEqual((existing / 'metrics.json').read_text(), 'preserve me')
        self.assertFalse((existing / 'retriever.pid').exists())

    def configure_search_r1_only(self):
        source = Path(__file__).with_name('eval_search_r1.sh').read_text()
        pinned = re.search(r'# BEGIN PINNED MODEL HASHES\nexpected = (.*?)\n# END PINNED MODEL HASHES', source, re.S)
        self.assertIsNotNone(pinned)
        original_hashes = json.loads(pinned.group(1))
        self.assertEqual(len(original_hashes), 7)
        self.fixture_model = self.root / 'my model'
        fixtures = {}
        for name in original_hashes:
            content = ('fixture weights for ' + name).encode()
            (self.fixture_model / name).write_bytes(content)
            fixtures[name] = hashlib.sha256(content).hexdigest()
        source = source.replace(pinned.group(0), '# BEGIN PINNED MODEL HASHES\nexpected = ' + json.dumps(fixtures) + '\n# END PINNED MODEL HASHES', 1)
        model_line = 'MODEL_PATH_IN_SCRIPT="/nfs/dataset-ofs-llm-ssd/user/luoqinwen/models/search-R1"'
        self.assertIn(model_line, source)
        source = source.replace(model_line, 'MODEL_PATH_IN_SCRIPT=' + shlex.quote(str(self.fixture_model)), 1)
        self.script = self.package / 'eval_search_r1.sh'
        self.script.write_text(source)

    def test_search_r1_only_checks_weights_and_writes_named_metrics(self):
        self.configure_search_r1_only()
        self.env['SEARCH_R1_MODEL_PATH'] = '/an/old/model/that/must/not/be/used'
        result, console, run = self.finish(self.start())
        self.assertEqual(result, 0, console)
        report = json.loads((run / 'model_integrity.json').read_text())
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(len(report['files']), 7)
        self.assertTrue(all(item['match'] for item in report['files']))
        metrics = json.loads((run / 'search-R1.metrics.json').read_text())
        self.assertEqual(metrics['model'], str(self.fixture_model))
        self.assertEqual((run / 'search-R1.metrics.json').read_bytes(), (run / 'evaluation/metrics.json').read_bytes())
        self.assertEqual(len(list(run.rglob('invocation.json'))), 1)
        self.assertEqual((self.root / 'sudo.log').read_text().splitlines(), [
            'ln -sT /nfs/dataset-ofs-llm-ssd /nfs/ofs-llm-ssd',
            'ln -sT /nfs/dataset-ofs-llab-hdd /nfs/ofs-llab-hdd',
        ])
        self.assert_stopped(run)

    def test_search_r1_only_rejects_changed_weight_before_retriever_or_model(self):
        self.configure_search_r1_only()
        path = self.fixture_model / 'model-00003-of-00007.safetensors'
        content = bytearray(path.read_bytes())
        content[-1] ^= 1
        path.write_bytes(content)
        result, console, run = self.finish(self.start())
        self.assertNotEqual(result, 0)
        report = json.loads((run / 'model_integrity.json').read_text())
        self.assertEqual(report['status'], 'failed')
        self.assertEqual([item['file'] for item in report['files'] if not item['match']], [path.name])
        self.assertIn('stage=model_integrity', (run / 'job_status.txt').read_text())
        self.assertFalse((run / 'retriever.pid').exists())
        self.assertFalse((run / 'evaluation').exists())
        self.assertFalse((run / 'search-R1.metrics.json').exists())


class BoundPortTests(unittest.TestCase):
    def test_automatic_port_is_held_until_server_uses_it(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        received = {}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'ready')

            def log_message(self, *args):
                pass

        class FakeServer:
            def __init__(self, config):
                pass

            def run(self, sockets):
                sock = sockets[0]
                received['port'] = sock.getsockname()[1]
                with socket.socket() as competitor:
                    try:
                        competitor.bind(sock.getsockname())
                    except OSError:
                        received['held'] = True
                server = HTTPServer(sock.getsockname(), Handler, bind_and_activate=False)
                server.socket.close()
                server.socket = sock
                server.server_activate()
                server.timeout = 5
                server.handle_request()

        upstream = types.SimpleNamespace(app=object(), uvicorn=types.SimpleNamespace(
            Config=lambda *args, **kwargs: kwargs, Server=FakeServer,
        ))
        with tempfile.TemporaryDirectory() as directory:
            port_file = Path(directory) / 'port'
            worker = threading.Thread(target=serve, args=(upstream, '127.0.0.1', 0, port_file), daemon=True)
            worker.start()
            deadline = time.monotonic() + 5
            while not port_file.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            port = int(port_file.read_text())
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=5) as response:
                self.assertEqual(response.read(), b'ready')
            worker.join(timeout=6)
            self.assertFalse(worker.is_alive())
            self.assertEqual(port, received['port'])
            self.assertTrue(received['held'])

    def test_manual_launcher_keeps_existing_api(self):
        upstream = types.SimpleNamespace(app=object(), uvicorn=types.SimpleNamespace(run=Mock()))
        serve(upstream, '127.0.0.1', 28711)
        upstream.uvicorn.run.assert_called_once_with(upstream.app, host='127.0.0.1', port=28711)


if __name__ == '__main__':
    unittest.main()
