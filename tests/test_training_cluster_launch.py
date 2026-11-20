"""Exercise both original-style head/worker branches using command substitutes.

No Ray cluster, retriever, model or optimizer is started by these checks.
"""

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    (ROOT, "llama3-8b-to-qwen25-7b-base.sh", 30271, False),
    (ROOT.with_name("AGS1024_answer_retrieval"), "7B-answer-retrieval.sh", 30563, True),
)


class DistributedLaunchTests(unittest.TestCase):
    def test_platform_two_node_dry_runs_select_head_and_worker(self):
        for project, name, port, direct in SCRIPTS:
            for gpus in (4, 8):
                for rank in (0, 1):
                    with self.subTest(script=name, gpus=gpus, rank=rank):
                        env = {**os.environ, "DRY_RUN": "1", "RESOURCE_NUM_GPU": str(gpus),
                               "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(gpus))),
                               "DISTRIBUTED_NODE_COUNT": "2", "DISTRIBUTED_NODE_RANK": str(rank),
                               "DISTRIBUTED_MASTER_HOSTS": "10.0.0.1"}
                        result = subprocess.run(["bash", str(project / "scripts" / name)],
                                                cwd="/tmp", env=env, text=True, capture_output=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertNotIn("server_tasks.ray_entry", result.stdout)
                        if rank == 0:
                            self.assertIn(f"ray start --head --port={port}", result.stdout)
                            self.assertIn("trainer.nnodes=2", result.stdout)
                            self.assertIn(f"trainer.n_gpus_per_node={gpus}", result.stdout)
                            retriever_url = "http://10.0.0.1:30517/retrieve" if direct else "http://127.0.0.1:8313/retrieve"
                            self.assertIn(f"retriever.url={retriever_url}", result.stdout)
                            self.assertEqual("context_mode=answer_retrieval" in result.stdout, direct)
                        else:
                            self.assertIn(f"ray start --address=10.0.0.1:{port}", result.stdout)
                            self.assertNotIn("ray job submit", result.stdout)

    def test_real_shell_control_flow_submits_training_only_on_head(self):
        for project, name, port, direct in SCRIPTS:
            for rank, listening in ((0, False), (0, True), (1, False)):
                with self.subTest(script=name, rank=rank, listening=listening), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    scripts = root / "scripts"
                    scripts.mkdir()
                    shutil.copy2(project / "scripts" / name, scripts / name)
                    shutil.copy2(project / "scripts/retriever_health.sh", scripts / "retriever_health.sh")
                    for folder in ("data", "proposer", "solver", "bin"):
                        (root / folder).mkdir()
                    for data in ("train.parquet", "nq_test.parquet", "train.json"):
                        (root / "data" / data).touch()
                    init = root / "conda.sh"
                    init.write_text('conda() { if [ "$1" = activate ]; then export CONDA_DEFAULT_ENV="$2"; fi; return 0; }\n')
                    trace = root / "ray_calls.jsonl"
                    ray = root / "bin/ray"
                    ray.write_text(f"#!{sys.executable}\n" +
                        "import json, os, sys\n"
                        "with open(os.environ['TEST_RAY_TRACE'], 'a') as stream:\n"
                        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                        "if sys.argv[1:3] == ['list', 'nodes']:\n"
                        "    print('ALIVE\\nALIVE')\n")
                    ray.chmod(0o755)
                    retriever_trace = root / "retriever.json"
                    curl_trace = root / "curl.jsonl"
                    python = root / "bin/python"
                    python.write_text(f"#!{sys.executable}\n" +
                        "import json, os, sys\n"
                        "print('retriever stdout', flush=True)\n"
                        "print('retriever stderr', file=sys.stderr, flush=True)\n"
                        "with open(os.environ['TEST_RETRIEVER_TRACE'], 'w') as stream:\n"
                        "    json.dump({'argv': sys.argv[1:], 'gpus': os.environ.get('CUDA_VISIBLE_DEVICES'),\n"
                        "               'conda': os.environ.get('CONDA_DEFAULT_ENV')}, stream)\n")
                    python.chmod(0o755)
                    curl = root / "bin/curl"
                    curl.write_text(f"#!{sys.executable}\n" +
                        "import json, os, sys, time\n"
                        "if os.environ['TEST_WAIT_RETRIEVER'] == '1':\n"
                        "    deadline = time.monotonic() + 2\n"
                        "    while not os.path.exists(os.environ['TEST_RETRIEVER_TRACE']):\n"
                        "        if time.monotonic() >= deadline: sys.exit(1)\n"
                        "        time.sleep(0.01)\n"
                        "with open(os.environ['TEST_CURL_TRACE'], 'a') as stream:\n"
                        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n")
                    curl.chmod(0o755)
                    ss = root / "bin/ss"
                    ss.write_text('#!/bin/bash\nif [ "$TEST_RETRIEVER_LISTENING" = 1 ]; then\n'
                                  '    echo "LISTEN 0 128 0.0.0.0:8313 0.0.0.0:*"\nfi\n')
                    ss.chmod(0o755)
                    pgrep = root / "bin/pgrep"
                    pgrep.write_text("#!/bin/bash\nexit 1\n")
                    pgrep.chmod(0o755)
                    for command in ("python3", "swanlab", "pip", "sleep", "sudo"):
                        stub = root / "bin" / command
                        stub.write_text("#!/bin/bash\nexit 0\n")
                        stub.chmod(0o755)
                    env = {**os.environ, "PATH": str(root / "bin") + os.pathsep + os.environ["PATH"],
                           "TEST_RAY_TRACE": str(trace), "DRY_RUN": "false", "SKIP_OFS_MOUNT": "1",
                           "TEST_RETRIEVER_TRACE": str(retriever_trace), "TEST_CURL_TRACE": str(curl_trace),
                           "TEST_RETRIEVER_LISTENING": str(int(listening)),
                           "TEST_WAIT_RETRIEVER": str(int(not direct and rank == 0 and not listening)),
                           "CONDA_INIT_FILE": str(init),
                           "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7" if direct else "4,5,6,7",
                           "RESOURCE_NUM_GPU": "8", "DISTRIBUTED_NODE_COUNT": "2",
                           "DISTRIBUTED_NODE_RANK": str(rank), "DISTRIBUTED_MASTER_HOSTS": "10.0.0.1",
                           "DATA_DIR": str(root / "data"), "PROPOSER_BASE_MODEL": str(root / "proposer"),
                           "SOLVER_BASE_MODEL": str(root / "solver"), "CHECKPOINT_DIR": str(root / "checkpoints"),
                           "RUN_LOG_DIR": str(root / "logs"), "INSTALL_FLASH_ATTN": "0"}
                    result = subprocess.run(["bash", str(scripts / name)], cwd="/tmp", env=env,
                                            text=True, capture_output=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    calls = [json.loads(line) for line in trace.read_text().splitlines()]
                    self.assertEqual(calls[0], ["stop"])
                    submissions = [call for call in calls if call[:2] == ["job", "submit"]]
                    if rank == 0:
                        self.assertIn("--head", calls[1])
                        self.assertIn(f"--port={port}", calls[1])
                        self.assertIn(["list", "nodes"], calls)
                        self.assertEqual(len(submissions), 1)
                        self.assertIn("main_ago", submissions[0])
                        self.assertIn("trainer.nnodes=2", submissions[0])
                        self.assertIn("trainer.solver_audit.save_freq=1", submissions[0])
                        self.assertEqual("proposer_multihop.context_mode=answer_retrieval" in submissions[0], direct)
                        if not direct:
                            health_calls = [json.loads(line) for line in curl_trace.read_text().splitlines()]
                            self.assertEqual(len(health_calls), 1)
                            self.assertEqual(health_calls[0][-1], "http://127.0.0.1:8313/retrieve")
                            if listening:
                                self.assertFalse(retriever_trace.exists())
                                self.assertIn("already listening, skip starting retriever", result.stdout)
                            else:
                                retrieval = json.loads(retriever_trace.read_text())
                                self.assertEqual(retrieval["conda"], "retriever")
                                self.assertEqual(retrieval["gpus"], "0,1,2,3,4,5,6,7")
                                self.assertEqual(retrieval["argv"], [
                                    "tools/search/retrieval_server.py",
                                    "--index_path", "/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/scripts/peterjin/debug_cache/e5_Flat.index",
                                    "--corpus_path", "/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/scripts/peterjin/debug_cache/wiki-18.jsonl",
                                    "--topk", "3", "--retriever_name", "e5",
                                    "--retriever_model", "/nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/models/retriever/intfloat/e5-base-v2",
                                    "--host", "0.0.0.0", "--port", "8313", "--faiss_gpu",
                                ])
                                self.assertEqual((root / "logs/retriever.log").read_text(),
                                                 "retriever stdout\nretriever stderr\n")
                                self.assertNotIn("retriever stdout", result.stdout)
                    else:
                        self.assertEqual(calls[1], ["start", f"--address=10.0.0.1:{port}"])
                        self.assertFalse(submissions)
                        self.assertFalse(retriever_trace.exists())
                        self.assertFalse(curl_trace.exists())


class OriginalValidationEntryTests(unittest.TestCase):
    def test_validation_keeps_original_python_entrypoint_and_exports_its_port(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for folder in ("val_only", "scripts", "bin", "model"):
                (root / folder).mkdir()
            entry = root / "val_only/validate_solver_only.sh"
            shutil.copy2(ROOT / "val_only/validate_solver_only.sh", entry)
            shutil.copy2(ROOT / "scripts/retriever_health.sh", root / "scripts/retriever_health.sh")
            data = root / "test.parquet"
            data.touch()
            init = root / "conda.sh"
            init.write_text("conda() { return 0; }\n")
            trace = root / "python.json"
            python = root / "bin/python3"
            python.write_text(f"#!{sys.executable}\n" +
                "import json, os, sys\n"
                "with open(os.environ['TEST_PYTHON_TRACE'], 'w') as stream:\n"
                "    json.dump({'argv': sys.argv[1:], 'port': os.environ.get('RAY_DASHBOARD_PORT')}, stream)\n")
            python.chmod(0o755)
            sudo = root / "bin/sudo"
            sudo.write_text("#!/bin/bash\nexit 0\n")
            sudo.chmod(0o755)
            env = {**os.environ, "PATH": str(root / "bin") + os.pathsep + os.environ["PATH"],
                   "TEST_PYTHON_TRACE": str(trace), "CONDA_INIT_SCRIPT": str(init),
                   "START_RETRIEVER": "false", "INSTALL_FLASH_ATTN": "false", "SKIP_OFS_MOUNT": "1",
                   "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "RAY_DASHBOARD_PORT": "28927",
                   "SOLVER_TOKENIZER_PATH": str(root / "model"), "TEST_LOG_DIR": str(root / "logs")}
            result = subprocess.run(["bash", str(entry), str(root / "model"), str(data)],
                                    cwd="/tmp", env=env, text=True, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            call = json.loads(trace.read_text())
            self.assertEqual(call["argv"][:2], ["-m", "val_only.main_solver_val"])
            self.assertEqual(call["port"], "28927")
            self.assertIn("trainer.nnodes=1", call["argv"])

    def test_original_validation_initializes_requested_ray_port(self):
        from omegaconf import OmegaConf
        import tempfile as tempfile_module
        source = ROOT / "val_only/main_solver_val.py"
        tree = ast.parse(source.read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        main.decorator_list = []
        ray = SimpleNamespace(is_initialized=lambda: False, init=Mock(), get=Mock())
        runner = SimpleNamespace(run=SimpleNamespace(remote=Mock(return_value="validation-ref")))
        namespace = {"os": os, "tempfile": tempfile_module, "OmegaConf": OmegaConf, "ray": ray,
                     "get_ppo_ray_runtime_env": lambda: {}, "is_cuda_available": False,
                     "SolverOnlyTaskRunner": SimpleNamespace(remote=lambda: runner)}
        exec(compile(ast.Module(body=[main], type_ignores=[]), str(source), "exec"), namespace)
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"RAY_DASHBOARD_PORT": "29153", "RAY_TMP_ROOT": temporary}):
            namespace["main"](OmegaConf.create({"trainer": {}, "ray_init": {"num_cpus": 4}}))
            kwargs = ray.init.call_args.kwargs
            self.assertEqual(kwargs["dashboard_port"], 29153)
            self.assertEqual(kwargs["num_cpus"], 4)
            self.assertEqual(kwargs["address"], "local")
            self.assertTrue(Path(kwargs["_temp_dir"]).is_dir())
            ray.get.assert_called_once_with("validation-ref")


if __name__ == "__main__":
    unittest.main()
