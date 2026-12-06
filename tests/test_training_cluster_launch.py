"""Launcher contracts and a two-rank CPU exercise with subprocess substitutes for Ray/GPU jobs."""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ["bash", str(ROOT / "scripts/train.sh")]
EVAL = ["bash", str(ROOT / "eval_model/validate_solver_only.sh")]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class LaunchTests(unittest.TestCase):
    def test_dry_runs_for_local_and_cluster(self):
        for script, module in [(TRAIN, "main_ago"), (EVAL + ["/models/solver", "/data/val"], "eval_model.main_solver_val")]:
            for count, rank in [(1, 0), (2, 0), (2, 1)]:
                with self.subTest(module=module, count=count, rank=rank):
                    env = dict(os.environ, DRY_RUN="1", VAL_FILE="/data/held-out.parquet",
                               CUDA_VISIBLE_DEVICES="0,1,2,3", DISTRIBUTED_NODE_COUNT=str(count),
                               DISTRIBUTED_NODE_RANK=str(rank), DISTRIBUTED_MASTER_HOSTS="head.cluster")
                    result = subprocess.run(script, cwd="/tmp", env=env, capture_output=True, text=True, check=True)
                    if rank:
                        self.assertIn("ray start --address=head.cluster:", result.stdout)
                        self.assertNotIn("python3 -m", result.stdout)
                        continue
                    args = shlex.split(result.stdout.splitlines()[-1])
                    self.assertEqual(args[:3], ["python3", "-m", module])
                    self.assertIn(f"trainer.nnodes={count}", args)
                    self.assertIn("trainer.n_gpus_per_node=4", args)
                    self.assertTrue(any(arg.startswith("retriever.url=http://head.cluster:") for arg in args))
                    if module == "main_ago":
                        self.assertIn("+experiment=zest_train", args)
                        self.assertIn("data.val_files=/data/held-out.parquet", args)
                    else:
                        self.assertIn("data.val_files=/data/val", args)

    def test_training_requires_explicit_validation_data_and_accepts_hydra_lists(self):
        env = dict(os.environ, DRY_RUN="1", CUDA_VISIBLE_DEVICES="0,1,2,3", VAL_FILE="")
        missing = subprocess.run(TRAIN, cwd="/tmp", env=env, capture_output=True, text=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("Set VAL_FILE", missing.stderr)
        self.assertNotIn("python3 -m", missing.stdout)

        override = "data.val_files=[/data/a.parquet,/data/b.parquet]"
        result = subprocess.run(TRAIN + [override], cwd="/tmp", env=env, capture_output=True,
                                text=True, check=True)
        self.assertIn(override, shlex.split(result.stdout.splitlines()[-1]))

    def test_refuses_invalid_rank_or_unreachable_head_before_launch(self):
        for host, rank in [("localhost", "1"), ("head.cluster", "2")]:
            env = dict(os.environ, DRY_RUN="1", DISTRIBUTED_NODE_COUNT="2", DISTRIBUTED_NODE_RANK=rank,
                       DISTRIBUTED_MASTER_HOSTS=host)
            result = subprocess.run(TRAIN, cwd="/tmp", env=env, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(b"python3 -m", result.stdout)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "multi-node lifecycle uses torch.distributed.TCPStore")
    def test_two_ranks_return_same_driver_status_and_stop_owned_processes(self):
        for mode, code in [("train", 0), ("eval", 17), ("head-failure", 1)]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                val_file = root / "held-out.parquet"
                for file in ["train.parquet", val_file.name, "train.json"]:
                    (root / file).touch()
                # A real TCPStore coordinates the two shell processes. These substitutes
                # stand in only for the Ray cluster and the expensive model entrypoints.
                (root / "ray.py").write_text(
                    "import os\nfrom pathlib import Path\n"
                    "def init(address): pass\ndef shutdown(): pass\n"
                    "def nodes():\n    return [{'Alive':True,'Resources':{'GPU':4}}] * "
                    "(1 + (Path(os.environ['TRACE'])/'worker.pid').exists())\n"
                )
                (root / "ray").write_text(f"#!{sys.executable}\n" + """
import os, socket, sys, time
from pathlib import Path
head = '--head' in sys.argv
trace = Path(os.environ['TRACE'])
assert '--min-worker-port=0' in sys.argv and '--max-worker-port=0' in sys.argv
if head and os.environ["FAIL_HEAD"] == "1":
    print("Injected Ray startup failure", flush=True)
    sys.exit(11)
if head:
    port = int(next(a.split('=')[1] for a in sys.argv if a.startswith('--port=')))
    listener = socket.socket()
    listener.bind(('127.0.0.1', port))
    listener.listen()
(trace / ('head.pid' if head else 'worker.pid')).write_text(str(os.getpid()))
while True: time.sleep(1)
""")
                (root / "python3").write_text(f"#!{sys.executable}\n" + """
import json, os, sys
from pathlib import Path
if sys.argv[1:2] == ['-m']:
    with (Path(os.environ['TRACE']) / 'driver.jsonl').open('a') as handle:
        print(json.dumps([sys.argv[2:], os.environ['RAY_ADDRESS'], os.environ['DISTRIBUTED_NODE_RANK']]), file=handle)
    sys.exit(int(os.environ['TEST_STATUS']))
os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
""")
                for name in ["python3", "ray"]:
                    (root / name).chmod(0o755)
                head_port = free_port()
                sync_port = free_port()
                env = dict(os.environ, TRACE=tmp, TEST_STATUS=str(code), FAIL_HEAD=str(int(mode == "head-failure")), PATH=tmp + ":" + os.environ["PATH"],
                           PYTHONPATH=tmp, DISTRIBUTED_NODE_COUNT="2", DISTRIBUTED_MASTER_HOSTS="localhost.",
                           CUDA_VISIBLE_DEVICES="0,1,2,3", DATA_DIR=tmp, VAL_FILE=str(val_file), RUN_LOG_DIR=tmp,
                           RAY_HEAD_PORT=str(head_port), ZEST_SYNC_PORT=str(sync_port), RAY_HEAD_WAIT_TIMEOUT="1800",
                           DRY_RUN="0", START_RETRIEVER="false", TEST_LOG_DIR=tmp)
                script = TRAIN if mode == "train" else EVAL + [tmp, str(val_file)]
                processes = [subprocess.Popen(script, env=dict(env, DISTRIBUTED_NODE_RANK=str(rank)),
                                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for rank in [1, 0]]
                try:
                    for process in processes:
                        out, _ = process.communicate(timeout=25)
                        self.assertEqual(process.returncode, code, out)
                finally:
                    for process in processes:
                        if process.poll() is None:
                            process.kill()
                        process.wait()
                if mode == "head-failure":
                    self.assertFalse((root / "driver.jsonl").exists())
                    self.assertFalse((root / "worker.pid").exists())
                    continue
                rows = (root / "driver.jsonl").read_text().splitlines()
                self.assertEqual(len(rows), 1)
                args, address, rank = json.loads(rows[0])
                self.assertIn("trainer.nnodes=2", args)
                self.assertEqual((address, rank), (f"localhost.:{head_port}", "0"))
                for name in ["head.pid", "worker.pid"]:
                    with self.assertRaises(ProcessLookupError):
                        os.kill(int((root / name).read_text()), 0)
