"""Run one Ray node per scheduler task and one driver for the whole allocation.

A PyTorch TCPStore on the head relays the driver exit code to each worker.
"""
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import timedelta


@contextmanager
def child(command, env=None):
    # Start each child and its descendants in a separate process group.
    process = subprocess.Popen(command, start_new_session=True, env=env)
    try:
        yield process
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def wait_for_port(host, port, deadline, process=None, store=None):
    while time.monotonic() < deadline:
        if store is not None and store.check(["driver_status"]):
            return False
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Ray head exited with code {process.returncode}")
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"Ray head did not start at {host}:{port}")


def check_node(node):
    if node.poll() is not None:
        raise RuntimeError(f"Local Ray node exited unexpectedly (code {node.returncode})")


def head(driver, address, nodes, gpus, store, deadline, node):
    import ray

    # Wait for the requested GPU resources to register on each node.
    ray.init(address=address)
    try:
        while time.monotonic() < deadline:
            check_node(node)
            if store.check(["worker_error"]):
                raise RuntimeError(store.get("worker_error").decode())
            live = [n for n in ray.nodes() if n["Alive"]]
            if len(live) == nodes and all(n["Resources"].get("GPU", 0) >= gpus for n in live):
                break
            time.sleep(0.5)
        else:
            raise TimeoutError(f"Expected {nodes} live Ray nodes with {gpus} GPUs each")
    finally:
        ray.shutdown()
    with child(driver, env={**os.environ, "RAY_ADDRESS": address}) as process:
        while process.poll() is None:
            check_node(node)
            if store.check(["worker_error"]):
                raise RuntimeError(store.get("worker_error").decode())
            time.sleep(0.5)
        return process.returncode if process.returncode >= 0 else 128 - process.returncode


def run(driver):
    from torch.distributed import TCPStore

    rank = int(os.environ["DISTRIBUTED_NODE_RANK"])
    nodes = int(os.environ["DISTRIBUTED_NODE_COUNT"])
    gpus = int(os.environ["NP"])
    host = os.environ["MASTER_HOST"]
    port = int(os.environ["RAY_HEAD_PORT"])
    address = f"{host}:{port}"
    timeout = int(os.environ.get("RAY_HEAD_WAIT_TIMEOUT", "1800"))
    if timeout <= 0:
        raise ValueError("RAY_HEAD_WAIT_TIMEOUT must be positive")
    store = TCPStore(host, int(os.environ["ZEST_SYNC_PORT"]), nodes, rank == 0,
                     timeout=timedelta(seconds=timeout))
    deadline = time.monotonic() + timeout
    # Ray assigns worker ports dynamically.
    command = ["ray", "start", f"--num-gpus={gpus}", "--min-worker-port=0", "--max-worker-port=0", "--block"]
    if rank == 0:
        command.extend(["--head", f"--port={port}", "--include-dashboard=true",
                        f"--dashboard-port={os.environ['RAY_DASHBOARD_PORT']}"])
        code = 1
        with ExitStack() as processes:
            try:
                node = processes.enter_context(child(command))
                wait_for_port(host, port, deadline, node)
                code = head(driver, address, nodes, gpus, store, deadline, node)
            finally:
                # Publish the final status, then collect worker acknowledgements.
                store.set("driver_status", str(code))
                try:
                    store.wait([f"ack/{i}" for i in range(1, nodes)], timedelta(seconds=30))
                except RuntimeError as exc:
                    print(f"Worker shutdown acknowledgement failed: {exc}", file=sys.stderr)
                    code = code or 1
        return code

    try:
        if wait_for_port(host, port, deadline, store=store):
            command.append(f"--address={address}")
            with child(command) as node:
                while not store.check(["driver_status"]):
                    check_node(node)
                    time.sleep(0.5)
        return int(store.get("driver_status"))
    except BaseException as exc:
        store.set("worker_error", f"Worker {rank}: {exc}")
        raise
    finally:
        store.set(f"ack/{rank}", "1")


def terminate(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    sys.exit(run(sys.argv[1:]))
