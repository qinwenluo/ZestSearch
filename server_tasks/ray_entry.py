"""Run one AGS entrypoint in an owned local Ray cluster, without global ray stop."""

import argparse
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--dashboard-port", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.run_dir = args.run_dir.expanduser().resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    os.environ.pop("RAY_ADDRESS", None)
    os.environ.pop("STEP0_RAY_PATCH_EXPECTED", None)
    paths = [str(root)]
    worker_env = {"SWANLAB_MODE": os.environ.get("SWANLAB_MODE", "offline")}
    if args.module == "proposer_step0_paired_experiment.main_step0":
        paths.insert(0, str(root / "proposer_step0_paired_experiment"))
        worker_env["STEP0_RAY_PATCH_EXPECTED"] = "1"
        for key in ("STEP0_REFERENCE_COUNT", "STEP0_REFERENCE_SEED", "STEP0_GENERATION_BATCH_SIZE", "STEP0_OUTPUT_DIR"):
            if key in os.environ:
                worker_env[key] = os.environ[key]
    # Do not inherit another checkout's PYTHONPATH or a step-0 sitecustomize.
    worker_env["PYTHONPATH"] = os.pathsep.join(paths)
    os.environ["PYTHONPATH"] = worker_env["PYTHONPATH"]
    import ray
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

    runtime_env = get_ppo_ray_runtime_env()
    runtime_env.setdefault("env_vars", {}).update(worker_env)
    # Ray assigns free internal GCS/worker ports. Only the dashboard has a fixed
    # port. A unique short /tmp path also avoids Unix-socket length limits.
    temporary = tempfile.mkdtemp(prefix="agsray_", dir=os.environ.get("RAY_TMP_ROOT", "/tmp"))
    try:
        context = ray.init(
            address="local", include_dashboard=True, dashboard_host="127.0.0.1",
            dashboard_port=args.dashboard_port, _temp_dir=temporary,
            runtime_env=runtime_env,
        )
        (args.run_dir / "ray_runtime.json").write_text(json.dumps({
            "address": context.address_info.get("gcs_address"),
            "dashboard_port": args.dashboard_port, "temp_dir": temporary,
            "internal_ports": "allocated dynamically by Ray",
        }, indent=2) + "\n")
        overrides = args.overrides[1:] if args.overrides[:1] == ["--"] else args.overrides
        sys.argv = [args.module, *overrides]
        runpy.run_module(args.module, run_name="__main__", alter_sys=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
