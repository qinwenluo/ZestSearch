"""Explicit entry point that propagates the isolated patch to Ray workers."""

import os
from pathlib import Path

import hydra

from proposer_step0_paired_experiment.step0_runner import install_patch

install_patch()

import main_ago  # noqa: E402


_original_runtime_env = main_ago.get_ppo_ray_runtime_env


def _step0_runtime_env():
    """Make the experiment package visible when Ray starts TaskRunner."""

    runtime_env = _original_runtime_env()
    runtime_env.setdefault("env_vars", {})
    experiment_dir = str(Path(__file__).resolve().parent)
    repo_root = str(Path(__file__).resolve().parent.parent)
    current_pythonpath = os.environ.get("PYTHONPATH", "")
    pythonpath_parts = [experiment_dir, repo_root]
    if current_pythonpath:
        pythonpath_parts.append(current_pythonpath)
    runtime_env["env_vars"]["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    runtime_env["env_vars"]["STEP0_RAY_PATCH_EXPECTED"] = "1"
    for name in (
        "STEP0_REFERENCE_COUNT",
        "STEP0_REFERENCE_SEED",
        "STEP0_GENERATION_BATCH_SIZE",
        "STEP0_OUTPUT_DIR",
    ):
        if name in os.environ:
            runtime_env["env_vars"][name] = os.environ[name]
    return runtime_env


main_ago.get_ppo_ray_runtime_env = _step0_runtime_env


@hydra.main(config_path="../config", config_name="ago_trainer", version_base=None)
def main(config):
    """Load the original AGS config from its filesystem directory."""

    main_ago.run_ago(config)


if __name__ == "__main__":
    main()
