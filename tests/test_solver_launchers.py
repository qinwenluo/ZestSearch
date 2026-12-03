"""CPU regressions for training and evaluation launchers."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]


def stub_sudo(directory):
    directory.mkdir()
    command = directory / "sudo"
    command.write_text("#!/bin/bash\nexit 0\n")
    command.chmod(0o755)
    return str(directory) + os.pathsep + os.environ["PATH"]


class LauncherTests(unittest.TestCase):
    def dry_run(self, script, *args, extra_env=None):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "absent"
            process_env = {**os.environ, "OUTPUT_ROOT": str(output), "DRY_RUN": "true",
                           "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "PORT_OFFSET": "0"}
            process_env.update(extra_env or {})
            completed = subprocess.run(["bash", script, *args], cwd=ROOT,
                                       env=process_env, capture_output=True, text=True)
            self.assertFalse(output.exists())
            return completed

    def test_three_solver_models_share_file_and_have_distinct_ports(self):
        result = self.dry_run("eval_model/eval_7b_reward_ablation_models.sh", "/fixed/test.parquet")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count(" /fixed/test.parquet"), 4)  # header plus 3 commands
        for name in ("ago-qwen2.5-7b-1-acc", "ago-qwen2.5-7b-solver-tool-reward0.2", "ago-qwen2.5-7b-solver-tool-reward0.5"):
            self.assertIn("/" + name + "/model", result.stdout)
        for port in (28657, 28927, 29153, 28669, 28939, 29167):
            self.assertIn(str(port), result.stdout)

    def test_default_training_recipe_uses_instruct_proposer_and_base_solver(self):
        roles = ("proposer", "solver")
        defaults = {f"{role.upper()}_{field}": "" for role in roles for field in ("BASE_MODEL", "TOKENIZER_PATH")}
        result = self.dry_run("scripts/train.sh", extra_env=defaults)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = shlex.split(result.stdout.splitlines()[-1])
        self.assertIn("+experiment=zest_train", args)
        recipe = OmegaConf.load(ROOT / "config/experiment/zest_train.yaml")
        role_keys = tuple(f"{role}_actor_rollout_ref.model." for role in roles)
        recipe.merge_with_dotlist([arg for arg in args if arg.startswith(role_keys)])
        for role, model_id in (("proposer", "Qwen/Qwen2.5-7B-Instruct"), ("solver", "Qwen/Qwen2.5-7B")):
            model = recipe[f"{role}_actor_rollout_ref"].model
            self.assertEqual(model.path, model_id)
            self.assertEqual(model.tokenizer_path, model_id)

    def test_training_paths_and_hydra_overrides_reach_driver(self):
        paths = {"PROPOSER_BASE_MODEL": "/models/proposer", "SOLVER_BASE_MODEL": "/models/solver",
                 "PROPOSER_TOKENIZER_PATH": "/tokenizers/proposer", "SOLVER_TOKENIZER_PATH": "/tokenizers/solver"}
        result = self.dry_run("scripts/train.sh", "trainer.total_training_steps=2", extra_env=paths)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = shlex.split(result.stdout.splitlines()[-1])
        for role in ("proposer", "solver"):
            self.assertIn(f"{role}_actor_rollout_ref.model.path=/models/{role}", args)
            self.assertIn(f"{role}_actor_rollout_ref.model.tokenizer_path=/tokenizers/{role}", args)
        self.assertEqual(args[-1], "trainer.total_training_steps=2")
        invalid = self.dry_run("scripts/train.sh", extra_env={"CUDA_VISIBLE_DEVICES": "0,1,2"})
        self.assertNotEqual(invalid.returncode, 0)

    def test_empty_evaluation_is_a_failure_and_raw_scores_are_retained(self):
        for log, expected in (("no scores", 2), ("step:0 - val/test_score/nq:0.7 - val/raw_correctness/nq:0.9 - val/search_rate/nq:0.5", 0)):
            with self.subTest(log=log), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary)
                validator = path / "validate.sh"
                validator.write_text("#!/bin/bash\nprintf '%s\\n' '" + log + "'\n")
                process_env = {**os.environ, "VALIDATE_SCRIPT": str(validator), "OUTPUT_ROOT": str(path / "out"),
                               "LOCAL_OUTPUT_ROOT": str(path / "local"), "MODEL_NAME": "test",
                               "PATH": stub_sudo(path / "bin")}
                result = subprocess.run(["bash", "eval_model/eval_one_model_solver_only.sh", "/fake/model", "/fake/data.parquet"],
                                        cwd=ROOT, env=process_env, capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                tsv = (path / "out/test/test.tsv").read_text().splitlines()
                row = dict(zip(tsv[0].split("\t"), tsv[1].split("\t")))
                self.assertEqual(row["status"], "failed" if expected else "success")
                if not expected:
                    self.assertEqual(row["raw_correctness_nq"], "0.9")


if __name__ == "__main__":
    unittest.main()
