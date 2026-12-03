"""CPU regressions for training and evaluation launchers."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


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
        result = self.dry_run("val_only/eval_7b_reward_ablation_models.sh", "/fixed/test.parquet")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count(" /fixed/test.parquet"), 4)  # header plus 3 commands
        for name in ("ago-qwen2.5-7b-1-acc", "ago-qwen2.5-7b-solver-tool-reward0.2", "ago-qwen2.5-7b-solver-tool-reward0.5"):
            self.assertIn("/" + name + "/model", result.stdout)
        for port in (28657, 28927, 29153, 28669, 28939, 29167):
            self.assertIn(str(port), result.stdout)

    def test_cross_family_separate_tokenizers_and_audit(self):
        result = self.dry_run("scripts/llama3-8b-to-qwen25-7b-base.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("proposer_actor_rollout_ref.model.tokenizer_path=/nfs/ofs-llm-ssd/models/opensource/Meta-Llama-3-8B-Instruct", result.stdout)
        self.assertIn("solver_actor_rollout_ref.model.tokenizer_path=/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B", result.stdout)
        self.assertIn("trainer.solver_audit.save_freq=1", result.stdout)
        self.assertIn("proposer_actor_rollout_ref.rollout.prompt_length=7168", result.stdout)
        self.assertNotIn("context_mode=answer_retrieval", result.stdout)
        invalid = self.dry_run("scripts/llama3-8b-to-qwen25-7b-base.sh", extra_env={"CUDA_VISIBLE_DEVICES": "0,1,2"})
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
                result = subprocess.run(["bash", "val_only/eval_one_model_solver_only.sh", "/fake/model", "/fake/data.parquet"],
                                        cwd=ROOT, env=process_env, capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                tsv = (path / "out/test/test.tsv").read_text().splitlines()
                row = dict(zip(tsv[0].split("\t"), tsv[1].split("\t")))
                self.assertEqual(row["status"], "failed" if expected else "success")
                if not expected:
                    self.assertEqual(row["raw_correctness_nq"], "0.9")


if __name__ == "__main__":
    unittest.main()
