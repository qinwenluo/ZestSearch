"""CPU checks for solver rewards and Ray initialization in the training entry point."""

import ast
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from omegaconf import OmegaConf

import numpy as np
import torch

from utils import qa_em


def load_entrypoint_definition(name, filename="main_ago.py", **bindings):
    # Load the production definition without importing the distributed training stack.
    source = Path(__file__).resolve().parents[1] / filename
    tree = ast.parse(source.read_text())
    definition = next(node for node in tree.body if getattr(node, "name", None) == name)
    definition.decorator_list = []
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), "exec"), bindings)
    return bindings[name]


class SolverToolRewardTests(unittest.TestCase):
    def setUp(self):
        reward_manager = load_entrypoint_definition(
            "RewardManager", np=np, torch=torch, os=os, DataProto=object, qa_em=qa_em,
        )
        tokenizer = SimpleNamespace(decode=lambda tokens: "<answer>Paris</answer>")
        self.reward = reward_manager(tokenizer, num_examine=0)
        # Two questions interleaved by sequence balancing, after the tool-cost warmup.
        self.batch = MagicMock()
        self.batch.__len__.return_value = 4
        self.batch.batch = {"responses": torch.ones(4, 1, dtype=torch.long)}
        self.batch.meta_info = {"global_steps": 21}
        self.batch.non_tensor_batch = {
            "search_nums": np.array([1, 3, 0, 1]),
            "uid": np.array(["a", "b", "a", "b"]),
            "proposer_idx": np.full(4, -1),
        }

        def row(i):
            return SimpleNamespace(
                batch={"prompts": torch.tensor([1]), "responses": self.batch.batch["responses"][i],
                       "attention_mask": torch.tensor([1, 1])},
                non_tensor_batch={"reward_model": {"ground_truth": {"target": ["Rome" if i == 3 else "Paris"]}}},
            )

        self.batch.__getitem__.side_effect = row

    def test_validation_decodes_only_logged_rows_and_scores_every_row(self):
        num_rows = 25
        self.batch.__len__.return_value = num_rows
        self.batch.batch["input_ids"] = torch.arange(num_rows)[:, None]
        self.batch.batch["responses"] = torch.ones(num_rows, 1, dtype=torch.long)
        self.reward.num_examine = 1

        def decode_log_rows(tokens, **kwargs):
            return [str(row.item()) for row in tokens]

        for limit, expected_count in [(None, 20), (3, 3), (0, 0)]:
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as out:
                self.reward.test_log_dir = out
                self.reward.validation_log_decode_limit = limit
                self.reward.tokenizer.batch_decode = MagicMock(side_effect=decode_log_rows)
                scores = self.reward(self.batch)
                expected_scores = torch.ones_like(self.batch.batch["responses"], dtype=torch.float32)
                expected_scores[3] = 0
                torch.testing.assert_close(scores, expected_scores)
                decoded = [len(call.args[0]) for call in self.reward.tokenizer.batch_decode.call_args_list]
                self.assertEqual(decoded, [expected_count, expected_count])
                log = (Path(out) / "validate.txt").read_text()
                self.assertEqual(log.count("No."), expected_count)
                for i in range(expected_count):
                    self.assertIn(f"No.{i}:\n \nPrompt: {i}\n", log)

    def test_custom_qa_source_uses_the_same_exact_match(self):
        original_row = self.batch.__getitem__.side_effect
        expected = self.reward(self.batch).clone()

        def custom_row(i):
            item = original_row(i)
            item.non_tensor_batch["data_source"] = "my_qa"
            return item

        self.batch.__getitem__.side_effect = custom_row
        torch.testing.assert_close(self.reward(self.batch), expected)

    def test_reused_questions_have_independent_maxima(self):
        scores = self.reward(self.batch)
        np.testing.assert_array_equal(self.batch.non_tensor_batch["max_search_num"], [1, 3, 1, 3])
        torch.testing.assert_close(scores[:, 0], torch.tensor([0.95, 0.925, 1.0, 0.0]))

    def test_older_generated_rows_can_group_by_proposer_index(self):
        del self.batch.non_tensor_batch["uid"]
        self.batch.non_tensor_batch["proposer_idx"] = np.array([5, 6, 5, 6])
        self.reward(self.batch)
        np.testing.assert_array_equal(self.batch.non_tensor_batch["max_search_num"], [1, 3, 1, 3])

    def test_reused_rows_require_rollout_identity(self):
        del self.batch.non_tensor_batch["uid"]
        with self.assertRaisesRegex(ValueError, "solver uid"):
            self.reward(self.batch)


class TrainRayInitializationTests(unittest.TestCase):
    def test_resources_are_configured_only_for_local_startup(self):
        for address in (None, "local", "auto", "10.0.0.1:6379"):
            with self.subTest(address=address):
                ray = MagicMock()
                ray.is_initialized.return_value = False
                run = load_entrypoint_definition(
                    "run_ago", os=os, ray=ray, TaskRunner=MagicMock(), is_cuda_available=False,
                    get_ppo_ray_runtime_env=lambda: {},
                )
                ray_config = MagicMock(num_cpus=4)
                ray_config.get.return_value = None
                env = {"RAY_ADDRESS": address} if address else {}
                with patch.dict(os.environ, env, clear=True):
                    run(SimpleNamespace(ray_init=ray_config))
                expected = {"runtime_env": {"env_vars": {"SWANLAB_MODE": "offline"}}}
                if address in (None, "local"):
                    expected["num_cpus"] = 4
                else:
                    expected["address"] = address
                ray.init.assert_called_once_with(**expected)


class ValidationRayInitializationTests(unittest.TestCase):
    def test_no_test_dataset_fails_before_ray_initialization(self):
        ray = MagicMock()
        main = load_entrypoint_definition("main", "eval_model/main_solver_val.py", ray=ray, OmegaConf=OmegaConf)
        for empty in (None, "", []):
            with self.subTest(empty=empty), self.assertRaisesRegex(ValueError, "data.val_files"):
                main(OmegaConf.create({"data": {"val_files": empty}}))
        ray.init.assert_not_called()

    def test_validation_log_writer_is_on_driver_node_with_local_or_cluster_ray(self):
        for address in (None, "10.0.0.1:6379"):
            with self.subTest(address=address), tempfile.TemporaryDirectory() as temp_dir:
                ray, runner, affinity = MagicMock(), MagicMock(), MagicMock()
                ray.is_initialized.return_value = False
                ray.get_runtime_context.return_value.get_node_id.return_value = "driver-node"
                main = load_entrypoint_definition(
                    "main", "eval_model/main_solver_val.py", os=os, tempfile=tempfile, ray=ray,
                    NodeAffinitySchedulingStrategy=affinity, SolverOnlyTaskRunner=runner,
                    is_cuda_available=False, OmegaConf=OmegaConf, get_ppo_ray_runtime_env=lambda: {},
                )
                env = {"RAY_DASHBOARD_PORT": "29153", "RAY_TMP_ROOT": temp_dir}
                if address:
                    env["RAY_ADDRESS"] = address
                with patch.dict(os.environ, env, clear=True):
                    main(OmegaConf.create({"data": {"val_files": "/inputs/my-evaluation.parquet"},
                                           "ray_init": {"num_cpus": 4}, "trainer": {}}))
                options = ray.init.call_args.kwargs
                if address:
                    self.assertEqual(set(options), {"address", "runtime_env"})
                    self.assertEqual(options["address"], address)
                else:
                    self.assertEqual(options["address"], "local")
                    self.assertEqual(options["dashboard_port"], 29153)
                    self.assertEqual(options["num_cpus"], 4)
                    self.assertTrue(Path(options["_temp_dir"]).is_dir())
                affinity.assert_called_once_with(node_id="driver-node", soft=False)
                runner.options.assert_called_once_with(scheduling_strategy=affinity.return_value)



if __name__ == "__main__":
    unittest.main()
