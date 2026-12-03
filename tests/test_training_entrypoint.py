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
