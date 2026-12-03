"""CPU regressions for proposer sampling and bounded QA deduplication indexes."""
from __future__ import annotations

import ast
from collections import defaultdict, deque
from copy import deepcopy
from pathlib import Path
import random
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from omegaconf import OmegaConf

from utils.prompt_prefix import make_prefix_for_proposer_answer


def load_buffer_and_proposer():
    # Compile the production definitions without loading Ray or FSDP workers.
    path = Path(__file__).resolve().parents[1] / "trainer/ago_ray_trainer.py"
    module = ast.parse(path.read_text())
    names = {"QABufferManager", "parse_config_bool", "_get_proposer_batch"}
    definitions = [node for node in ast.walk(module) if getattr(node, "name", None) in names]
    namespace = dict(globals())
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["QABufferManager"], namespace["_get_proposer_batch"]


QABufferManager, get_proposer_batch = load_buffer_and_proposer()


class CountingDeque(deque):
    iterations = 0

    def __iter__(self):
        self.iterations += 1
        return super().__iter__()


class QABufferTests(unittest.TestCase):
    def test_training_prompts_match_two_stage_draws_and_snapshot_once(self):
        self.addCleanup(random.setstate, random.getstate())
        config = OmegaConf.create({
            "data": {"train_batch_size": 128},
            "proposer_multihop": {"answer_oversample_ratio": 1.5},
            "proposer_actor_rollout_ref": {
                "model": {"path": "Qwen/Qwen2.5-7B-Instruct"},
                "rollout": {"temperature": 1.0, "prompt_length": 10240},
            },
        })
        for enabled, size in [(True, 21), (False, 21), (True, 3)]:
            with self.subTest(writeback=enabled, size=size):
                rows = [{"Question": f"Reference question {i}?"} for i in range(size)]
                manager = QABufferManager(seed=12, update_from_generated_cfg={"enable": enabled})
                manager.qa_data = CountingDeque(rows)
                prepared = SimpleNamespace(meta_info={})
                trainer = SimpleNamespace(
                    config=config, qa_buffer_manager=manager, proposer_tokenizer=None,
                    actor_rollout_wg=[SimpleNamespace(world_size=1)],
                    _prepare_generation_batch=Mock(return_value=prepared),
                    _oversample_real_rows_to_divisor=Mock(return_value=(prepared, 0)),
                )
                random.seed(19)
                get_proposer_batch(trainer)

                original_global, original_buffer = random.Random(19), random.Random(12)
                expected = []
                for _ in range(192):
                    candidates = (original_buffer.sample(rows, min(5, size))
                                  if enabled else original_global.sample(rows, 5))
                    question = original_global.choice(candidates)["Question"]
                    expected.append(make_prefix_for_proposer_answer(question, config.proposer_actor_rollout_ref.model.path))
                self.assertEqual(trainer._prepare_generation_batch.call_args.args[0], expected)
                self.assertEqual(random.getstate(), original_global.getstate())
                self.assertEqual(manager.random.getstate(), original_buffer.getstate())
                self.assertEqual(manager.qa_data.iterations, 1)

    def test_fifo_eviction_keeps_exact_live_candidates_in_recency_order(self):
        manager = QABufferManager(max_size=4, update_from_generated_cfg={"enable": True})
        for i, answer in enumerate(["Paris", "Paris", "Rome", "Paris", "Oslo", "Tokyo", "Ottawa"]):
            sample = {"Question": f"City clue {i}?", "Answer": answer}
            manager._append_indexed_sample(sample, "original" if i < 3 else "generated")

        self.assertEqual(manager.stats()["qa_buffer/original_size"], 0)
        self.assertEqual(manager.stats()["qa_buffer/generated_size"], 4)
        self.assertEqual(set(manager.answer_to_ids), {"paris", "oslo", "tokyo", "ottawa"})
        self.assertEqual(list(manager.answer_to_ids["paris"]), [3])
        self.assertEqual(manager._answer_candidates("rome"), [])
        self.assertEqual(manager._duplicate_reason("City clue 3?", "paris"), "exact")
        self.assertEqual(manager._duplicate_reason("Extra city clue 3?", "paris"), "fuzzy")
        self.assertIsNone(manager._duplicate_reason("City clue 2?", "rome"))

        manager._append_indexed_sample({"Question": "New capital clue?", "Answer": "Oslo"}, "generated")
        self.assertEqual([r["_qa_buffer_id"] for r in manager._answer_candidates("oslo")], [7, 4])
        self.assertNotIn("paris", manager.answer_to_ids)


if __name__ == "__main__":
    unittest.main()
