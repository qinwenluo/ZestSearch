"""CPU regressions for prompt consistency, role warmup, and skipped-step saves.

Compile the actual trainer methods without importing the distributed GPU stack.
Run: python3 -m unittest discover -s tests -p 'test_proposer_training_fixes.py' -v
"""
from __future__ import annotations

import ast
from collections import defaultdict
from contextlib import nullcontext
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from omegaconf import OmegaConf, open_dict
import torch

SOURCE = Path(__file__).resolve().parents[1] / "trainer/ago_ray_trainer.py"


class Batch:
    @staticmethod
    def from_single_dict(values):
        return SimpleNamespace(
            batch={k: v for k, v in values.items() if isinstance(v, torch.Tensor)},
            non_tensor_batch={k: v for k, v in values.items() if not isinstance(v, torch.Tensor)},
            meta_info={},
        )


class Tokenizer:
    # A genuine BOS token deliberately equals the padding token, as can happen
    # with EOS padding. Dropping tokens by equality would corrupt the context.
    pad_token_id = 0

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return ["|".join(m["role"] + ":" + m["content"] for m in row) + "|assistant:" for row in messages]

    def __call__(self, texts, **kwargs):
        rows = [[0] + [ord(c) for c in text] for text in texts]
        width = max(map(len, rows))
        return {
            "input_ids": torch.tensor([row + [0] * (width-len(row)) for row in rows]),
            "attention_mask": torch.tensor([[1] * len(row) + [0] * (width-len(row)) for row in rows]),
        }

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i) if i else "<BOS>" for i in ids)


def postprocess_data(input_ids, attention_mask, max_length, **kwargs):
    rows = [ids[mask.bool()].tolist() for ids, mask in zip(input_ids, attention_mask)]
    if any(len(row) > max_length for row in rows):
        raise ValueError("prompt is too long")
    return (
        torch.tensor([[0] * (max_length-len(row)) + row for row in rows]),
        torch.tensor([[0] * (max_length-len(row)) + [1] * len(row) for row in rows]),
    )


def load_trainer():
    tree = ast.parse(SOURCE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AgoRayPPOTrainer")
    fit = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "fit")
    loop = next(n for n in fit.body if isinstance(n, ast.While))
    # Execute the actual outer-loop checkpoint statements with no generation or
    # update calls. This fails if saving is moved back into the nested update().
    checkpoint_index = next(i for i,n in enumerate(loop.body) if isinstance(n, ast.Assign) and any(
        isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "_maybe_save_checkpoint"
        for c in ast.walk(n)))
    fragment = ast.parse("def finish_step(self, is_last_step, total_timing_raw, solver_metrics, global_step_started_at):\n    pass").body[0]
    fragment.body = loop.body[checkpoint_index-1:checkpoint_index+1]
    fragment.body.append(ast.Return(value=ast.Name(id="solver_metrics", ctx=ast.Load())))
    names = {"_prepare_generation_batch", "_to_1d_object_array", "_sync_role_optimizer_training_steps",
             "_maybe_save_checkpoint", "_record_proposer_answer_samples"}
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names] + [fragment]
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    namespace = {
        "np": np, "torch": torch, "OmegaConf": OmegaConf, "open_dict": open_dict,
        "DataProto": Batch, "verl_F": SimpleNamespace(postprocess_data=postprocess_data),
        "os": os, "json": json, "defaultdict": defaultdict,
        "time": SimpleNamespace(perf_counter=lambda: 25),
        "should_save_ckpt_esi": Mock(return_value=False),
        "marked_timer": lambda *args, **kwargs: nullcontext(),
    }
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    trainer = namespace["AgoRayPPOTrainer"]()
    trainer.config = OmegaConf.create({
        "data": {"max_prompt_length": 256},
        "trainer": {"save_freq": 100, "esi_redundant_time": 0, "test_freq": 50, "default_local_dir": "unused"},
        "actor_rollout_ref": {"actor": {"optim": {"total_training_steps": 600}}},
        "proposer_actor_rollout_ref": {"rollout": {"prompt_length": 256}, "actor": {"optim": {"total_training_steps": -1, "lr_warmup_steps_ratio": .285}}},
        "solver_actor_rollout_ref": {"actor": {"optim": {"total_training_steps": -1, "lr_warmup_steps_ratio": .285}}},
    })
    trainer.proposer_tokenizer = trainer.solver_tokenizer = Tokenizer()
    trainer.total_training_steps = 600
    trainer.global_steps = 1
    trainer.max_steps_duration = 0
    trainer._save_checkpoint = Mock()
    return trainer, namespace


class PromptTests(unittest.TestCase):
    def test_backend_prompt_and_training_context_are_identical_for_ragged_chat(self):
        trainer, _ = load_trainer()
        batch = trainer._prepare_generation_batch(
            ["short", "a longer question"], answers=["a", "b"],
            tokenizer=trainer.proposer_tokenizer, system_prompt="Follow the format.",
        )
        for index, raw in enumerate(batch.non_tensor_batch["raw_prompt_ids"]):
            expected = batch.batch["input_ids"][index][batch.batch["attention_mask"][index].bool()].tolist()
            self.assertEqual(raw, expected)
            self.assertEqual(raw[0], 0)  # Keep a real BOS that equals the pad ID.
            rendered = trainer.proposer_tokenizer.decode(raw)
            self.assertIn("system:Follow the format.", rendered)
            self.assertTrue(rendered.endswith("|assistant:"))
        self.assertEqual(batch.non_tensor_batch["raw_prompt"].tolist(), ["short", "a longer question"])
        self.assertEqual(batch.non_tensor_batch["target_answers"].tolist(), ["a", "b"])

    def test_context_limit_is_enforced_before_backend_submission(self):
        trainer, _ = load_trainer()
        with self.assertRaisesRegex(ValueError, "too long"):
            trainer._prepare_generation_batch(["long prompt"], max_prompt_length=4)


class WarmupTests(unittest.TestCase):
    def test_both_materialized_role_configs_receive_total_steps(self):
        trainer, _ = load_trainer()
        OmegaConf.set_struct(trainer.config, True)
        trainer._sync_role_optimizer_training_steps()
        for role in ("proposer_actor_rollout_ref", "solver_actor_rollout_ref"):
            optim = trainer.config[role].actor.optim
            self.assertEqual(optim.total_training_steps, 600)
            # Match the worker's integer conversion (0.285 * 600 is just below 171).
            self.assertEqual(int(optim.total_training_steps * optim.lr_warmup_steps_ratio), 170)


class SaveTests(unittest.TestCase):
    def test_skipped_solver_step_still_saves_at_200(self):
        trainer, _ = load_trainer()
        trainer.global_steps = 200
        metrics = {"schedule/actor_update_ran": 0, "schedule/solver_actor_update_skipped": 1}
        result = trainer.finish_step(False, {}, metrics, 5)
        trainer._save_checkpoint.assert_called_once_with()
        self.assertEqual(result["schedule/checkpoint_saved"], 1)
        self.assertEqual(result["schedule/actor_update_ran"], 0)
        self.assertEqual(trainer.max_steps_duration, 20)

    def test_non_multiple_final_step_saves_even_with_empty_solver_metrics(self):
        trainer, _ = load_trainer()
        trainer.global_steps = 430
        trainer.finish_step(True, {}, {}, 5)
        trainer._save_checkpoint.assert_called_once_with()

    def test_ordinary_step_disabled_saving_and_instance_expiration(self):
        trainer, namespace = load_trainer()
        trainer.global_steps = 201
        self.assertFalse(trainer._maybe_save_checkpoint(False, {}))
        namespace["should_save_ckpt_esi"].return_value = True
        self.assertTrue(trainer._maybe_save_checkpoint(False, {}))
        trainer.config.trainer.save_freq = -1
        self.assertFalse(trainer._maybe_save_checkpoint(True, {}))
        trainer._save_checkpoint.assert_called_once_with()


class AnswerAuditTests(unittest.TestCase):
    def test_first_step_keeps_full_responses_with_bounded_examples_per_reason(self):
        trainer, _ = load_trainer()
        texts = ["..." * 1500] * 8 + ["Paris"]
        answers = ["..."] * 8 + ["Paris"]
        reasons = ["placeholder_answer"] * 8 + [None]
        batch = trainer._prepare_generation_batch(["p"] * 9)
        prompts = batch.batch["input_ids"]
        batch.batch["prompts"] = prompts
        batch.batch["responses"] = torch.tensor([[5, 0]] * 9)
        batch.batch["attention_mask"] = torch.cat((batch.batch["attention_mask"], torch.tensor([[1, 0]] * 9)), dim=1)
        with tempfile.TemporaryDirectory() as directory:
            trainer.config.trainer.default_local_dir = directory
            metrics = {}
            trainer._record_proposer_answer_samples(batch, texts, answers, reasons, metrics)
            output = Path(directory) / "proposer_answer_samples/step_00000001.jsonl"
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0]["response"], texts[0])
            self.assertEqual(rows[0]["prompt_token_ids"][0], 0)
            self.assertEqual(rows[0]["response_token_ids"], [5])
            self.assertEqual(metrics["answer_sample_dumped"], 1)
            trainer.global_steps = 2
            trainer._record_proposer_answer_samples(batch, texts, answers, reasons, metrics)
            self.assertEqual(metrics["answer_sample_dumped"], 0)
            self.assertFalse((output.parent / "step_00000002.jsonl").exists())
            trainer.global_steps = 50
            trainer._record_proposer_answer_samples(batch, texts, answers, reasons, metrics)
            self.assertTrue((output.parent / "step_00000050.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
