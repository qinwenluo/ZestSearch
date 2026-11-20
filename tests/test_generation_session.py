"""CPU regression coverage for the real multi-turn loop's session boundary.

The distributed backend is replaced with a deterministic worker, while the
production loop, active-row selection, GPU padding and tensor assembly execute.
"""
from __future__ import annotations

import ast
import copy
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "llm_agent/generation.py"


class Batch:
    def __init__(self, tensors):
        self.batch = tensors
        self.non_tensor_batch = {}
        self.meta_info = {}

    @classmethod
    def from_dict(cls, tensors):
        return cls(tensors)


def load_manager_class():
    tree = ast.parse(SOURCE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LLMGenerationManager")
    names = {
        "rollout_session", "run_llm_loop", "_run_llm_loop", "_generate_with_gpu_padding",
        "_trim_padding_value", "_update_rolling_state", "_update_right_side",
        "_info_masked_concatenate_with_padding", "_compose_final_output",
        "_timed_stage", "_prepare_generation_inputs",
    }
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls,
    ], type_ignores=[])
    namespace = {
        "torch": torch, "np": np, "copy": copy, "DataProto": Batch,
        "logger": logging.getLogger("generation-session-test"),
        "contextmanager": contextmanager,
        "time": time,
    }
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace["LLMGenerationManager"]


# Load the actual tensor helper without importing verl through the package.
helper_namespace = {}
exec(compile((ROOT / "llm_agent/tensor_helper.py").read_text(), "tensor_helper.py", "exec"), helper_namespace)
Manager = load_manager_class()


class Worker:
    def __init__(self, events, keep_active=True, failure=None):
        self.events = events
        self.keep_active = keep_active
        self.failure = failure
        self.active = False
        self.turn = 0
        self.prompts = []
        self.report_lifecycle_timing = False

    def begin_rollout_session(self):
        self.events.append("begin")
        self.active = True
        if self.failure == "begin":
            raise ValueError("partial begin failure")

    def end_rollout_session(self):
        self.events.append("end")
        self.active = False
        if self.failure in {"end", "both"}:
            raise RuntimeError("cleanup failure")

    def generate_sequences(self, batch):
        if self.keep_active:
            assert self.active, "generation escaped the rollout session"
        self.turn += 1
        self.events.append("generate")
        if self.failure in {"generation", "both"}:
            raise ValueError("generation failure")
        self.prompts.append({key: value.clone() for key, value in batch.batch.items()})
        # The original prompt's first nonpadding token identifies each row,
        # including later turns where the loop rebuilds non-tensor metadata.
        ids = [(row[row != 0][0].item() - 1) // 2 for row in batch.batch["input_ids"]]
        output = Batch.from_dict({"responses": torch.tensor([[10 * (int(i) + 1) + self.turn] for i in ids])})
        output.meta_info = {"timing": {"generate_sequences": 1.0}}
        if self.report_lifecycle_timing:
            reused = self.keep_active and self.turn > 1
            output.meta_info["timing"].update(
                generate_sequences=float(self.turn), reshard=0.0 if reused else 4.0,
                weight_sync_count=float(not reused), weight_sync_skipped=float(reused),
                engine_session_reuse=float(reused),
            )
        return output


def setup(keep_active=True, failure=None, early_done=False):
    events = []
    worker = Worker(events, keep_active, failure)
    manager = Manager()
    manager.is_validation = False
    manager.config = SimpleNamespace(
        keep_engine_active=keep_active, num_gpus=2, max_turns=2,
        max_start_length=8, max_prompt_length=32,
    )
    manager.actor_rollout_wg = worker
    manager.tokenizer = SimpleNamespace(pad_token_id=0, pad_token="<pad>")
    manager.tensor_fn = helper_namespace["TensorHelper"](
        helper_namespace["TensorConfig"](pad_token_id=0, max_prompt_length=32, max_obs_length=8, max_start_length=8)
    )
    manager._postprocess_responses = lambda ids: (ids, [str(row[0].item()) for row in ids])
    manager._process_next_obs = lambda obs: torch.tensor([[7 if text else 0] for text in obs])

    def execute(predictions, pad_token, active_mask=None, do_search=True):
        events.append("search" if do_search else "final_action")
        if failure == "search":
            raise LookupError("retrieval failure")
        done = [not bool(active) or early_done or not do_search or i < worker.turn
                for i, active in enumerate(active_mask)]
        searching = [int(bool(active) and not finished) for active, finished in zip(active_mask, done)]
        return ["observation" if search else "" for search in searching], done, list(map(int, active_mask)), searching

    manager.execute_predictions = execute
    batch = Batch.from_dict({
        "input_ids": torch.tensor([[1, 2], [3, 4], [5, 6]]),
        "attention_mask": torch.ones((3, 2), dtype=torch.long),
        "position_ids": torch.tensor([[0, 1]] * 3),
    })
    batch.non_tensor_batch["sample_id"] = np.array([0, 1, 2])
    batch.meta_info["temperature"] = 1.0
    return manager, worker, batch, events


class GenerationSessionTests(unittest.TestCase):
    def test_outer_evaluation_session_reuses_engine_across_batches_without_output_changes(self):
        outputs = []
        for across_batches in (False, True):
            manager, worker, batch, events = setup()
            manager.is_validation = True
            results = []
            def evaluate_batches():
                for _ in range(2):
                    current = copy.deepcopy(batch)
                    results.append(manager.run_llm_loop(current, current.batch['input_ids']))
            if across_batches:
                with manager.rollout_session():
                    evaluate_batches()
                    self.assertTrue(worker.active)
                    self.assertEqual(events.count('end'), 0)
            else:
                evaluate_batches()
            self.assertFalse(worker.active)
            self.assertEqual(events.count('begin'), 1 if across_batches else 2)
            self.assertEqual(events.count('end'), 1 if across_batches else 2)
            outputs.append((results, worker.prompts))
        for old, new in zip(outputs[0][0], outputs[1][0]):
            for key in old.batch:
                self.assertTrue(torch.equal(old.batch[key], new.batch[key]), key)
            self.assertEqual(old.meta_info, new.meta_info)
            np.testing.assert_array_equal(old.non_tensor_batch['search_nums'], new.non_tensor_batch['search_nums'])
        for old, new in zip(outputs[0][1], outputs[1][1]):
            for key in old:
                self.assertTrue(torch.equal(old[key], new[key]), key)

    def test_only_standalone_evaluation_skips_final_context_update(self):
        for is_validation in (False, True):
            with self.subTest(is_validation=is_validation):
                manager, _, batch, _ = setup(early_done=True)
                manager.is_validation = is_validation
                context_updates = []
                update_rolling_state = manager._update_rolling_state

                def record_update(*args):
                    context_updates.append(True)
                    return update_rolling_state(*args)

                manager._update_rolling_state = record_update
                manager.run_llm_loop(batch, batch.batch["input_ids"])
                self.assertEqual(len(context_updates), int(not is_validation))

    def test_later_batch_failure_closes_outer_session_and_allows_a_new_session(self):
        manager, worker, batch, events = setup()
        with self.assertRaisesRegex(ValueError, 'generation failure'):
            with manager.rollout_session():
                manager.run_llm_loop(copy.deepcopy(batch), batch.batch['input_ids'])
                worker.failure = 'generation'
                manager.run_llm_loop(copy.deepcopy(batch), batch.batch['input_ids'])
        self.assertFalse(worker.active)
        self.assertEqual(events.count('begin'), 1)
        self.assertEqual(events.count('end'), 1)
        worker.failure = None
        manager.run_llm_loop(copy.deepcopy(batch), batch.batch['input_ids'])
        self.assertEqual(events.count('begin'), 2)
        self.assertEqual(events.count('end'), 2)

    def test_lifecycle_counters_include_first_sync_and_all_later_turns(self):
        manager, worker, batch, _ = setup()
        worker.report_lifecycle_timing = True
        output = manager.run_llm_loop(batch, batch.batch["input_ids"])
        timing = output.meta_info["timing"]
        self.assertEqual(timing["weight_sync_count"], 1.0)
        self.assertEqual(timing["weight_sync_skipped"], 2.0)
        self.assertEqual(timing["engine_session_reuse"], 2.0)
        # Ordinary timing fields still report the final generation, as before.
        self.assertEqual(timing["generate_sequences"], 3.0)
        self.assertEqual(timing["reshard"], 0.0)

    def test_lifecycle_counters_cover_early_exit_and_disabled_session(self):
        for keep_active, early_done, expected_syncs in ((True, True, 1.0), (False, False, 3.0)):
            with self.subTest(keep_active=keep_active, early_done=early_done):
                manager, worker, batch, _ = setup(keep_active, early_done=early_done)
                worker.report_lifecycle_timing = True
                output = manager.run_llm_loop(batch, batch.batch["input_ids"])
                timing = output.meta_info["timing"]
                self.assertEqual(timing["weight_sync_count"], expected_syncs)
                self.assertEqual(timing["engine_session_reuse"], 0.0)

    def test_enabled_and_disabled_paths_preserve_all_turn_prompts_and_outputs(self):
        results = []
        for enabled in (False, True):
            manager, worker, batch, events = setup(enabled)
            output = manager.run_llm_loop(batch, batch.batch["input_ids"])
            results.append((output, worker.prompts, events))
            self.assertFalse(worker.active)
        old_output, old_prompts, old_events = results[0]
        output, prompts, events = results[1]
        self.assertEqual(events, ["begin", "generate", "search", "generate", "search", "generate", "final_action", "end"])
        self.assertEqual(old_events, events[1:-1])
        # Three real rows are padded to four, then two active rows, then one
        # active row padded to two for the final generation.
        self.assertEqual([p["input_ids"].shape[0] for p in prompts], [4, 2, 2])
        for old, new in zip(old_prompts, prompts):
            for key in old:
                self.assertTrue(torch.equal(old[key], new[key]), key)
        for key in old_output.batch:
            self.assertTrue(torch.equal(old_output.batch[key], output.batch[key]), key)
        self.assertEqual(old_output.meta_info, output.meta_info)
        np.testing.assert_array_equal(old_output.non_tensor_batch["search_nums"], output.non_tensor_batch["search_nums"])

    def test_early_completion_closes_session_without_final_generation(self):
        manager, worker, batch, events = setup(early_done=True)
        manager.run_llm_loop(batch, batch.batch["input_ids"])
        self.assertEqual(events, ["begin", "generate", "search", "end"])
        self.assertFalse(worker.active)

    def test_generation_and_retrieval_errors_release_session(self):
        for failure, error_type, message in (("generation", ValueError, "generation failure"), ("search", LookupError, "retrieval failure")):
            with self.subTest(failure=failure):
                manager, worker, batch, events = setup(failure=failure)
                with self.assertRaisesRegex(error_type, message):
                    manager.run_llm_loop(batch, batch.batch["input_ids"])
                self.assertEqual(events[-1], "end")
                self.assertFalse(worker.active)

    def test_partial_collective_begin_failure_is_cleaned_up(self):
        manager, worker, batch, events = setup(failure="begin")
        with self.assertRaisesRegex(ValueError, "partial begin failure"):
            manager.run_llm_loop(batch, batch.batch["input_ids"])
        self.assertEqual(events, ["begin", "end"])
        self.assertFalse(worker.active)

    def test_cleanup_failure_prevents_return_to_training(self):
        manager, worker, batch, _ = setup(failure="end")
        with self.assertRaisesRegex(RuntimeError, "cleanup failure"):
            manager.run_llm_loop(batch, batch.batch["input_ids"])

    def test_cleanup_failure_does_not_mask_generation_error(self):
        manager, worker, batch, events = setup(failure="both")
        with self.assertLogs("generation-session-test", level="ERROR") as logs:
            with self.assertRaisesRegex(ValueError, "generation failure"):
                manager.run_llm_loop(batch, batch.batch["input_ids"])
        self.assertIn("cleanup failure", " ".join(logs.output))
        self.assertEqual(events, ["begin", "generate", "end"])

    def test_missing_worker_api_is_explicit_and_flag_can_restore_legacy_path(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                manager, worker, batch, _ = setup(enabled)
                manager.actor_rollout_wg = SimpleNamespace(generate_sequences=worker.generate_sequences)
                if enabled:
                    with self.assertRaisesRegex(RuntimeError, "deploy matching workers"):
                        manager.run_llm_loop(batch, batch.batch["input_ids"])
                    self.assertEqual(worker.turn, 0)
                else:
                    manager.run_llm_loop(batch, batch.batch["input_ids"])
                    self.assertEqual(worker.turn, 3)


if __name__ == "__main__":
    unittest.main()
