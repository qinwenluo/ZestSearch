"""Local audit regression checks; no Ray, verl, models, or retriever required.

Run: python3 -m unittest discover -s tests -p 'test_solver_audit.py' -v
Trainer metadata methods are compiled from the real source in isolation because
the local development environment need not have the GPU training stack installed.
"""

from __future__ import annotations

import ast
import json
import random
import tempfile
import unittest
import uuid
from collections import deque
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from utils.solver_audit import SolverAuditWriter, collect_solver_audit_records, snapshot_evidence


class TensorBatch(dict):
    def __len__(self):
        return len(self["input_ids"])


def make_batch(rows):
    count = len(rows)
    tensors = TensorBatch(
        input_ids=np.ones((count, 2)),
        responses=np.ones((count, 2)),
        rewards=np.full((count, 2), -0.5),  # tool penalties must not define accuracy
        response_mask=np.ones((count, 2)),
    )
    metadata = {}
    for key in rows[0] if rows else []:
        values = np.empty(count, dtype=object)
        for index, row in enumerate(rows):
            values[index] = row[key]
        metadata[key] = values
    return SimpleNamespace(batch=tensors, non_tensor_batch=metadata, meta_info={})


def group(uid, scores, *, answer="Paris", question="What is the city?", origin=None, source="generated", pool_uid=""):
    evidence = {
        "path": {"path_id": "P1", "entities": [{"name": "France"}, {"name": answer}], "edges": []},
        "source_documents": {"D1": {"text": "正文" * 4000, "contents": "original chunk", "title": "Title"}},
        "gold_passages": [],
        "missing_document_ids": [],
    }
    return [
        {
            "uid": uid,
            "question_uid": "shared-proposer-prompt",
            "proposer_idx": 0,  # may collide across generation rounds
            "question_source": source,
            "problem_pool_uid": pool_uid,
            "questions": question,
            "reward_model": {"ground_truth": {"target": [answer], "style": "rule"}},
            "question_materials": "materials" * 600,
            "correctness_reward": score,
            "raw_correctness_reward": score,
            "search_nums": 1,
            "solver_audit": {
                "origin_question_id": origin or uid,
                "generation_step": 1,
                "answer_group_id": "answer-generation-1",
                "evidence": evidence,
            },
        }
        for score in scores
    ]


def collect(rows, step=1):
    batch = make_batch(rows)
    return collect_solver_audit_records(batch, batch.non_tensor_batch["correctness_reward"], step)


class RecordSelectionTests(unittest.TestCase):
    def test_accuracy_uses_correctness_not_total_reward_and_keeps_questions_separate(self):
        rows = (
            group("a", [1, 0])
            + group("b", [0, 1], question="Which city has this landmark?")
            + group("correct", [1, 1])
            + group("wrong", [0, 0])
            + group("padding", [1, 0], source="zero_loss_padding")
            + group("dummy", [1, 0], source="dummy")
        )
        batch = make_batch(rows)
        before = deepcopy(batch)
        records = collect_solver_audit_records(
            batch, batch.non_tensor_batch["correctness_reward"], 50,
            decode_answer=lambda index: f"solver-answer-{index}",
        )
        self.assertEqual(len(records), 2)
        self.assertEqual([record["solver_accuracy"] for record in records], [0.5, 0.5])
        self.assertEqual(records[0]["solver_rollouts"][0]["total_reward"], -1)
        self.assertEqual(records[0]["solver_rollouts"][0]["final_answer"], "solver-answer-0")
        self.assertEqual(records[0]["source_documents"]["D1"]["text"], "正文" * 4000)
        self.assertEqual(records[0]["question_materials"], "materials" * 600)
        for key in ("answer_correct", "answer_unique", "evidence_entails_answer", "multihop_necessary"):
            self.assertIsNone(records[0]["independent_audit"][key])
        for key in batch.batch:
            np.testing.assert_array_equal(batch.batch[key], before.batch[key])
        for key in batch.non_tensor_batch:
            self.assertEqual(batch.non_tensor_batch[key].tolist(), before.non_tensor_batch[key].tolist())

    def test_replay_groups_match_pool_filter_even_across_different_rollout_uids(self):
        rows = group("replay-a", [1, 1], source="reused", pool_uid="pool-1")
        rows += group("replay-b", [0, 0], source="reused", pool_uid="pool-1")
        # Simulate sequence balancing: group rows need not be contiguous.
        rows = [rows[index] for index in (3, 0, 2, 1)]
        records = collect(rows)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["update_group"], {"key": "problem_pool_uid", "value": "pool-1"})
        self.assertEqual(records[0]["rollout_count"], 4)
        self.assertEqual(records[0]["solver_accuracy"], 0.5)

    def test_all_masked_groups_and_padding_uid_are_excluded(self):
        rows = group("masked", [1, 0]) + group("zero_loss_padding:test", [1, 0])
        batch = make_batch(rows)
        batch.batch["loss_mask"] = np.zeros((4, 2))
        self.assertEqual(collect_solver_audit_records(batch, [1, 0, 1, 0], 1), [])

    def test_missing_evidence_and_misaligned_scores_are_explicit(self):
        rows = group("a", [1, 0])
        for row in rows:
            row["solver_audit"] = None
        self.assertEqual(collect(rows)[0]["evidence_status"], "unavailable")
        with self.assertRaises(ValueError):
            collect_solver_audit_records(make_batch(rows), [1], 1)


@dataclass
class Document:
    source_doc_id: str
    chunk_id: str
    title: str
    text: str
    contents: str


class EvidenceTests(unittest.TestCase):
    def test_snapshot_keeps_full_selected_chunks_and_explicit_missing_ids(self):
        doc = Document("D1", "C1", "Title", "start " + "x" * 9000 + " tail", "raw\ncontents")
        payload = {
            "path": {"edges": [{"source_doc_id": "D1"}, {"source_doc_id": "missing"}]},
            "source_documents": {"D1": {"title": "Title"}},
            "gold_passages": [],
        }
        original = deepcopy(payload)
        evidence = snapshot_evidence(payload, {"D1": doc, "unused": doc})
        self.assertEqual(evidence["source_documents"]["D1"]["text"], doc.text)
        self.assertEqual(evidence["source_documents"]["D1"]["contents"], doc.contents)
        self.assertNotIn("unused", evidence["source_documents"])
        self.assertEqual(evidence["missing_document_ids"], ["missing"])
        self.assertEqual(payload, original)
        self.assertEqual(snapshot_evidence(None, {"D1": doc}), {})


class PersistenceTests(unittest.TestCase):
    def test_interval_flush_counts_frequency_without_rollout_or_replay_inflation(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = SolverAuditWriter(directory)
            writer.record_update(collect(group("a", [1, 0], origin="original-1"), step=1))
            writer.record_update(collect(group("oversampled", [1, 0], origin="original-1"), step=2))
            writer.record_update(collect(group("b", [1, 0], answer="  PARIS  ", origin="original-2"), step=49))
            writer.record_update(collect(group("reused", [1, 0], source="reused", pool_uid="pool-1"), step=49))
            self.assertIsNone(writer.flush(49))
            self.assertEqual(list(writer.output_dir.glob("*.jsonl")), [])
            path = writer.flush(50)
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([record["global_step"] for record in records], [1, 2, 49, 49])
            summary = json.loads(path.with_suffix(".summary.json").read_text())
            self.assertEqual(summary["interval"]["updated_question_groups"], 4)
            self.assertEqual(summary["interval"]["solver_rollouts"], 8)
            self.assertEqual(summary["interval"]["generated_questions"], 2)
            self.assertEqual(summary["interval"]["distinct_target_entities"], 1)
            self.assertEqual(summary["interval"]["reused_question_groups"], 1)
            self.assertEqual(summary["interval"]["entity_frequencies"][0]["generated_fraction"], 1)
            self.assertIsNone(writer.flush(50))
            writer.record_update(collect(group("c", [1, 0], answer="London"), step=51))
            partial = writer.flush(51, force=True)
            summary = json.loads(partial.with_suffix(".summary.json").read_text())
            self.assertEqual(summary["interval_start_step"], 51)
            self.assertEqual(summary["interval"]["updated_question_groups"], 1)
            self.assertEqual(summary["cumulative_since_run_start"]["updated_question_groups"], 5)
            self.assertEqual(summary["cumulative_since_run_start"]["distinct_target_entities"], 2)

    def test_empty_and_resumed_runs_do_not_overwrite_each_other(self):
        with tempfile.TemporaryDirectory() as directory:
            first = SolverAuditWriter(directory)
            second = SolverAuditWriter(directory, start_step=76)
            self.assertNotEqual(first.output_dir, second.output_dir)
            empty = first.flush(50)
            self.assertEqual(empty.read_text(), "")
            empty_summary = json.loads(empty.with_suffix(".summary.json").read_text())
            self.assertEqual(empty_summary["interval"]["distinct_target_entities"], 0)
            second.record_update(collect(group("a", [1, 0]), step=76))
            resumed = second.flush(100)
            self.assertEqual(resumed.name, "steps_00000076_00000100.jsonl")

    def test_record_snapshot_is_immutable_after_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = SolverAuditWriter(directory)
            record = collect(group("a", [1, 0]))[0]
            writer.record_update([record])
            record["source_documents"]["D1"]["text"] = "changed later"
            path = writer.flush(1, force=True)
            self.assertEqual(json.loads(path.read_text())["source_documents"]["D1"]["text"], "正文" * 4000)


def load_trainer_metadata_class():
    """Exercise actual trainer method bodies without importing distributed verl."""
    source = Path(__file__).resolve().parents[1] / "trainer" / "ago_ray_trainer.py"
    tree = ast.parse(source.read_text())
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AgoRayPPOTrainer")
    methods = {
        "_to_1d_object_array", "_solver_audit_metadata", "_make_solver_problem_record",
        "_create_solver_batch_from_records", "_record_problem_pool_entries", "_get_reuse_problem_records",
    }
    trainer.bases = []
    trainer.body = [node for node in trainer.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    pool = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ProblemPoolManager")
    isolated = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), pool, trainer], type_ignores=[])
    namespace = {
        "np": np, "uuid": uuid, "random": random, "deepcopy": deepcopy, "deque": deque,
        "make_prefix_for_solver": lambda question: question,
    }
    exec(compile(ast.fix_missing_locations(isolated), str(source), "exec"), namespace)
    instance = namespace["AgoRayPPOTrainer"]()
    instance.solver_audit_enabled = True
    instance.problem_pool_manager = namespace["ProblemPoolManager"]()
    instance.apo_pool_min_success_rate = 0.4
    instance.apo_reuse_success_rate_threshold = 0.5
    instance.qa_buffer_manager = None
    instance.solver_tokenizer = None
    instance.config = SimpleNamespace(solver_actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(temperature=1, prompt_length=32)))

    def prepare(raw_prompts, **kwargs):
        return SimpleNamespace(batch={"input_ids": np.zeros((len(raw_prompts), 2))}, non_tensor_batch={}, meta_info={})

    instance._prepare_generation_batch = prepare
    return instance


class TrainerMetadataTests(unittest.TestCase):
    def test_full_evidence_survives_problem_pool_reuse_and_single_record_batch(self):
        trainer = load_trainer_metadata_class()
        rows = group("original", [1, 0])
        for row in rows:
            row["solver_audit"].pop("origin_question_id")
        proposer = make_batch(rows)
        proposer.non_tensor_batch["validated_question_text"] = np.array([row["questions"] for row in rows], dtype=object)
        proposer.non_tensor_batch["target_answers"] = np.array(["Paris", "Paris"], dtype=object)
        trainer._record_problem_pool_entries(proposer, {0: 0.5})
        reused = trainer._get_reuse_problem_records(1)
        self.assertEqual(reused[0]["source"], "reused")
        self.assertEqual(reused[0]["solver_audit"]["origin_question_id"], "shared-proposer-prompt:0")
        self.assertNotEqual(reused[0]["question_uid"], "shared-proposer-prompt")
        solver = trainer._create_solver_batch_from_records(reused)
        self.assertEqual(solver.non_tensor_batch["solver_audit"].shape, (1,))
        self.assertEqual(solver.non_tensor_batch["solver_audit"][0]["evidence"]["source_documents"]["D1"]["text"], "正文" * 4000)
        dummy = trainer._make_solver_problem_record("dummy", "dummy", -1, "dummy")
        padded = trainer._create_solver_batch_from_records(reused + [dummy])
        self.assertEqual(padded.non_tensor_batch["solver_audit"].shape, (2,))
        self.assertIsNone(padded.non_tensor_batch["solver_audit"][1])
        for values in padded.non_tensor_batch.values():
            self.assertEqual(values.shape, (2,))

    def test_distinct_proposer_responses_keep_distinct_origins(self):
        trainer = load_trainer_metadata_class()
        rows = group("shared", [1, 0])
        for row in rows:
            row["solver_audit"].pop("origin_question_id")
        proposer = make_batch(rows)
        first = trainer._solver_audit_metadata(proposer, 0)
        second = trainer._solver_audit_metadata(proposer, 1)
        self.assertNotEqual(first["origin_question_id"], second["origin_question_id"])
        for key, values in proposer.non_tensor_batch.items():
            proposer.non_tensor_batch[key] = values[[1, 0]]
        self.assertEqual(trainer._solver_audit_metadata(proposer, 0)["origin_question_id"], second["origin_question_id"])
        trainer.solver_audit_enabled = False
        self.assertIsNone(trainer._solver_audit_metadata(proposer, 0))
        record = trainer._make_solver_problem_record("question", "answer", 0, "generated")
        batch = trainer._create_solver_batch_from_records([record])
        self.assertNotIn("solver_audit", batch.non_tensor_batch)


class ActorUpdateHookTests(unittest.TestCase):
    def test_audit_only_follows_successful_solver_actor_updates(self):
        source = Path(__file__).resolve().parents[1] / "trainer" / "ago_ray_trainer.py"
        tree = ast.parse(source.read_text())
        trainer_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AgoRayPPOTrainer")
        fit = next(node for node in trainer_class.body if isinstance(node, ast.FunctionDef) and node.name == "fit")
        update = next(node for node in fit.body if isinstance(node, ast.FunctionDef) and node.name == "update")
        start = next(index for index, node in enumerate(update.body) if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "skip_actor_update" for target in node.targets))
        hook = compile(ast.fix_missing_locations(ast.Module(body=update.body[start:start + 2], type_ignores=[])), str(source), "exec")

        scenarios = [
            (False, 6, 0, False, ["actor", "audit", "flush"]),
            (False, 4, 0, False, []),  # solver warmup
            (False, 6, 20, False, []),  # critic warmup
            (True, 6, 0, False, ["actor"]),
            (False, 6, 0, True, ["actor"]),
        ]
        for is_proposer, step, critic_warmup, fail, expected_events in scenarios:
            with self.subTest(is_proposer=is_proposer, step=step, critic_warmup=critic_warmup, fail=fail):
                events = []

                def actor_update(batch):
                    events.append("actor")
                    if fail:
                        raise RuntimeError("simulated update failure")
                    return SimpleNamespace(meta_info={"metrics": {}})

                def record_update(records):
                    self.assertEqual(len(records), 1)
                    events.append("audit")

                batch = make_batch(group("a", [1, 0]))
                instance = SimpleNamespace(
                    apo_compat_enabled=True,
                    global_steps=step,
                    apo_schedule_solver_warm_up_steps=5,
                    config=SimpleNamespace(do_search=False, trainer=SimpleNamespace(critic_warmup=critic_warmup)),
                    actor_rollout_wg=[SimpleNamespace(update_actor=actor_update)] * 2,
                    solver_audit_writer=SimpleNamespace(record_update=record_update, flush=lambda *args, **kwargs: events.append("flush")),
                    _get_correctness_scores=lambda batch: batch.non_tensor_batch["correctness_reward"],
                    solver_tokenizer=SimpleNamespace(decode=lambda *args, **kwargs: "<answer>Paris</answer>"),
                )
                namespace = {
                    "self": instance, "is_proposer": is_proposer, "role_index": 0 if is_proposer else 1,
                    "batch": batch, "timing_raw": {}, "metrics": {}, "is_last_step": False,
                    "actor_rollout_ref_cfg": SimpleNamespace(rollout=SimpleNamespace(multi_turn=SimpleNamespace(enable=False))),
                    "marked_timer": lambda *args, **kwargs: nullcontext(),
                    "collect_solver_audit_records": collect_solver_audit_records,
                    "extract_solution": lambda *args, **kwargs: "Paris",
                    "reduce_metrics": lambda metrics: metrics,
                }
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "simulated update failure"):
                        exec(hook, namespace)
                else:
                    exec(hook, namespace)
                self.assertEqual(events, expected_events)


if __name__ == "__main__":
    unittest.main()
