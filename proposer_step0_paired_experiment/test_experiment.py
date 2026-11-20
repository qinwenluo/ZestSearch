from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from proposer_step0_paired_experiment.reference_sampler import (
    extract_reference_question,
    sample_reference_questions,
)
from proposer_step0_paired_experiment.audit_outputs import audit_timing


class ReferenceSamplerTests(unittest.TestCase):
    def test_extracts_last_user_message(self):
        row = {
            "prompt": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "Who wrote the novel?"},
            ]
        }
        self.assertEqual(extract_reference_question(row), "Who wrote the novel?")

    def test_sampling_is_unique_and_deterministic(self):
        rows = [
            (0, {"question": "Question A?"}),
            (1, {"question": " question   a "}),
            (2, {"question": "Question B?"}),
            (3, {"question": "Question C?"}),
        ]
        with tempfile.TemporaryDirectory() as directory:
            parquet = Path(directory) / "train.parquet"
            parquet.touch()
            with patch(
                "proposer_step0_paired_experiment.reference_sampler._iter_parquet_rows",
                return_value=iter(rows),
            ):
                first = sample_reference_questions(parquet, count=3, seed=7)
            with patch(
                "proposer_step0_paired_experiment.reference_sampler._iter_parquet_rows",
                return_value=iter(rows),
            ):
                second = sample_reference_questions(parquet, count=3, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len({row["reference_question_sha256"] for row in first}), 3)


class AnswerRetrievalContextTests(unittest.TestCase):
    def test_zero_expansion_context_has_no_edges(self):
        try:
            from proposer_step0_paired_experiment.contexts import (
                build_answer_retrieval_context,
                make_answer_retrieval_question_prompt,
            )
        except ModuleNotFoundError as exc:
            self.skipTest(f"optional AGS runtime dependency is unavailable: {exc.name}")
        raw = [
            {
                "document": {
                    "id": "doc-1",
                    "title": "Paris",
                    "text": "Paris is the capital and largest city of France.",
                },
                "score": 0.9,
            }
        ]
        context, materials, metadata = build_answer_retrieval_context("Paris", raw)
        self.assertEqual(metadata["expansion_rounds"], 0)
        self.assertEqual(metadata["path"]["edges"], [])
        self.assertIn("Paris", context)
        self.assertTrue(materials.strip())
        prompt = make_answer_retrieval_question_prompt("Paris", context)
        self.assertNotIn("evidence path", prompt.casefold())
        self.assertNotIn("bridge", prompt.casefold())


class TimingAuditTests(unittest.TestCase):
    def test_accepts_complete_schema_v2_timing(self):
        def metric(total, count):
            return {
                "total_seconds": total,
                "input_count": count,
                "seconds_per_input": total / count if count else None,
            }

        def generation_metric(total, count):
            result = metric(total, count)
            result["sub_stages"] = {
                "batch_preparation": metric(total * 0.1, count),
                "proposer_rollout": metric(total * 0.8, count),
                "response_decode": metric(total * 0.1, count),
            }
            return result

        def context_metric(total, count, retrieval_total=0.0, retrieval_queries=0):
            result = metric(total, count)
            result["sub_stages"] = {
                "expansion_retrieval": metric(retrieval_total, retrieval_queries),
                "context_compute_excluding_retrieval": metric(
                    total - retrieval_total, count
                ),
            }
            return result

        summary = {
            "schema_version": 2,
            "reference_count": 2,
            "pre_retrieval_target_count": 2,
            "eligible_target_count": 1,
            "conditions": {
                condition: {
                    "generation_attempt_count": 1,
                    "valid_question_count": 1,
                }
                for condition in ("answer_retrieval", "path_guided")
            },
        }
        summary["timing"] = {
            "clock": "time.perf_counter",
            "unit": "seconds",
            "pipeline_total_seconds": 3.0,
            "accounted_stage_seconds": 2.5,
            "unattributed_overhead_seconds": 0.5,
            "shared_stages": {
                "reference_sampling": metric(0.1, 2),
                "reference_manifest_write": metric(0.1, 2),
                "target_prompt_construction": metric(0.1, 2),
                "target_generation": generation_metric(0.5, 2),
                "target_parsing_and_filtering": metric(0.1, 2),
                "seed_retrieval": metric(0.5, 2),
                "retrieval_filtering_and_audit": metric(0.1, 2),
                "eligible_targets_write": metric(0.1, 1),
                "combined_valid_output_write": metric(0.1, 2),
            },
            "conditions": {},
        }
        for condition in ("answer_retrieval", "path_guided"):
            condition_timing = {
                "context_construction": context_metric(
                    0.2,
                    1,
                    retrieval_total=0.1 if condition == "path_guided" else 0.0,
                    retrieval_queries=1 if condition == "path_guided" else 0,
                ),
                "question_generation": generation_metric(0.4, 1),
                "question_validation": metric(0.1, 1),
                "valid_output_write": metric(0.1, 1),
            }
            condition_timing["method_total_seconds"] = 0.7
            condition_timing["method_seconds_per_eligible_target"] = 0.7
            summary["timing"]["conditions"][condition] = condition_timing

        audit_timing(summary)

    def test_rejects_missing_schema_v2_timing(self):
        summary = {"schema_version": 2}
        with self.assertRaisesRegex(AssertionError, "timing metrics"):
            audit_timing(summary)


if __name__ == "__main__":
    unittest.main()
