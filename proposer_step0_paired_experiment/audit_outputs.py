"""Audit a completed paired run without invoking any model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def audit_timing(summary: dict) -> None:
    """Validate timing coverage and denominators for schema-v2 outputs."""

    if int(summary.get("schema_version", 1)) < 2:
        return
    timing = summary.get("timing")
    if not isinstance(timing, dict):
        raise AssertionError("schema-v2 summary is missing timing metrics")
    if timing.get("clock") != "time.perf_counter" or timing.get("unit") != "seconds":
        raise AssertionError("timing clock or unit is inconsistent")

    def assert_metric(metric: dict, expected_count: int, label: str) -> None:
        if not isinstance(metric, dict):
            raise AssertionError(f"{label}: timing metric is missing")
        elapsed = metric.get("total_seconds")
        if not isinstance(elapsed, (int, float)) or elapsed < 0:
            raise AssertionError(f"{label}: total_seconds must be non-negative")
        if metric.get("input_count") != expected_count:
            raise AssertionError(f"{label}: timing input_count is inconsistent")
        per_input = metric.get("seconds_per_input")
        expected_per_input = elapsed / expected_count if expected_count else None
        if expected_per_input is None:
            if per_input is not None:
                raise AssertionError(f"{label}: seconds_per_input must be null for zero inputs")
        elif not isinstance(per_input, (int, float)) or abs(per_input - expected_per_input) > 1e-12:
            raise AssertionError(f"{label}: seconds_per_input is inconsistent")

    def assert_generation_metric(metric: dict, expected_count: int, label: str) -> None:
        assert_metric(metric, expected_count, label)
        sub_stages = metric.get("sub_stages", {})
        for stage in ("batch_preparation", "proposer_rollout", "response_decode"):
            assert_metric(sub_stages.get(stage), expected_count, f"{label}.{stage}")
        nested_total = sum(sub_stages[stage]["total_seconds"] for stage in sub_stages)
        if nested_total - metric["total_seconds"] > 1e-12:
            raise AssertionError(f"{label}: generation sub-stages exceed stage total")

    shared = timing.get("shared_stages", {})
    shared_counts = {
        "reference_sampling": summary["reference_count"],
        "reference_manifest_write": summary["reference_count"],
        "target_prompt_construction": summary["reference_count"],
        "target_generation": summary["reference_count"],
        "target_parsing_and_filtering": summary["reference_count"],
        "seed_retrieval": summary["pre_retrieval_target_count"],
        "retrieval_filtering_and_audit": summary["pre_retrieval_target_count"],
        "eligible_targets_write": summary["eligible_target_count"],
        "combined_valid_output_write": sum(
            summary["conditions"][condition]["valid_question_count"]
            for condition in ("answer_retrieval", "path_guided")
        ),
    }
    for stage, expected_count in shared_counts.items():
        if stage == "target_generation":
            assert_generation_metric(shared.get(stage), expected_count, f"shared.{stage}")
        else:
            assert_metric(shared.get(stage), expected_count, f"shared.{stage}")

    for condition in ("answer_retrieval", "path_guided"):
        condition_timing = timing.get("conditions", {}).get(condition, {})
        attempt_count = summary["conditions"][condition]["generation_attempt_count"]
        valid_count = summary["conditions"][condition]["valid_question_count"]
        assert_metric(
            condition_timing.get("context_construction"),
            summary["eligible_target_count"],
            f"{condition}.context_construction",
        )
        context_sub_stages = condition_timing["context_construction"].get("sub_stages", {})
        expected_expansion_queries = (
            context_sub_stages.get("expansion_retrieval", {}).get("input_count")
        )
        if not isinstance(expected_expansion_queries, int) or expected_expansion_queries < 0:
            raise AssertionError(f"{condition}: expansion retrieval query count is invalid")
        assert_metric(
            context_sub_stages.get("expansion_retrieval"),
            expected_expansion_queries,
            f"{condition}.context_construction.expansion_retrieval",
        )
        assert_metric(
            context_sub_stages.get("context_compute_excluding_retrieval"),
            summary["eligible_target_count"],
            f"{condition}.context_construction.context_compute_excluding_retrieval",
        )
        context_nested_total = sum(
            metric["total_seconds"] for metric in context_sub_stages.values()
        )
        if context_nested_total - condition_timing["context_construction"]["total_seconds"] > 1e-12:
            raise AssertionError(f"{condition}: context sub-stages exceed stage total")
        assert_generation_metric(
            condition_timing.get("question_generation"),
            attempt_count,
            f"{condition}.question_generation",
        )
        assert_metric(
            condition_timing.get("question_validation"),
            attempt_count,
            f"{condition}.question_validation",
        )
        assert_metric(
            condition_timing.get("valid_output_write"),
            valid_count,
            f"{condition}.valid_output_write",
        )
        expected_method_total = sum(
            condition_timing[stage]["total_seconds"]
            for stage in ("context_construction", "question_generation", "question_validation")
        )
        if abs(condition_timing.get("method_total_seconds", -1) - expected_method_total) > 1e-12:
            raise AssertionError(f"{condition}: method_total_seconds is inconsistent")

    for field in (
        "pipeline_total_seconds",
        "accounted_stage_seconds",
        "unattributed_overhead_seconds",
    ):
        value = timing.get(field)
        if not isinstance(value, (int, float)) or value < 0:
            raise AssertionError(f"timing.{field} must be non-negative")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def audit(run_dir: Path) -> dict:
    from utils.multihop_proposer import (
        contains_answer_surface_leak,
        validate_question_against_certified_materials,
    )

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    audit_timing(summary)
    reference_rows = read_jsonl(run_dir / "reference_manifest.jsonl")
    if len(reference_rows) != summary["reference_count"]:
        raise AssertionError("reference manifest count differs from summary")
    normalized_refs = {" ".join(row["reference_question"].casefold().split()) for row in reference_rows}
    if len(normalized_refs) != len(reference_rows):
        raise AssertionError("reference manifest contains duplicate questions")
    reference_ids = {row["reference_id"] for row in reference_rows}
    eligible_rows = read_jsonl(run_dir / "eligible_targets.jsonl")
    eligible_by_id = {row["reference_id"]: row for row in eligible_rows}
    if len(eligible_by_id) != len(eligible_rows):
        raise AssertionError("eligible target file contains duplicate reference IDs")
    if not set(eligible_by_id).issubset(reference_ids):
        raise AssertionError("eligible target refers to an unknown reference ID")
    if len(eligible_rows) != summary["eligible_target_count"]:
        raise AssertionError("eligible target count differs from summary")

    validator = summary["validator"]

    def assert_still_valid(row: dict) -> None:
        question = str(row.get("question") or "").strip()
        answer = str(row.get("target_answer") or "")
        materials = str(row.get("materials") or "")
        char_count = len(question)
        word_count = len(question.split())
        if validator["apo_compat_enabled"]:
            if char_count < validator["apo_question_min_chars"]:
                raise AssertionError("persisted question fails minimum character count")
            maximum = validator["apo_question_max_chars"]
            if maximum > 0 and char_count > maximum:
                raise AssertionError("persisted question fails maximum character count")
            if word_count < validator["apo_question_min_words"]:
                raise AssertionError("persisted question fails minimum word count")
            if validator["apo_disallow_answer_in_question"] and contains_answer_surface_leak(question, answer):
                raise AssertionError("persisted question leaks its target answer")
            if validator["apo_require_supporting_info"] and not materials.strip():
                raise AssertionError("persisted question lacks supporting materials")
            errors = validate_question_against_certified_materials(
                question,
                answer,
                materials,
                require_outer_entity=validator["apo_require_outer_entity"],
                disallow_bridge_entities=validator["apo_disallow_bridge_entities"],
                disallow_answer=validator["apo_disallow_answer_in_question"],
            )
        else:
            if validator["question_length_filter_enabled"]:
                if char_count < validator["question_min_chars"]:
                    raise AssertionError("persisted question fails minimum character count")
                maximum = validator["question_max_chars"]
                if maximum > 0 and char_count > maximum:
                    raise AssertionError("persisted question fails maximum character count")
            errors = validate_question_against_certified_materials(question, answer, materials)
        if errors:
            raise AssertionError(f"persisted question fails certified validation: {errors}")

    result = {"ok": True, "reference_count": len(reference_rows), "conditions": {}}
    combined_expected = 0
    for condition in ("answer_retrieval", "path_guided"):
        path = run_dir / "valid_questions" / f"{condition}.jsonl"
        rows = read_jsonl(path)
        expected = summary["conditions"][condition]["valid_question_count"]
        if len(rows) != expected:
            raise AssertionError(f"{condition}: file count {len(rows)} != summary count {expected}")
        if any(row.get("condition") != condition for row in rows):
            raise AssertionError(f"{condition}: condition label mismatch")
        if any(row.get("validation_status") != "valid" for row in rows):
            raise AssertionError(f"{condition}: non-valid status was persisted")
        if any(not str(row.get("question") or "").strip().endswith("?") for row in rows):
            raise AssertionError(f"{condition}: persisted row has no legal question text")
        ids = [row["reference_id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise AssertionError(f"{condition}: more than one persisted question for a reference")
        for row in rows:
            eligible = eligible_by_id.get(row["reference_id"])
            if eligible is None:
                raise AssertionError(f"{condition}: question does not belong to an eligible target")
            if row["target_answer"] != eligible["target_answer"]:
                raise AssertionError(f"{condition}: target answer differs from eligible target")
            if row["seed_retrieval_sha256"] != eligible["seed_retrieval_sha256"]:
                raise AssertionError(f"{condition}: seed retrieval hash differs from eligible target")
            assert_still_valid(row)
        expected_rate = len(rows) / summary["reference_count"]
        actual_rate = summary["conditions"][condition]["valid_rate_per_reference"]
        if abs(expected_rate - actual_rate) > 1e-12:
            raise AssertionError(f"{condition}: valid rate is inconsistent")
        attempt_count = summary["conditions"][condition]["generation_attempt_count"]
        failures = sum(summary["conditions"][condition]["context_failure_reason_counts"].values())
        if attempt_count + failures != summary["eligible_target_count"]:
            raise AssertionError(f"{condition}: attempt and context-failure accounting is inconsistent")
        expected_attempt_rate = len(rows) / attempt_count if attempt_count else 0.0
        actual_attempt_rate = summary["conditions"][condition]["valid_rate_per_generation_attempt"]
        if abs(expected_attempt_rate - actual_attempt_rate) > 1e-12:
            raise AssertionError(f"{condition}: per-attempt valid rate is inconsistent")
        combined_expected += len(rows)
        result["conditions"][condition] = {
            "valid_question_count": len(rows),
            "valid_rate_per_reference": actual_rate,
            "generation_attempt_count": summary["conditions"][condition]["generation_attempt_count"],
        }

    combined = read_jsonl(run_dir / "valid_questions" / "combined.jsonl")
    if len(combined) != combined_expected:
        raise AssertionError("combined valid-question count is inconsistent")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.run_dir.expanduser().resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
