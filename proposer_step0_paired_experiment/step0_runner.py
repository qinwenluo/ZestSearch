"""Paired step-0 proposer generation using the production AGS flow.

This module is injected at process startup by this experiment's sitecustomize.
Only ``AgoRayPPOTrainer._run_qa_generation_only`` is replaced; all model
rollout, retrieval, evidence-path, prompt, and validation implementations are
reused from the unmodified AGScopy tree.
"""

from __future__ import annotations

import json
import hashlib
import os
import random
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from omegaconf import OmegaConf

from trainer.ago_ray_trainer import AgoRayPPOTrainer, parse_config_bool
from utils.answer_filtration import answer_pre_retrieval_filter_reason, retrieval_filter_reason
from utils.multihop_proposer import (
    MultihopSharedCache,
    adapt_retrieval_results,
    build_certified_multihop_context,
    build_context_from_path,
    path_to_dict,
)
from utils.prompt_prefix import make_prefix_for_proposer_answer, make_prefix_for_proposer_question
from utils.qa_em_format import extract_solution
from utils.spacy_runtime import SpacyRuntimeError

from proposer_step0_paired_experiment.contexts import (
    build_answer_retrieval_context,
    make_answer_retrieval_question_prompt,
)
from proposer_step0_paired_experiment.reference_sampler import sample_reference_questions


SCHEMA_VERSION = 2
CONDITIONS = ("answer_retrieval", "path_guided")


def _cfg(config: Any, key: str, default: Any) -> Any:
    value = OmegaConf.select(config, key)
    return default if value is None else value


def _first_train_file(value: Any) -> str:
    if isinstance(value, str):
        return value
    values = list(value)
    if not values:
        raise ValueError("data.train_files is empty")
    return str(values[0])


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _seed_retrieval_audit(raw_results: list) -> tuple[str, list[str]]:
    canonical = json.dumps(raw_results, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    document_ids = [document.source_doc_id for document in adapt_retrieval_results(raw_results)]
    return digest, document_ids


def _timing_metric(elapsed_seconds: float, input_count: int, **extra: Any) -> dict[str, Any]:
    metric = {
        "total_seconds": elapsed_seconds,
        "input_count": input_count,
        "seconds_per_input": elapsed_seconds / input_count if input_count else None,
    }
    metric.update(extra)
    return metric


def _generate_texts(
    self: AgoRayPPOTrainer,
    prompts: list[str],
    batch_size: int,
) -> tuple[list[str], dict[str, Any]]:
    started = time.perf_counter()
    texts: list[str] = []
    batch_count = 0
    preparation_seconds = 0.0
    rollout_seconds = 0.0
    decode_seconds = 0.0
    temperature = float(_cfg(self.config, "proposer_actor_rollout_ref.rollout.temperature", 1.0))
    prompt_length = int(_cfg(self.config, "proposer_actor_rollout_ref.rollout.prompt_length", 4096))
    for start in range(0, len(prompts), batch_size):
        batch_count += 1
        prompt_chunk = prompts[start : start + batch_size]
        substage_started = time.perf_counter()
        batch = self._prepare_generation_batch(
            prompt_chunk,
            temperature=temperature,
            tokenizer=self.proposer_tokenizer,
            max_prompt_length=prompt_length,
        )
        preparation_seconds += time.perf_counter() - substage_started
        substage_started = time.perf_counter()
        generated = self._generate_role_sequences_for_qa_only(batch, role="proposer")
        rollout_seconds += time.perf_counter() - substage_started
        substage_started = time.perf_counter()
        chunk_texts = self.proposer_tokenizer.batch_decode(
            generated.batch["responses"], skip_special_tokens=True
        )
        decode_seconds += time.perf_counter() - substage_started
        if len(chunk_texts) != len(prompt_chunk):
            raise RuntimeError(
                "This paired experiment requires exactly one proposer rollout per prompt; "
                f"received {len(chunk_texts)} responses for {len(prompt_chunk)} prompts. "
                "Set proposer_actor_rollout_ref.rollout.n=1."
            )
        texts.extend(chunk_texts)
    elapsed = time.perf_counter() - started
    return texts, _timing_metric(
        elapsed,
        len(prompts),
        batch_count=batch_count,
        configured_batch_size=batch_size,
        sub_stages={
            "batch_preparation": _timing_metric(preparation_seconds, len(prompts)),
            "proposer_rollout": _timing_metric(rollout_seconds, len(prompts)),
            "response_decode": _timing_metric(decode_seconds, len(prompts)),
        },
    )


def _generate_condition_texts(
    self: AgoRayPPOTrainer,
    candidates: list[dict[str, Any]],
    batch_size: int,
    seed: int,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Generate pure-condition batches in alternating order for exact timing."""

    indices = {
        condition: [
            index
            for index, candidate in enumerate(candidates)
            if candidate["condition"] == condition
        ]
        for condition in CONDITIONS
    }
    offsets = {condition: 0 for condition in CONDITIONS}
    texts: list[str | None] = [None] * len(candidates)
    elapsed = Counter()
    batch_counts = Counter()
    substage_elapsed = {
        condition: Counter() for condition in CONDITIONS
    }
    round_index = 0
    while any(offsets[condition] < len(indices[condition]) for condition in CONDITIONS):
        condition_order = list(CONDITIONS)
        if (int(seed) + round_index) % 2:
            condition_order.reverse()
        for condition in condition_order:
            start = offsets[condition]
            batch_indices = indices[condition][start : start + batch_size]
            if not batch_indices:
                continue
            batch_texts, batch_timing = _generate_texts(
                self,
                [candidates[index]["prompt"] for index in batch_indices],
                batch_size,
            )
            for index, text in zip(batch_indices, batch_texts):
                texts[index] = text
            offsets[condition] += len(batch_indices)
            elapsed[condition] += float(batch_timing["total_seconds"])
            batch_counts[condition] += int(batch_timing["batch_count"])
            for stage, metric in batch_timing["sub_stages"].items():
                substage_elapsed[condition][stage] += float(metric["total_seconds"])
        round_index += 1

    if any(text is None for text in texts):
        raise RuntimeError("Question generation did not return a response for every candidate")
    timings = {
        condition: _timing_metric(
            float(elapsed[condition]),
            len(indices[condition]),
            batch_count=int(batch_counts[condition]),
            configured_batch_size=batch_size,
            sub_stages={
                stage: _timing_metric(float(stage_elapsed), len(indices[condition]))
                for stage, stage_elapsed in sorted(substage_elapsed[condition].items())
            },
        )
        for condition in CONDITIONS
    }
    return [str(text) for text in texts], timings


def _path_config(self: AgoRayPPOTrainer) -> dict[str, Any]:
    return {
        "search_topk": int(_cfg(self.config, "proposer_multihop.search_topk", 5)),
        "beam_width": int(_cfg(self.config, "proposer_multihop.beam_width", 3)),
        "target_hops": max(1, min(int(_cfg(self.config, "proposer_multihop.target_hops", self.config.max_turns)), 3)),
        "spacy_model": self.proposer_spacy_model,
        "use_spacy": self.proposer_use_spacy_configured,
        "min_edge_strength": str(_cfg(self.config, "proposer_multihop.min_edge_strength", "weak")),
        "max_weak_edges": _cfg(self.config, "proposer_multihop.max_weak_edges", None),
        "max_candidate_paths": int(_cfg(self.config, "proposer_multihop.max_candidate_paths", 2000)),
        "strict_certification": parse_config_bool(
            _cfg(self.config, "proposer_multihop.strict_certification", False),
            default=False,
            name="proposer_multihop.strict_certification",
        ),
        "max_certify_paths": int(_cfg(self.config, "proposer_multihop.max_certify_paths", 200)),
        "max_entities_per_retrieval": _cfg(self.config, "proposer_multihop.max_entities_per_retrieval", None),
        "max_frontier_entities": _cfg(self.config, "proposer_multihop.max_frontier_entities", None),
        "use_path_sampling": parse_config_bool(
            _cfg(self.config, "proposer_multihop.use_path_sampling", False),
            default=False,
            name="proposer_multihop.use_path_sampling",
        ),
        "path_sample_width": int(_cfg(self.config, "proposer_multihop.path_sample_width", 2)),
        "path_sample_top_n": int(_cfg(self.config, "proposer_multihop.path_sample_top_n", 8)),
        "question_path_random_top_n": max(
            1, int(_cfg(self.config, "proposer_multihop.question_path_random_top_n", 1))
        ),
        "share_frontier_cache": parse_config_bool(
            _cfg(self.config, "proposer_multihop.share_frontier_cache", True),
            default=True,
            name="proposer_multihop.share_frontier_cache",
        ),
    }


def _make_question_candidates(
    self: AgoRayPPOTrainer,
    eligible: list[dict[str, Any]],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Counter], dict[str, dict[str, Any]]]:
    cfg = _path_config(self)
    model_path = str(self.config.proposer_actor_rollout_ref.model.path)
    failures = {condition: Counter() for condition in CONDITIONS}
    candidates: list[dict[str, Any]] = []

    def add_candidate(record: dict[str, Any], condition: str, context_text: str, materials: str, metadata: dict):
        candidates.append(
            {
                **record,
                "condition": condition,
                "context_text": context_text,
                "materials": materials,
                "context_metadata": metadata,
                "prompt": (
                    make_answer_retrieval_question_prompt(record["target_answer"], context_text)
                    if condition == "answer_retrieval"
                    else make_prefix_for_proposer_question(
                        record["target_answer"],
                        context_text,
                        cfg["target_hops"],
                        proposer_model_path=model_path,
                    )
                ),
            }
        )

    # The direct condition consumes exactly the already-frozen seed retrieval.
    direct_started = time.perf_counter()
    for record in eligible:
        try:
            context_text, materials, metadata = build_answer_retrieval_context(
                record["target_answer"], record["seed_results"]
            )
            add_candidate(record, "answer_retrieval", context_text, materials, metadata)
        except Exception as exc:
            failures["answer_retrieval"][f"context_error:{type(exc).__name__}"] += 1
    direct_elapsed = time.perf_counter() - direct_started

    shared_cache = MultihopSharedCache() if cfg["share_frontier_cache"] else None
    expansion_retrieval_seconds = 0.0
    expansion_retrieval_calls = 0
    expansion_retrieval_queries = 0

    def retrieve_one(query: str, topk: int):
        nonlocal expansion_retrieval_seconds, expansion_retrieval_calls, expansion_retrieval_queries
        retrieval_started = time.perf_counter()
        result = self.generation_manager._batch_search_with_topk([query], topk)["result"][0]
        expansion_retrieval_seconds += time.perf_counter() - retrieval_started
        expansion_retrieval_calls += 1
        expansion_retrieval_queries += 1
        return result

    def retrieve_many(queries: list[str], topk: int):
        nonlocal expansion_retrieval_seconds, expansion_retrieval_calls, expansion_retrieval_queries
        if not queries:
            return []
        retrieval_started = time.perf_counter()
        result = self.generation_manager._batch_search_with_topk(queries, topk)["result"]
        expansion_retrieval_seconds += time.perf_counter() - retrieval_started
        expansion_retrieval_calls += 1
        expansion_retrieval_queries += len(queries)
        return result

    path_started = time.perf_counter()
    for record in eligible:
        item_seed = int(seed) * 1_000_000 + int(record["sample_index"])
        try:
            certified = build_certified_multihop_context(
                answer=record["target_answer"],
                seed_raw_results=record["seed_results"],
                retrieve_fn=retrieve_one,
                retrieve_many_fn=retrieve_many,
                target_hops=cfg["target_hops"],
                expansion_topk=cfg["search_topk"],
                beam_width=cfg["beam_width"],
                spacy_model=cfg["spacy_model"],
                use_spacy=cfg["use_spacy"],
                min_edge_strength=cfg["min_edge_strength"],
                max_weak_edges=cfg["max_weak_edges"],
                max_candidate_paths=cfg["max_candidate_paths"],
                strict_certification=cfg["strict_certification"],
                max_certify_paths=cfg["max_certify_paths"],
                max_entities_per_retrieval=cfg["max_entities_per_retrieval"],
                max_frontier_entities=cfg["max_frontier_entities"],
                use_path_sampling=cfg["use_path_sampling"],
                path_sample_width=cfg["path_sample_width"],
                path_sample_top_n=cfg["path_sample_top_n"],
                path_sample_seed=item_seed,
                shared_cache=shared_cache,
            )
            if certified is None:
                failures["path_guided"]["no_certified_context"] += 1
                continue
            ranked_paths = list(certified.candidate_paths or (certified.path,))
            choice_pool = ranked_paths[: min(len(ranked_paths), cfg["question_path_random_top_n"])]
            if not choice_pool:
                failures["path_guided"]["no_candidate_path"] += 1
                continue
            path = random.Random(item_seed).choice(choice_pool)
            path_context = (
                certified
                if path.path_id == certified.path.path_id
                else build_context_from_path(
                    path,
                    certified.documents,
                    certified.all_edges,
                    candidate_paths=certified.candidate_paths or (path,),
                )
            )
            add_candidate(
                record,
                "path_guided",
                path_context.context_text,
                path_context.materials,
                {
                    "expansion_rounds": max(0, cfg["target_hops"] - 1),
                    "path": path_to_dict(path),
                },
            )
        except SpacyRuntimeError:
            raise
        except Exception as exc:
            failures["path_guided"][f"context_error:{type(exc).__name__}"] += 1
    path_elapsed = time.perf_counter() - path_started
    timings = {
        "answer_retrieval": _timing_metric(
            direct_elapsed,
            len(eligible),
            sub_stages={
                "expansion_retrieval": _timing_metric(
                    0.0, 0, call_count=0, search_topk=cfg["search_topk"]
                ),
                "context_compute_excluding_retrieval": _timing_metric(
                    direct_elapsed, len(eligible)
                ),
            },
        ),
        "path_guided": _timing_metric(
            path_elapsed,
            len(eligible),
            sub_stages={
                "expansion_retrieval": _timing_metric(
                    expansion_retrieval_seconds,
                    expansion_retrieval_queries,
                    call_count=expansion_retrieval_calls,
                    search_topk=cfg["search_topk"],
                ),
                "context_compute_excluding_retrieval": _timing_metric(
                    max(0.0, path_elapsed - expansion_retrieval_seconds), len(eligible)
                ),
            },
        ),
    }
    return candidates, failures, timings


def run_step0_paired(self: AgoRayPPOTrainer, logger=None):
    """Run target proposal and paired question proposal, then stop before solver."""

    del logger
    pipeline_started = time.perf_counter()
    cfg = self.config.get("qa_generation_only", {}) or {}
    reference_count = int(os.environ.get("STEP0_REFERENCE_COUNT", cfg.get("reference_count", 500)))
    reference_seed = int(os.environ.get("STEP0_REFERENCE_SEED", cfg.get("reference_seed", 42)))
    generation_batch_size = int(
        os.environ.get(
            "STEP0_GENERATION_BATCH_SIZE",
            cfg.get("generation_batch_size", self.config.data.train_batch_size),
        )
    )
    if generation_batch_size <= 0:
        raise ValueError("qa_generation_only.generation_batch_size must be positive")
    rollout_n = int(_cfg(self.config, "proposer_actor_rollout_ref.rollout.n", 1))
    if rollout_n != 1:
        raise ValueError("Set proposer_actor_rollout_ref.rollout.n=1 for paired one-to-one generation")

    output_dir_value = os.environ.get("STEP0_OUTPUT_DIR", cfg.get("output_dir", None))
    if not output_dir_value:
        output_dir_value = os.path.join(self.load_log_path, "proposer_step0_paired")
    output_dir = Path(str(output_dir_value)).expanduser().resolve()
    valid_dir = output_dir / "valid_questions"
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)

    shared_timings: dict[str, dict[str, Any]] = {}
    train_file = _first_train_file(self.config.data.train_files)
    stage_started = time.perf_counter()
    references = sample_reference_questions(train_file, reference_count, reference_seed)
    shared_timings["reference_sampling"] = _timing_metric(
        time.perf_counter() - stage_started, len(references)
    )
    stage_started = time.perf_counter()
    _atomic_jsonl(output_dir / "reference_manifest.jsonl", references)
    shared_timings["reference_manifest_write"] = _timing_metric(
        time.perf_counter() - stage_started, len(references)
    )

    model_path = str(self.config.proposer_actor_rollout_ref.model.path)
    stage_started = time.perf_counter()
    answer_prompts = [
        make_prefix_for_proposer_answer(row["reference_question"], proposer_model_path=model_path)
        for row in references
    ]
    shared_timings["target_prompt_construction"] = _timing_metric(
        time.perf_counter() - stage_started, len(answer_prompts)
    )
    answer_texts, shared_timings["target_generation"] = _generate_texts(
        self, answer_prompts, generation_batch_size
    )

    path_cfg = _path_config(self)
    answer_failures: Counter = Counter()
    pre_retrieval: list[dict[str, Any]] = []
    stage_started = time.perf_counter()
    for reference, response_text in zip(references, answer_texts):
        answer = extract_solution(response_text, target_tag="answer")
        reason = answer_pre_retrieval_filter_reason(
            answer,
            spacy_model=path_cfg["spacy_model"],
            use_spacy=path_cfg["use_spacy"],
        )
        if reason:
            answer_failures[reason] += 1
            continue
        pre_retrieval.append({**reference, "target_answer": answer})
    shared_timings["target_parsing_and_filtering"] = _timing_metric(
        time.perf_counter() - stage_started, len(references)
    )

    seed_groups: list[list] = []
    stage_started = time.perf_counter()
    if pre_retrieval:
        seed_groups = self.generation_manager._batch_search_with_topk(
            [row["target_answer"] for row in pre_retrieval], path_cfg["search_topk"]
        )["result"]
    shared_timings["seed_retrieval"] = _timing_metric(
        time.perf_counter() - stage_started,
        len(pre_retrieval),
        search_topk=path_cfg["search_topk"],
    )
    if len(seed_groups) != len(pre_retrieval):
        raise RuntimeError("Seed retriever returned a different number of result groups")

    eligible: list[dict[str, Any]] = []
    stage_started = time.perf_counter()
    for record, raw_results in zip(pre_retrieval, seed_groups):
        reason = retrieval_filter_reason(
            record["target_answer"], raw_results, top_k=path_cfg["search_topk"]
        )
        if reason:
            answer_failures[reason] += 1
            continue
        seed_hash, seed_document_ids = _seed_retrieval_audit(raw_results)
        eligible.append(
            {
                **record,
                "seed_retrieval_sha256": seed_hash,
                "seed_retrieval_document_ids": seed_document_ids,
                "seed_results": raw_results,
            }
        )
    shared_timings["retrieval_filtering_and_audit"] = _timing_metric(
        time.perf_counter() - stage_started, len(pre_retrieval)
    )

    # This file contains accepted targets, not generated questions. Raw proposer
    # completions and rejected questions are deliberately never persisted.
    stage_started = time.perf_counter()
    _atomic_jsonl(
        output_dir / "eligible_targets.jsonl",
        (
            {key: value for key, value in row.items() if key != "seed_results"}
            for row in eligible
        ),
    )
    shared_timings["eligible_targets_write"] = _timing_metric(
        time.perf_counter() - stage_started, len(eligible)
    )

    candidates, context_failures, context_timings = _make_question_candidates(
        self, eligible, reference_seed
    )
    # Interleave conditions reproducibly to avoid a systematic generation-order bias.
    random.Random(reference_seed + 17).shuffle(candidates)
    question_texts, question_generation_timings = _generate_condition_texts(
        self, candidates, generation_batch_size, reference_seed
    )

    valid_by_condition = {condition: [] for condition in CONDITIONS}
    invalid_reasons = {condition: Counter() for condition in CONDITIONS}
    attempts = Counter()
    validation_elapsed = Counter()
    for candidate, response_text in zip(candidates, question_texts):
        condition = candidate["condition"]
        attempts[condition] += 1
        validation_started = time.perf_counter()
        valid, question, reason, char_count, word_count = self._validate_generated_question(
            response_text,
            candidate["target_answer"],
            candidate["materials"],
        )
        validation_elapsed[condition] += time.perf_counter() - validation_started
        if not valid:
            invalid_reasons[condition][reason or "unknown"] += 1
            continue
        valid_by_condition[condition].append(
            {
                "schema_version": SCHEMA_VERSION,
                "condition": condition,
                "reference_id": candidate["reference_id"],
                "sample_index": candidate["sample_index"],
                "parquet_row_index": candidate["parquet_row_index"],
                "reference_question": candidate["reference_question"],
                "target_answer": candidate["target_answer"],
                "seed_retrieval_sha256": candidate["seed_retrieval_sha256"],
                "seed_retrieval_document_ids": candidate["seed_retrieval_document_ids"],
                "question": question,
                "validation_status": "valid",
                "question_char_count": char_count,
                "question_word_count": word_count,
                "materials": candidate["materials"],
                "context_metadata": candidate["context_metadata"],
            }
        )

    combined = []
    condition_summaries = {}
    condition_output_write_timings = {}
    attempted_reference_ids = {
        condition: {
            candidate["reference_id"]
            for candidate in candidates
            if candidate["condition"] == condition
        }
        for condition in CONDITIONS
    }
    shared_attempt_ids = set.intersection(*attempted_reference_ids.values())
    for condition in CONDITIONS:
        rows = sorted(valid_by_condition[condition], key=lambda row: row["sample_index"])
        stage_started = time.perf_counter()
        _atomic_jsonl(valid_dir / f"{condition}.jsonl", rows)
        condition_output_write_timings[condition] = _timing_metric(
            time.perf_counter() - stage_started, len(rows)
        )
        combined.extend(rows)
        valid_count = len(rows)
        attempt_count = int(attempts[condition])
        condition_summaries[condition] = {
            "reference_count": reference_count,
            "eligible_target_count": len(eligible),
            "generation_attempt_count": attempt_count,
            "valid_question_count": valid_count,
            "valid_rate_per_reference": valid_count / reference_count,
            "valid_rate_per_generation_attempt": valid_count / attempt_count if attempt_count else 0.0,
            "context_failure_reason_counts": dict(sorted(context_failures[condition].items())),
            "invalid_question_reason_counts": dict(sorted(invalid_reasons[condition].items())),
        }
    combined.sort(key=lambda row: (row["sample_index"], row["condition"]))
    stage_started = time.perf_counter()
    _atomic_jsonl(valid_dir / "combined.jsonl", combined)
    shared_timings["combined_valid_output_write"] = _timing_metric(
        time.perf_counter() - stage_started, len(combined)
    )

    condition_timings = {}
    for condition in CONDITIONS:
        validation_timing = _timing_metric(
            float(validation_elapsed[condition]), int(attempts[condition])
        )
        method_total = (
            float(context_timings[condition]["total_seconds"])
            + float(question_generation_timings[condition]["total_seconds"])
            + float(validation_timing["total_seconds"])
        )
        condition_timings[condition] = {
            "context_construction": context_timings[condition],
            "question_generation": question_generation_timings[condition],
            "question_validation": validation_timing,
            "valid_output_write": condition_output_write_timings[condition],
            "method_total_seconds": method_total,
            "method_seconds_per_eligible_target": method_total / len(eligible) if eligible else None,
        }

    measured_pipeline_seconds = time.perf_counter() - pipeline_started
    accounted_seconds = sum(
        float(metric["total_seconds"]) for metric in shared_timings.values()
    ) + sum(
        float(condition_timings[condition]["method_total_seconds"])
        + float(condition_timings[condition]["valid_output_write"]["total_seconds"])
        for condition in CONDITIONS
    )
    timing = {
        "clock": "time.perf_counter",
        "unit": "seconds",
        "pipeline_total_seconds": measured_pipeline_seconds,
        "accounted_stage_seconds": accounted_seconds,
        "unattributed_overhead_seconds": max(0.0, measured_pipeline_seconds - accounted_seconds),
        "shared_stages": shared_timings,
        "conditions": condition_timings,
        "measurement_notes": [
            "Shared target proposal and seed-retrieval stages are reported separately and are not attributed to either condition.",
            "Question-generation time includes prompt tensor preparation, proposer rollout, and response decoding.",
            "Generation and context sub-stages are nested diagnostics and are not added again to accounted_stage_seconds.",
            "Conditions use pure-condition batches in alternating order with the same configured batch size.",
            "Context-construction time includes any condition-specific retrieval and evidence-path expansion.",
            "Pipeline total ends after valid-question outputs are written and before summary.json serialization.",
        ],
    }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "mode": "step0_paired_proposer_only",
        "train_file": str(Path(train_file).expanduser().resolve()),
        "reference_seed": reference_seed,
        "reference_count": reference_count,
        "target_generation_attempt_count": reference_count,
        "pre_retrieval_target_count": len(pre_retrieval),
        "eligible_target_count": len(eligible),
        "eligible_target_rate_per_reference": len(eligible) / reference_count,
        "target_failure_reason_counts": dict(sorted(answer_failures.items())),
        "proposer_model": model_path,
        "generation_batch_size": generation_batch_size,
        "path_guided_target_hops": path_cfg["target_hops"],
        "answer_retrieval_expansion_rounds": 0,
        "solver_workers_initialized_by_main_ago": True,
        "solver_rollout_called": False,
        "solver_update_called": False,
        "proposer_update_called": False,
        "validator": {
            "apo_compat_enabled": bool(self.apo_compat_enabled),
            "apo_question_min_chars": int(getattr(self, "apo_question_min_chars", 0)),
            "apo_question_max_chars": int(getattr(self, "apo_question_max_chars", 0)),
            "apo_question_min_words": int(getattr(self, "apo_question_min_words", 0)),
            "apo_require_supporting_info": bool(getattr(self, "apo_require_supporting_info", False)),
            "apo_disallow_answer_in_question": bool(getattr(self, "apo_disallow_answer_in_question", True)),
            "apo_require_outer_entity": bool(getattr(self, "apo_require_outer_entity", False)),
            "apo_disallow_bridge_entities": bool(getattr(self, "apo_disallow_bridge_entities", False)),
            "question_length_filter_enabled": bool(getattr(self, "question_length_filter_enabled", False)),
            "question_min_chars": int(getattr(self, "question_min_chars", 0)),
            "question_max_chars": int(getattr(self, "question_max_chars", 0)),
        },
        "conditions": condition_summaries,
        "timing": timing,
        "shared_generation_attempt_reference_count": len(shared_attempt_ids),
        "valid_question_files": {
            condition: str(valid_dir / f"{condition}.jsonl") for condition in CONDITIONS
        },
        "combined_valid_question_file": str(valid_dir / "combined.jsonl"),
        "note": (
            "Only questions passing the production legality validator are persisted. "
            "The unchanged main_ago initializes both role workers, but this fit override calls only proposer rollout."
        ),
    }
    _atomic_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def install_patch() -> None:
    """Install the isolated runtime override idempotently."""

    if getattr(AgoRayPPOTrainer, "_step0_paired_patch_installed", False):
        return
    def fit_step0_only(self):
        # Match the beginning of the production fit(): step 0 and checkpoint
        # restoration.  Then deliberately execute proposer generation only.
        self.global_steps = 0
        self._load_checkpoint()
        return run_step0_paired(self, logger=None)

    AgoRayPPOTrainer._run_qa_generation_only = run_step0_paired
    AgoRayPPOTrainer.fit = fit_step0_only
    AgoRayPPOTrainer._step0_paired_patch_installed = True
    print(
        "[proposer-step0-paired] isolated QA-generation override installed "
        f"pid={os.getpid()} ray_expected={os.environ.get('STEP0_RAY_PATCH_EXPECTED', '0')}",
        flush=True,
    )
