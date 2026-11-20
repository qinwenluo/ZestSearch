"""Lossless audit records for mixed-accuracy questions actually used by solver.

Records are buffered across updates and flushed every N *global* steps, including
an empty interval when all updates were skipped. A normal final step flushes the
partial interval. Each training invocation gets its own directory so restarting
from an older checkpoint cannot overwrite or silently double-count a prior run.
Entity frequencies use NFKC/casefold/whitespace-normalized answer surfaces; they
are not entity linking. Independent judgments deliberately start as null.
"""

from __future__ import annotations

import json
import math
import os
import unicodedata
import uuid
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path


def normalize_target_entity(answer):
    return " ".join(unicodedata.normalize("NFKC", str(answer)).casefold().split())


def json_safe(value):
    """Convert metadata without the truncation used by diagnostic sample logs."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported solver audit value: {type(value).__name__}")


def snapshot_evidence(payload, documents):
    """Keep the selected path and full retrieved chunks, without changing prompts.

    `text` and `contents` are preserved exactly as returned by the retrieval
    adapter. They are retrieved chunks, not necessarily entire source articles.
    """
    if not payload:
        return {}
    snapshot = deepcopy(payload)
    document_ids = list(snapshot.get("source_documents", {}))
    document_ids.extend(edge["source_doc_id"] for edge in snapshot.get("path", {}).get("edges", []))
    document_ids.extend(passage["source_doc_id"] for passage in snapshot.get("gold_passages", []))
    snapshot["source_documents"] = {
        doc_id: asdict(documents[doc_id])
        for doc_id in dict.fromkeys(document_ids)
        if doc_id in documents
    }
    snapshot["missing_document_ids"] = sorted(set(document_ids) - set(documents))
    return snapshot


def collect_solver_audit_records(batch, correctness_scores, global_step, decode_answer=None):
    """Read the final update batch, grouping just as the mixed/reuse filters do.

    `decode_answer(index)` may return the solver's extracted final answer. It is
    called only for selected questions. No training tensor/metadata is modified.
    """
    row_count = len(batch.batch)
    if len(correctness_scores) != row_count:
        raise ValueError("Solver audit correctness scores do not align with the update batch")
    metadata = batch.non_tensor_batch

    def get(key, index, default=None):
        values = metadata.get(key)
        return values[index] if values is not None else default

    groups = defaultdict(list)
    for index in range(row_count):
        source = str(get("question_source", index, "generated"))
        uid = str(get("uid", index, get("question_uid", index, index)))
        if source in {"dummy", "zero_loss_padding"} or uid.startswith("zero_loss_padding:"):
            continue
        pool_uid = str(get("problem_pool_uid", index, ""))
        if source == "reused" and pool_uid:
            group_id = (source, "problem_pool_uid", pool_uid)
        else:
            # uid is assigned once per solver input before rollout repetition.
            # proposer_idx is only round-local in non-dynamic sampling modes.
            group_id = (source, "uid", uid)
        groups[group_id].append(index)

    records = []
    for group_id, indices in groups.items():
        scores = [float(correctness_scores[index]) for index in indices]
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("Solver audit received non-finite correctness scores")
        correct_count = sum(score > 0.0 for score in scores)
        if not 0 < correct_count < len(indices):
            continue
        # A fully masked group cannot contribute to the actor update.
        mask = batch.batch.get("loss_mask", batch.batch.get("response_mask"))
        if mask is not None and not any(float(mask[index].sum()) > 0 for index in indices):
            continue
        first = indices[0]
        audit = get("solver_audit", first) or {}
        evidence = audit.get("evidence") or {}
        reward_model = json_safe(get("reward_model", first, {}))
        ground_truth = reward_model.get("ground_truth", {})
        answers = ground_truth.get("target", [])
        if isinstance(answers, str):
            answers = [answers]
        answer = str(answers[0]) if answers else ""
        question = str(get("questions", first, ""))
        # A repeated proposer prompt may produce different questions. Never use
        # question_uid alone to merge them, even when they share an answer/path.
        for index in indices:
            if str(get("questions", index, "")) != question or json_safe(get("reward_model", index, {})) != reward_model:
                raise ValueError("Solver audit group contains different question-answer pairs")

        rollouts = []
        for index, score in zip(indices, scores):
            rollout = {
                "uid": str(get("uid", index, "")),
                "correctness_score": score,
                "correct": score > 0.0,
            }
            if decode_answer is not None:
                rollout["final_answer"] = decode_answer(index)
            if "rewards" in batch.batch:
                rollout["total_reward"] = float(batch.batch["rewards"][index].sum())
            for key in (
                "raw_correctness_reward", "protocol_valid_correctness_reward",
                "tool_cost_reward", "invalid_information_reward", "search_nums",
            ):
                if key in metadata:
                    rollout[key] = json_safe(get(key, index))
            rollouts.append(rollout)

        documents = evidence.get("source_documents", {})
        records.append(json_safe({
            "schema_version": 1,
            "global_step": int(global_step),
            "source": group_id[0],
            "update_group": {"key": group_id[1], "value": group_id[2]},
            "question_uid": get("question_uid", first),
            "proposer_idx": get("proposer_idx", first),
            "problem_pool_uid": get("problem_pool_uid", first),
            "origin_question_id": audit.get("origin_question_id"),
            "generation_step": audit.get("generation_step"),
            "answer_group_id": audit.get("answer_group_id"),
            "question": question,
            "answer": answer,
            "accepted_answers": answers,
            "target_entity_key": normalize_target_entity(answer),
            "solver_accuracy": correct_count / len(indices),
            "correctness_source": "correctness_reward" if "correctness_reward" in metadata else "positive_reward_fallback",
            "correct_rollouts": correct_count,
            "rollout_count": len(indices),
            "solver_rollouts": rollouts,
            "evidence_path": evidence.get("path"),
            "source_documents": documents,
            "gold_passages": evidence.get("gold_passages", []),
            "missing_document_ids": evidence.get("missing_document_ids", []),
            "evidence_status": (
                "captured" if documents and evidence.get("path") and not evidence.get("missing_document_ids")
                else "incomplete" if evidence else "unavailable"
            ),
            "question_materials": get("question_materials", first, ""),
            "independent_audit": {
                "status": "pending",
                "answer_correct": None,
                "answer_unique": None,
                "evidence_entails_answer": None,
                "multihop_necessary": None,
                "minimal_required_hops": None,
                "alternative_answers": [],
                "reviewer": None,
                "notes": "",
            },
        }))
    return records


class _EntitySummary:
    def __init__(self):
        self.update_counts = Counter()
        self.generated_counts = Counter()
        self.reused_counts = Counter()
        self.forms = defaultdict(Counter)
        self.generated_origins = set()
        self.rollout_count = 0
        self.missing_evidence_count = 0

    def add(self, record):
        key = record["target_entity_key"]
        self.update_counts[key] += 1
        self.forms[key][record["answer"]] += 1
        self.rollout_count += record["rollout_count"]
        self.missing_evidence_count += record["evidence_status"] != "captured" or bool(record["missing_document_ids"])
        if record["source"] == "reused":
            self.reused_counts[key] += 1
        elif record["source"] == "generated":
            origin = record["origin_question_id"] or record["record_id"]
            if origin not in self.generated_origins:
                self.generated_origins.add(origin)
                self.generated_counts[key] += 1

    def to_dict(self):
        total = sum(self.update_counts.values())
        generated_total = sum(self.generated_counts.values())
        return {
            "updated_question_groups": total,
            "solver_rollouts": self.rollout_count,
            "distinct_target_entities": len(self.update_counts),
            "generated_questions": generated_total,
            "generated_distinct_target_entities": len(self.generated_counts),
            "reused_question_groups": sum(self.reused_counts.values()),
            "questions_missing_evidence": self.missing_evidence_count,
            "entity_frequencies": [
                {
                    "target_entity_key": key,
                    "answer_forms": dict(self.forms[key]),
                    "updated_question_groups": count,
                    "update_fraction": count / total,
                    "generated_questions": self.generated_counts[key],
                    "generated_fraction": self.generated_counts[key] / generated_total if generated_total else 0.0,
                    "reused_question_groups": self.reused_counts[key],
                }
                for key, count in self.update_counts.most_common()
            ],
        }


class SolverAuditWriter:
    def __init__(self, output_dir, save_freq=50, start_step=1, run_metadata=None):
        if int(save_freq) <= 0:
            raise ValueError("trainer.solver_audit.save_freq must be positive")
        self.save_freq = int(save_freq)
        self.start_step = int(start_step)
        self.window_start = self.start_step
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"run_{timestamp}_{uuid.uuid4().hex[:8]}"
        self.output_dir = Path(output_dir).expanduser().resolve() / self.run_id
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.pending = []
        self.cumulative = _EntitySummary()
        self.window = _EntitySummary()
        self.record_count = 0
        self._write_json("manifest.json", {
            "schema_version": 1,
            "run_id": self.run_id,
            "start_step": self.start_step,
            "save_freq_global_steps": self.save_freq,
            "selection": "successful solver actor update; 0 < group accuracy < 1; exclude dummy/zero-loss padding",
            "frequency_scope": "only audited solver update questions, not all proposer generations",
            "entity_key_rule": "NFKC + casefold + whitespace collapse; no alias or homonym resolution",
            "generated_count_rule": "distinct generated origin_question_id; exclude replay and solver input oversampling duplicates",
            "document_scope": "full retrieved chunks referenced by the selected proposer evidence path/passages",
            "buffering": "all updates are buffered; flush at global step multiples and normal final step; unflushed data is lost on abrupt termination",
            "run_metadata": json_safe(run_metadata or {}),
        })

    def _write_json(self, filename, payload):
        target = self.output_dir / filename
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, target)

    def record_update(self, records):
        for record in records:
            self.record_count += 1
            record = dict(record, run_id=self.run_id, record_id=f"{self.run_id}:{self.record_count}")
            # Serialize now so neither reused problem-pool dictionaries nor later
            # batch operations can change an already captured update.
            self.pending.append(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            self.cumulative.add(record)
            self.window.add(record)

    def flush(self, global_step, force=False):
        step = int(global_step)
        if step < self.window_start or (not force and step % self.save_freq):
            return None
        stem = f"steps_{self.window_start:08d}_{step:08d}"
        target = self.output_dir / f"{stem}.jsonl"
        temporary = target.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            handle.writelines(self.pending)
        os.replace(temporary, target)
        self._write_json(f"{stem}.summary.json", {
            "schema_version": 1,
            "run_id": self.run_id,
            "interval_start_step": self.window_start,
            "interval_end_step": step,
            "records_file": target.name,
            "interval": self.window.to_dict(),
            "cumulative_since_run_start": self.cumulative.to_dict(),
        })
        self.pending.clear()
        self.window = _EntitySummary()
        self.window_start = step + 1
        return target
