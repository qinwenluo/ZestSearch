"""Freeze unique reference questions directly from the configured train parquet."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, Optional


def normalize_question(text: str) -> str:
    text = str(text or "").strip().casefold()
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _maybe_json(value: str) -> Any:
    value = str(value or "").strip()
    if not value or value[0] not in "[{":
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _message_question(value: Any) -> Optional[str]:
    if isinstance(value, str):
        parsed = _maybe_json(value)
        if parsed is not value:
            return _message_question(parsed)
        return value.strip() or None
    if isinstance(value, dict):
        role = str(value.get("role") or "").casefold()
        content = value.get("content")
        if role in {"user", "human"} and isinstance(content, str) and content.strip():
            return content.strip()
        for key in ("question", "Question", "query", "problem"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return None
    if isinstance(value, (list, tuple)):
        user_messages = []
        other_messages = []
        for item in value:
            candidate = _message_question(item)
            if not candidate:
                continue
            if isinstance(item, dict) and str(item.get("role") or "").casefold() in {"user", "human"}:
                user_messages.append(candidate)
            else:
                other_messages.append(candidate)
        if user_messages:
            return user_messages[-1]
        if other_messages:
            return other_messages[-1]
    return None


def extract_reference_question(row: dict[str, Any]) -> Optional[str]:
    """Extract the same user question represented by a train-parquet row.

    AGS datasets have used both direct question columns and chat-message prompt
    columns.  Direct columns take precedence; prompt-like columns fall back to
    the last user message.
    """

    for key in ("question", "Question", "query", "problem"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for key in ("prompt", "raw_prompt", "messages"):
        if key in row:
            candidate = _message_question(row.get(key))
            if candidate:
                return candidate
    return None


def _iter_parquet_rows(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("pyarrow is required to read train.parquet") from exc

    parquet = pq.ParquetFile(path)
    row_index = 0
    for batch in parquet.iter_batches(batch_size=2048):
        for row in batch.to_pylist():
            yield row_index, row
            row_index += 1


def sample_reference_questions(
    train_file: str | Path,
    count: int = 500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample unique reference questions without replacement and freeze row IDs."""

    path = Path(train_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"train parquet not found: {path}")
    if count <= 0:
        raise ValueError("count must be positive")

    candidates: list[tuple[int, str, str]] = []
    seen = set()
    for row_index, row in _iter_parquet_rows(path):
        question = extract_reference_question(row)
        key = normalize_question(question or "")
        if not key or key in seen:
            continue
        seen.add(key)
        candidates.append((row_index, question.strip(), key))

    if len(candidates) < count:
        raise ValueError(
            f"train parquet contains only {len(candidates)} unique parseable questions; requested {count}"
        )

    rng = random.Random(int(seed))
    selected = rng.sample(candidates, count)
    records = []
    for sample_index, (row_index, question, normalized) in enumerate(selected):
        digest = hashlib.sha256(
            f"{path}|{row_index}|{normalized}".encode("utf-8")
        ).hexdigest()
        records.append(
            {
                "reference_id": f"ref_{sample_index:04d}_{digest[:12]}",
                "sample_index": sample_index,
                "parquet_row_index": row_index,
                "reference_question": question,
                "reference_question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
                "train_file": str(path),
                "sample_seed": int(seed),
            }
        )
    return records

