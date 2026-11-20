"""Condition contexts for the paired step-0 proposer comparison."""

from __future__ import annotations

import re
from typing import Any

from utils.multihop_proposer import (
    EntityRef,
    EvidencePath,
    adapt_retrieval_results,
    build_context_from_path,
    stable_entity_id,
)


MAX_PASSAGE_CHARS = 4000


def _clean(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def build_answer_retrieval_context(answer: str, seed_raw_results: list) -> tuple[str, str, dict]:
    """Return a zero-expansion context backed only by the seed retrieval.

    No entity extraction, frontier search, or evidence-edge construction occurs.
    The certified-material wrapper is used only so the production question
    validator can apply the same answer-leak and supporting-info checks.
    """

    documents = adapt_retrieval_results(seed_raw_results)
    documents_by_id = {document.source_doc_id: document for document in documents}
    answer_entity = EntityRef(
        stable_entity_id(answer),
        answer,
        (answer,),
        label="ANSWER",
        canonical_key=f"answer::{answer.casefold().strip()}",
        confidence=1.0,
    )
    answer_only_path = EvidencePath(
        path_id="ANSWER_RETRIEVAL_ZERO_EXPANSION",
        entities=(answer_entity,),
        edges=(),
    )
    certified = build_context_from_path(
        answer_only_path,
        documents_by_id,
        [],
        candidate_paths=(answer_only_path,),
    )

    lines = ["Retrieved evidence for the target answer (zero path-expansion rounds):"]
    public_documents = []
    for index, document in enumerate(documents, 1):
        passage = _clean(document.text)[:MAX_PASSAGE_CHARS]
        lines.append(
            f"[Evidence {index}]\nTitle: {_clean(document.title) or '(untitled)'}\nPassage: {passage}"
        )
        public_documents.append(
            {
                "source_doc_id": document.source_doc_id,
                "chunk_id": document.chunk_id,
                "title": _clean(document.title),
                "passage": passage,
                "retrieval_rank": document.retrieval_rank,
                "retrieval_score": document.retrieval_score,
            }
        )
    return "\n\n".join(lines), certified.materials, {
        "expansion_rounds": 0,
        "retrieved_documents": public_documents,
        "path": {"path_id": answer_only_path.path_id, "entities": [answer], "edges": []},
    }


def make_answer_retrieval_question_prompt(answer: str, evidence_context: str) -> str:
    """Direct-evidence control prompt without path/bridge terminology."""

    return f"""You are an expert question proposer for Wikipedia QA generation.

Target answer:
{answer}

Retrieved evidence:
{evidence_context}

Create exactly ONE clear question whose intended answer is exactly the target answer.

Use <think>...</think> to reason step by step. The target answer may appear in
<think>, but it must not appear in <question>.

Rules:
- Ground the question only in the retrieved evidence.
- Do not add unsupported facts.
- Ask for the target answer itself, not another entity.
- Do not reveal the target answer or an obvious alias in the question.
- The target answer must be the single natural answer.
- Write one concise, self-contained sentence, preferably under 30 words.
- Produce exactly one final question.

Output exactly:
<think>
...
</think>
<question>...</question>

After </question>, stop immediately.
"""

