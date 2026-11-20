#!/usr/bin/env python3
"""Standalone test runner for AGO proposer multi-hop question generation.

This script intentionally avoids Ray/training dependencies. It validates the
optimized evidence-chain builder and can optionally call an OpenAI-compatible
proposer endpoint to generate <question>...</question>.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.multihop_proposer import (  # noqa: E402
    build_certified_multihop_context,
    extract_certified_payload,
    normalize_for_match,
    split_title_and_text,
    validate_question_against_certified_materials,
)
from utils.prompt_prefix import make_prefix_for_proposer_question  # noqa: E402
from utils.spacy_runtime import SpacyRuntimeError, get_spacy_ner_nlp  # noqa: E402


def str2bool(value: str) -> bool:
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid bool value: {value}")


def safe_slug(text: str, max_len: int = 80) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    return (slug or "case")[:max_len]


def read_answers(args: argparse.Namespace) -> List[str]:
    answers: List[str] = []
    if args.answers_file:
        for line in Path(args.answers_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                answers.append(line)
    answers.extend(args.answers or [])
    seen = set()
    deduped = []
    for answer in answers:
        key = normalize_for_match(answer)
        if key and key not in seen:
            seen.add(key)
            deduped.append(answer)
    return deduped


class HttpRetriever:
    def __init__(self, url: str, timeout: float = 60.0, retries: int = 2):
        self.url = url
        self.timeout = timeout
        self.retries = retries

    def batch(self, queries: List[str], topk: int) -> List[list]:
        payload = {"queries": queries, "topk": topk, "return_scores": True}
        last_error: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                response = requests.post(self.url, json=payload, timeout=self.timeout)
                response.raise_for_status()
                data = response.json()
                if "result" not in data:
                    raise KeyError(f"retriever response missing result: keys={list(data.keys())}")
                return data["result"]
            except Exception as exc:  # pragma: no cover - cluster/network dependent
                last_error = exc
                if attempt < self.retries:
                    time.sleep(1.0 + attempt)
        raise RuntimeError(f"retriever request failed after {self.retries + 1} attempts: {last_error}")

    def one(self, query: str, topk: int) -> list:
        return self.batch([query], topk)[0]


class LocalWiki18KeywordRetriever:
    """Small local smoke-test retriever.

    This is not a replacement for the real AGS retriever. It exists only for
    fast cluster/job sanity checks when a small wiki18 sample jsonl is available.
    """

    def __init__(self, jsonl_path: Path):
        self.jsonl_path = jsonl_path
        self.rows = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            title, text, contents = split_title_and_text(row)
            self.rows.append((row, title, text, normalize_for_match(contents)))

    def one(self, query: str, topk: int) -> list:
        qnorm = normalize_for_match(query)
        tokens = set(qnorm.split())
        scored = []
        for idx, (row, title, _text, norm) in enumerate(self.rows):
            title_norm = normalize_for_match(title)
            score = 0.0
            if qnorm == title_norm:
                score += 5.0
            if qnorm and qnorm in norm:
                score += 3.0
            if qnorm and qnorm in title_norm:
                score += 2.0
            score += 0.05 * sum(1 for token in tokens if len(token) > 2 and token in norm)
            if score > 0:
                scored.append((score, idx, row))
        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        return [{"document": row, "score": float(score)} for score, _idx, row in scored[:topk]]

    def batch(self, queries: List[str], topk: int) -> List[list]:
        return [self.one(query, topk) for query in queries]


def call_openai_chat_proposer(
    prompt: str,
    url: str,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    api_key: Optional[str],
) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"unexpected proposer response shape: {data}") from exc


def extract_tag(text: str, tag: str) -> Optional[str]:
    matches = re.findall(rf"<{tag}>(.*?)</{tag}>", text or "", flags=re.DOTALL)
    if not matches:
        return None
    contents = [match.strip() for match in matches if match.strip() and match.strip() != "..."]
    if not contents:
        return None
    value = contents[-1]
    return value or None


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def case_to_markdown(case: Dict[str, Any]) -> List[str]:
    lines = [f"### {case['answer']}", ""]
    lines.append(f"- Status: `{case['status']}`")
    if case["status"] != "success":
        lines.append(f"- Reason: {case.get('reason', '')}")
        lines.append("")
        return lines

    lines.append(f"- Chain: `{' -> '.join(case['chain'])}`")
    lines.append(f"- Entity labels: `{case['entity_labels']}`")
    lines.append(f"- Edge strengths: `{case['edge_strengths']}`")
    lines.append(f"- Edge rules: `{case['edge_rules']}`")
    lines.append(f"- Source docs: `{case['source_docs']}`")
    lines.append(f"- Gold passages: `{case['gold_passage_count']}`")
    if case.get("generated_question"):
        lines.append(f"- Generated question: {case['generated_question']}")
        lines.append(f"- Validation errors: `{case.get('validation_errors', [])}`")
    lines.append("")
    return lines


def build_case(
    answer: str,
    retriever: Any,
    args: argparse.Namespace,
    output_dir: Path,
) -> Dict[str, Any]:
    start = time.time()
    timing: Dict[str, float] = {}
    stage_start = time.time()
    seed_results = retriever.one(answer, args.topk)
    timing["timing/seed_retrieval_sec"] = round(time.time() - stage_start, 6)
    stage_start = time.time()
    context = build_certified_multihop_context(
        answer=answer,
        seed_raw_results=seed_results,
        retrieve_fn=lambda query, topk: retriever.one(query, topk),
        target_hops=args.target_hops,
        expansion_topk=args.topk,
        beam_width=args.beam_width,
        spacy_model=args.spacy_model,
        use_spacy=args.use_spacy,
        min_edge_strength=args.min_edge_strength,
        max_weak_edges=args.max_weak_edges,
        max_candidate_paths=args.max_candidate_paths,
        strict_certification=args.strict_certification,
        max_certify_paths=args.max_certify_paths,
        max_entities_per_retrieval=args.max_entities_per_retrieval,
        max_frontier_entities=args.max_frontier_entities,
        use_path_sampling=args.use_path_sampling,
        path_sample_width=args.path_sample_width,
        path_sample_top_n=args.path_sample_top_n,
        path_sample_seed=args.path_sample_seed,
        timing_accumulator=timing,
    )
    timing["timing/evidence_context_build_wall_sec"] = round(time.time() - stage_start, 6)

    case: Dict[str, Any] = {
        "answer": answer,
        "status": "failed" if context is None else "success",
        "elapsed_sec": round(time.time() - start, 3),
        "timing": timing,
    }
    if context is None:
        case["reason"] = "no_certified_multihop_path"
        return case

    payload = extract_certified_payload(context.materials) or {}
    stage_start = time.time()
    prompt = make_prefix_for_proposer_question(
        answer,
        context.context_text,
        args.target_hops,
        proposer_model_path=args.proposer_model_path,
    )
    timing["timing/prompt_build_sec"] = round(time.time() - stage_start, 6)
    slug = safe_slug(answer)
    stage_start = time.time()
    write_text(output_dir / "prompts" / f"{slug}.txt", prompt)
    write_text(output_dir / "materials" / f"{slug}.txt", context.materials)
    write_text(output_dir / "materials" / f"{slug}.json", json.dumps(payload, ensure_ascii=False, indent=2))
    timing["timing/material_write_sec"] = round(time.time() - stage_start, 6)

    case.update(
        {
            "chain": [entity.name for entity in context.path.entities],
            "entity_labels": [entity.label for entity in context.path.entities],
            "edge_strengths": [edge.relation_strength for edge in context.path.edges],
            "edge_rules": [edge.relation_rule for edge in context.path.edges],
            "source_docs": context.path.source_doc_ids,
            "gold_passage_count": len(payload.get("gold_passages", [])),
            "prompt_path": str(output_dir / "prompts" / f"{slug}.txt"),
            "materials_path": str(output_dir / "materials" / f"{slug}.txt"),
            "materials_json_path": str(output_dir / "materials" / f"{slug}.json"),
        }
    )

    if args.generate_question:
        stage_start = time.time()
        raw_response = call_openai_chat_proposer(
            prompt=prompt,
            url=args.proposer_url,
            model=args.proposer_model,
            temperature=args.proposer_temperature,
            max_tokens=args.proposer_max_tokens,
            timeout=args.timeout,
            api_key=args.proposer_api_key,
        )
        timing["timing/proposer_question_generation_sec"] = round(time.time() - stage_start, 6)
        stage_start = time.time()
        write_text(output_dir / "questions" / f"{slug}.raw.txt", raw_response)
        question = extract_tag(raw_response, "question")
        if question and not question.endswith("?"):
            question += "?"
        errors = (
            validate_question_against_certified_materials(
                question,
                answer,
                context.materials,
                require_outer_entity=args.require_outer_entity,
                disallow_bridge_entities=args.disallow_bridge_entities,
                disallow_answer=True,
            )
            if question
            else ["missing_unique_question_tag"]
        )
        timing["timing/question_parse_validate_log_sec"] = round(time.time() - stage_start, 6)
        case.update(
            {
                "raw_proposer_response_path": str(output_dir / "questions" / f"{slug}.raw.txt"),
                "generated_question": question,
                "validation_errors": errors,
                "question_valid": bool(question and not errors),
            }
        )
    return case


def make_retriever(args: argparse.Namespace) -> Any:
    if args.retriever_url:
        return HttpRetriever(args.retriever_url, timeout=args.timeout, retries=args.retries)
    if args.wiki18_jsonl:
        return LocalWiki18KeywordRetriever(Path(args.wiki18_jsonl))
    default_sample = ROOT / ".cache" / "wiki18" / "wiki-18.sample.5000.jsonl"
    if default_sample.exists():
        return LocalWiki18KeywordRetriever(default_sample)
    raise ValueError("provide --retriever-url or --wiki18-jsonl")


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", nargs="*", default=[], help="Inline answer strings.")
    parser.add_argument("--answers-file", help="One answer per line.")
    parser.add_argument("--retriever-url", help="AGS/AGO /retrieve endpoint.")
    parser.add_argument("--wiki18-jsonl", help="Local wiki18 jsonl sample for smoke tests.")
    parser.add_argument("--output-dir", default=str(ROOT / "proposer_generation_test" / "outputs" / "run"))
    parser.add_argument("--target-hops", type=int, default=3)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--beam-width", type=int, default=2)
    parser.add_argument("--max-candidate-paths", type=int, default=200)
    parser.add_argument("--strict-certification", type=str2bool, default=False)
    parser.add_argument("--max-certify-paths", type=int, default=50)
    parser.add_argument("--max-entities-per-retrieval", type=int, default=8)
    parser.add_argument("--max-frontier-entities", type=int, default=4)
    parser.add_argument("--use-path-sampling", type=str2bool, default=True)
    parser.add_argument("--path-sample-width", type=int, default=2)
    parser.add_argument("--path-sample-top-n", type=int, default=8)
    parser.add_argument("--path-sample-seed", type=int, default=0)
    parser.add_argument("--require-outer-entity", type=str2bool, default=False)
    parser.add_argument("--disallow-bridge-entities", type=str2bool, default=False)
    parser.add_argument("--use-spacy", type=str2bool, default=True)
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--min-edge-strength", choices=["weak", "medium", "strong"], default="weak")
    parser.add_argument("--max-weak-edges", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--generate-question", action="store_true")
    parser.add_argument("--proposer-url", default=os.environ.get("PROPOSER_URL"))
    parser.add_argument("--proposer-model", default=os.environ.get("PROPOSER_MODEL", "proposer"))
    parser.add_argument(
        "--proposer-model-path",
        default=os.environ.get("PROPOSER_BASE_MODEL") or os.environ.get("PROPOSER_MODEL", "proposer"),
        help="Model path/name used only for prompt selection, e.g. Qwen3-specific prompts.",
    )
    parser.add_argument("--proposer-api-key", default=os.environ.get("PROPOSER_API_KEY"))
    parser.add_argument("--proposer-temperature", type=float, default=0.0)
    parser.add_argument("--proposer-max-tokens", type=int, default=512)
    args = parser.parse_args(argv)
    if args.generate_question and not args.proposer_url:
        parser.error("--generate-question requires --proposer-url or PROPOSER_URL")
    return args


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    if not args.use_spacy:
        raise SpacyRuntimeError("spaCy NER is required for question generation; --use-spacy must be true.")
    get_spacy_ner_nlp(args.spacy_model)
    answers = read_answers(args)
    if not answers:
        raise SystemExit("no answers provided; use --answers or --answers-file")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    retriever = make_retriever(args)

    cases_path = output_dir / "cases.jsonl"
    summary_lines = [
        "# Proposer Generation Test Summary",
        "",
        f"- Answers: {len(answers)}",
        f"- Retriever: {'http' if args.retriever_url else 'local_wiki18'}",
        f"- target_hops: {args.target_hops}",
        f"- topk: {args.topk}",
        f"- use_path_sampling: {args.use_path_sampling}",
        f"- path_sample_width: {args.path_sample_width}",
        f"- path_sample_top_n: {args.path_sample_top_n}",
        f"- use_spacy: {args.use_spacy}",
        f"- generate_question: {args.generate_question}",
        f"- proposer_model_path: {args.proposer_model_path}",
        "",
    ]

    cases = []
    with cases_path.open("w", encoding="utf-8") as handle:
        for index, answer in enumerate(answers, 1):
            print(f"[{index}/{len(answers)}] {answer}", flush=True)
            case = build_case(answer, retriever, args, output_dir)
            cases.append(case)
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"  status={case['status']} elapsed={case['elapsed_sec']}s", flush=True)

    success_count = sum(1 for case in cases if case["status"] == "success")
    summary_lines.extend(
        [
            f"- Certified paths: {success_count}/{len(cases)}",
            "",
            "## Cases",
            "",
        ]
    )
    for case in cases:
        summary_lines.extend(case_to_markdown(case))
    write_text(output_dir / "summary.md", "\n".join(summary_lines))

    print(f"cases_jsonl={cases_path}")
    print(f"summary_md={output_dir / 'summary.md'}")
    print(f"certified_paths={success_count}/{len(cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
