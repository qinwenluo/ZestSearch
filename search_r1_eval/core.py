"""Search-R1 evaluation semantics, independent of the inference framework.

Adapted from PeterGriffinJin/Search-R1 (Apache-2.0); see UPSTREAM.json.
The original answer extractor, observation truncation, and response prefix
limit are deliberate compatibility choices. Full traces are kept for auditing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__:
    from .vendor.qa_em import em_check, extract_solution
else:
    from vendor.qa_em import em_check, extract_solution


UPSTREAM_COMMIT = "598e61bd1d36895726d28a8d06b3a15bed19f5d3"
ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
ACTION_PATTERN = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL)
INVALID_ACTION = (
    "\nMy previous action is invalid. "
    "If I want to search, I should put the query between <search> and </search>. "
    "If I want to give the final answer, I should put the answer between "
    "<answer> and </answer>. Let me try again.\n"
)


@dataclass(frozen=True)
class EvalConfig:
    max_turns: int = 4
    max_prompt_length: int = 4096
    max_start_length: int = 2048
    max_response_length: int = 500
    max_obs_length: int = 500
    topk: int = 3

    def __post_init__(self):
        for key, value in vars(self).items():
            if not isinstance(value, int) or value < (0 if key == "max_turns" else 1):
                raise ValueError(f"Invalid {key}: {value}")
        if self.max_start_length > self.max_prompt_length:
            raise ValueError("max_start_length must not exceed max_prompt_length")


@dataclass(frozen=True)
class Example:
    sample_id: str
    source_file: str
    row_index: int
    data_source: str
    question: str | None
    golden_answers: list[str]
    messages: list[dict[str, str]]


def search_r1_prompt(question: str) -> str:
    """Exact base prefix from scripts/data_process/qa_search_test_merge.py."""
    question = question.strip()
    if not question:
        raise ValueError("Question is empty")
    if not question.endswith("?"):
        question += "?"
    return (
        "Answer the given question. "
        "You must conduct reasoning inside <think> and </think> first every time you get new information. "
        "After reasoning, if you find you lack some knowledge, you can call a search engine by "
        "<search> query </search> and it will return the top searched results between "
        "<information> and </information>. "
        "You can search as many times as your want. "
        "If you find no further external knowledge needed, you can directly provide the answer inside "
        "<answer> and </answer>, without detailed illustrations. For example, "
        f"<answer> Beijing </answer>. Question: {question}\n"
    )


def normalize_row(row: dict[str, Any], path: Path, index: int, file_index: int,
                  prompt_mode: str) -> Example:
    if not isinstance(row, dict):
        raise ValueError(f"{path}:{index}: expected a JSON object")
    messages = row.get("prompt")
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if messages is not None:
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{path}:{index}: prompt must be a nonempty message list or string")
        if any(not isinstance(m, dict) or not isinstance(m.get("content"), str)
               or m.get("role") not in {"system", "user", "assistant"} for m in messages):
            raise ValueError(f"{path}:{index}: only text chat messages are supported")
    extra = row.get("extra_info") or {}
    question = row.get("question") or (extra.get("question") if isinstance(extra, dict) else None)
    if not question and messages:
        user_messages = [m["content"] for m in messages if m["role"] == "user"]
        match = re.search(r"\bQuestion:\s*(.+)\Z", user_messages[-1], re.DOTALL | re.IGNORECASE) if user_messages else None
        if match:
            question = match.group(1).strip()
    if question is not None and not isinstance(question, str):
        raise ValueError(f"{path}:{index}: question must be a string")
    if prompt_mode == "search-r1":
        if not question:
            raise ValueError(
                f"{path}:{index}: cannot extract question. Supply a question field, "
                "a prompt containing 'Question:', or explicitly use --prompt-mode dataset."
            )
        messages = [{"role": "user", "content": search_r1_prompt(question)}]
    elif prompt_mode == "dataset":
        if not messages:
            raise ValueError(f"{path}:{index}: --prompt-mode dataset requires a prompt field")
    else:
        raise ValueError(f"Unknown prompt_mode: {prompt_mode}")

    reward_model = row.get("reward_model") or {}
    ground_truth = reward_model.get("ground_truth", {}) if isinstance(reward_model, dict) else {}
    targets = ground_truth.get("target") if isinstance(ground_truth, dict) else None
    if targets is None:
        targets = row.get("golden_answers", row.get("answers"))
    if isinstance(targets, str):
        targets = [targets]
    if not isinstance(targets, list) or not targets or any(not isinstance(t, str) for t in targets):
        raise ValueError(f"{path}:{index}: expected nonempty string/list answer aliases in reward_model.ground_truth.target or golden_answers")
    return Example(
        sample_id=f"{file_index}:{index}", source_file=str(path.resolve()), row_index=index,
        data_source=str(row.get("data_source") or path.stem), question=question,
        golden_answers=targets, messages=messages,
    )


def load_examples(paths: list[str], prompt_mode: str = "search-r1") -> list[Example]:
    examples = []
    for file_index, filename in enumerate(paths):
        path = Path(filename).expanduser()
        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq
            rows = pq.read_table(path).to_pylist()
        elif path.suffix.lower() == ".jsonl":
            with path.open(encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
        elif path.suffix.lower() == ".json":
            rows = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                raise ValueError(f"{path}: JSON input must contain a list of records")
        else:
            raise ValueError(f"Unsupported data file: {path}; use parquet, jsonl, or json")
        examples.extend(normalize_row(row, path, i, file_index, prompt_mode) for i, row in enumerate(rows))
    return examples


def postprocess_response(text: str) -> str:
    # Search has priority even if an answer closing tag occurs earlier upstream.
    if "</search>" in text:
        return text.split("</search>", 1)[0] + "</search>"
    if "</answer>" in text:
        return text.split("</answer>", 1)[0] + "</answer>"
    return text


def parse_action(text: str) -> tuple[str | None, str]:
    match = ACTION_PATTERN.search(text)
    return (match.group(1), match.group(2).strip()) if match else (None, "")


def passages_to_string(documents: list[dict]) -> str:
    pieces = []
    for index, item in enumerate(documents):
        content = item["document"]["contents"]
        title, *body = content.split("\n")
        pieces.append(f"Doc {index + 1}(Title: {title}) " + "\n".join(body) + "\n")
    return "".join(pieces)


def official_em(solution: str, aliases: list[str]) -> float:
    # Same rule as vendored compute_score_em; omit its random console printing.
    answer = extract_solution(solution)
    return float(answer is not None and em_check(answer, aliases))


class HTTPRetriever:
    def __init__(self, url: str, topk: int = 3, timeout: float = 30, retries: int = 2):
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        self.url, self.topk, self.timeout = url, topk, timeout
        self.session = requests.Session()
        self.session.mount("http://", HTTPAdapter(max_retries=Retry(
            total=retries, backoff_factor=0.2, allowed_methods=["POST"],
            status_forcelist=[429, 500, 502, 503, 504],
        )))
        self.session.mount("https://", self.session.adapters["http://"])

    def search(self, queries: list[str]) -> list[list[dict]]:
        if not queries:
            return []
        response = self.session.post(self.url, json={
            "queries": queries, "topk": self.topk, "return_scores": True,
        }, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        results = payload.get("result") if isinstance(payload, dict) else None
        if not isinstance(results, list) or len(results) != len(queries):
            raise ValueError("Retriever must return one result list per query")
        for documents in results:
            if not isinstance(documents, list):
                raise ValueError("Retriever result must contain document lists")
            for item in documents:
                if not isinstance(item, dict) or not isinstance(item.get("document"), dict) or not isinstance(item["document"].get("contents"), str):
                    raise ValueError("Expected retriever item.document.contents as text (return_scores=true)")
        return results

    def close(self):
        self.session.close()


@dataclass
class _State:
    example: Example
    prompt_text: str
    scoring_prompt_ids: list[int]
    history: list[int]
    response_ids: list[int] = field(default_factory=list)
    generated_ids: list[int] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    active: bool = True
    stop_reason: str = "turn_limit"
    search_count: int = 0
    history_dropped_tokens: int = 0
    prompt_pad_tokens: int = 0


def run_batch(examples: list[Example], tokenizer, backend, retriever,
              config: EvalConfig) -> list[dict]:
    """Run 4 searchable turns + 1 final generation with default config.

    backend.generate accepts token-ID lists and returns token_ids/finish_reason
    dictionaries in input order. No chat template is reapplied between turns.
    """
    pad_id = tokenizer.pad_token_id

    def encode(text):
        return list(tokenizer.encode(text, add_special_tokens=False))

    def without_padding(token_ids):
        return [t for t in token_ids if t != pad_id]

    states = []
    for example in examples:
        prompt_text = (tokenizer.apply_chat_template(example.messages, tokenize=False, add_generation_prompt=True)
                       if tokenizer.chat_template else example.messages[0]["content"])
        input_ids = encode(prompt_text)
        if not input_ids or len(input_ids) > config.max_prompt_length:
            raise ValueError(f"{example.sample_id}: prompt has {len(input_ids)} tokens; expected 1..{config.max_prompt_length}. No silent input truncation.")
        # Upstream uses the full initial prompt for generation, but only the
        # last max_start_length tokens as the prompt returned to RewardManager.
        scoring_tail = input_ids[-config.max_start_length:]
        nonpad_count = sum(t != pad_id for t in scoring_tail)
        if not nonpad_count:
            raise ValueError(f"{example.sample_id}: prompt contains only pad tokens")
        # RewardManager takes the last attention_mask.sum() prompt tokens.
        # This also preserves its behavior when EOS is used as padding.
        scoring_ids = scoring_tail[-nonpad_count:]
        first_nonpad = next(i for i, t in enumerate(input_ids) if t != pad_id)
        state = _State(example, prompt_text, scoring_ids, input_ids[first_nonpad:])
        state.prompt_pad_tokens = input_ids.count(pad_id)
        states.append(state)

    for turn in range(config.max_turns + 1):
        active = [s for s in states if s.active]
        if not active:
            break
        outputs = backend.generate([s.history for s in active])
        if len(outputs) != len(active):
            raise ValueError("Inference backend returned a different number of outputs than prompts")
        processed = []
        queries = []
        for state, output in zip(active, outputs):
            raw_text = tokenizer.decode(output["token_ids"], skip_special_tokens=True)
            text = postprocess_response(raw_text)
            response_ids = without_padding(encode(text))
            action, content = parse_action(text)
            execute_search = action == "search" and turn < config.max_turns
            if execute_search:
                queries.append(content)
            processed.append((state, output, raw_text, text, response_ids, action, content, execute_search))
        documents_by_query = iter(retriever.search(queries))
        for state, output, raw_text, text, response_ids, action, content, execute_search in processed:
            documents = next(documents_by_query) if execute_search else []
            if execute_search:
                observation_raw = f"\n\n<information>{passages_to_string(documents).strip()}</information>\n\n"
                state.search_count += 1
            elif action is None and turn < config.max_turns:
                observation_raw = INVALID_ACTION
            else:
                observation_raw = ""
            original_obs_ids = encode(observation_raw)
            # Deliberately preserve upstream's hard token cut, including a
            # possibly incomplete </information> tag. AGS repairs that tag.
            obs_ids = without_padding(original_obs_ids[:config.max_obs_length])
            step = {
                "turn": turn + 1, "search_enabled": turn < config.max_turns,
                "history_tokens": len(state.history), "raw_response": raw_text,
                "response": text, "generated_token_ids": list(output["token_ids"]),
                "finish_reason": output.get("finish_reason"), "action": action,
                "query": content if action == "search" else None,
                "search_executed": execute_search, "documents": documents,
                "observation_raw": observation_raw,
                "observation": tokenizer.decode(obs_ids, skip_special_tokens=False),
                "observation_token_ids": obs_ids,
                "observation_truncated": len(original_obs_ids) > config.max_obs_length,
            }
            state.steps.append(step)
            state.response_ids.extend(response_ids + obs_ids)
            state.generated_ids.extend(response_ids)
            if action == "answer":
                state.active, state.stop_reason = False, "answer"
            elif turn == config.max_turns:
                state.active = False
                state.stop_reason = "search_budget_exhausted" if action == "search" else "no_final_answer"
            else:
                combined = without_padding(state.history + response_ids + obs_ids)
                state.history_dropped_tokens += max(0, len(combined) - config.max_prompt_length)
                state.history = combined[-config.max_prompt_length:]

    records = []
    for state in states:
        scored_ids = state.response_ids[:config.max_prompt_length]
        solution = tokenizer.decode(state.scoring_prompt_ids + scored_ids, skip_special_tokens=False)
        full_solution = tokenizer.decode(state.scoring_prompt_ids + state.response_ids, skip_special_tokens=False)
        score = official_em(solution, state.example.golden_answers)
        full_score = official_em(full_solution, state.example.golden_answers)
        generated_text = tokenizer.decode(state.generated_ids, skip_special_tokens=True)
        records.append({
            "sample_id": state.example.sample_id, "source_file": state.example.source_file,
            "row_index": state.example.row_index, "data_source": state.example.data_source,
            "question": state.example.question, "golden_answers": state.example.golden_answers,
            "prompt": state.prompt_text,
            "scoring_prompt": tokenizer.decode(state.scoring_prompt_ids, skip_special_tokens=False),
            "response": tokenizer.decode(scored_ids, skip_special_tokens=False),
            "full_response": tokenizer.decode(state.response_ids, skip_special_tokens=False),
            "scoring_prompt_token_ids": state.scoring_prompt_ids,
            "full_response_token_ids": state.response_ids,
            "prediction": extract_solution(solution), "score": score,
            "full_trace_score": full_score, "stop_reason": state.stop_reason,
            "search_count": state.search_count, "steps": state.steps,
            "response_tokens": len(state.response_ids), "scored_response_tokens": len(scored_ids),
            "trajectory_truncated": len(state.response_ids) > len(scored_ids),
            "correct_answer_lost_to_truncation": full_score > score,
            "history_dropped_tokens": state.history_dropped_tokens,
            "prompt_pad_tokens": state.prompt_pad_tokens,
            "prompt_has_answer_example": bool(ANSWER_PATTERN.search(tokenizer.decode(state.scoring_prompt_ids, skip_special_tokens=False))),
            "generated_answer_present": bool(ANSWER_PATTERN.search(generated_text)),
            "self_generated_information": bool(re.search(r"</?information>", generated_text, re.IGNORECASE)),
        })
    return records


def summarize(records: list[dict]) -> dict:
    if not records:
        raise ValueError("Cannot report an evaluation with zero samples")

    def group_summary(group):
        n = len(group)
        return {
            "count": n, "correct": sum(r["score"] for r in group),
            "em": sum(r["score"] for r in group) / n,
            "full_trace_em": sum(r["full_trace_score"] for r in group) / n,
            "searches_mean": sum(r["search_count"] for r in group) / n,
            "trajectory_truncated_count": sum(r["trajectory_truncated"] for r in group),
            "correct_answer_lost_to_truncation_count": sum(r["correct_answer_lost_to_truncation"] for r in group),
            "self_generated_information_count": sum(r["self_generated_information"] for r in group),
            "prompts_without_answer_example": sum(not r["prompt_has_answer_example"] for r in group),
            "positive_score_without_generated_answer_count": sum(r["score"] > 0 and not r["generated_answer_present"] for r in group),
            "search_budget_exhausted_count": sum(r["stop_reason"] == "search_budget_exhausted" for r in group),
        }
    groups = {}
    for record in records:
        groups.setdefault(record["data_source"], []).append(record)
    per_source = {name: group_summary(group) for name, group in sorted(groups.items())}
    return {
        "metric": "search_r1_em", "scale": "0..1", "overall": group_summary(records),
        "macro_em": sum(item["em"] for item in per_source.values()) / len(per_source),
        "per_data_source": per_source,
    }
