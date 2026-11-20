import hashlib
import re
import unicodedata
from typing import Iterable, List, Optional, Tuple

from utils.spacy_runtime import get_spacy_ner_nlp as get_answer_spacy_nlp

NON_ENTITY_PATTERNS = [
    # 纯数字 / 小数 / 分数
    r'^\d+$',
    r'^\d+\.\d+$',
    r'^\d+/\d+$',

    # 年份
    r'^(1[5-9]\d{2}|20\d{2}|2100)$',

    # 完整日期
    r'^\d{4}-\d{1,2}-\d{1,2}$',
    r'^\d{1,2}/\d{1,2}/\d{2,4}$',
    r'^\d{1,2}-\d{1,2}-\d{2,4}$',

    # 月份+年份 / 年月
    r'^(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}$',
    r'^\d{4}\s*(AD|BC|BCE|CE)?$',

    # 时间
    r'^\d{1,2}:\d{2}(\s?[APMapm]{2})?$',

    # 百分比
    r'^\d+(\.\d+)?%$',

    # 金额
    r'^[\$£€¥]\s?\d+(\.\d+)?$',
    r'^\d+(\.\d+)?\s?(dollars|usd|yuan|rmb|eur|euros|pounds)$',

    # 时长 / 测量
    r'^\d+(\.\d+)?\s?(years?|months?|weeks?|days?|hours?|minutes?|seconds?)$',
    r'^\d+(\.\d+)?\s?(km|kilometers?|m|meters?|cm|mm|miles?|kg|g|lbs?|feet|ft|inches?)$',

    # 布尔 / 是非
    r'^(yes|no|true|false)$',

    # 序数 / 排名
    r'^\d+(st|nd|rd|th)$',
]

NON_ENTITY_WORDS = {
    "yes", "no", "true", "false",
    "unknown", "none", "n/a",
}

ANSWER_ALLOWED_NER_LABELS = {
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "FAC",
    "NORP",
    "WORK_OF_ART",
    "PRODUCT",
    "EVENT",
    "LAW",
    "LANGUAGE",
}

ANSWER_BLOCKED_NER_LABELS = {
    "DATE",
    "TIME",
    "PERCENT",
    "MONEY",
    "QUANTITY",
    "ORDINAL",
    "CARDINAL",
}

PLACEHOLDER_ANSWERS = {"", "...", "n/a", "na", "none", "unknown"}
QUESTION_PREFIX_PATTERN = re.compile(
    r"^(who|what|when|where|which|why|how|are|is|does|did|do)\b",
    flags=re.IGNORECASE,
)
CJK_PATTERN = re.compile(r"[\u3400-\u9fff]")
TAG_RESIDUE_PATTERN = re.compile(
    r"</?(answer|question|think|tool_call|search|information)\b",
    flags=re.IGNORECASE,
)
URL_PATTERN = re.compile(r"https?://|www\.", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\S+@\S+\.\S+")

def normalize_answer(ans: str) -> str:
    ans = str(ans or "").strip()
    ans = re.sub(r'^[\'"\(\[]+|[\'"\)\]]+$', '', ans)
    ans = re.sub(r'\s+', ' ', ans)
    return ans

def is_non_entity_answer(ans: str) -> bool:
    ans = normalize_answer(ans)
    low = ans.lower()

    if low in NON_ENTITY_WORDS:
        return True

    for p in NON_ENTITY_PATTERNS:
        if re.fullmatch(p, ans, flags=re.IGNORECASE):
            return True

    # “只有数字和单位”的情况
    if re.fullmatch(r'^\d+(\.\d+)?\s?[a-zA-Z%]+$', ans):
        return True

    return False


def normalize_for_match(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text)
    text = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def answer_tokens(text: str) -> List[str]:
    return [token for token in normalize_for_match(text).split() if token]


def token_overlap_ratio(left: str, right: str) -> float:
    left_tokens = set(answer_tokens(left))
    right_tokens = set(answer_tokens(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def abnormal_char_ratio(text: str) -> float:
    if not text:
        return 1.0
    abnormal = 0
    for ch in text:
        category = unicodedata.category(ch)
        if ch.isspace() or category[0] in {"L", "N"}:
            continue
        if ch in ".,'’\"&()/-:+#":
            continue
        abnormal += 1
    return abnormal / max(len(text), 1)


def surface_answer_filter_reason(ans: str) -> Optional[str]:
    raw = str(ans or "")
    if "\n" in raw or "\r" in raw:
        return "multiline_answer"

    ans = normalize_answer(raw)
    low = ans.casefold()

    if low in PLACEHOLDER_ANSWERS:
        return "placeholder_answer"
    if "```" in ans:
        return "code_block_answer"
    if TAG_RESIDUE_PATTERN.search(ans):
        return "tag_residue_answer"
    if URL_PATTERN.search(ans):
        return "url_answer"
    if EMAIL_PATTERN.search(ans):
        return "email_answer"
    if "?" in ans or QUESTION_PREFIX_PATTERN.search(ans):
        return "question_like_answer"
    if len(ans) > 100:
        return "too_long_answer_chars"
    if len(ans.split()) > 12:
        return "too_long_answer_words"
    if CJK_PATTERN.search(ans):
        return "cjk_residue_answer"
    if abnormal_char_ratio(ans) > 0.25:
        return "abnormal_char_answer"
    return None


def is_surface_invalid_answer(ans: str) -> bool:
    return surface_answer_filter_reason(ans) is not None


def ner_answer_filter_reason(
    ans: str,
    spacy_model: str = "en_core_web_sm",
    use_spacy: bool = True,
) -> Optional[str]:
    if not use_spacy:
        return None

    nlp = get_answer_spacy_nlp(spacy_model)

    ans = normalize_answer(ans)
    if not ans:
        return "empty_answer"

    doc = nlp(ans)
    labels = [ent.label_ for ent in doc.ents]
    if not labels:
        return None
    if any(label in ANSWER_ALLOWED_NER_LABELS for label in labels):
        return None

    blocked_ents = [ent for ent in doc.ents if ent.label_ in ANSWER_BLOCKED_NER_LABELS]
    if len(blocked_ents) != len(doc.ents):
        return None

    covered_chars = sum(len(ent.text.strip()) for ent in blocked_ents)
    compact_answer_len = len(re.sub(r"\s+", "", ans))
    if compact_answer_len and covered_chars / compact_answer_len >= 0.75:
        return "blocked_ner_label"
    return None


def answer_pre_retrieval_filter_reason(
    ans: str,
    spacy_model: str = "en_core_web_sm",
    use_spacy: bool = True,
) -> Optional[str]:
    if not ans:
        return "missing_answer"
    reason = surface_answer_filter_reason(ans)
    if reason:
        return reason
    if is_non_entity_answer(ans):
        return "non_entity_answer"
    return ner_answer_filter_reason(ans, spacy_model=spacy_model, use_spacy=use_spacy)


def split_title_and_text(document: dict) -> Tuple[str, str]:
    contents = str(document.get("contents") or "")
    title = str(document.get("title") or "").strip().strip('"')
    text = str(document.get("text") or "").strip()
    if contents and not text:
        parts = contents.split("\n", 1)
        title = title or parts[0].strip().strip('"')
        text = parts[1].strip() if len(parts) > 1 else parts[0].strip()
    return title, text


def iter_retrieved_documents(raw_results: Iterable) -> Iterable[Tuple[str, str, float, int]]:
    seen = set()
    for rank, item in enumerate(raw_results or [], 1):
        if isinstance(item, dict) and "document" in item:
            raw_doc = item.get("document") or {}
            score = float(item.get("score", 0.0))
        else:
            raw_doc = item or {}
            score = float(raw_doc.get("score", 0.0)) if isinstance(raw_doc, dict) else 0.0
        if not isinstance(raw_doc, dict):
            continue
        title, text = split_title_and_text(raw_doc)
        if not title and not text:
            continue
        doc_key = (
            raw_doc.get("source_doc_id")
            or raw_doc.get("doc_id")
            or raw_doc.get("document_id")
            or raw_doc.get("id")
            or title
            or hashlib.sha1(f"{title}\n{text}".encode("utf-8")).hexdigest()[:16]
        )
        if doc_key in seen:
            continue
        seen.add(doc_key)
        yield title, text, score, rank


def retrieval_support_reason(
    ans: str,
    raw_results: Iterable,
    top_k: int = 8,
    text_window_chars: int = 1200,
) -> Optional[str]:
    ans = normalize_answer(ans)
    answer_key = normalize_for_match(ans)
    if not answer_key:
        return None

    answer_token_count = len(answer_tokens(ans))
    for index, (title, text, _score, _rank) in enumerate(iter_retrieved_documents(raw_results), 1):
        if index > top_k:
            break

        title_key = normalize_for_match(title)
        if title_key and title_key == answer_key:
            return "retrieval_title_exact"
        if title_key and len(answer_key) >= 4 and len(title_key) >= 4:
            if answer_key in title_key or title_key in answer_key:
                return "retrieval_title_contains"
            if token_overlap_ratio(ans, title) >= 0.8:
                return "retrieval_title_overlap"

        # Text mention is intentionally limited to concise entities. Long
        # descriptive phrases can appear verbatim in a document without being
        # a Wikipedia-style entity.
        if answer_token_count <= 6:
            text_key = normalize_for_match((text or "")[:text_window_chars])
            if answer_key and answer_key in text_key:
                return "retrieval_text_mention"

    return None


def retrieval_filter_reason(ans: str, raw_results: Iterable, top_k: int = 8) -> Optional[str]:
    if retrieval_support_reason(ans, raw_results, top_k=top_k):
        return None
    return "no_retrieval_support"
