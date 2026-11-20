import hashlib
import itertools
import json
import random
import re
import time
import unicodedata
from collections import OrderedDict
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import networkx as nx

from utils.spacy_runtime import SpacyRuntimeError, get_spacy_ner_nlp


CERTIFIED_PATH_START = "<CERTIFIED_MULTIHOP_PATH_JSON>"
CERTIFIED_PATH_END = "</CERTIFIED_MULTIHOP_PATH_JSON>"
CERTIFIED_CONTEXT_START = "<CERTIFIED_MULTIHOP_CONTEXT>"
CERTIFIED_CONTEXT_END = "</CERTIFIED_MULTIHOP_CONTEXT>"

UNICODE_ENTITY_TOKEN = r"[A-ZÀ-ÖØ-Þ](?:[^\W_]|['’.-])*"
ENTITY_CONNECTOR_WORDS = {"of", "the", "and", "de", "da", "del", "des", "du", "di", "la", "le", "les", "van", "von"}
ENTITY_PATTERN = re.compile(
    rf"\b(?:{UNICODE_ENTITY_TOKEN})(?:\s+(?:{'|'.join(sorted(ENTITY_CONNECTOR_WORDS))}|{UNICODE_ENTITY_TOKEN}))*",
    re.UNICODE,
)
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
SINGLE_INITIAL_END_PATTERN = re.compile(r"(?<!\.)\b[A-Z]\.$")
ALLOWED_NER_LABELS = {
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "FAC",
    "WORK_OF_ART",
    "EVENT",
    "PRODUCT",
}
BLOCKED_NER_LABELS = {
    "DATE",
    "TIME",
    "PERCENT",
    "MONEY",
    "QUANTITY",
    "ORDINAL",
    "CARDINAL",
}
RELATION_STRENGTH_ORDER = {"reject": 0, "weak": 1, "medium": 2, "strong": 3}
DEFAULT_SPACY_MODEL = "en_core_web_sm"
SPACY_PIPE_BATCH_SIZE = 64
MAX_EDGE_OPTIONS_PER_NODE_PAIR = 4
MAX_SOURCE_DOCUMENT_CHARS = 3000
WEAK_ENTITY_STARTS = {
    "A",
    "An",
    "And",
    "Aside",
    "As",
    "At",
    "By",
    "Doc",
    "For",
    "From",
    "He",
    "Her",
    "His",
    "In",
    "It",
    "Its",
    "On",
    "She",
    "The",
    "This",
    "That",
    "They",
    "There",
    "Was",
    "When",
    "Who",
}
WEAK_SINGLE_TOKEN_ENTITIES = {
    "American",
    "Americans",
    "British",
    "Canadian",
    "Chinese",
    "English",
    "European",
    "French",
    "German",
    "Greek",
    "Indian",
    "International",
    "Italian",
    "Japanese",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
    "National",
    "Portuguese",
    "Roman",
    "Spanish",
    "Soviet",
    "Swedish",
    "World",
    "Société",
    "Jews",
}


def add_timing(timing_accumulator: Optional[Dict[str, float]], key: str, value: float):
    if timing_accumulator is not None:
        timing_accumulator[key] = float(timing_accumulator.get(key, 0.0)) + float(value)


def add_counter(timing_accumulator: Optional[Dict[str, float]], key: str, value: int = 1):
    if timing_accumulator is not None:
        timing_accumulator[key] = float(timing_accumulator.get(key, 0.0)) + float(value)
GENERIC_ENTITY_NAMES = {
    "Actor",
    "Actress",
    "Airline",
    "Airport",
    "Album",
    "Author",
    "Battle",
    "Book",
    "City",
    "Company",
    "Country",
    "County",
    "Director",
    "DVD",
    "Episode",
    "Episodes",
    "Film",
    "Football",
    "Game",
    "Government",
    "Historian",
    "Hospital",
    "King",
    "Language",
    "Magazine",
    "Mountain",
    "Museum",
    "Novel",
    "Note",
    "Notes",
    "Organization",
    "Party",
    "Politician",
    "President",
    "River",
    "School",
    "Series",
    "Song",
    "Team",
    "University",
    "Village",
    "War",
}
AMBIGUOUS_BRIDGE_NAMES = {
    "Board of Regents",
    "North Africa",
    "South America",
    "Central America",
    "United States",
    "United Kingdom",
    "Government",
    "State",
    "City",
    "Country",
}
STRONG_RELATION_TERMS = {
    "located",
    "situated",
    "lies",
    "based",
    "headquartered",
    "founded",
    "established",
    "born",
    "died",
    "part",
    "member",
    "owned",
    "written",
    "directed",
    "created",
    "produced",
    "served",
    "affiliated",
    "capital",
    "county",
    "province",
    "state",
    "city",
    "river",
    "dam",
    "university",
    "museum",
}
MEDIUM_RELATION_TERMS = {
    "of",
    "in",
    "at",
    "from",
    "by",
    "for",
    "with",
    "near",
    "within",
    "during",
    "under",
    "including",
    "includes",
    "known",
    "called",
    "named",
}
STRONG_RELATION_TERMS.update(
    {
        "governed",
        "chartered",
        "regulated",
        "administered",
        "managed",
        "operated",
        "conquered",
        "captured",
        "appointed",
        "advisor",
        "chief",
        "bishop",
        "professor",
        "president",
        "leader",
        "founder",
        "author",
        "composer",
        "designer",
        "developer",
    }
)


@dataclass(frozen=True)
class RetrievedDocument:
    source_doc_id: str
    chunk_id: str
    title: str
    text: str
    retrieval_score: float
    retrieval_rank: int = 0
    contents: str = ""


@dataclass(frozen=True)
class EntityRef:
    entity_id: str
    name: str
    aliases: Tuple[str, ...] = ()
    label: str = "UNKNOWN"
    canonical_key: str = ""
    source_doc_id: str = ""
    source_title: str = ""
    title_anchored: bool = False
    generic: bool = False
    confidence: float = 0.0


@dataclass(frozen=True)
class TypedEntity:
    name: str
    label: str = "UNKNOWN"
    source: str = "regex"
    title_anchored: bool = False
    generic: bool = False
    confidence: float = 0.0


@dataclass(frozen=True)
class SentenceMatchInfo:
    normalized_sentence: str
    entity_count: int


@dataclass
class MultihopSharedCache:
    """Round-local retrieval cache with optionally shared deterministic preprocessing."""

    raw_retrieval_by_query: Dict[Tuple[str, int], list] = field(default_factory=dict)
    adapted_documents_by_query: Dict[Tuple[str, int], Tuple[RetrievedDocument, ...]] = field(default_factory=dict)
    document_sentences: MutableMapping[Tuple, Tuple[str, ...]] = field(default_factory=dict)
    sentence_entities: MutableMapping[Tuple, Tuple[TypedEntity, ...]] = field(default_factory=dict)
    sentence_match_info: MutableMapping[Tuple, SentenceMatchInfo] = field(default_factory=dict)
    # Temporary splitter fallbacks must not enter the shared cross-round table.
    fallback_document_sentences: Dict[Tuple, Tuple[str, ...]] = field(default_factory=dict)

    @staticmethod
    def retrieval_key(query: str, topk: int) -> Tuple[str, int]:
        return (str(query or "").strip(), int(topk))


class _BoundedPreprocessingCache(MutableMapping):
    """Entry-bounded LRU; eviction only causes deterministic work to be repeated."""

    def __init__(self, max_entries: int):
        self.max_entries = int(max_entries)
        if self.max_entries < 0:
            raise ValueError("document preprocessing cache limits must be non-negative")
        self._entries = OrderedDict()
        self.evictions = 0

    def __getitem__(self, key):
        value = self._entries[key]
        self._entries.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        if self.max_entries == 0:
            return
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self.evictions += 1

    def __delitem__(self, key):
        del self._entries[key]

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def clear(self):
        self._entries.clear()
        self.evictions = 0


class DocumentPreprocessingCache:
    """Process-local, bounded cache of answer-independent document processing.

    Construct once for a fixed preprocessing setup, and call ``new_round_cache``
    for each generation round. Query results, retrieval ranks/scores, evidence
    edges, and sampled paths remain round-local. ``namespace`` identifies the
    model/package/configuration signature; changing it invalidates all entries.
    Nothing here is serialized into checkpoints or reused across process runs.
    """

    def __init__(self, max_documents: int = 4096, max_sentences: int = 65536, namespace: str = ""):
        self.document_sentences = _BoundedPreprocessingCache(max_documents)
        self.sentence_entities = _BoundedPreprocessingCache(max_sentences)
        self.sentence_match_info = _BoundedPreprocessingCache(max_sentences)
        self._namespace = str(namespace)

    @property
    def namespace(self):
        return self._namespace

    @namespace.setter
    def namespace(self, value):
        value = str(value)
        if value != self._namespace:
            self.clear()
            self._namespace = value

    def new_round_cache(self) -> MultihopSharedCache:
        return MultihopSharedCache(
            document_sentences=self.document_sentences,
            sentence_entities=self.sentence_entities,
            sentence_match_info=self.sentence_match_info,
        )

    def clear(self):
        self.document_sentences.clear()
        self.sentence_entities.clear()
        self.sentence_match_info.clear()

    def stats(self) -> Dict[str, int]:
        return {
            "document_entries": len(self.document_sentences),
            "entity_entries": len(self.sentence_entities),
            "sentence_info_entries": len(self.sentence_match_info),
            "evictions": sum(cache.evictions for cache in (
                self.document_sentences, self.sentence_entities, self.sentence_match_info
            )),
        }


@dataclass(frozen=True)
class EvidenceEdge:
    edge_id: str
    from_entity_id: str
    to_entity_id: str
    source_doc_id: str
    chunk_id: str
    sentence_id: str
    evidence: str
    relation_strength: str = "weak"
    relation_rule: str = "cooccurrence"
    source_entity_label: str = "UNKNOWN"
    target_entity_label: str = "UNKNOWN"
    title_anchored: bool = False
    source_entity_generic: bool = False
    retrieval_rank: int = 0
    retrieval_score: float = 0.0


@dataclass(frozen=True)
class EvidencePath:
    path_id: str
    entities: Tuple[EntityRef, ...]
    edges: Tuple[EvidenceEdge, ...]

    @property
    def entity_ids(self) -> List[str]:
        return [entity.entity_id for entity in self.entities]

    @property
    def edge_ids(self) -> List[str]:
        return [edge.edge_id for edge in self.edges]

    @property
    def source_doc_ids(self) -> List[str]:
        return [edge.source_doc_id for edge in self.edges]


@dataclass
class CertifiedMultihopContext:
    path: EvidencePath
    documents: Dict[str, RetrievedDocument]
    all_edges: List[EvidenceEdge]
    context_text: str
    materials: str
    errors: List[str]
    candidate_paths: Tuple[EvidencePath, ...] = ()


@dataclass(frozen=True)
class EdgeQualityReport:
    edge_id: str
    score: float
    hard_reject: bool = False
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class BridgeQualityReport:
    entity_id: str
    name: str
    score: float
    hard_reject: bool = False
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PathQualityReport:
    path_id: str
    score: float
    hard_reject: bool = False
    reasons: Tuple[str, ...] = ()
    edge_reports: Tuple[EdgeQualityReport, ...] = ()
    bridge_reports: Tuple[BridgeQualityReport, ...] = ()


def normalize_for_match(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_aliases(aliases: Iterable[str]) -> Tuple[str, ...]:
    normalized = []
    seen = set()
    for alias in aliases:
        normalized_alias = normalize_for_match(alias)
        if normalized_alias and normalized_alias not in seen:
            seen.add(normalized_alias)
            normalized.append(normalized_alias)
    return tuple(normalized)


def contains_normalized_alias(normalized_text: str, normalized_alias: str) -> bool:
    if not normalized_alias:
        return False
    if normalized_alias.isascii():
        return re.search(rf"(?<!\w){re.escape(normalized_alias)}(?!\w)", normalized_text) is not None
    return normalized_alias in normalized_text


def contains_any_normalized_alias(normalized_text: str, normalized_aliases: Iterable[str]) -> bool:
    return any(contains_normalized_alias(normalized_text, alias) for alias in normalized_aliases)


def contains_alias(text: str, alias: str) -> bool:
    normalized_text = normalize_for_match(text)
    normalized_alias = normalize_for_match(alias)
    return contains_normalized_alias(normalized_text, normalized_alias)


def contains_any_alias(text: str, aliases: Iterable[str]) -> bool:
    return any(contains_alias(text, alias) for alias in aliases)


def answer_surface_aliases(answer: str) -> Tuple[str, ...]:
    raw = unicodedata.normalize("NFKC", str(answer or "")).strip()
    aliases = []
    seen = set()

    def add(alias: str):
        alias = str(alias or "").strip()
        if not alias or alias in seen:
            return
        seen.add(alias)
        aliases.append(alias)

    add(raw)
    no_parenthetical = re.sub(r"\s*\([^)]*\)\s*$", "", raw).strip()
    add(no_parenthetical)

    for base in (raw, no_parenthetical):
        if not base:
            continue
        spaced = "".join(ch if ch.isalnum() else " " for ch in base)
        spaced = re.sub(r"\s+", " ", spaced).strip()
        compact = "".join(ch for ch in base if ch.isalnum()).strip()
        normalized = normalize_for_match(base)
        add(spaced)
        add(compact)
        normalized_tokens = normalized.split()
        if len(normalized_tokens) >= 2 or len(normalized) >= 4:
            add(normalized)

    return tuple(aliases)


def contains_exact_surface_token(text: str, token: str) -> bool:
    token = str(token or "").strip()
    if not token or not all(ch.isalnum() for ch in token):
        return False
    return re.search(rf"(?<!\w){re.escape(token)}(?!\w)", str(text or "")) is not None


def contains_punctuated_acronym_surface(text: str, token: str) -> bool:
    token = str(token or "").strip()
    if len(token) < 2 or len(token) > 6:
        return False
    if not token.isupper() or not token.isalnum():
        return False
    pattern = r"(?<![A-Za-z0-9])" + r"[\W_]*".join(re.escape(ch) for ch in token) + r"(?![A-Za-z0-9])"
    return re.search(pattern, str(text or "")) is not None


def contains_answer_surface_leak(question: str, answer: str) -> bool:
    normalized_question = normalize_for_match(question)
    for alias in answer_surface_aliases(answer):
        normalized_alias = normalize_for_match(alias)
        if not normalized_alias:
            continue
        alias_tokens = normalized_alias.split()
        if len(alias_tokens) >= 2:
            if contains_normalized_alias(normalized_question, normalized_alias):
                return True
            continue

        token = alias_tokens[0]
        if len(token) >= 4:
            if contains_normalized_alias(normalized_question, token):
                return True
            continue

        if contains_exact_surface_token(question, alias):
            return True
        compact_alias = "".join(ch for ch in alias if ch.isalnum())
        if contains_punctuated_acronym_surface(question, compact_alias):
            return True
    return False


def stable_entity_id(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_").upper()
    if not slug:
        slug = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8].upper()
    return f"E_{slug[:40]}"


def split_title_and_text(document: dict) -> Tuple[str, str, str]:
    contents = str(document.get("contents") or "")
    title = str(document.get("title") or "").strip().strip('"')
    text = str(document.get("text") or "").strip()
    if contents and not text:
        parts = contents.split("\n", 1)
        title = title or parts[0].strip().strip('"')
        text = parts[1].strip() if len(parts) > 1 else parts[0].strip()
    if not contents:
        contents = f"{title}\n{text}".strip()
    return title, text, contents


def adapt_retrieval_results(raw_results: list) -> List[RetrievedDocument]:
    documents = []
    seen_doc_ids = set()
    seen_content_hashes = set()
    for rank, item in enumerate(raw_results or []):
        if isinstance(item, dict) and "document" in item:
            raw_doc = item.get("document") or {}
            score = float(item.get("score", 0.0))
        else:
            raw_doc = item or {}
            score = float(raw_doc.get("score", 0.0)) if isinstance(raw_doc, dict) else 0.0
        if not isinstance(raw_doc, dict):
            continue

        title, text, contents = split_title_and_text(raw_doc)
        if not text and not title:
            continue

        doc_id = (
            raw_doc.get("source_doc_id")
            or raw_doc.get("doc_id")
            or raw_doc.get("document_id")
            or raw_doc.get("id")
            or title
            or hashlib.sha1(contents.encode("utf-8")).hexdigest()[:16]
        )
        content_hash = hashlib.sha1(contents.encode("utf-8")).hexdigest()[:16]
        if str(doc_id) in seen_doc_ids or content_hash in seen_content_hashes:
            continue
        seen_doc_ids.add(str(doc_id))
        seen_content_hashes.add(content_hash)
        chunk_id = raw_doc.get("chunk_id") or raw_doc.get("id") or f"{doc_id}#rank{rank}"
        documents.append(
            RetrievedDocument(
                source_doc_id=str(doc_id),
                chunk_id=str(chunk_id),
                title=title,
                text=text,
                retrieval_score=score,
                retrieval_rank=rank + 1,
                contents=contents,
            )
        )
    return documents


def spacy_language_from_model(spacy_model: str = DEFAULT_SPACY_MODEL) -> str:
    model_name = str(spacy_model or DEFAULT_SPACY_MODEL).rstrip("/").rsplit("/", 1)[-1]
    if "_" in model_name:
        lang = model_name.split("_", 1)[0]
        return lang or "en"
    if "-" in model_name:
        lang = model_name.split("-", 1)[0]
        return lang or "en"
    return "en"


@lru_cache(maxsize=4)
def get_spacy_sentencizer(spacy_model: str = DEFAULT_SPACY_MODEL):
    try:
        import spacy

        nlp = spacy.blank(spacy_language_from_model(spacy_model))
        nlp.add_pipe("sentencizer")
        return nlp
    except Exception:
        try:
            import spacy

            nlp = spacy.load(
                spacy_model,
                disable=[
                    "tok2vec",
                    "tagger",
                    "parser",
                    "attribute_ruler",
                    "lemmatizer",
                    "ner",
                ],
            )
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            return nlp
        except Exception:
            return None


def get_spacy_nlp(spacy_model: str = DEFAULT_SPACY_MODEL):
    return get_spacy_ner_nlp(spacy_model)


def regex_sentence_split(text: str) -> List[str]:
    sentences = []
    for fragment in SENTENCE_SPLIT_PATTERN.split(text or ""):
        fragment = fragment.strip()
        if not fragment:
            continue
        if sentences and SINGLE_INITIAL_END_PATTERN.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {fragment}"
        else:
            sentences.append(fragment)
    return sentences


def sentence_split(text: str, spacy_model: str = DEFAULT_SPACY_MODEL) -> List[str]:
    nlp = get_spacy_sentencizer(spacy_model)
    if nlp is not None:
        doc = nlp(text or "")
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        if sentences:
            return sentences

    return regex_sentence_split(text)


def _sentence_split_many_with_status(
    texts: List[str], spacy_model: str = DEFAULT_SPACY_MODEL,
) -> Tuple[List[List[str]], List[bool]]:
    """Return sentences and which successful results may be shared across rounds."""
    nlp = get_spacy_sentencizer(spacy_model)
    if nlp is not None:
        try:
            output = []
            cacheable = []
            for text, doc in zip(
                texts,
                nlp.pipe((text or "" for text in texts), batch_size=SPACY_PIPE_BATCH_SIZE),
            ):
                sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
                output.append(sentences if sentences else regex_sentence_split(text))
                cacheable.append(bool(sentences))
            return output, cacheable
        except Exception:
            pass

    return [regex_sentence_split(text) for text in texts], [False] * len(texts)


def sentence_split_many(texts: List[str], spacy_model: str = DEFAULT_SPACY_MODEL) -> List[List[str]]:
    sentences, _ = _sentence_split_many_with_status(texts, spacy_model)
    return sentences


def is_weak_entity_name(entity: str) -> bool:
    entity = entity.strip()
    if not entity:
        return True
    if entity in GENERIC_ENTITY_NAMES:
        return True
    tokens = entity.split()
    if len(tokens) == 1 and entity in WEAK_SINGLE_TOKEN_ENTITIES:
        return True
    return False


def is_generic_or_ambiguous_entity(entity: str, label: str = "UNKNOWN") -> bool:
    entity = entity.strip()
    if not entity:
        return True
    if is_weak_entity_name(entity):
        return True
    if entity in AMBIGUOUS_BRIDGE_NAMES:
        return True
    normalized = normalize_for_match(entity)
    ambiguous_keys = {normalize_for_match(name) for name in AMBIGUOUS_BRIDGE_NAMES}
    if normalized in ambiguous_keys:
        return True
    if label in BLOCKED_NER_LABELS:
        return True
    return False


def strip_trailing_connectors(entity: str) -> str:
    parts = entity.split()
    while parts and parts[-1].casefold() in ENTITY_CONNECTOR_WORDS:
        parts.pop()
    return " ".join(parts)


def strip_weak_prefixes(entity: str) -> str:
    parts = entity.split()
    while len(parts) > 1 and parts[0] in WEAK_ENTITY_STARTS:
        parts = parts[1:]
    return " ".join(parts)


def clean_entity_name(entity: str) -> str:
    entity = entity.strip(" \t\n\r,.;:()[]{}\"'")
    entity = strip_trailing_connectors(entity)
    entity = strip_weak_prefixes(entity)
    return entity.strip()


def extract_entities_by_regex(sentence: str, title: str = "") -> List[str]:
    entities = []
    candidates = list(ENTITY_PATTERN.finditer(sentence or ""))
    if title and contains_alias(sentence, title) and not is_weak_entity_name(title.strip()):
        entities.append(title.strip())
    for match in candidates:
        entity = clean_entity_name(match.group(0))
        if not entity:
            continue
        if not entity[0].isupper():
            continue
        first = entity.split()[0]
        if first in WEAK_ENTITY_STARTS and len(entity.split()) == 1:
            continue
        if is_weak_entity_name(entity):
            continue
        if len(entity) <= 1:
            continue
        entities.append(entity)
    deduped = []
    seen = set()
    for entity in entities:
        key = normalize_for_match(entity)
        if key and key not in seen:
            seen.add(key)
            deduped.append(entity)
    return deduped


def dedupe_typed_entities(entities: Iterable[TypedEntity]) -> List[TypedEntity]:
    priority = {"title": 3, "spacy": 2, "regex": 1}
    chosen: Dict[str, TypedEntity] = {}
    for entity in entities:
        key = normalize_for_match(entity.name)
        if not key:
            continue
        current = chosen.get(key)
        if current is None:
            chosen[key] = entity
            continue
        current_key = (priority.get(current.source, 0), current.confidence, int(not current.generic))
        entity_key = (priority.get(entity.source, 0), entity.confidence, int(not entity.generic))
        if entity_key > current_key:
            chosen[key] = entity
    return list(chosen.values())


def extract_typed_entities(
    sentence: str,
    title: str = "",
    spacy_model: str = DEFAULT_SPACY_MODEL,
    use_spacy: bool = True,
) -> List[TypedEntity]:
    nlp = get_spacy_ner_nlp(spacy_model) if use_spacy else None
    spacy_doc = nlp(sentence or "") if nlp is not None else None
    return extract_typed_entities_from_doc(sentence, title, spacy_doc)


def extract_typed_entities_from_doc(
    sentence: str,
    title: str = "",
    spacy_doc=None,
) -> List[TypedEntity]:
    entities: List[TypedEntity] = []

    if title and contains_alias(sentence, title) and not is_weak_entity_name(title.strip()):
        title_name = title.strip()
        entities.append(
            TypedEntity(
                name=title_name,
                label="TITLE",
                source="title",
                title_anchored=True,
                generic=is_generic_or_ambiguous_entity(title_name, "TITLE"),
                confidence=1.0,
            )
        )

    if spacy_doc is not None:
        for ent in spacy_doc.ents:
            label = ent.label_
            if label in BLOCKED_NER_LABELS:
                continue
            if label not in ALLOWED_NER_LABELS:
                continue
            name = clean_entity_name(ent.text)
            if not name or len(name) <= 1 or is_weak_entity_name(name):
                continue
            title_anchored = bool(title and (contains_alias(title, name) or contains_alias(name, title)))
            entities.append(
                TypedEntity(
                    name=name,
                    label=label,
                    source="spacy",
                    title_anchored=title_anchored,
                    generic=is_generic_or_ambiguous_entity(name, label),
                    confidence=0.85,
                )
            )

    has_non_title_entity = any(entity.source != "title" for entity in entities)
    if not has_non_title_entity:
        for name in extract_entities_by_regex(sentence, title):
            entities.append(
                TypedEntity(
                    name=name,
                    label="UNKNOWN",
                    source="regex",
                    title_anchored=bool(title and (contains_alias(title, name) or contains_alias(name, title))),
                    generic=is_generic_or_ambiguous_entity(name, "UNKNOWN"),
                    confidence=0.45,
                )
            )

    return dedupe_typed_entities(entities)


def extract_entities(sentence: str, title: str = "") -> List[str]:
    return [entity.name for entity in extract_typed_entities(sentence, title)]


def text_hash(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:16]


def preprocessing_text_hash(text: str) -> str:
    """Full content digest for cross-step caches; leave public evidence IDs unchanged."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def document_sentence_cache_key(document: RetrievedDocument, spacy_model: str) -> Tuple[str, ...]:
    return (
        document.source_doc_id,
        document.chunk_id,
        preprocessing_text_hash(document.text),
        preprocessing_text_hash(document.title),
        spacy_model,
    )


def sentence_entity_cache_key(
    document: RetrievedDocument,
    sent_no: int,
    sentence: str,
    spacy_model: str,
    use_spacy: bool,
) -> Tuple[str, str, int, str, str, str, bool]:
    return (
        document.source_doc_id,
        document.chunk_id,
        int(sent_no),
        preprocessing_text_hash(sentence),
        preprocessing_text_hash(document.title),
        spacy_model,
        bool(use_spacy),
    )


def sentence_match_info_cache_key(
    document: RetrievedDocument,
    sent_no: int,
    sentence: str,
) -> Tuple[str, str, int, str, str]:
    return (
        document.source_doc_id,
        document.chunk_id,
        int(sent_no),
        preprocessing_text_hash(sentence),
        preprocessing_text_hash(document.title),
    )


def get_document_sentences_many(
    documents: List[RetrievedDocument],
    spacy_model: str = DEFAULT_SPACY_MODEL,
    shared_cache: Optional[MultihopSharedCache] = None,
    timing_accumulator: Optional[Dict[str, float]] = None,
) -> List[List[str]]:
    if shared_cache is None:
        return sentence_split_many([document.text for document in documents], spacy_model)

    output: List[Optional[List[str]]] = [None] * len(documents)
    missing_indices = []
    missing_texts = []
    missing_keys = []
    for index, document in enumerate(documents):
        cache_key = document_sentence_cache_key(document, spacy_model)
        cached = shared_cache.document_sentences.get(cache_key)
        if cached is None:
            cached = shared_cache.fallback_document_sentences.get(cache_key)
        if cached is not None:
            output[index] = list(cached)
            add_counter(timing_accumulator, "count/evidence_shared_sentence_cache_hit", 1)
            continue
        missing_indices.append(index)
        missing_texts.append(document.text)
        missing_keys.append(cache_key)
        add_counter(timing_accumulator, "count/evidence_shared_sentence_cache_miss", 1)

    if missing_indices:
        split_start = time.perf_counter()
        missing_sentences, cacheable = _sentence_split_many_with_status(missing_texts, spacy_model)
        add_timing(
            timing_accumulator,
            "timing/evidence_shared_sentence_split_sec",
            time.perf_counter() - split_start,
        )
        for index, cache_key, sentences, can_share in zip(
            missing_indices, missing_keys, missing_sentences, cacheable
        ):
            target_cache = (shared_cache.document_sentences if can_share
                            else shared_cache.fallback_document_sentences)
            target_cache[cache_key] = tuple(sentences)
            output[index] = list(sentences)

    return [sentences if sentences is not None else [] for sentences in output]


def get_typed_entities_for_sentence_rows(
    sentence_rows: List[Tuple[RetrievedDocument, int, str]],
    spacy_model: str = DEFAULT_SPACY_MODEL,
    use_spacy: bool = True,
    shared_cache: Optional[MultihopSharedCache] = None,
    timing_accumulator: Optional[Dict[str, float]] = None,
) -> List[List[TypedEntity]]:
    if shared_cache is None:
        spacy_docs = [None] * len(sentence_rows)
        nlp = get_spacy_ner_nlp(spacy_model) if use_spacy and sentence_rows else None
        if nlp is not None:
            sentence_texts = [sentence for _document, _sent_no, sentence in sentence_rows]
            try:
                spacy_docs = list(nlp.pipe(sentence_texts, batch_size=SPACY_PIPE_BATCH_SIZE))
            except Exception as exc:
                raise SpacyRuntimeError(
                    f"spaCy NER inference failed for model {spacy_model!r}; "
                    "refusing to fall back to regex entity extraction."
                ) from exc
        return [
            extract_typed_entities_from_doc(sentence, document.title, spacy_doc)
            for (document, _sent_no, sentence), spacy_doc in zip(sentence_rows, spacy_docs)
        ]

    output: List[Optional[List[TypedEntity]]] = [None] * len(sentence_rows)
    missing_rows = []
    missing_indices = []
    missing_keys = []
    for index, (document, sent_no, sentence) in enumerate(sentence_rows):
        cache_key = sentence_entity_cache_key(document, sent_no, sentence, spacy_model, use_spacy)
        cached = shared_cache.sentence_entities.get(cache_key)
        if cached is not None:
            output[index] = list(cached)
            add_counter(timing_accumulator, "count/evidence_shared_entity_cache_hit", 1)
            continue
        missing_rows.append((document, sent_no, sentence))
        missing_indices.append(index)
        missing_keys.append(cache_key)
        add_counter(timing_accumulator, "count/evidence_shared_entity_cache_miss", 1)

    if missing_rows:
        entity_start = time.perf_counter()
        spacy_docs = [None] * len(missing_rows)
        nlp = get_spacy_ner_nlp(spacy_model) if use_spacy else None
        if nlp is not None:
            sentence_texts = [sentence for _document, _sent_no, sentence in missing_rows]
            try:
                spacy_docs = list(nlp.pipe(sentence_texts, batch_size=SPACY_PIPE_BATCH_SIZE))
            except Exception as exc:
                raise SpacyRuntimeError(
                    f"spaCy NER inference failed for model {spacy_model!r}; "
                    "refusing to fall back to regex entity extraction."
                ) from exc
        add_timing(
            timing_accumulator,
            "timing/evidence_shared_entity_parse_sec",
            time.perf_counter() - entity_start,
        )
        for index, cache_key, (document, _sent_no, sentence), spacy_doc in zip(
            missing_indices,
            missing_keys,
            missing_rows,
            spacy_docs,
        ):
            entities = extract_typed_entities_from_doc(sentence, document.title, spacy_doc)
            shared_cache.sentence_entities[cache_key] = tuple(entities)
            output[index] = list(entities)

    return [entities if entities is not None else [] for entities in output]


def evidence_edge_id(from_entity: str, to_entity: str, source_doc_id: str, sentence_id: str) -> str:
    digest = hashlib.sha1(f"{from_entity}|{to_entity}|{source_doc_id}|{sentence_id}".encode("utf-8")).hexdigest()[:10]
    return f"EDGE_{digest}"


def resolve_entity_ref(entity: TypedEntity, document: RetrievedDocument, sentence: str) -> EntityRef:
    name_key = normalize_for_match(entity.name)
    title_key = normalize_for_match(document.title)
    context_hash = hashlib.sha1(f"{document.source_doc_id}|{sentence}".encode("utf-8")).hexdigest()[:10]

    if title_key and name_key == title_key:
        canonical_key = f"wiki_title::{title_key}::{entity.label}"
        confidence = 1.0
        title_anchored = True
    elif title_key and (contains_alias(document.title, entity.name) or contains_alias(entity.name, document.title)):
        canonical_key = f"title_anchored::{title_key}::{name_key}::{entity.label}"
        confidence = max(entity.confidence, 0.85)
        title_anchored = True
    elif entity.generic:
        canonical_key = f"ambiguous::{name_key}::{entity.label}::{document.source_doc_id}::{context_hash}"
        confidence = min(entity.confidence, 0.35)
        title_anchored = False
    else:
        canonical_key = f"name_type::{name_key}::{entity.label}"
        confidence = max(entity.confidence, 0.65)
        title_anchored = False

    return EntityRef(
        entity_id=stable_entity_id(canonical_key),
        name=entity.name,
        aliases=(entity.name,),
        label=entity.label,
        canonical_key=canonical_key,
        source_doc_id=document.source_doc_id,
        source_title=document.title,
        title_anchored=title_anchored,
        generic=entity.generic,
        confidence=confidence,
    )


def sentence_entity_count(sentence: str, title: str = "") -> int:
    return len(extract_entities_by_regex(sentence, title))


def relation_terms_between(
    sentence: str,
    source_name: str,
    target_name: str,
    normalized_sentence: Optional[str] = None,
    normalized_source: Optional[str] = None,
    normalized_target: Optional[str] = None,
) -> Tuple[str, str]:
    normalized = normalized_sentence if normalized_sentence is not None else normalize_for_match(sentence)
    source = normalized_source if normalized_source is not None else normalize_for_match(source_name)
    target = normalized_target if normalized_target is not None else normalize_for_match(target_name)
    source_pos = normalized.find(source)
    target_pos = normalized.find(target)
    if source_pos < 0 or target_pos < 0:
        return "reject", "missing_entity_after_normalization"

    start = min(source_pos + (len(source) if source_pos < target_pos else len(target)), target_pos + (len(target) if target_pos < source_pos else len(source)))
    end = max(source_pos, target_pos)
    between = normalized[start:end]
    window_start = max(0, min(source_pos, target_pos) - 80)
    window_end = min(len(normalized), max(source_pos + len(source), target_pos + len(target)) + 80)
    local_window = normalized[window_start:window_end]
    between_terms = set(between.split())
    window_terms = set(local_window.split())

    if between_terms & STRONG_RELATION_TERMS or window_terms & STRONG_RELATION_TERMS:
        return "strong", "strong_relation_term"
    if between_terms & MEDIUM_RELATION_TERMS:
        return "medium", "medium_relation_term_between"
    if "," in sentence and abs(source_pos - target_pos) < 120:
        return "medium", "apposition_or_comma_window"
    if abs(source_pos - target_pos) < 80:
        return "weak", "near_cooccurrence"
    return "weak", "cooccurrence"


def classify_relation_strength(
    sentence: str,
    source_entity: EntityRef,
    target_entity: EntityRef,
    document: RetrievedDocument,
    answer_aliases: Iterable[str],
    allow_answer_mentions: bool,
    sentence_info: Optional[SentenceMatchInfo] = None,
    normalized_source: Optional[str] = None,
    normalized_target: Optional[str] = None,
    document_has_answer: Optional[bool] = None,
) -> Tuple[str, str]:
    normalized_sentence = (
        sentence_info.normalized_sentence
        if sentence_info is not None
        else normalize_for_match(sentence)
    )
    normalized_source = normalized_source if normalized_source is not None else normalize_for_match(source_entity.name)
    normalized_target = normalized_target if normalized_target is not None else normalize_for_match(target_entity.name)
    if (
        not contains_normalized_alias(normalized_sentence, normalized_source)
        or not contains_normalized_alias(normalized_sentence, normalized_target)
    ):
        return "reject", "missing_endpoint"

    entity_count = (
        sentence_info.entity_count
        if sentence_info is not None
        else sentence_entity_count(sentence, document.title)
    )
    strength, rule = relation_terms_between(
        sentence,
        source_entity.name,
        target_entity.name,
        normalized_sentence=normalized_sentence,
        normalized_source=normalized_source,
        normalized_target=normalized_target,
    )

    if strength == "weak" and source_entity.generic:
        rule = f"{rule};generic_source"
    if strength == "weak" and entity_count >= 7:
        return "reject", "too_many_entities_without_relation"
    if document_has_answer is None:
        document_has_answer = contains_any_alias(document.text, answer_aliases)
    if not allow_answer_mentions and document_has_answer:
        return "reject", "answer_in_non_anchor_document"
    return strength, rule


def edge_rank_key(edge: EvidenceEdge, entity_by_id: Optional[Dict[str, EntityRef]] = None) -> Tuple:
    strength_value = RELATION_STRENGTH_ORDER.get(edge.relation_strength, 0)
    source_entity = entity_by_id.get(edge.from_entity_id) if entity_by_id else None
    source_confidence = source_entity.confidence if source_entity else 0.0
    source_generic = source_entity.generic if source_entity else edge.source_entity_generic
    title_anchored = edge.title_anchored or bool(source_entity and source_entity.title_anchored)
    return (
        strength_value,
        int(title_anchored),
        int(not source_generic),
        source_confidence,
        -edge.retrieval_rank,
        edge.retrieval_score,
    )


def edge_strength_at_least(edge: EvidenceEdge, min_strength: str) -> bool:
    return RELATION_STRENGTH_ORDER.get(edge.relation_strength, 0) >= RELATION_STRENGTH_ORDER.get(min_strength, 1)


def find_edges_to_target(
    documents: List[RetrievedDocument],
    target: EntityRef,
    forbidden_entities: Iterable[str],
    answer_aliases: Iterable[str],
    allow_answer_mentions: bool,
    spacy_model: str = DEFAULT_SPACY_MODEL,
    use_spacy: bool = True,
    shared_cache: Optional[MultihopSharedCache] = None,
    timing_accumulator: Optional[Dict[str, float]] = None,
) -> Tuple[List[Tuple[EntityRef, EvidenceEdge, RetrievedDocument, Tuple]], List[EvidenceEdge]]:
    forbidden_keys = {normalize_for_match(entity) for entity in forbidden_entities}
    target_aliases = (target.name, *target.aliases)
    normalized_target_aliases = normalize_aliases(target_aliases)
    normalized_answer_aliases = normalize_aliases(answer_aliases)
    normalized_target_name = normalize_for_match(target.name)
    candidates = []
    all_edges = []
    sentence_rows = []
    sentence_info_by_key: Dict[Tuple[str, str, int, str, str], SentenceMatchInfo] = {}
    normalized_sentence_by_key: Dict[Tuple[str, str, int, str, str], str] = {}

    prefilter_start = time.perf_counter()
    eligible_documents = []
    for document in documents:
        add_counter(timing_accumulator, "count/evidence_document_prefilter_total", 1)
        normalized_document_text = normalize_for_match(document.text)
        if (
            not allow_answer_mentions
            and contains_any_normalized_alias(normalized_document_text, normalized_answer_aliases)
        ):
            add_counter(timing_accumulator, "count/evidence_document_prefilter_answer_skipped", 1)
            continue
        if not contains_any_normalized_alias(normalized_document_text, normalized_target_aliases):
            add_counter(timing_accumulator, "count/evidence_document_prefilter_target_skipped", 1)
            continue
        add_counter(timing_accumulator, "count/evidence_document_prefilter_kept", 1)
        eligible_documents.append(document)
    add_timing(
        timing_accumulator,
        "timing/evidence_document_prefilter_sec",
        time.perf_counter() - prefilter_start,
    )

    document_sentences = get_document_sentences_many(
        eligible_documents,
        spacy_model=spacy_model,
        shared_cache=shared_cache,
        timing_accumulator=timing_accumulator,
    )
    for document, sentences in zip(eligible_documents, document_sentences):
        for sent_no, sentence in enumerate(sentences):
            sentence_cache_key = sentence_match_info_cache_key(document, sent_no, sentence)
            cached_info = (
                shared_cache.sentence_match_info.get(sentence_cache_key)
                if shared_cache is not None
                else None
            )
            normalized_sentence = (
                cached_info.normalized_sentence
                if cached_info is not None
                else normalize_for_match(sentence)
            )
            if not contains_any_normalized_alias(normalized_sentence, normalized_target_aliases):
                continue
            if cached_info is not None:
                sentence_info_by_key[sentence_cache_key] = cached_info
                add_counter(timing_accumulator, "count/evidence_shared_sentence_info_cache_hit", 1)
            else:
                normalized_sentence_by_key[sentence_cache_key] = normalized_sentence
            sentence_rows.append((document, sent_no, sentence))

    typed_entity_rows = get_typed_entities_for_sentence_rows(
        sentence_rows,
        spacy_model=spacy_model,
        use_spacy=use_spacy,
        shared_cache=shared_cache,
        timing_accumulator=timing_accumulator,
    )

    for (document, sent_no, sentence), typed_entities in zip(sentence_rows, typed_entity_rows):
        sentence_cache_key = sentence_match_info_cache_key(document, sent_no, sentence)
        sentence_info = sentence_info_by_key.get(sentence_cache_key)
        if sentence_info is None:
            add_counter(timing_accumulator, "count/evidence_shared_sentence_info_cache_miss", int(shared_cache is not None))
            info_start = time.perf_counter()
            sentence_info = SentenceMatchInfo(
                normalized_sentence=normalized_sentence_by_key.get(
                    sentence_cache_key,
                    normalize_for_match(sentence),
                ),
                entity_count=sentence_entity_count(sentence, document.title),
            )
            add_timing(
                timing_accumulator,
                "timing/evidence_sentence_info_compute_sec",
                time.perf_counter() - info_start,
            )
            sentence_info_by_key[sentence_cache_key] = sentence_info
            if shared_cache is not None:
                shared_cache.sentence_match_info[sentence_cache_key] = sentence_info
        for typed_entity in typed_entities:
            entity_name = typed_entity.name
            entity_key = normalize_for_match(entity_name)
            if not entity_key or entity_key in forbidden_keys:
                continue
            if (
                contains_normalized_alias(entity_key, normalized_target_name)
                or contains_normalized_alias(normalized_target_name, entity_key)
            ):
                continue
            entity = resolve_entity_ref(typed_entity, document, sentence)
            relation_strength, relation_rule = classify_relation_strength(
                sentence,
                entity,
                target,
                document,
                answer_aliases,
                allow_answer_mentions,
                sentence_info=sentence_info,
                normalized_source=entity_key,
                normalized_target=normalized_target_name,
                document_has_answer=False if not allow_answer_mentions else None,
            )
            if relation_strength == "reject":
                continue
            sentence_id = f"{document.chunk_id}:sent{sent_no}"
            edge = EvidenceEdge(
                edge_id=evidence_edge_id(entity.entity_id, target.entity_id, document.source_doc_id, sentence_id),
                from_entity_id=entity.entity_id,
                to_entity_id=target.entity_id,
                source_doc_id=document.source_doc_id,
                chunk_id=document.chunk_id,
                sentence_id=sentence_id,
                evidence=sentence,
                relation_strength=relation_strength,
                relation_rule=relation_rule,
                source_entity_label=entity.label,
                target_entity_label=target.label,
                title_anchored=entity.title_anchored or target.title_anchored,
                source_entity_generic=entity.generic,
                retrieval_rank=document.retrieval_rank,
                retrieval_score=document.retrieval_score,
            )
            all_edges.append(edge)
            candidates.append((entity, edge, document, edge_rank_key(edge, {entity.entity_id: entity})))
    candidates.sort(key=lambda item: item[3], reverse=True)
    return candidates, all_edges


def build_graph(edges: Iterable[EvidenceEdge]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for edge in edges:
        graph.add_edge(
            edge.from_entity_id,
            edge.to_entity_id,
            key=edge.edge_id,
            source_doc_id=edge.source_doc_id,
            sentence_id=edge.sentence_id,
            evidence=edge.evidence,
            relation_strength=edge.relation_strength,
            relation_rule=edge.relation_rule,
            source_entity_label=edge.source_entity_label,
            target_entity_label=edge.target_entity_label,
            title_anchored=edge.title_anchored,
            source_entity_generic=edge.source_entity_generic,
            retrieval_rank=edge.retrieval_rank,
            retrieval_score=edge.retrieval_score,
        )
    return graph


def remove_document_edges(graph: nx.MultiDiGraph, source_doc_id: str) -> nx.MultiDiGraph:
    reduced = graph.copy()
    reduced.remove_edges_from(
        [
            (u, v, key)
            for u, v, key, data in reduced.edges(keys=True, data=True)
            if data.get("source_doc_id") == source_doc_id
        ]
    )
    return reduced


def certify_path(
    path: EvidencePath,
    all_edges: List[EvidenceEdge],
    documents_by_source_id: Dict[str, RetrievedDocument],
    answer_entity_id: str,
    expected_hops: int,
    answer_aliases: Iterable[str],
    min_edge_strength: str = "weak",
    max_weak_edges: Optional[int] = None,
) -> List[str]:
    errors = []
    if expected_hops > 0 and len(path.edges) > expected_hops:
        errors.append("too_many_hops")
    if path.entities[-1].entity_id != answer_entity_id:
        errors.append("answer_not_last")
    if len(set(path.entity_ids)) != len(path.entity_ids):
        errors.append("repeated_entity")

    for index, edge in enumerate(path.edges):
        source_entity = path.entities[index]
        target_entity = path.entities[index + 1]
        if edge.from_entity_id != source_entity.entity_id or edge.to_entity_id != target_entity.entity_id:
            errors.append(f"edge_not_contiguous:{edge.edge_id}")
        doc = documents_by_source_id.get(edge.source_doc_id)
        if doc is None or edge.evidence not in doc.text:
            errors.append(f"evidence_not_verbatim:{edge.edge_id}")
        if not contains_alias(edge.evidence, source_entity.name):
            errors.append(f"source_not_in_evidence:{edge.edge_id}")
        if not contains_alias(edge.evidence, target_entity.name):
            errors.append(f"target_not_in_evidence:{edge.edge_id}")
        if edge.relation_strength == "reject":
            errors.append(f"rejected_edge:{edge.edge_id}")
        if not edge_strength_at_least(edge, min_edge_strength):
            errors.append(f"edge_strength_below_threshold:{edge.edge_id}")

    if max_weak_edges is not None:
        weak_edges = sum(1 for edge in path.edges if edge.relation_strength == "weak")
        if weak_edges > max_weak_edges:
            errors.append("too_many_weak_edges")
    return errors


def check_path_basic(
    path: EvidencePath,
    documents_by_source_id: Dict[str, RetrievedDocument],
    answer_entity_id: str,
    min_edge_strength: str = "weak",
    max_weak_edges: Optional[int] = None,
) -> List[str]:
    errors = []
    if path.entities[-1].entity_id != answer_entity_id:
        errors.append("answer_not_last")
    if len(set(path.entity_ids)) != len(path.entity_ids):
        errors.append("repeated_entity")

    for index, edge in enumerate(path.edges):
        source_entity = path.entities[index]
        target_entity = path.entities[index + 1]
        if edge.from_entity_id != source_entity.entity_id or edge.to_entity_id != target_entity.entity_id:
            errors.append(f"edge_not_contiguous:{edge.edge_id}")
        doc = documents_by_source_id.get(edge.source_doc_id)
        if doc is None or edge.evidence not in doc.text:
            errors.append(f"evidence_not_verbatim:{edge.edge_id}")
        if not contains_alias(edge.evidence, source_entity.name):
            errors.append(f"source_not_in_evidence:{edge.edge_id}")
        if not contains_alias(edge.evidence, target_entity.name):
            errors.append(f"target_not_in_evidence:{edge.edge_id}")
        if edge.relation_strength == "reject":
            errors.append(f"rejected_edge:{edge.edge_id}")
        if not edge_strength_at_least(edge, min_edge_strength):
            errors.append(f"edge_strength_below_threshold:{edge.edge_id}")

    if max_weak_edges is not None:
        weak_edges = sum(1 for edge in path.edges if edge.relation_strength == "weak")
        if weak_edges > max_weak_edges:
            errors.append("too_many_weak_edges")
    return errors


def path_score(path: EvidencePath, edge_scores: Dict[str, float]) -> float:
    return sum(edge_scores.get(edge.edge_id, 0.0) for edge in path.edges)


def path_rank_key(path: EvidencePath, entity_by_id: Dict[str, EntityRef]) -> Tuple:
    strengths = [edge.relation_strength for edge in path.edges]
    bridge_entities = path.entities[:-1]
    strong_edges = strengths.count("strong")
    medium_edges = strengths.count("medium")
    weak_edges = strengths.count("weak")
    title_anchored = sum(1 for entity in bridge_entities if entity.title_anchored)
    non_generic = sum(1 for entity in bridge_entities if not entity.generic)
    generic = sum(1 for entity in bridge_entities if entity.generic)
    distinct_docs = len(set(path.source_doc_ids))
    avg_rank = sum(edge.retrieval_rank for edge in path.edges) / max(len(path.edges), 1)
    retrieval_tie_breaker = sum(edge.retrieval_score for edge in path.edges)
    confidence = sum(entity_by_id.get(entity.entity_id, entity).confidence for entity in bridge_entities)
    return (
        strong_edges,
        medium_edges,
        title_anchored,
        non_generic,
        distinct_docs,
        confidence,
        -weak_edges,
        -generic,
        -avg_rank,
        retrieval_tie_breaker,
    )


PATH_QUALITY_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "for",
    "from",
    "has",
    "have",
    "he",
    "her",
    "his",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "she",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "which",
    "who",
    "with",
}
PATH_QUALITY_LABEL_FAMILY = {
    "PERSON": "person",
    "ORG": "org",
    "GPE": "place",
    "LOC": "place",
    "FAC": "place",
    "WORK_OF_ART": "work",
    "PRODUCT": "work",
    "EVENT": "event",
    "LAW": "work",
    "LANGUAGE": "language",
    "NORP": "group",
    "TITLE": "title",
    "ANSWER": "answer",
    "UNKNOWN": "unknown",
}


def quality_tokens(text: str) -> List[str]:
    return [
        token
        for token in normalize_for_match(text).split()
        if token and token not in PATH_QUALITY_STOPWORDS and len(token) > 1
    ]


def token_overlap_ratio(left_text: str, right_text: str) -> float:
    left_tokens = set(quality_tokens(left_text))
    right_tokens = set(quality_tokens(right_text))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / max(1, min(len(left_tokens), len(right_tokens)))


def normalized_entity_token_count(entity_name: str) -> int:
    return len(quality_tokens(entity_name))


def endpoint_distance(sentence: str, source_name: str, target_name: str) -> Optional[int]:
    normalized = normalize_for_match(sentence)
    source = normalize_for_match(source_name)
    target = normalize_for_match(target_name)
    if not normalized or not source or not target:
        return None
    source_pos = normalized.find(source)
    target_pos = normalized.find(target)
    if source_pos < 0 or target_pos < 0:
        return None
    return abs(source_pos - target_pos)


def document_title_support(entity: EntityRef, document: Optional[RetrievedDocument]) -> Tuple[bool, bool, bool]:
    if document is None:
        return False, False, False
    entity_key = normalize_for_match(entity.name)
    title_key = normalize_for_match(document.title)
    if not entity_key or not title_key:
        return False, False, False
    exact = entity_key == title_key
    contains = exact or contains_alias(document.title, entity.name) or contains_alias(entity.name, document.title)
    qualified = bool(contains and not exact)
    return exact, bool(contains), qualified


def entity_context_window(sentence: str, entity_name: str, window: int = 10) -> str:
    sentence_tokens = normalize_for_match(sentence).split()
    entity_tokens = normalize_for_match(entity_name).split()
    if not sentence_tokens or not entity_tokens:
        return ""
    start_index = -1
    entity_length = len(entity_tokens)
    for index in range(0, max(0, len(sentence_tokens) - entity_length + 1)):
        if sentence_tokens[index:index + entity_length] == entity_tokens:
            start_index = index
            break
    if start_index < 0:
        return ""
    left = max(0, start_index - window)
    right = min(len(sentence_tokens), start_index + entity_length + window)
    context_tokens = sentence_tokens[left:start_index] + sentence_tokens[start_index + entity_length:right]
    return " ".join(context_tokens)


def labels_conflict(left_label: str, right_label: str) -> bool:
    left_family = PATH_QUALITY_LABEL_FAMILY.get(left_label or "UNKNOWN", "unknown")
    right_family = PATH_QUALITY_LABEL_FAMILY.get(right_label or "UNKNOWN", "unknown")
    if "unknown" in (left_family, right_family):
        return False
    if "title" in (left_family, right_family):
        return False
    if "answer" in (left_family, right_family):
        return False
    return left_family != right_family


def score_edge_quality(
    edge: EvidenceEdge,
    source_entity: EntityRef,
    target_entity: EntityRef,
    document: Optional[RetrievedDocument],
) -> EdgeQualityReport:
    reasons = []
    score = {
        "strong": 18.0,
        "medium": 11.0,
        "weak": 4.0,
    }.get(edge.relation_strength, 0.0)

    source_exact, source_title, _source_qualified = document_title_support(source_entity, document)
    target_exact, target_title, _target_qualified = document_title_support(target_entity, document)
    title_supported = edge.title_anchored or source_entity.title_anchored or target_entity.title_anchored or source_title or target_title
    if title_supported:
        score += 5.0
    if source_exact or target_exact:
        score += 3.0

    if edge.retrieval_rank <= 3:
        score += 3.0
    elif edge.retrieval_rank <= 8:
        score += 1.0
    if edge.retrieval_score:
        score += max(-2.0, min(float(edge.retrieval_score), 2.0))

    entity_count = sentence_entity_count(edge.evidence, document.title if document else "")
    distance = endpoint_distance(edge.evidence, source_entity.name, target_entity.name)
    hard_reject = False

    if edge.relation_strength == "weak":
        if distance is not None and distance > 120:
            score -= 6.0
            reasons.append("weak_far_endpoints")
        if entity_count >= 6:
            score -= 6.0
            reasons.append("weak_entity_dense_sentence")
        if distance is not None and distance > 120 and not title_supported:
            hard_reject = True
            reasons.append("weak_far_no_title_support")
        if entity_count >= 7 and not title_supported:
            hard_reject = True
            reasons.append("weak_dense_no_title_support")

    if source_entity.generic or target_entity.generic or edge.source_entity_generic:
        score -= 3.0
        reasons.append("generic_endpoint")

    if not contains_alias(edge.evidence, source_entity.name) or not contains_alias(edge.evidence, target_entity.name):
        hard_reject = True
        reasons.append("missing_endpoint_alias")

    return EdgeQualityReport(
        edge_id=edge.edge_id,
        score=score,
        hard_reject=hard_reject,
        reasons=tuple(reasons),
    )


def score_bridge_quality(
    path: EvidencePath,
    bridge_index: int,
    documents_by_source_id: Dict[str, RetrievedDocument],
) -> BridgeQualityReport:
    bridge = path.entities[bridge_index]
    left_edge = path.edges[bridge_index - 1]
    right_edge = path.edges[bridge_index]
    left_doc = documents_by_source_id.get(left_edge.source_doc_id)
    right_doc = documents_by_source_id.get(right_edge.source_doc_id)

    left_context = entity_context_window(left_edge.evidence, bridge.name)
    right_context = entity_context_window(right_edge.evidence, bridge.name)
    overlap = token_overlap_ratio(left_context, right_context)
    score = 10.0 + (20.0 * overlap)
    reasons = []
    hard_reject = False

    left_exact, left_contains, left_qualified = document_title_support(bridge, left_doc)
    right_exact, right_contains, right_qualified = document_title_support(bridge, right_doc)
    if left_exact or right_exact:
        score += 8.0
    elif left_contains or right_contains:
        score += 3.0

    bridge_is_short = normalized_entity_token_count(bridge.name) <= 1
    label_conflict = labels_conflict(left_edge.target_entity_label, right_edge.source_entity_label)
    if label_conflict:
        score -= 8.0
        reasons.append("bridge_label_conflict")

    if bridge.generic:
        score -= 6.0
        reasons.append("generic_bridge")
    if bridge_is_short and overlap < 0.08 and not (left_exact or right_exact):
        score -= 8.0
        reasons.append("short_bridge_low_context_overlap")

    qualified_mismatch = bool(left_qualified) != bool(right_qualified)
    if bridge_is_short and overlap < 0.05 and not (left_exact or right_exact) and (label_conflict or qualified_mismatch):
        score -= 12.0
        reasons.append("severe_bridge_disambiguation_conflict")

    return BridgeQualityReport(
        entity_id=bridge.entity_id,
        name=bridge.name,
        score=score,
        hard_reject=hard_reject,
        reasons=tuple(reasons),
    )


def score_path_quality(
    path: EvidencePath,
    documents_by_source_id: Dict[str, RetrievedDocument],
    entity_by_id: Dict[str, EntityRef],
) -> PathQualityReport:
    if not path.edges:
        return PathQualityReport(
            path_id=path.path_id,
            score=-25.0,
            hard_reject=False,
            reasons=("answer_only_context",),
        )

    edge_reports = []
    for index, edge in enumerate(path.edges):
        source_entity = path.entities[index]
        target_entity = path.entities[index + 1]
        edge_reports.append(
            score_edge_quality(
                edge,
                entity_by_id.get(source_entity.entity_id, source_entity),
                entity_by_id.get(target_entity.entity_id, target_entity),
                documents_by_source_id.get(edge.source_doc_id),
            )
        )

    bridge_reports = [
        score_bridge_quality(path, bridge_index, documents_by_source_id)
        for bridge_index in range(1, max(1, len(path.entities) - 1))
    ]
    score = sum(report.score for report in edge_reports) + sum(report.score for report in bridge_reports)
    reasons = []
    if len(path.edges) == 3:
        score += 6.0
    elif len(path.edges) == 2:
        score += 3.0
    elif len(path.edges) == 1:
        score += 0.5
        reasons.append("short_one_hop_path")
    score += min(4.0, float(len(set(path.source_doc_ids))))

    hard_reject = any(report.hard_reject for report in edge_reports) or any(
        report.hard_reject for report in bridge_reports
    )
    for report in edge_reports:
        reasons.extend(report.reasons)
    for report in bridge_reports:
        reasons.extend(report.reasons)

    rank_key = path_rank_key(path, entity_by_id)
    score += sum(float(value) for value in rank_key if isinstance(value, (int, float))) * 0.02
    return PathQualityReport(
        path_id=path.path_id,
        score=score,
        hard_reject=hard_reject,
        reasons=tuple(sorted(set(reasons))),
        edge_reports=tuple(edge_reports),
        bridge_reports=tuple(bridge_reports),
    )


def rank_paths_with_quality(
    paths: List[EvidencePath],
    documents_by_source_id: Dict[str, RetrievedDocument],
    entity_by_id: Dict[str, EntityRef],
    timing_accumulator: Optional[Dict[str, float]] = None,
) -> Tuple[EvidencePath, ...]:
    reports = [
        (path, score_path_quality(path, documents_by_source_id, entity_by_id))
        for path in paths
    ]
    add_counter(timing_accumulator, "count/evidence_quality_checked_paths", len(reports))
    for _path, report in reports:
        if report.hard_reject:
            add_counter(timing_accumulator, "count/evidence_quality_rejected_paths", 1)
        if "answer_only_context" in report.reasons:
            add_counter(timing_accumulator, "count/evidence_quality_answer_only_paths", 1)
        if any("weak_" in reason for reason in report.reasons):
            add_counter(timing_accumulator, "count/evidence_quality_weak_edge_paths", 1)
        if any("bridge" in reason for reason in report.reasons):
            add_counter(timing_accumulator, "count/evidence_quality_bridge_issue_paths", 1)

    kept = [(path, report) for path, report in reports if not report.hard_reject]
    if not kept and reports:
        add_counter(timing_accumulator, "count/evidence_quality_fallback_original", 1)
        reports.sort(key=lambda item: path_rank_key(item[0], entity_by_id), reverse=True)
        kept = reports[:1]

    kept.sort(
        key=lambda item: (
            item[1].score,
            path_rank_key(item[0], entity_by_id),
        ),
        reverse=True,
    )
    add_counter(timing_accumulator, "count/evidence_quality_kept_paths", len(kept))
    if kept:
        add_counter(
            timing_accumulator,
            "count/evidence_quality_best_path_score_x100_total",
            int(kept[0][1].score * 100),
        )
        add_counter(timing_accumulator, "count/evidence_quality_best_path_score_records", 1)
    return tuple(path for path, _report in kept)


def materialize_edge_paths(
    graph: nx.MultiDiGraph,
    node_path: List[str],
    edge_by_id: Dict[str, EvidenceEdge],
    entity_by_id: Dict[str, EntityRef],
) -> Iterable[Tuple[EvidenceEdge, ...]]:
    edge_options: List[List[EvidenceEdge]] = []
    for source_id, target_id in zip(node_path, node_path[1:]):
        edge_data = graph.get_edge_data(source_id, target_id) or {}
        options = [
            edge_by_id[key]
            for key in edge_data.keys()
            if key in edge_by_id
        ]
        options.sort(key=lambda edge: edge_rank_key(edge, entity_by_id), reverse=True)
        options = options[:MAX_EDGE_OPTIONS_PER_NODE_PAIR]
        if not options:
            return
        edge_options.append(options)

    for edge_combo in itertools.product(*edge_options):
        yield tuple(edge_combo)


def enumerate_exact_paths_to_answer(
    all_edges: List[EvidenceEdge],
    entity_by_id: Dict[str, EntityRef],
    answer_entity_id: str,
    target_hops: int,
    max_candidate_paths: int = 2000,
) -> List[EvidencePath]:
    graph = build_graph(all_edges)
    edge_by_id = {edge.edge_id: edge for edge in all_edges}
    paths = []

    for source_id in list(graph.nodes):
        if source_id == answer_entity_id:
            continue
        try:
            node_paths = nx.all_simple_paths(graph, source_id, answer_entity_id, cutoff=target_hops)
            for node_path in node_paths:
                if len(node_path) != target_hops + 1:
                    continue
                if any(node_id not in entity_by_id for node_id in node_path):
                    continue
                for edge_path in materialize_edge_paths(graph, node_path, edge_by_id, entity_by_id):
                    paths.append(
                        EvidencePath(
                            path_id=f"CANDIDATE_{len(paths) + 1}",
                            entities=tuple(entity_by_id[node_id] for node_id in node_path),
                            edges=edge_path,
                        )
                    )
                    if len(paths) >= max_candidate_paths:
                        return paths
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
    return paths


def limit_candidate_entities(
    candidates: List[Tuple[EntityRef, EvidenceEdge, RetrievedDocument, Tuple]],
    max_entities: Optional[int],
) -> List[Tuple[EntityRef, EvidenceEdge, RetrievedDocument, Tuple]]:
    if max_entities is None or int(max_entities) <= 0:
        return candidates
    selected = []
    seen = set()
    for item in sorted(candidates, key=lambda candidate: candidate[3], reverse=True):
        entity = item[0]
        if entity.entity_id in seen:
            continue
        seen.add(entity.entity_id)
        selected.append(item)
        if len(selected) >= int(max_entities):
            break
    return selected


def sample_candidate_entities(
    candidates: List[Tuple[EntityRef, EvidenceEdge, RetrievedDocument, Tuple]],
    top_n: int,
    sample_width: int,
    rng: random.Random,
    min_edge_strength: str = "weak",
) -> List[Tuple[EntityRef, EvidenceEdge, RetrievedDocument, Tuple]]:
    strength_filtered = [
        item for item in candidates
        if edge_strength_at_least(item[1], min_edge_strength)
    ]
    ranked = limit_candidate_entities(strength_filtered, max(1, int(top_n)))
    if not ranked:
        return []

    sample_width = max(1, int(sample_width))
    if len(ranked) <= sample_width:
        return ranked

    selected = [ranked[0]]
    random_pool = ranked[1:]
    random_count = min(sample_width - 1, len(random_pool))
    if random_count > 0:
        selected.extend(rng.sample(random_pool, random_count))
    return selected


def select_frontier_entities(
    candidates: List[Tuple[EntityRef, EvidenceEdge, RetrievedDocument, Tuple]],
    max_frontiers: int,
) -> List[EntityRef]:
    selected = []
    seen = set()
    for entity, _edge, _document, _rank_key in sorted(candidates, key=lambda item: item[3], reverse=True):
        if entity.entity_id in seen:
            continue
        seen.add(entity.entity_id)
        selected.append(entity)
        if len(selected) >= max_frontiers:
            break
    return selected


def build_certified_multihop_context(
    answer: str,
    seed_raw_results: list,
    retrieve_fn: Callable[[str, int], list],
    retrieve_many_fn: Optional[Callable[[List[str], int], List[list]]] = None,
    target_hops: int = 3,
    expansion_topk: int = 5,
    beam_width: int = 3,
    spacy_model: str = DEFAULT_SPACY_MODEL,
    use_spacy: bool = True,
    min_edge_strength: str = "weak",
    max_weak_edges: Optional[int] = None,
    max_candidate_paths: int = 2000,
    strict_certification: bool = True,
    max_certify_paths: int = 200,
    max_entities_per_retrieval: Optional[int] = None,
    max_frontier_entities: Optional[int] = None,
    use_path_sampling: bool = False,
    path_sample_width: int = 2,
    path_sample_top_n: int = 8,
    path_sample_seed: Optional[int] = None,
    timing_accumulator: Optional[Dict[str, float]] = None,
    shared_cache: Optional[MultihopSharedCache] = None,
) -> Optional[CertifiedMultihopContext]:
    total_start = time.perf_counter()
    target_hops = max(1, min(int(target_hops), 3))
    answer_entity = EntityRef(
        stable_entity_id(answer),
        answer,
        (answer,),
        label="ANSWER",
        canonical_key=f"answer::{normalize_for_match(answer)}",
        confidence=1.0,
    )
    answer_aliases = (answer,)

    documents_by_source_id: Dict[str, RetrievedDocument] = {}
    all_edges: List[EvidenceEdge] = []
    entity_by_id: Dict[str, EntityRef] = {answer_entity.entity_id: answer_entity}
    edge_ids_seen = set()
    retrieval_cache: Dict[Tuple[str, int], list] = {}
    max_frontiers = (
        max(1, int(max_frontier_entities))
        if max_frontier_entities is not None and int(max_frontier_entities) > 0
        else max(beam_width * 4, beam_width, 12)
    )
    rng_seed_material = f"{path_sample_seed if path_sample_seed is not None else 0}|{normalize_for_match(answer)}"
    rng_seed = int(hashlib.sha1(rng_seed_material.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(rng_seed)

    def register_candidates(candidates: List[Tuple[EntityRef, EvidenceEdge, RetrievedDocument, Tuple]]):
        for entity, edge, document, _rank_key in candidates:
            entity_by_id[entity.entity_id] = entity
            documents_by_source_id[document.source_doc_id] = document
            if edge.edge_id not in edge_ids_seen:
                edge_ids_seen.add(edge.edge_id)
                all_edges.append(edge)

    def retrieve_cached_many(queries: List[str], topk: int) -> List[list]:
        outputs: List[Optional[list]] = [None] * len(queries)
        missing_by_key: Dict[Tuple[str, int], Tuple[str, List[int]]] = {}
        for index, query in enumerate(queries):
            cache_key = MultihopSharedCache.retrieval_key(query, topk)
            add_counter(timing_accumulator, "count/evidence_expansion_retrieval_requests", 1)
            add_counter(timing_accumulator, "count/evidence_expansion_retrieval_logical_queries", 1)
            if shared_cache is not None and cache_key in shared_cache.raw_retrieval_by_query:
                add_counter(timing_accumulator, "count/evidence_shared_retrieval_cache_hit", 1)
                outputs[index] = shared_cache.raw_retrieval_by_query[cache_key]
                continue
            if cache_key in retrieval_cache:
                add_counter(timing_accumulator, "count/evidence_local_retrieval_cache_hit", 1)
                outputs[index] = retrieval_cache[cache_key]
                continue
            if cache_key in missing_by_key:
                add_counter(timing_accumulator, "count/evidence_pending_retrieval_dedup_hit", 1)
                missing_by_key[cache_key][1].append(index)
                continue

            add_counter(timing_accumulator, "count/evidence_shared_retrieval_cache_miss", int(shared_cache is not None))
            missing_by_key[cache_key] = (query, [index])

        if missing_by_key:
            missing_items = list(missing_by_key.items())
            miss_queries = [query for _cache_key, (query, _indices) in missing_items]
            raw_groups = None
            retrieval_start = time.perf_counter()
            if retrieve_many_fn is not None and len(miss_queries) > 1:
                try:
                    raw_groups = retrieve_many_fn(miss_queries, topk)
                    if len(raw_groups) != len(miss_queries):
                        raise ValueError(
                            f"retrieve_many_fn returned {len(raw_groups)} groups for {len(miss_queries)} queries"
                        )
                    add_counter(timing_accumulator, "count/evidence_expansion_retrieval_calls", 1)
                    add_counter(timing_accumulator, "count/evidence_expansion_retrieval_batch_calls", 1)
                    add_counter(
                        timing_accumulator,
                        "count/evidence_expansion_retrieval_batched_queries",
                        len(miss_queries),
                    )
                except Exception:
                    raw_groups = None
                    add_counter(timing_accumulator, "count/evidence_expansion_retrieval_batch_fallbacks", 1)

            if raw_groups is None:
                raw_groups = [retrieve_fn(query, topk) for query in miss_queries]
                add_counter(timing_accumulator, "count/evidence_expansion_retrieval_calls", len(miss_queries))
            add_timing(
                timing_accumulator,
                "timing/evidence_expansion_retrieval_sec",
                time.perf_counter() - retrieval_start,
            )

            for (cache_key, (_query, indices)), raw_results in zip(missing_items, raw_groups):
                retrieval_cache[cache_key] = raw_results
                if shared_cache is not None:
                    shared_cache.raw_retrieval_by_query[cache_key] = raw_results
                for index in indices:
                    outputs[index] = raw_results

        return [raw_results if raw_results is not None else [] for raw_results in outputs]

    def retrieve_cached(query: str, topk: int):
        return retrieve_cached_many([query], topk)[0]

    def adapt_cached(cache_key: Tuple[str, int], raw_results: list, timing_key: str) -> List[RetrievedDocument]:
        if shared_cache is not None and cache_key in shared_cache.adapted_documents_by_query:
            add_counter(timing_accumulator, "count/evidence_shared_adapt_cache_hit", 1)
            return list(shared_cache.adapted_documents_by_query[cache_key])

        add_counter(timing_accumulator, "count/evidence_shared_adapt_cache_miss", int(shared_cache is not None))
        adapt_start = time.perf_counter()
        documents = adapt_retrieval_results(raw_results)
        add_timing(timing_accumulator, timing_key, time.perf_counter() - adapt_start)
        if shared_cache is not None:
            shared_cache.adapted_documents_by_query[cache_key] = tuple(documents)
        return documents

    seed_cache_key = MultihopSharedCache.retrieval_key(answer, expansion_topk)
    if shared_cache is not None and seed_cache_key not in shared_cache.raw_retrieval_by_query:
        shared_cache.raw_retrieval_by_query[seed_cache_key] = seed_raw_results

    seed_documents = adapt_cached(seed_cache_key, seed_raw_results, "timing/evidence_seed_adapt_sec")
    add_counter(timing_accumulator, "count/evidence_seed_documents", len(seed_documents))
    for document in seed_documents:
        documents_by_source_id[document.source_doc_id] = document

    seed_edge_start = time.perf_counter()
    anchor_candidates, discovered = find_edges_to_target(
        seed_documents,
        answer_entity,
        forbidden_entities={answer},
        answer_aliases=answer_aliases,
        allow_answer_mentions=True,
        spacy_model=spacy_model,
        use_spacy=use_spacy,
        shared_cache=shared_cache,
        timing_accumulator=timing_accumulator,
    )
    add_timing(timing_accumulator, "timing/evidence_seed_edge_extract_sec", time.perf_counter() - seed_edge_start)
    add_counter(timing_accumulator, "count/evidence_seed_candidate_edges", len(anchor_candidates))
    add_counter(timing_accumulator, "count/evidence_seed_discovered_edges", len(discovered))
    add_counter(timing_accumulator, "count/evidence_path_sampling_enabled", int(use_path_sampling))

    if use_path_sampling:
        sample_start = time.perf_counter()
        add_counter(timing_accumulator, "count/evidence_sample_width", max(1, int(path_sample_width)))
        add_counter(timing_accumulator, "count/evidence_sample_top_n", max(1, int(path_sample_top_n)))
        sampled_anchor_candidates = sample_candidate_entities(
            anchor_candidates,
            path_sample_top_n,
            path_sample_width,
            rng,
            min_edge_strength=min_edge_strength,
        )
        add_counter(timing_accumulator, "count/evidence_seed_kept_entities", len(sampled_anchor_candidates))
        register_candidates(sampled_anchor_candidates)
        partial_paths: List[Tuple[Tuple[EntityRef, ...], Tuple[EvidenceEdge, ...]]] = [
            ((entity, answer_entity), (edge,))
            for entity, edge, _document, _rank_key in sampled_anchor_candidates
        ]
        add_counter(timing_accumulator, "count/evidence_initial_frontiers", len(partial_paths))
        sampled_candidate_cache: Dict[str, List[Tuple[EntityRef, EvidenceEdge, RetrievedDocument, Tuple]]] = {}

        if not partial_paths:
            add_counter(timing_accumulator, "count/evidence_failure_no_frontier", 1)
            add_counter(timing_accumulator, "count/evidence_answer_only_context", 1)
            candidate_paths = [EvidencePath(path_id="ANSWER_ONLY", entities=(answer_entity,), edges=())]
        else:
            for _ in range(1, target_hops):
                next_partial_paths: List[Tuple[Tuple[EntityRef, ...], Tuple[EvidenceEdge, ...]]] = []
                frontiers_to_fetch = []
                seen_frontier_ids = set()
                for entities, edges in partial_paths:
                    frontier = entities[0]
                    if frontier.entity_id not in sampled_candidate_cache and frontier.entity_id not in seen_frontier_ids:
                        frontiers_to_fetch.append(frontier)
                        seen_frontier_ids.add(frontier.entity_id)

                if frontiers_to_fetch:
                    raw_result_groups = retrieve_cached_many(
                        [frontier.name for frontier in frontiers_to_fetch],
                        expansion_topk,
                    )
                    for frontier, raw_results in zip(frontiers_to_fetch, raw_result_groups):
                        retrieved_documents = adapt_cached(
                            MultihopSharedCache.retrieval_key(frontier.name, expansion_topk),
                            raw_results,
                            "timing/evidence_expansion_adapt_sec",
                        )
                        add_counter(timing_accumulator, "count/evidence_expansion_documents", len(retrieved_documents))
                        for document in retrieved_documents:
                            documents_by_source_id[document.source_doc_id] = document
                        edge_start = time.perf_counter()
                        candidates, discovered = find_edges_to_target(
                            retrieved_documents,
                            frontier,
                            forbidden_entities=[answer, frontier.name],
                            answer_aliases=answer_aliases,
                            allow_answer_mentions=False,
                            spacy_model=spacy_model,
                            use_spacy=use_spacy,
                            shared_cache=shared_cache,
                            timing_accumulator=timing_accumulator,
                        )
                        add_timing(timing_accumulator, "timing/evidence_expansion_edge_extract_sec", time.perf_counter() - edge_start)
                        add_counter(timing_accumulator, "count/evidence_expansion_candidate_edges", len(candidates))
                        add_counter(timing_accumulator, "count/evidence_expansion_discovered_edges", len(discovered))
                        sampled_candidates = sample_candidate_entities(
                            candidates,
                            path_sample_top_n,
                            path_sample_width,
                            rng,
                            min_edge_strength=min_edge_strength,
                        )
                        add_counter(timing_accumulator, "count/evidence_expansion_kept_entities", len(sampled_candidates))
                        register_candidates(sampled_candidates)
                        sampled_candidate_cache[frontier.entity_id] = sampled_candidates

                for entities, edges in partial_paths:
                    frontier = entities[0]
                    seen_entity_ids = {entity.entity_id for entity in entities}
                    for candidate_entity, candidate_edge, _document, _rank_key in sampled_candidate_cache[frontier.entity_id]:
                        if candidate_entity.entity_id in seen_entity_ids:
                            continue
                        next_partial_paths.append(
                            ((candidate_entity,) + entities, (candidate_edge,) + edges)
                        )

                if not next_partial_paths:
                    add_counter(timing_accumulator, "count/evidence_failure_no_frontier", 1)
                    add_counter(timing_accumulator, "count/evidence_short_path_used", len(partial_paths))
                    break
                partial_paths = next_partial_paths[:max(1, int(max_candidate_paths))]
                add_counter(timing_accumulator, "count/evidence_selected_frontiers", len(partial_paths))

            candidate_paths = [
                EvidencePath(
                    path_id=f"SAMPLED_{index + 1}",
                    entities=entities,
                    edges=edges,
                )
                for index, (entities, edges) in enumerate(partial_paths[:max(1, int(max_candidate_paths))])
            ]
        add_timing(timing_accumulator, "timing/evidence_path_sample_sec", time.perf_counter() - sample_start)
        add_timing(timing_accumulator, "timing/evidence_path_enumerate_sec", time.perf_counter() - sample_start)
        add_counter(timing_accumulator, "count/evidence_sampled_paths", len(candidate_paths))
    else:
        anchor_candidates = limit_candidate_entities(anchor_candidates, max_entities_per_retrieval)
        add_counter(timing_accumulator, "count/evidence_seed_kept_entities", len(anchor_candidates))
        register_candidates(anchor_candidates)

        frontier_start = time.perf_counter()
        frontier_entities = select_frontier_entities(anchor_candidates, max_frontiers)
        add_timing(timing_accumulator, "timing/evidence_frontier_select_sec", time.perf_counter() - frontier_start)
        add_counter(timing_accumulator, "count/evidence_initial_frontiers", len(frontier_entities))
        reached_hops = 1 if frontier_entities else 0
        for _ in range(1, target_hops):
            if not frontier_entities:
                break
            round_candidates: List[Tuple[EntityRef, EvidenceEdge, RetrievedDocument, Tuple]] = []
            raw_result_groups = retrieve_cached_many(
                [frontier.name for frontier in frontier_entities],
                expansion_topk,
            )
            for frontier, raw_results in zip(frontier_entities, raw_result_groups):
                retrieved_documents = adapt_cached(
                    MultihopSharedCache.retrieval_key(frontier.name, expansion_topk),
                    raw_results,
                    "timing/evidence_expansion_adapt_sec",
                )
                add_counter(timing_accumulator, "count/evidence_expansion_documents", len(retrieved_documents))
                for document in retrieved_documents:
                    documents_by_source_id[document.source_doc_id] = document
                edge_start = time.perf_counter()
                candidates, discovered = find_edges_to_target(
                    retrieved_documents,
                    frontier,
                    forbidden_entities=[answer, frontier.name],
                    answer_aliases=answer_aliases,
                    allow_answer_mentions=False,
                    spacy_model=spacy_model,
                    use_spacy=use_spacy,
                    shared_cache=shared_cache,
                    timing_accumulator=timing_accumulator,
                )
                candidates = limit_candidate_entities(candidates, max_entities_per_retrieval)
                add_timing(timing_accumulator, "timing/evidence_expansion_edge_extract_sec", time.perf_counter() - edge_start)
                add_counter(timing_accumulator, "count/evidence_expansion_candidate_edges", len(candidates))
                add_counter(timing_accumulator, "count/evidence_expansion_discovered_edges", len(discovered))
                add_counter(timing_accumulator, "count/evidence_expansion_kept_entities", len(candidates))
                register_candidates(candidates)
                round_candidates.extend(candidates)
            frontier_start = time.perf_counter()
            frontier_entities = select_frontier_entities(round_candidates, max_frontiers)
            add_timing(timing_accumulator, "timing/evidence_frontier_select_sec", time.perf_counter() - frontier_start)
            add_counter(timing_accumulator, "count/evidence_selected_frontiers", len(frontier_entities))
            if not frontier_entities:
                add_counter(timing_accumulator, "count/evidence_failure_no_frontier", 1)
                add_counter(timing_accumulator, "count/evidence_short_path_used", 1)
                break
            reached_hops += 1

        enumerate_start = time.perf_counter()
        if reached_hops <= 0:
            add_counter(timing_accumulator, "count/evidence_answer_only_context", 1)
            candidate_paths = [EvidencePath(path_id="ANSWER_ONLY", entities=(answer_entity,), edges=())]
        else:
            candidate_paths = enumerate_exact_paths_to_answer(
                all_edges=all_edges,
                entity_by_id=entity_by_id,
                answer_entity_id=answer_entity.entity_id,
                target_hops=reached_hops,
                max_candidate_paths=max_candidate_paths,
            )
        add_timing(timing_accumulator, "timing/evidence_path_enumerate_sec", time.perf_counter() - enumerate_start)
    if not candidate_paths:
        add_counter(timing_accumulator, "count/evidence_answer_only_context", 1)
        candidate_paths = [EvidencePath(path_id="ANSWER_ONLY", entities=(answer_entity,), edges=())]
    add_counter(timing_accumulator, "count/evidence_candidate_paths", len(candidate_paths))
    sort_start = time.perf_counter()
    candidate_paths.sort(key=lambda item: path_rank_key(item, entity_by_id), reverse=True)
    add_timing(timing_accumulator, "timing/evidence_path_sort_sec", time.perf_counter() - sort_start)

    certified = []
    certify_start = time.perf_counter()
    paths_to_check = candidate_paths if strict_certification else candidate_paths[:max(1, int(max_certify_paths))]
    for index, path in enumerate(paths_to_check):
        path = EvidencePath(
            path_id=f"P{index + 1}",
            entities=path.entities,
            edges=path.edges,
        )
        if strict_certification:
            errors = certify_path(
                path,
                all_edges,
                documents_by_source_id,
                answer_entity.entity_id,
                target_hops,
                answer_aliases,
                min_edge_strength=min_edge_strength,
                max_weak_edges=max_weak_edges,
            )
        else:
            errors = check_path_basic(
                path,
                documents_by_source_id,
                answer_entity.entity_id,
                min_edge_strength=min_edge_strength,
                max_weak_edges=max_weak_edges,
            )
        if not errors:
            certified.append(path)
    add_timing(timing_accumulator, "timing/evidence_path_certify_sec", time.perf_counter() - certify_start)
    add_counter(timing_accumulator, "count/evidence_certified_paths", len(certified))
    add_counter(timing_accumulator, "count/evidence_checked_paths", len(paths_to_check))
    add_counter(timing_accumulator, "count/evidence_strict_certification", int(strict_certification))

    if not certified:
        add_counter(timing_accumulator, "count/evidence_failure_no_certified_path", 1)
        certified = [candidate_paths[0]]
        add_counter(timing_accumulator, "count/evidence_uncertified_path_used", 1)

    quality_start = time.perf_counter()
    ranked_paths = rank_paths_with_quality(
        certified,
        documents_by_source_id,
        entity_by_id,
        timing_accumulator=timing_accumulator,
    )
    add_timing(timing_accumulator, "timing/evidence_path_quality_filter_sec", time.perf_counter() - quality_start)

    format_start = time.perf_counter()
    context = build_context_from_path(
        ranked_paths[0],
        documents_by_source_id,
        all_edges,
        candidate_paths=ranked_paths,
    )
    add_timing(timing_accumulator, "timing/evidence_format_serialize_sec", time.perf_counter() - format_start)
    add_timing(timing_accumulator, "timing/evidence_build_total_sec", time.perf_counter() - total_start)
    return context


def format_certified_context(path: EvidencePath, documents_by_source_id: Dict[str, RetrievedDocument]) -> str:
    bridge_names = [entity.name for entity in path.entities[1:-1]]
    lines = [
        "Evidence path and source information. Use these materials as grounding for a clear, answerable question.",
        "Entities in reasoning order (outer clue -> possible bridge(s) -> answer):",
    ]
    for index, entity in enumerate(path.entities, 1):
        role = "outer" if index == 1 else "answer" if index == len(path.entities) else "bridge"
        lines.append(f"{index}. {entity.entity_id}: {entity.name} ({role})")
    if bridge_names:
        lines.append("Bridge entity names. Prefer not to reveal them if a natural multi-hop question is possible:")
        lines.append(", ".join(bridge_names))
    lines.append("Evidence edges:")
    if path.edges:
        for edge in path.edges:
            doc = documents_by_source_id.get(edge.source_doc_id)
            title = f"Title: {doc.title}; " if doc and doc.title else ""
            lines.append(
                f"- {edge.edge_id}: {edge.from_entity_id} -> {edge.to_entity_id}; "
                f"source_doc_id={edge.source_doc_id}; strength={edge.relation_strength}; "
                f"rule={edge.relation_rule}; {title}evidence=\"{edge.evidence}\""
            )
        lines.append("Source documents for selected evidence:")
        seen_doc_ids = set()
        for edge in path.edges:
            doc = documents_by_source_id.get(edge.source_doc_id)
            if doc is None or doc.source_doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc.source_doc_id)
            text = re.sub(r"\s+", " ", doc.text or "").strip()
            if len(text) > MAX_SOURCE_DOCUMENT_CHARS:
                text = text[:MAX_SOURCE_DOCUMENT_CHARS].rstrip() + "..."
            lines.append(
                f"- source_doc_id={doc.source_doc_id}; Title: {doc.title}; "
                f"raw_document=\"{text}\""
            )
    else:
        lines.append("- No certified edge was found. Use the answer document passages below as grounding.")
        for passage in build_answer_only_passages(path.entities[-1], documents_by_source_id):
            lines.append(
                f"- source_doc_id={passage['source_doc_id']}; Title: {passage['title']}; "
                f"passage=\"{passage['passage']}\""
            )
    lines.append(
        "Final question guidance: ask a natural, self-contained question for the answer. "
        "Avoid mentioning the answer itself. Use the most relevant evidence; do not force awkward use of every edge."
    )
    return "\n".join(lines)


def path_to_dict(path: EvidencePath) -> dict:
    return {
        "path_id": path.path_id,
        "entities": [
            {
                "entity_id": entity.entity_id,
                "name": entity.name,
                "aliases": list(entity.aliases),
                "label": entity.label,
                "canonical_key": entity.canonical_key,
                "title_anchored": entity.title_anchored,
                "generic": entity.generic,
            }
            for entity in path.entities
        ],
        "edges": [
            {
                "edge_id": edge.edge_id,
                "from_entity_id": edge.from_entity_id,
                "to_entity_id": edge.to_entity_id,
                "source_doc_id": edge.source_doc_id,
                "chunk_id": edge.chunk_id,
                "sentence_id": edge.sentence_id,
                "evidence": edge.evidence,
                "relation_strength": edge.relation_strength,
                "relation_rule": edge.relation_rule,
                "retrieval_rank": edge.retrieval_rank,
                "retrieval_score": edge.retrieval_score,
            }
            for edge in path.edges
        ],
    }


def evidence_passage(
    document: RetrievedDocument,
    evidence: str,
    window_sentences: int = 1,
    spacy_model: str = DEFAULT_SPACY_MODEL,
) -> str:
    sentences = sentence_split(document.text, spacy_model)
    if not sentences:
        return evidence
    for index, sentence in enumerate(sentences):
        if sentence == evidence or evidence in sentence or sentence in evidence:
            start = max(0, index - window_sentences)
            end = min(len(sentences), index + window_sentences + 1)
            return " ".join(sentences[start:end]).strip()
    return evidence


def answer_document_passage(
    document: RetrievedDocument,
    answer: str,
    window_sentences: int = 1,
    spacy_model: str = DEFAULT_SPACY_MODEL,
) -> str:
    sentences = sentence_split(document.text, spacy_model)
    if not sentences:
        return document.text[:800].strip()
    for index, sentence in enumerate(sentences):
        if contains_alias(sentence, answer):
            start = max(0, index - window_sentences)
            end = min(len(sentences), index + window_sentences + 1)
            return " ".join(sentences[start:end]).strip()
    return " ".join(sentences[: min(2, len(sentences))]).strip()


def build_answer_only_passages(
    answer_entity: EntityRef,
    documents_by_source_id: Dict[str, RetrievedDocument],
    limit: int = 3,
) -> List[dict]:
    ranked_documents = sorted(
        documents_by_source_id.values(),
        key=lambda document: (-document.retrieval_score, document.retrieval_rank),
    )
    matched_documents = [
        document
        for document in ranked_documents
        if contains_alias(document.title, answer_entity.name) or contains_alias(document.text, answer_entity.name)
    ]
    selected_documents = matched_documents if matched_documents else ranked_documents
    passages = []
    seen = set()
    for document in selected_documents:
        if document.source_doc_id in seen:
            continue
        seen.add(document.source_doc_id)
        passages.append(
            {
                "source_doc_id": document.source_doc_id,
                "chunk_id": document.chunk_id,
                "title": document.title,
                "passage": answer_document_passage(document, answer_entity.name),
                "retrieval_rank": document.retrieval_rank,
                "retrieval_score": document.retrieval_score,
            }
        )
        if len(passages) >= limit:
            break
    return passages


def build_gold_passages(
    path: EvidencePath,
    documents_by_source_id: Dict[str, RetrievedDocument],
    window_sentences: int = 1,
) -> List[dict]:
    if not path.edges and path.entities:
        return build_answer_only_passages(path.entities[-1], documents_by_source_id)

    passages = []
    seen = set()
    for edge in path.edges:
        document = documents_by_source_id.get(edge.source_doc_id)
        if document is None:
            continue
        key = (edge.source_doc_id, edge.evidence)
        if key in seen:
            continue
        seen.add(key)
        passages.append(
            {
                "source_doc_id": edge.source_doc_id,
                "chunk_id": edge.chunk_id,
                "title": document.title,
                "passage": evidence_passage(document, edge.evidence, window_sentences),
                "retrieval_rank": document.retrieval_rank,
                "retrieval_score": document.retrieval_score,
            }
        )
    return passages


def serialize_certified_materials(
    path: EvidencePath,
    documents_by_source_id: Dict[str, RetrievedDocument],
    context_text: str,
) -> str:
    source_doc_ids = set(path.source_doc_ids)
    if not source_doc_ids and not path.edges:
        source_doc_ids = {
            passage["source_doc_id"]
            for passage in build_answer_only_passages(path.entities[-1], documents_by_source_id)
        }
    payload = {
        "path": path_to_dict(path),
        "source_documents": {
            source_doc_id: {
                "title": document.title,
                "chunk_id": document.chunk_id,
                "retrieval_rank": document.retrieval_rank,
                "retrieval_score": document.retrieval_score,
            }
            for source_doc_id, document in documents_by_source_id.items()
            if source_doc_id in source_doc_ids
        },
        "gold_passages": build_gold_passages(path, documents_by_source_id),
    }
    return (
        f"{CERTIFIED_PATH_START}\n"
        f"{json.dumps(payload, ensure_ascii=False, sort_keys=True)}\n"
        f"{CERTIFIED_PATH_END}\n"
        f"{CERTIFIED_CONTEXT_START}\n"
        f"{context_text}\n"
        f"{CERTIFIED_CONTEXT_END}"
    )


def build_context_from_path(
    path: EvidencePath,
    documents_by_source_id: Dict[str, RetrievedDocument],
    all_edges: List[EvidenceEdge],
    candidate_paths: Optional[Iterable[EvidencePath]] = None,
) -> CertifiedMultihopContext:
    context_text = format_certified_context(path, documents_by_source_id)
    materials = serialize_certified_materials(path, documents_by_source_id, context_text)
    return CertifiedMultihopContext(
        path=path,
        documents=documents_by_source_id,
        all_edges=all_edges,
        context_text=context_text,
        materials=materials,
        errors=[],
        candidate_paths=tuple(candidate_paths or (path,)),
    )


def extract_certified_payload(materials: str) -> Optional[dict]:
    match = re.search(
        rf"{re.escape(CERTIFIED_PATH_START)}\s*(.*?)\s*{re.escape(CERTIFIED_PATH_END)}",
        materials or "",
        re.DOTALL,
    )
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def validate_question_against_certified_materials(
    question: str,
    answer: str,
    materials: str,
    require_outer_entity: bool = False,
    disallow_bridge_entities: bool = False,
    disallow_answer: bool = True,
) -> List[str]:
    payload = extract_certified_payload(materials)
    if not payload:
        return []

    path = payload.get("path", {})
    entities = path.get("entities", [])
    errors = []
    if disallow_answer and contains_answer_surface_leak(question, answer):
        errors.append("answer_leak")
    if entities:
        outer = entities[0].get("name", "")
        if require_outer_entity and outer and not contains_alias(question, outer):
            errors.append("outer_entity_missing")
        if disallow_bridge_entities:
            for entity in entities[1:-1]:
                name = entity.get("name", "")
                if name and contains_alias(question, name):
                    errors.append(f"bridge_entity_leak:{entity.get('entity_id', name)}")
    return errors


def extract_gold_passages_for_solver(materials: str) -> List[dict]:
    payload = extract_certified_payload(materials)
    if not payload:
        return []
    passages = payload.get("gold_passages", [])
    return passages if isinstance(passages, list) else []


def summarize_certified_materials(materials: str) -> dict:
    payload = extract_certified_payload(materials)
    if not payload:
        return {}
    path = payload.get("path", {}) or {}
    entities = path.get("entities", []) or []
    edges = path.get("edges", []) or []
    return {
        "chain": [entity.get("name", "") for entity in entities],
        "entity_labels": [entity.get("label", "") for entity in entities],
        "edge_strengths": [edge.get("relation_strength", "") for edge in edges],
        "edge_rules": [edge.get("relation_rule", "") for edge in edges],
        "source_doc_ids": [edge.get("source_doc_id", "") for edge in edges],
        "gold_passage_count": len(payload.get("gold_passages", []) or []),
        "gold_passages": payload.get("gold_passages", []) or [],
    }
