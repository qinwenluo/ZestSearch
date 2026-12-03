"""CPU checks for deterministic document preprocessing reuse across rounds.

The spaCy pipeline is represented by a deterministic stand-in; relation/edge
construction and all cache lookup/invalidation paths use the production code.
"""

from dataclasses import replace
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from utils.multihop_proposer import (
    DocumentPreprocessingCache,
    EntityRef,
    EvidencePath,
    RetrievedDocument,
    build_answer_only_passages,
    build_context_from_path,
    extract_certified_payload,
    find_edges_to_target,
    format_certified_context,
    get_document_sentences_many,
    get_typed_entities_for_sentence_rows,
    regex_sentence_split,
    serialize_certified_materials,
)


class DocumentPreprocessingCacheTests(unittest.TestCase):
    def setUp(self):
        self.document = RetrievedDocument(
            "doc-1", "chunk-1", "Paris", "Paris is located in France.", 0.8, 1
        )
        self.ner_calls = []

        def pipe(texts, batch_size):
            texts = list(texts)
            self.ner_calls.append(texts)
            return [SimpleNamespace(ents=[
                SimpleNamespace(text=name, label_="GPE")
                for name in ("Paris", "France", "Berlin", "Germany") if name in text
            ]) for text in texts]

        self.nlp = SimpleNamespace(pipe=pipe)
        pipeline_patch = patch("utils.multihop_proposer.get_spacy_ner_nlp", return_value=self.nlp)
        self.pipeline = pipeline_patch.start()
        self.addCleanup(pipeline_patch.stop)
        def sentence_pipe(texts, batch_size):
            return [SimpleNamespace(sents=[SimpleNamespace(text=sentence)
                    for sentence in regex_sentence_split(text)]) for text in texts]

        splitter_patch = patch(
            "utils.multihop_proposer.get_spacy_sentencizer",
            return_value=SimpleNamespace(pipe=sentence_pipe),
        )
        self.splitter = splitter_patch.start()
        self.addCleanup(splitter_patch.stop)

    def extract(self, document, cache):
        return find_edges_to_target(
            [document], EntityRef("paris", "Paris", label="GPE"),
            forbidden_entities=[], answer_aliases=[], allow_answer_mentions=True,
            spacy_model="test-model", shared_cache=cache,
        )

    def test_answer_only_context_shares_passages_with_serialized_materials(self):
        self.splitter.return_value = None
        path = EvidencePath("ANSWER_ONLY", (EntityRef("paris", "Paris"),), ())
        for docs in ({}, {self.document.source_doc_id: self.document}):
            with self.subTest(documents=list(docs)):
                text = format_certified_context(path, docs)
                materials = serialize_certified_materials(path, docs, text)
                with patch("utils.multihop_proposer.build_answer_only_passages",
                           wraps=build_answer_only_passages) as build_passages:
                    context = build_context_from_path(path, docs, [])
                build_passages.assert_called_once_with(path.entities[-1], docs)
                self.assertEqual(context.context_text, text)
                self.assertEqual(context.materials, materials)
                payload = extract_certified_payload(context.materials)
                self.assertEqual(set(payload["source_documents"]), set(docs))
                self.assertEqual([p["source_doc_id"] for p in payload["gold_passages"]], list(docs))

    def test_cross_round_reuse_matches_uncached_edges_without_stale_retrieval_metadata(self):
        persistent = DocumentPreprocessingCache()
        round_one = persistent.new_round_cache()
        first = self.extract(self.document, round_one)
        self.assertTrue(first[1], "fixture must exercise actual edge construction")
        self.assertTrue(round_one.sentence_match_info)
        self.assertEqual(len(self.ner_calls), 1)
        self.assertEqual(self.splitter.call_count, 1)
        round_one.raw_retrieval_by_query[("Paris", 8)] = ["old retrieval"]
        round_one.adapted_documents_by_query[("Paris", 8)] = (self.document,)

        round_two = persistent.new_round_cache()
        self.assertEqual(round_two.raw_retrieval_by_query, {})
        self.assertEqual(round_two.adapted_documents_by_query, {})
        current_document = replace(self.document, retrieval_score=0.95, retrieval_rank=3)
        second = self.extract(current_document, round_two)
        self.assertEqual(len(self.ner_calls), 1)
        self.assertEqual(self.splitter.call_count, 1)
        self.assertTrue(all(edge.retrieval_score == 0.95 and edge.retrieval_rank == 3 for edge in second[1]))
        uncached = self.extract(current_document, None)
        self.assertEqual(second, uncached)

    def test_content_title_model_and_ner_mode_changes_miss_cached_results(self):
        persistent = DocumentPreprocessingCache()
        documents = [
            self.document,
            replace(self.document, text="Paris is located in Germany."),
            replace(self.document, title="France"),
        ]
        for document in documents:
            round_cache = persistent.new_round_cache()
            get_document_sentences_many([document], "model-a", round_cache)
            get_typed_entities_for_sentence_rows(
                [(document, 0, document.text)], "model-a", True, round_cache
            )
        self.assertEqual(self.splitter.call_count, 3)
        self.assertEqual(len(self.ner_calls), 3)

        round_cache = persistent.new_round_cache()
        get_document_sentences_many([self.document], "model-b", round_cache)
        get_typed_entities_for_sentence_rows(
            [(self.document, 0, self.document.text)], "model-b", True, round_cache
        )
        self.assertEqual(self.splitter.call_count, 4)
        self.assertEqual(len(self.ner_calls), 4)
        regex_entities = get_typed_entities_for_sentence_rows(
            [(self.document, 0, self.document.text)], "model-a", False, round_cache
        )
        self.assertTrue(all(entity.source != "spacy" for entity in regex_entities[0]))
        self.assertEqual(len(round_cache.sentence_entities), 5)

    def test_namespace_change_invalidates_all_preprocessing_but_not_existing_round_retrieval(self):
        persistent = DocumentPreprocessingCache(namespace="spacy-model-v1/config-a")
        round_cache = persistent.new_round_cache()
        self.extract(self.document, round_cache)
        round_cache.raw_retrieval_by_query[("Paris", 8)] = ["retrieval"]
        persistent.namespace = "spacy-model-v1/config-a"
        self.assertTrue(persistent.sentence_entities)
        persistent.namespace = "spacy-model-v2/config-a"
        self.assertEqual(persistent.stats(), {
            "document_entries": 0, "entity_entries": 0, "sentence_info_entries": 0, "evictions": 0,
        })
        self.assertEqual(round_cache.raw_retrieval_by_query[("Paris", 8)], ["retrieval"])
        self.extract(self.document, persistent.new_round_cache())
        self.assertEqual(len(self.ner_calls), 2)

    def test_lru_eviction_recomputes_same_output_and_respects_all_capacity_limits(self):
        persistent = DocumentPreprocessingCache(max_documents=2, max_sentences=2)
        docs = [replace(self.document, source_doc_id=f"doc-{i}", chunk_id=f"chunk-{i}") for i in range(3)]
        original = self.extract(docs[0], persistent.new_round_cache())
        self.extract(docs[1], persistent.new_round_cache())
        self.extract(docs[0], persistent.new_round_cache())  # refresh first, evict second next
        self.extract(docs[2], persistent.new_round_cache())
        self.assertEqual(len(self.ner_calls), 3)
        self.assertEqual(self.extract(docs[0], persistent.new_round_cache()), original)
        self.assertEqual(len(self.ner_calls), 3)
        self.extract(docs[1], persistent.new_round_cache())
        self.assertEqual(len(self.ner_calls), 4)
        stats = persistent.stats()
        self.assertEqual(stats["document_entries"], 2)
        self.assertEqual(stats["entity_entries"], 2)
        self.assertEqual(stats["sentence_info_entries"], 2)
        self.assertGreaterEqual(stats["evictions"], 6)

    def test_returned_lists_cannot_mutate_cached_preprocessing(self):
        persistent = DocumentPreprocessingCache()
        first_cache = persistent.new_round_cache()
        sentences = get_document_sentences_many([self.document], "model-a", first_cache)
        entities = get_typed_entities_for_sentence_rows(
            [(self.document, 0, self.document.text)], "model-a", True, first_cache
        )
        expected_entities = list(entities[0])
        sentences[0].clear()
        entities[0].clear()
        second_cache = persistent.new_round_cache()
        self.assertEqual(
            get_document_sentences_many([self.document], "model-a", second_cache), [[self.document.text]]
        )
        self.assertEqual(get_typed_entities_for_sentence_rows(
            [(self.document, 0, self.document.text)], "model-a", True, second_cache
        ), [expected_entities])

    def test_cached_and_uncached_paths_do_not_consume_global_random_state(self):
        state = random.getstate()
        persistent = DocumentPreprocessingCache()
        self.extract(self.document, persistent.new_round_cache())
        self.extract(self.document, persistent.new_round_cache())
        self.assertEqual(random.getstate(), state)

    def test_zero_capacity_disables_storage_and_negative_capacity_is_rejected(self):
        persistent = DocumentPreprocessingCache(max_documents=0, max_sentences=0)
        first = self.extract(self.document, persistent.new_round_cache())
        second = self.extract(self.document, persistent.new_round_cache())
        self.assertEqual(first, second)
        self.assertEqual(len(self.ner_calls), 2)
        self.assertEqual(persistent.stats()["document_entries"], 0)
        self.assertEqual(persistent.stats()["entity_entries"], 0)
        self.assertEqual(persistent.stats()["sentence_info_entries"], 0)
        for kwargs in ({"max_documents": -1}, {"max_sentences": -1}):
            with self.assertRaises(ValueError):
                DocumentPreprocessingCache(**kwargs)


class SentenceSplittingFallbackCacheTests(unittest.TestCase):
    def setUp(self):
        self.document = RetrievedDocument(
            "doc-1", "chunk-1", "Paris", "Mr. Smith visited Paris.", 0.8, 1
        )
        self.bad_document = replace(
            self.document, source_doc_id="bad-doc", text="Fail this batch."
        )
        self.calls = []
        self.empty_sentences = False

        def pipe(texts, batch_size):
            texts = list(texts)
            self.calls.append(texts)
            for text in texts:
                if text == self.bad_document.text:
                    raise ValueError("temporary batch parsing failure")
                yield SimpleNamespace(sents=(
                    [] if self.empty_sentences else [SimpleNamespace(text=text)]
                ))

        self.nlp = SimpleNamespace(pipe=pipe)
        splitter_patch = patch(
            "utils.multihop_proposer.get_spacy_sentencizer", return_value=self.nlp
        )
        self.splitter = splitter_patch.start()
        self.addCleanup(splitter_patch.stop)
        self.persistent = DocumentPreprocessingCache()

    def split(self, documents, cache):
        return get_document_sentences_many(documents, "test-model", cache)

    def assert_next_round_recovers(self):
        self.assertEqual(len(self.persistent.document_sentences), 0)
        expected = [[self.document.text]]
        recovered = self.split([self.document], self.persistent.new_round_cache())
        self.assertEqual(recovered, expected)
        self.assertEqual(len(self.persistent.document_sentences), 1)
        call_count = len(self.calls)
        self.assertEqual(self.split([self.document], self.persistent.new_round_cache()), expected)
        self.assertEqual(len(self.calls), call_count)
        self.assertEqual(recovered, self.split([self.document], None))

    def test_batch_failure_fallback_stays_in_current_round_and_recovers_next_round(self):
        round_cache = self.persistent.new_round_cache()
        # The first document parses successfully before a later document raises.
        # Preserve the original whole-batch fallback for this round only.
        fallback = self.split([self.document, self.bad_document], round_cache)
        self.assertEqual(fallback[0], ["Mr.", "Smith visited Paris."])
        self.assertEqual(len(self.calls), 1)
        fallback[0].clear()
        self.assertEqual(
            self.split([self.document], round_cache), [["Mr.", "Smith visited Paris."]]
        )
        self.assertEqual(len(self.calls), 1)
        self.assert_next_round_recovers()

    def test_empty_spacy_result_fallback_is_retried_next_round(self):
        self.empty_sentences = True
        fallback = self.split([self.document], self.persistent.new_round_cache())
        self.assertEqual(fallback, [["Mr.", "Smith visited Paris."]])
        self.empty_sentences = False
        self.assert_next_round_recovers()

    def test_unavailable_sentencizer_fallback_is_retried_next_round(self):
        self.splitter.return_value = None
        fallback = self.split([self.document], self.persistent.new_round_cache())
        self.assertEqual(fallback, [["Mr.", "Smith visited Paris."]])
        self.splitter.return_value = self.nlp
        self.assert_next_round_recovers()

    def test_successful_results_are_shared_when_another_document_needs_fallback(self):
        other = replace(self.document, source_doc_id="other-doc", text="Paris is in France.")

        def pipe(texts, batch_size):
            texts = list(texts)
            self.calls.append(texts)
            return [SimpleNamespace(sents=(
                [] if text == self.document.text else [SimpleNamespace(text=text)]
            )) for text in texts]

        self.nlp.pipe = pipe
        self.split([self.document, other], self.persistent.new_round_cache())
        self.assertEqual(len(self.persistent.document_sentences), 1)
        self.nlp.pipe = lambda texts, batch_size: [
            SimpleNamespace(sents=[SimpleNamespace(text=text)]) for text in texts
        ]
        self.assertEqual(
            self.split([other, self.document], self.persistent.new_round_cache()),
            [[other.text], [self.document.text]],
        )
        self.assertEqual(len(self.persistent.document_sentences), 2)


if __name__ == "__main__":
    unittest.main()
