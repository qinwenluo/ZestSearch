"""Check the dense retriever's corpus lookups against individual FAISS hits."""

import importlib.util
import unittest
from unittest.mock import Mock


@unittest.skipUnless(importlib.util.find_spec("faiss"), "requires the retriever environment")
class RetrieverRowTests(unittest.TestCase):
    def test_query_order_scores_and_repeated_hits(self):
        import faiss
        import numpy as np
        from datasets import Dataset
        from tools.search.retrieval_server import DenseRetriever, load_docs

        self.addCleanup(faiss.omp_set_num_threads, faiss.omp_get_max_threads())
        faiss.omp_set_num_threads(1)
        vectors = np.array([[1, 0], [0, 1], [-1, -1]], dtype=np.float32)
        index = faiss.IndexFlatIP(2)
        index.add(vectors)
        corpus = Dataset.from_dict({"id": ["a", "b", "c"], "contents": ["A", "B", "C"]})
        retriever = DenseRetriever.__new__(DenseRetriever)
        retriever.index = index
        retriever.corpus = corpus
        retriever.topk = 2
        retriever.batch_size = 2
        retriever.encoder = Mock()
        retriever.encoder.encode.side_effect = lambda queries: vectors[[int(q) for q in queries]]

        queries = ["1", "0", "1"]
        scores, indices = index.search(vectors[[1, 0, 1]], 2)
        expected = [[corpus[int(idx)] for idx in hits] for hits in indices]
        self.assertEqual(retriever.batch_search(queries, return_score=True), (expected, scores.tolist()))
        self.assertEqual(retriever.batch_search(queries), expected)
        self.assertEqual(load_docs(corpus, []), [])
        self.assertEqual(load_docs(corpus, [-1, 0, -1]), [corpus[-1], corpus[0], corpus[-1]])
