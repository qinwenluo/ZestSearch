"""CPU regressions for mandatory spaCy startup and runtime failure handling.

Trainer methods are compiled from source in isolation, as in test_solver_audit,
so these tests do not need the distributed GPU training stack.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from utils.answer_filtration import get_answer_spacy_nlp, ner_answer_filter_reason
from utils.multihop_proposer import (
    MultihopSharedCache,
    RetrievedDocument,
    get_spacy_nlp,
    get_typed_entities_for_sentence_rows,
)
from utils.spacy_runtime import SpacyRuntimeError, get_spacy_ner_nlp


def load_startup_functions():
    source = Path(__file__).resolve().parents[1] / "trainer" / "ago_ray_trainer.py"
    tree = ast.parse(source.read_text())
    check = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "check_spacy_model_loadable")
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AgoRayPPOTrainer")
    record = next(node for node in trainer.body if isinstance(node, ast.FunctionDef) and node.name == "_record_spacy_startup_check")
    isolated = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        check, record,
    ], type_ignores=[])
    namespace = dict(json=json, os=os, time=time, SpacyRuntimeError=SpacyRuntimeError,
                     get_spacy_ner_nlp=get_spacy_ner_nlp)
    exec(compile(ast.fix_missing_locations(isolated), str(source), "exec"), namespace)
    return namespace["check_spacy_model_loadable"], namespace["_record_spacy_startup_check"]


check_startup, record_startup = load_startup_functions()


class SpacyRuntimeTests(unittest.TestCase):
    def setUp(self):
        get_spacy_ner_nlp.cache_clear()
        self.doc = SimpleNamespace(
            ents=[SimpleNamespace(text="Paris", label_="GPE")],
            has_annotation=lambda name: name == "ENT_IOB",
        )
        self.nlp = Mock(pipe_names=["tok2vec", "ner"], return_value=self.doc)
        self.nlp.pipe.return_value = [self.doc]
        self.spacy = SimpleNamespace(__version__="test", load=Mock(return_value=self.nlp))
        self.modules = patch.dict(sys.modules, {"spacy": self.spacy})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.addCleanup(get_spacy_ner_nlp.cache_clear)

    def rows(self):
        document = RetrievedDocument("doc-1", "chunk-1", "", "Paris is in France.", 1.0)
        return [(document, 0, document.text)]

    def trainer(self, directory, enabled=True):
        available, error, version, duration = check_startup("en_core_web_sm") if enabled else (False, "", "", 0.0)
        return SimpleNamespace(
            proposer_use_spacy_configured=enabled,
            proposer_spacy_model="en_core_web_sm",
            proposer_spacy_model_available=available,
            proposer_spacy_model_error=error,
            proposer_spacy_version=version,
            proposer_spacy_model_load_sec=duration,
            load_log_path=directory,
        )

    def test_startup_and_both_consumers_share_the_verified_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            record_startup(self.trainer(directory))
            status = json.loads((Path(directory) / "spacy_startup_check.json").read_text())
        self.assertTrue(status["available"])
        self.assertTrue(status["ner_smoke_test_passed"])
        self.assertIs(get_answer_spacy_nlp("en_core_web_sm"), self.nlp)
        self.assertIs(get_spacy_nlp("en_core_web_sm"), self.nlp)
        self.assertIsNone(ner_answer_filter_reason("Paris"))
        entities = get_typed_entities_for_sentence_rows(self.rows())
        self.assertTrue(any(entity.name == "Paris" and entity.source == "spacy" for entity in entities[0]))
        self.spacy.load.assert_called_once()
        self.assertEqual(self.nlp.pipe.call_count, 2)  # startup smoke test + actual extraction

    def test_missing_package_is_fatal_with_installation_hint(self):
        with patch.dict(sys.modules, {"spacy": None}):
            with self.assertRaisesRegex(SpacyRuntimeError, "python -m pip install spacy"):
                get_spacy_ner_nlp()

    def test_missing_model_cannot_silently_skip_answer_filter_or_entity_ner(self):
        self.spacy.load.side_effect = OSError("model missing")
        with self.assertRaisesRegex(SpacyRuntimeError, "model missing"):
            ner_answer_filter_reason("Paris")
        with self.assertRaisesRegex(SpacyRuntimeError, "model missing"):
            get_typed_entities_for_sentence_rows(self.rows())

    def test_pipeline_without_active_ner_is_rejected(self):
        self.nlp.pipe_names = ["sentencizer"]
        with self.assertRaisesRegex(SpacyRuntimeError, "no active ner"):
            get_spacy_ner_nlp()

    def test_missing_ner_annotations_are_rejected(self):
        self.doc.has_annotation = lambda name: False
        with self.assertRaisesRegex(SpacyRuntimeError, "entity annotations"):
            get_spacy_ner_nlp()

    def test_single_and_batch_smoke_failures_are_rejected(self):
        for component in (self.nlp, self.nlp.pipe):
            with self.subTest(component=component):
                component.side_effect = ValueError("inference broken")
                with self.assertRaisesRegex(SpacyRuntimeError, "inference broken"):
                    get_spacy_ner_nlp()
                component.side_effect = None

    def test_failed_initialization_is_not_cached(self):
        self.spacy.load.side_effect = OSError("temporarily missing")
        with self.assertRaises(SpacyRuntimeError):
            get_spacy_ner_nlp()
        self.spacy.load.side_effect = None
        self.assertIs(get_spacy_ner_nlp(), self.nlp)
        self.assertEqual(self.spacy.load.call_count, 2)

    def test_runtime_batch_failure_aborts_both_cache_paths_without_caching_fallback(self):
        get_spacy_ner_nlp("en_core_web_sm")

        def broken_pipe(*args, **kwargs):
            yield self.doc
            raise ValueError("batch failed after a partial result")

        self.nlp.pipe.side_effect = broken_pipe
        for cache in (None, MultihopSharedCache()):
            with self.subTest(shared_cache=cache is not None):
                with self.assertRaisesRegex(SpacyRuntimeError, "NER inference failed"):
                    get_typed_entities_for_sentence_rows(self.rows(), shared_cache=cache)
                if cache is not None:
                    self.assertEqual(cache.sentence_entities, {})

    def test_failed_startup_writes_failure_and_stops(self):
        self.spacy.load.side_effect = OSError("missing model")
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(directory)
            with self.assertRaisesRegex(SpacyRuntimeError, "startup check failed"):
                record_startup(trainer)
            status = json.loads((Path(directory) / "spacy_startup_check.json").read_text())
        self.assertFalse(status["available"])
        self.assertFalse(status["ner_smoke_test_passed"])
        self.assertIn("missing model", status["error"])

    def test_disabling_spacy_stops_training(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(SpacyRuntimeError, "use_spacy must be true"):
                record_startup(self.trainer(directory, enabled=False))
        self.spacy.load.assert_not_called()

    def test_log_write_failure_cannot_bypass_startup_failure(self):
        self.spacy.load.side_effect = OSError("missing model")
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(str(Path(directory) / "absent"))
            with self.assertRaisesRegex(SpacyRuntimeError, "startup check failed"):
                record_startup(trainer)

    def test_standalone_generation_checks_ner_before_retrieval(self):
        from proposer_generation_test.run_question_generation_test import main

        with self.assertRaisesRegex(SpacyRuntimeError, "must be true"):
            main(["--answers", "Paris", "--use-spacy", "false"])
        self.spacy.load.side_effect = OSError("missing model")
        with self.assertRaisesRegex(SpacyRuntimeError, "missing model"):
            main(["--answers", "Paris"])


if __name__ == "__main__":
    unittest.main()
