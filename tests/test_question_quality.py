"""Evidence-only question judgment against a local HTTP stub."""

import json
import os
from pathlib import Path
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import unittest
from unittest.mock import patch

from tools.judge.question_quality import (
    evaluate, evidence_documents, judge_row, quality_pass, validate_blind, validate_judgment,
)


def verdict(**overrides):
    return dict(well_posed=True, answer_correct=True, answer_unique=True, evidence_entails_answer=True,
                multihop_necessary=False, minimal_required_hops=1, alternative_answers=[], reason="Supported", **overrides)


class JudgmentTests(unittest.TestCase):
    def row(self):
        return {"id": "sample", "model_name": "m", "condition": "path_guided", "reference_id": "ref",
                "question": "What is the capital of France?", "target_answer": "Paris",
                "materials": '<CERTIFIED_MULTIHOP_PATH_JSON>' + json.dumps({
                    "path": {"target": "DO NOT SEND THIS LABEL"},
                    "gold_passages": [{"title": "France", "passage": "Paris is the capital of France."}]
                }) + '</CERTIFIED_MULTIHOP_PATH_JSON>'}

    def test_blind_payload_strips_chain_and_target_labels(self):
        payloads = []
        def fake_chat(url, model, system, payload, validate):
            payloads.append(payload)
            result = {"answer": "Paris", "answerable": True, "supporting_quotes": [{"doc_id": "D1", "quote": "Paris is the capital of France."}]} if len(payloads) == 1 else verdict()
            return validate(result), [{"raw": json.dumps(result)}]
        result = judge_row(self.row(), "http://unused", "judge", fake_chat)
        self.assertTrue(result["quality_pass"])
        self.assertEqual(set(payloads[0]), {"question", "documents"})
        self.assertNotIn("DO NOT SEND THIS LABEL", json.dumps(payloads))

    def test_failures_and_uncertainty_never_count_as_wrong(self):
        result = judge_row(self.row(), "http://unused", "judge", lambda *args: (None, [{"error": "timeout"}]))
        self.assertEqual(result["status"], "judge_error")
        self.assertIsNone(result["quality_pass"])
        value = verdict()
        value["answer_unique"] = None
        self.assertIsNone(quality_pass({"answerable": True}, value))

    def test_fabricated_quotes_and_string_booleans_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_blind({"answer": "Paris", "answerable": True, "supporting_quotes": [{"doc_id": "D1", "quote": "made up"}]}, evidence_documents(self.row()))
        value = verdict()
        value["answer_correct"] = "true"
        with self.assertRaises(ValueError):
            validate_judgment(value)

    def test_http_judge_writes_results_and_retains_transport_failures(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                payload = json.loads(request["messages"][1]["content"])
                if payload["question"] == "unavailable service":
                    self.send_error(503)
                    return
                result = verdict() if "proposed_answer" in payload else {
                    "answer": "Paris", "answerable": True,
                    "supporting_quotes": [{"doc_id": "D1", "quote": "Paris is the capital of France."}]}
                response = json.dumps({"choices": [{"message": {"content": json.dumps(result)}, "finish_reason": "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"JUDGE_RETRIES": "1"}):
                root = Path(temporary)
                rows = [dict(self.row(), id=index) for index in range(2)]
                rows[1]["question"] = "unavailable service"
                source = root / "questions.jsonl"
                source.write_text("".join(json.dumps(row) + "\n" for row in rows))
                output = root / "judgments.jsonl"
                with self.assertRaisesRegex(RuntimeError, "1 QA judgments failed"):
                    evaluate(source, output, f"http://127.0.0.1:{server.server_port}/v1", "test-judge")
                records = [json.loads(line) for line in output.read_text().splitlines()]
                self.assertEqual([row["quality_pass"] for row in records], [True, None])
                self.assertEqual([row["status"] for row in records], ["judged", "judge_error"])
                self.assertIn("error", records[1]["blind_attempts"][0])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
