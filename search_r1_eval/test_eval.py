"""CPU behavioral tests. These do not claim a GPU/vLLM benchmark has run."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

if __package__:
    from . import core, evaluate
else:
    import core
    import evaluate


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(t) for t in ids if t > 1)


class ScriptedBackend:
    def __init__(self, turns):
        self.turns = iter(turns)
        self.prompts = []

    def generate(self, prompts):
        self.prompts.append([list(p) for p in prompts])
        responses = next(self.turns)
        if len(responses) != len(prompts):
            raise AssertionError("Unexpected active batch size")
        return [{"token_ids": Tokenizer().encode(text), "finish_reason": "stop"} for text in responses]


class FakeRetriever:
    def __init__(self, *args, text="Paris\nParis is the capital of France."):
        self.queries = []
        self.text = text
        self.closed = False

    def search(self, queries):
        self.queries.extend(queries)
        return [[{"document": {"id": "doc-1", "contents": self.text}, "score": 0.9}] for _ in queries]

    def close(self):
        self.closed = True


def example(index=0, source="nq", aliases=None):
    return core.normalize_row({
        "question": "What is the capital of France", "golden_answers": aliases or ["Paris"],
        "data_source": source,
    }, Path("fixture.jsonl"), index, 0, "search-r1")


class SemanticsTests(unittest.TestCase):
    def test_normalized_aliases_and_two_answer_blocks(self):
        prefix = core.search_r1_prompt("Where")
        self.assertEqual(core.official_em(prefix + "<answer>The PARIS.</answer>", ["London", "Paris"]), 1)
        self.assertEqual(core.official_em("<answer>Paris</answer>", ["Paris"]), 0)
        # The actual upstream prefix has two complete blocks: "and" and Beijing.
        # Keep its example-contamination behavior visible instead of fixing it.
        self.assertEqual(core.official_em(prefix, ["Beijing"]), 1)
        self.assertEqual(core.official_em("Example: <answer>Beijing</answer>", ["Beijing"]), 0)
        self.assertEqual(core.official_em(prefix + "Paris", ["Paris"]), 0)

    def test_self_generated_information_is_not_penalized(self):
        backend = ScriptedBackend([["<information>invented</information><answer>Paris</answer>"]])
        row = core.run_batch([example()], Tokenizer(), backend, FakeRetriever(), core.EvalConfig())[0]
        self.assertEqual(row["score"], 1)
        self.assertTrue(row["self_generated_information"])

    def test_prompt_example_contamination_is_reported(self):
        row = core.run_batch([example(aliases=["Beijing"])], Tokenizer(),
            ScriptedBackend([["I cannot answer."]]), FakeRetriever(), core.EvalConfig(max_turns=0))[0]
        self.assertEqual(row["score"], 1)
        self.assertFalse(row["generated_answer_present"])
        self.assertEqual(core.summarize([row])["overall"]["positive_score_without_generated_answer_count"], 1)

    def test_active_batch_alignment_and_observation_format(self):
        backend = ScriptedBackend([
            ["<answer>Paris</answer>", "<think>Need evidence.</think><search>capital of France</search>discarded"],
            ["<answer>Paris</answer>discarded"],
        ])
        retriever = FakeRetriever()
        rows = core.run_batch([example(0), example(1)], Tokenizer(), backend, retriever, core.EvalConfig())
        self.assertEqual([r["score"] for r in rows], [1, 1])
        self.assertEqual([r["search_count"] for r in rows], [0, 1])
        self.assertEqual([len(p) for p in backend.prompts], [2, 1])
        self.assertEqual(retriever.queries, ["capital of France"])
        self.assertIn("<information>Doc 1(Title: Paris) Paris is the capital of France.</information>", rows[1]["full_response"])
        self.assertNotIn("discarded", rows[1]["response"])

    def test_final_search_is_not_executed(self):
        retriever = FakeRetriever()
        backend = ScriptedBackend([["<search>first</search>"], ["<search>second</search>"]])
        row = core.run_batch([example()], Tokenizer(), backend, retriever, core.EvalConfig(max_turns=1))[0]
        self.assertEqual(retriever.queries, ["first"])
        self.assertEqual(row["search_count"], 1)
        self.assertEqual(row["stop_reason"], "search_budget_exhausted")
        self.assertEqual(row["score"], 0)
        self.assertEqual(len(row["steps"]), 2)

    def test_invalid_action_feedback_then_recovery(self):
        backend = ScriptedBackend([["I need another try."], ["<answer>Paris</answer>"]])
        row = core.run_batch([example()], Tokenizer(), backend, FakeRetriever(), core.EvalConfig())[0]
        self.assertEqual(row["score"], 1)
        self.assertIn(core.INVALID_ACTION, row["response"])

    def test_observation_is_hard_cut_without_tag_repair(self):
        backend = ScriptedBackend([["<search>q</search>"], ["<answer>Paris</answer>"]])
        row = core.run_batch([example()], Tokenizer(), backend, FakeRetriever(text="Title\n" + "x" * 300),
                             core.EvalConfig(max_obs_length=80))[0]
        first = row["steps"][0]
        self.assertTrue(first["observation_truncated"])
        self.assertEqual(len(first["observation_token_ids"]), 80)
        self.assertNotIn("</information>", first["observation"])

    def test_length_budget_can_hide_correct_final_answer(self):
        suffix = "</think><search>q</search>"
        search = "<think>" + "r" * (450 - len("<think>") - len(suffix)) + suffix
        turns = [[search], [search], [search], ["." * 330 + "<answer>Paris</answer>"]]
        results = []
        for obs_length in [500, 800]:
            results.append(core.run_batch([example()], Tokenizer(), ScriptedBackend(turns),
                FakeRetriever(text="Title\n" + "x" * 1500), core.EvalConfig(max_turns=3, max_obs_length=obs_length))[0])
        self.assertEqual([r["response_tokens"] for r in results], [3202, 4102])
        self.assertEqual([r["score"] for r in results], [1, 0])
        self.assertEqual(results[1]["full_trace_score"], 1)
        self.assertTrue(results[1]["correct_answer_lost_to_truncation"])
        self.assertEqual(results[1]["scored_response_tokens"], 4096)

    def test_initial_generation_uses_full_prompt_scoring_uses_suffix(self):
        backend = ScriptedBackend([["<answer>Paris</answer>"]])
        row = core.run_batch([example()], Tokenizer(), backend, FakeRetriever(),
                             core.EvalConfig(max_start_length=20))[0]
        self.assertGreater(len(backend.prompts[0][0]), 20)
        self.assertEqual(len(row["scoring_prompt_token_ids"]), 20)
        self.assertFalse(row["prompt_has_answer_example"])
        self.assertEqual(row["score"], 0)

    def test_search_closing_priority_and_first_action(self):
        text = "<answer>Paris</answer><search>query</search>tail"
        processed = core.postprocess_response(text)
        self.assertEqual(processed, text[:-4])
        self.assertEqual(core.parse_action(processed), ("answer", "Paris"))

    def test_overlong_prompt_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No silent input truncation"):
            core.run_batch([example()], Tokenizer(), ScriptedBackend([]), FakeRetriever(),
                           core.EvalConfig(max_prompt_length=30, max_start_length=20))

    def test_macro_and_micro_are_separate(self):
        rows = core.run_batch([example(0), example(1), example(2, "bamboogle")], Tokenizer(),
            ScriptedBackend([["<answer>Paris</answer>", "<answer>Paris</answer>", "<answer>London</answer>"]]),
            FakeRetriever(), core.EvalConfig())
        metrics = core.summarize(rows)
        self.assertEqual(metrics["overall"]["em"], 2 / 3)
        self.assertEqual(metrics["macro_em"], 0.5)

    def test_original_prompt_can_be_preserved_or_rebuilt(self):
        row = {"prompt": [{"role": "user", "content": "Custom instruction. Question: Where is Paris?"}],
               "reward_model": {"ground_truth": {"target": ["France"]}}}
        rebuilt = core.normalize_row(row, Path("x.parquet"), 0, 0, "search-r1")
        original = core.normalize_row(row, Path("x.parquet"), 0, 0, "dataset")
        self.assertEqual(rebuilt.messages[0]["content"], core.search_r1_prompt("Where is Paris?"))
        self.assertEqual(original.messages, row["prompt"])


class EntryPointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="search-r1-eval-test-")
        self.root = Path(self.temp.name)
        self.data = self.root / "data.jsonl"
        self.data.write_text("\n".join(json.dumps({
            "question": "capital of France", "golden_answers": ["Paris"], "data_source": "nq",
        }) for _ in range(3)), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def args(self, *more):
        return evaluate.parser().parse_args([
            "--model", "/placeholder/model", "--data", str(self.data),
            "--output-dir", str(self.root / "results"), *more,
        ])

    def test_default_keeps_tail_and_drop_last_is_explicit(self):
        _, rows, manifest = evaluate.prepare(self.args("--batch-size", "2"))
        self.assertEqual(len(rows), 3)
        self.assertEqual(manifest["dropped_count"], 0)
        _, rows, manifest = evaluate.prepare(self.args("--batch-size", "2", "--drop-last"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(manifest["dropped_sample_ids"], ["0:2"])
        with self.assertRaisesRegex(ValueError, "No samples remain"):
            evaluate.prepare(self.args("--drop-last"))

    def test_dry_run_never_loads_model_or_contacts_retriever(self):
        fail = lambda *args: self.fail("Dry run called runtime dependency")
        with contextlib.redirect_stdout(io.StringIO()):
            manifest = evaluate.run(self.args("--dry-run"), backend_factory=fail,
                                    tokenizer_factory=fail, retriever_factory=fail)
        self.assertEqual(manifest["evaluated_count"], 3)
        self.assertFalse((self.root / "results").exists())

    def test_full_mock_evaluation_writes_metrics_and_complete_traces(self):
        backend = ScriptedBackend([["<answer>Paris</answer>"] * 2, ["<answer>Paris</answer>"]])
        retriever = FakeRetriever()
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = evaluate.run(self.args("--batch-size", "2"),
                backend_factory=lambda *_: backend, tokenizer_factory=lambda _: Tokenizer(),
                retriever_factory=lambda *_: retriever)
        self.assertEqual(metrics["overall"]["em"], 1)
        self.assertTrue(retriever.closed)
        manifest = json.loads((self.root / "results/manifest.json").read_text())
        self.assertEqual(manifest["status"], "completed")
        rows = [json.loads(line) for line in (self.root / "results/predictions.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(rows[0]["steps"]), 1)

    def test_retrieval_failure_is_not_scored_as_wrong_answer(self):
        class Broken(FakeRetriever):
            def search(self, queries):
                raise TimeoutError("unavailable")
        with self.assertRaises(TimeoutError):
            evaluate.run(self.args(), backend_factory=lambda *_: self.fail("Model was loaded"), retriever_factory=Broken)
        manifest = json.loads((self.root / "results/manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["completed_count"], 0)
        self.assertFalse((self.root / "results/metrics.json").exists())

    def test_existing_output_is_never_overwritten(self):
        (self.root / "results").mkdir()
        marker = self.root / "results/keep.txt"
        marker.write_text("keep")
        with self.assertRaises(FileExistsError):
            evaluate.run(self.args())
        self.assertEqual(marker.read_text(), "keep")

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "pyarrow not installed")
    def test_existing_ags_parquet_schema(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        path = self.root / "test.parquet"
        pq.write_table(pa.Table.from_pylist([{
            "data_source": "bamboogle",
            "prompt": [{"role": "user", "content": "Instructions. Question: capital of France?"}],
            "reward_model": {"ground_truth": {"target": ["Paris"]}},
        }]), path)
        rows = core.load_examples([str(path)])
        self.assertEqual(rows[0].golden_answers, ["Paris"])
        self.assertEqual(rows[0].data_source, "bamboogle")

    def test_copied_folder_runs_without_ags_or_verl(self):
        standalone = self.root / "copied-evaluator"
        shutil.copytree(Path(__file__).parent, standalone, ignore=shutil.ignore_patterns("__pycache__", "outputs"))
        result = subprocess.run([sys.executable, str(standalone / "evaluate.py"),
            "--model", "not-loaded", "--data", str(self.data), "--dry-run"],
            cwd=self.root, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["evaluated_count"], 3)

    def test_vllm_receives_explicit_sampling_and_token_ids(self):
        captured = {}
        class FakeLLM:
            def __init__(self, **kwargs):
                captured["engine"] = kwargs
            def generate(self, prompts, **kwargs):
                captured["prompts"] = prompts
                return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[10, 20], finish_reason="stop")])]
        def sampling(**kwargs):
            captured["sampling"] = kwargs
            return kwargs
        with patch.dict(sys.modules, {"vllm": types.SimpleNamespace(LLM=FakeLLM, SamplingParams=sampling)}):
            backend = evaluate.VLLMBackend(self.args(), core.EvalConfig())
            output = backend.generate([[30, 40]])
        self.assertEqual(captured["engine"]["generation_config"], "vllm")
        self.assertEqual(captured["engine"]["tokenizer"], "/placeholder/model")
        self.assertEqual(captured["sampling"]["temperature"], 1)
        self.assertEqual(captured["sampling"]["top_p"], 0.95)
        self.assertEqual(captured["sampling"]["n"], 1)
        self.assertEqual(captured["prompts"], [{"prompt_token_ids": [30, 40]}])
        self.assertEqual(output[0]["token_ids"], [10, 20])
        with patch.dict(sys.modules, {"vllm": types.SimpleNamespace(LLM=FakeLLM, SamplingParams=sampling)}):
            evaluate.VLLMBackend(self.args("--temperature", "0"), core.EvalConfig())
        self.assertEqual(captured["sampling"]["temperature"], 0)
        self.assertEqual(captured["sampling"]["top_p"], 1)


@unittest.skipUnless(importlib.util.find_spec("requests"), "requests not installed")
class HTTPContractTests(unittest.TestCase):
    def test_real_http_schema_and_failure_handling(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        captured = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                captured.append(payload)
                data = ({"bad": []} if payload["queries"] == ["bad"] else
                        {"result": [[{"document": {"contents": "Title\nBody"}, "score": 1}] for _ in payload["queries"]]})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = core.HTTPRetriever(f"http://127.0.0.1:{server.server_port}/retrieve", retries=0)
        try:
            self.assertEqual(len(client.search(["q1", "q2"])), 2)
            self.assertEqual(captured[0], {"queries": ["q1", "q2"], "topk": 3, "return_scores": True})
            with self.assertRaises(ValueError):
                client.search(["bad"])
        finally:
            client.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
