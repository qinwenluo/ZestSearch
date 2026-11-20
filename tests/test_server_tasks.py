"""CPU regressions for launch isolation, evaluation failures and judgment accounting."""

import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from server_tasks.question_quality import MODEL_NAMES, evaluate, evidence_documents, judge_row, quality_pass, summarize, validate_blind, validate_judgment
from server_tasks.judge_runtime import owned_process

ROOT = Path(__file__).resolve().parents[1]


def stub_sudo(directory):
    directory.mkdir()
    command = directory / "sudo"
    command.write_text("#!/bin/bash\nexit 0\n")
    command.chmod(0o755)
    return str(directory) + os.pathsep + os.environ["PATH"]


class LauncherTests(unittest.TestCase):
    def dry_run(self, script, *args, extra_env=None):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "absent"
            process_env = {**os.environ, "OUTPUT_ROOT": str(output), "DRY_RUN": "true",
                           "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "PORT_OFFSET": "0"}
            process_env.update(extra_env or {})
            completed = subprocess.run(["bash", script, *args], cwd=ROOT,
                                       env=process_env, capture_output=True, text=True)
            self.assertFalse(output.exists())
            return completed

    def test_three_solver_models_share_file_and_have_distinct_ports(self):
        result = self.dry_run("val_only/eval_7b_reward_ablation_models.sh", "/fixed/test.parquet")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count(" /fixed/test.parquet"), 4)  # header plus 3 commands
        for name in ("ago-qwen2.5-7b-1-acc", "ago-qwen2.5-7b-solver-tool-reward0.2", "ago-qwen2.5-7b-solver-tool-reward0.5"):
            self.assertIn("/" + name + "/model", result.stdout)
        for port in (28657, 28927, 29153, 28669, 28939, 29167):
            self.assertIn(str(port), result.stdout)

    def test_generation_keeps_exact_checkpoint_and_owned_ray(self):
        result = self.dry_run("proposer_generation_test/generate_two_models_qa.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("/nfs/dataset-ofs-llm-ssd/user/luoqinwen/models/proposer_7B", result.stdout)
        self.assertEqual(result.stdout.count("proposer_actor_rollout_ref.model.path="), 1)
        self.assertNotIn("solver_actor_merged_hf", result.stdout)
        self.assertEqual(MODEL_NAMES, ("proposer_7B",))
        self.assertIn("server_tasks.ray_entry", result.stdout)
        self.assertIn("reference_seed=42", result.stdout)
        for port in (29411, 29423, 29437):
            self.assertIn(str(port), result.stdout)

    def test_no_argument_quality_pipeline_passes_same_output_and_stops_on_generation_failure(self):
        for failure in (False, True):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "proposer_generation_test").mkdir()
                (root / "server_tasks").mkdir()
                entry = root / "proposer_generation_test/generate_and_judge_two_models.sh"
                shutil.copy2(ROOT / "proposer_generation_test/generate_and_judge_two_models.sh", entry)
                (entry.parent / "generate_two_models_qa.sh").write_text(
                    'printf "generate:%s\\n" "$OUTPUT_ROOT" >> "$TEST_TRACE"\n' + ('exit 5\n' if failure else 'exit 0\n'))
                (root / "server_tasks/judge_final_questions.sh").write_text(
                    'printf "judge:%s\\n" "$1" >> "$TEST_TRACE"\n')
                output = root / "qa"
                trace = root / "trace"
                result = subprocess.run(["bash", str(entry)], cwd="/tmp", capture_output=True, text=True,
                    env={**os.environ, "OUTPUT_ROOT": str(output), "TEST_TRACE": str(trace),
                         "PATH": stub_sudo(root / "bin"),
                         "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"})
                self.assertEqual(result.returncode, 5 if failure else 0, result.stderr)
                expected = [f"generate:{output}"] + ([] if failure else [f"judge:{output}"])
                self.assertEqual(trace.read_text().splitlines(), expected)

    def test_cross_family_separate_tokenizers_and_audit(self):
        result = self.dry_run("scripts/llama3-8b-to-qwen25-7b-base.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("proposer_actor_rollout_ref.model.tokenizer_path=/nfs/ofs-llm-ssd/models/opensource/Meta-Llama-3-8B-Instruct", result.stdout)
        self.assertIn("solver_actor_rollout_ref.model.tokenizer_path=/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B", result.stdout)
        self.assertIn("trainer.solver_audit.save_freq=1", result.stdout)
        self.assertIn("proposer_actor_rollout_ref.rollout.prompt_length=7168", result.stdout)
        self.assertNotIn("context_mode=answer_retrieval", result.stdout)
        invalid = self.dry_run("scripts/llama3-8b-to-qwen25-7b-base.sh", extra_env={"CUDA_VISIBLE_DEVICES": "0,1,2"})
        self.assertNotEqual(invalid.returncode, 0)

    def test_empty_evaluation_is_a_failure_and_raw_scores_are_retained(self):
        for log, expected in (("no scores", 2), ("step:0 - val/test_score/nq:0.7 - val/raw_correctness/nq:0.9 - val/search_rate/nq:0.5", 0)):
            with self.subTest(log=log), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary)
                validator = path / "validate.sh"
                validator.write_text("#!/bin/bash\nprintf '%s\\n' '" + log + "'\n")
                process_env = {**os.environ, "VALIDATE_SCRIPT": str(validator), "OUTPUT_ROOT": str(path / "out"),
                               "LOCAL_OUTPUT_ROOT": str(path / "local"), "MODEL_NAME": "test",
                               "PATH": stub_sudo(path / "bin")}
                result = subprocess.run(["bash", "val_only/eval_one_model_solver_only.sh", "/fake/model", "/fake/data.parquet"],
                                        cwd=ROOT, env=process_env, capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                tsv = (path / "out/test/test.tsv").read_text().splitlines()
                row = dict(zip(tsv[0].split("\t"), tsv[1].split("\t")))
                self.assertEqual(row["status"], "failed" if expected else "success")
                if not expected:
                    self.assertEqual(row["raw_correctness_nq"], "0.9")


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
        summaries = {"m": {"reference_count": 10, "conditions": {"path_guided": {"valid_question_count": 1}}}}
        summary = summarize([result], summaries)["models"]["m"]["path_guided"]
        self.assertIsNone(summary["quality_rate_among_known_judgments"])
        self.assertEqual(summary["quality_pass_counts"], {"true": 0, "false": 0, "unknown": 1})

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
            with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"JUDGE_RETRIES": "1", "START_JUDGE": "false"}):
                root = Path(temporary)
                name = MODEL_NAMES[0]
                rows = [dict(self.row(), id=f"{name}:{index}", model_name=name, reference_id=f"ref-{index}") for index in range(2)]
                rows[1]["question"] = "unavailable service"
                (root / f"{name}.qa_pairs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
                (root / name).mkdir()
                (root / name / "summary.json").write_text(json.dumps({"reference_count": 2, "conditions": {"path_guided": {"valid_question_count": 2}}}))
                output = root / "quality"
                output.mkdir()
                with self.assertRaisesRegex(RuntimeError, "1 QA judgments failed"):
                    evaluate(root, output, f"http://127.0.0.1:{server.server_port}/v1", "test-judge")
                records = [json.loads(line) for line in (output / "judgments.jsonl").read_text().splitlines()]
                self.assertEqual([row["quality_pass"] for row in records], [True, None])
                manifest = json.loads((output / "manifest.json").read_text())
                self.assertEqual(manifest["status"], "complete_with_errors")
                self.assertEqual(len(manifest["input_sha256"]), 2)
                summary = json.loads((output / "quality_summary.json").read_text())
                self.assertEqual(summary["models"][name]["path_guided"]["quality_pass_counts"]["unknown"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


class ProcessTests(unittest.TestCase):
    def test_owned_child_is_terminated_on_context_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            with owned_process([sys.executable, "-c", "import time; time.sleep(60)"], Path(temporary) / "child.log") as process:
                self.assertIsNone(process.poll())
            self.assertIsNotNone(process.poll())

    def test_ray_wrapper_propagates_step0_patch_and_shuts_down_on_failure(self):
        from server_tasks import ray_entry
        fake_ray = SimpleNamespace(init=Mock(return_value=SimpleNamespace(address_info={"gcs_address": "local-test"})), shutdown=Mock())
        fake_verl = SimpleNamespace(get_ppo_ray_runtime_env=lambda: {"env_vars": {}})
        argv = list(sys.argv)
        cwd = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"STEP0_RAY_PATCH_EXPECTED": "1", "STEP0_REFERENCE_COUNT": "9"}), patch.dict(sys.modules, {"ray": fake_ray, "verl.trainer.constants_ppo": fake_verl}), patch.object(ray_entry.runpy, "run_module", side_effect=RuntimeError("entry failed")):
                sys.argv = ["ray_entry", "--module", "proposer_step0_paired_experiment.main_step0", "--dashboard-port", "29423", "--run-dir", temporary, "--", "trainer.total_training_steps=1"]
                with self.assertRaisesRegex(RuntimeError, "entry failed"):
                    ray_entry.main()
                kwargs = fake_ray.init.call_args.kwargs
                self.assertEqual(kwargs["address"], "local")
                self.assertEqual(kwargs["dashboard_port"], 29423)
                self.assertEqual(kwargs["runtime_env"]["env_vars"]["STEP0_RAY_PATCH_EXPECTED"], "1")
                self.assertEqual(kwargs["runtime_env"]["env_vars"]["STEP0_REFERENCE_COUNT"], "9")
                self.assertIn("proposer_step0_paired_experiment", kwargs["runtime_env"]["env_vars"]["PYTHONPATH"])
                fake_ray.shutdown.assert_called_once()
                self.assertEqual(sys.argv[-1], "trainer.total_training_steps=1")
        finally:
            sys.argv = argv
            os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
