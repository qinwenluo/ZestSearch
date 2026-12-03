"""CPU regressions of production evaluation batching and retrieval caching.

Extract the owning methods with AST because this host has no verl/GPU runtime.
The tensor reductions, ordering, metrics and session scopes are real code.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import requests
import torch
from omegaconf import OmegaConf, open_dict

ROOT = Path(__file__).resolve().parents[1]


def load_class(relative, class_name, methods, namespace):
    source = ROOT / relative
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls,
    ], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace[class_name]


SearchManager = load_class("llm_agent/generation.py", "LLMGenerationManager", {
    "batch_search", "_batch_search_with_topk", "_passages2string",
}, {"time": time, "requests": requests})


def search_manager(cache_size):
    manager = SearchManager()
    manager.is_validation = True
    manager.config = SimpleNamespace(search_cache_size=cache_size, topk=3,
                                     search_url="http://test/retrieve", search_timeout=30)
    manager._search_cache = OrderedDict()
    manager.search_cache_hits = manager.search_cache_misses = 0
    manager.search_timing_s = 0.0
    calls = []

    def post(url, json, timeout):
        calls.append((url, json))
        result = [[{"document": {"contents": query + "\nbody " + str(json["topk"])}}]
                  for query in json["queries"]]
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"result": result})
    manager.search_session = SimpleNamespace(post=post)
    return manager, calls


class RetrievalCacheTests(unittest.TestCase):
    def test_training_retrieval_preserves_duplicates_without_evaluation_metrics(self):
        manager, calls = search_manager(0)
        manager.is_validation = False
        self.assertEqual(len(manager.batch_search(["a", "a"])), 2)
        self.assertEqual(calls[0][1]["queries"], ["a", "a"])
        self.assertEqual(manager.search_cache_hits, 0)
        self.assertEqual(manager.search_timing_s, 0)

    def test_cached_and_uncached_outputs_match_with_duplicates_and_small_cache(self):
        for size in (1, 2, 10):
            with self.subTest(size=size):
                cached, calls = search_manager(size)
                uncached, _ = search_manager(0)
                for queries in (["a", "b", "a", "c", "b"], ["c", "c", "b"], [], ["z"]):
                    self.assertEqual(cached.batch_search(queries), uncached.batch_search(queries))
                    self.assertLessEqual(len(cached._search_cache), size)
                self.assertEqual(calls[0][1]["queries"], ["a", "b", "c"])
                self.assertGreater(cached.search_cache_hits, 0)
                self.assertGreater(cached.search_timing_s, 0)

    def test_cross_batch_cache_avoids_http_and_key_includes_topk_and_endpoint(self):
        manager, calls = search_manager(10)
        initial = manager.batch_search(["b", "a", "b"])
        self.assertEqual(manager.batch_search(["b", "a", "b"]), initial)
        self.assertEqual(len(calls), 1)
        manager.batch_search("a", topk=5)
        manager.config.search_url = "http://different/retrieve"
        manager.batch_search("a", topk=5)
        self.assertEqual(len(calls), 3)
        self.assertEqual(manager.search_cache_hits, 4)
        self.assertEqual(manager.search_cache_misses, 4)

    def test_lru_eviction_keeps_recent_hits(self):
        manager, calls = search_manager(2)
        manager.batch_search(["a", "b"])
        manager.batch_search(["a"])
        manager.batch_search(["c"])
        manager.batch_search(["a"])
        self.assertEqual(len(calls), 2)
        manager.batch_search(["b"])
        self.assertEqual(len(calls), 3)

    def test_failures_and_malformed_responses_are_never_cached(self):
        for result in (None, [], [[{"missing_document": True}]]):
            with self.subTest(result=result):
                manager, calls = search_manager(10)
                healthy_post = manager.search_session.post
                if result is None:
                    def post(*args, **kwargs):
                        raise TimeoutError("retriever timeout")
                else:
                    def post(*args, **kwargs):
                        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"result": result})
                manager.search_session.post = post
                with self.assertRaises((TimeoutError, ValueError, KeyError)):
                    manager.batch_search(["a"])
                self.assertFalse(manager._search_cache)
                manager.search_session.post = healthy_post
                self.assertEqual(len(manager.batch_search(["a"])), 1)
                self.assertEqual(len(calls), 1)


class Config(dict):
    __getattr__ = dict.__getitem__


class Proto:
    def __init__(self, values):
        self.batch = {k: v for k, v in values.items() if isinstance(v, torch.Tensor)}
        self.non_tensor_batch = {k: v for k, v in values.items() if not isinstance(v, torch.Tensor)}
        self.meta_info = {}

    @classmethod
    def from_single_dict(cls, values):
        return cls(values)

    def pop(self, batch_keys):
        return Proto({key: self.batch.pop(key) for key in batch_keys})

    def union(self, other):
        self.batch.update(other.batch)
        self.non_tensor_batch.update(other.non_tensor_batch)
        self.meta_info.update(other.meta_info)
        return self


@contextmanager
def fake_timer(name, timing, **kwargs):
    yield
    # Fixed batch times catch accidental last-batch-only aggregation.
    timing[name] = {"val_gen": 2.0, "val_score": 3.0, "val_step": 7.0}[name]


Trainer = load_class("eval_model/solver_only_trainer.py", "SolverOnlyValTrainer", {
    "_validate", "_validate_batches",
}, {"time": time, "np": np, "torch": torch, "nullcontext": nullcontext,
    "DataProto": Proto, "marked_timer": fake_timer,
    "pad_dataproto_to_divisor": lambda batch, size: (batch, 0),
    "unpad_dataproto": lambda batch, pad_size: batch})


def evaluator(keep_active=True, do_search=True):
    trainer = Trainer()
    trainer.config = Config(trainer=Config(val_keep_engine_active=keep_active), do_search=do_search)
    trainer.solver_tokenizer = SimpleNamespace(eos_token_id=1, pad_token_id=0)
    events = []
    @contextmanager
    def session():
        events.append("begin")
        try:
            yield
        finally:
            events.append("end")
    trainer.generation_manager = SimpleNamespace(search_cache_hits=0, search_cache_misses=0,
                                                 search_timing_s=0.0, rollout_session=session)
    trainer.val_dataloader = []
    for ids, sources in (([1, 2], ["nq", "hotpotqa"]), ([3], ["nq"])):
        trainer.val_dataloader.append({
            "input_ids": torch.tensor(ids)[:, None],
            "attention_mask": torch.ones(len(ids), 1, dtype=torch.long),
            "position_ids": torch.zeros(len(ids), 1, dtype=torch.long),
            "data_source": np.array(sources),
        })
    def generate(batch):
        events.append("generate")
        n = batch.batch["input_ids"].shape[0]
        result = Proto({"responses": batch.batch["input_ids"].clone(),
                        "search_nums": np.arange(n, dtype=np.float32)})
        return result
    def search_loop(batch, timing, name):
        with fake_timer(name, timing):
            result = generate(batch)
        return result, timing
    trainer.search_loop = search_loop
    trainer.actor_rollout_wg = SimpleNamespace(world_size=1, generate_sequences=generate)
    def reward(batch):
        responses = batch.batch["responses"]
        # Mixed correct/incorrect results with an uneven final batch.
        score = (responses != 2).float()
        batch.non_tensor_batch["raw_correctness_reward"] = score[:, 0].numpy()
        batch.non_tensor_batch["correctness_reward"] = score[:, 0].numpy()
        batch.non_tensor_batch["invalid_information"] = np.zeros(len(score))
        return score
    trainer.val_reward_fn = reward
    return trainer, events


class ValidationPerformanceTests(unittest.TestCase):
    def test_training_and_solver_only_validation_sum_generation_time_across_batches(self):
        trainer, _ = evaluator()
        independent = trainer._validate()
        training_class = load_class("trainer/ago_ray_trainer.py", "AgoRayPPOTrainer", {"_validate"}, {
            "torch": torch, "np": np, "DataProto": Proto, "marked_timer": fake_timer,
        })
        training = training_class._validate(trainer)

        for key in ("val/test_score/nq", "val/test_score/hotpotqa",
                    "val/raw_correctness/nq", "val/protocol_valid_correctness/hotpotqa",
                    "val/invalid_information_rate/nq"):
            self.assertEqual(training[key], independent[key])
        self.assertEqual(training["val_gen_timing_s"], 2.0)
        self.assertEqual(independent["val_gen_timing_s"], 4.0)
        for metrics in (training, independent):
            self.assertEqual(metrics["val_gen_total_timing_s"], 4.0)
            self.assertEqual(metrics["val_num_batches"], 2)

    def test_all_batches_including_tail_have_identical_scores_with_optimization_off(self):
        baseline, _ = evaluator(False)
        expected = baseline._validate()
        optimized, events = evaluator()
        actual = optimized._validate()
        for key in expected:
            if key.startswith(("val/test_score/", "val/raw_correctness/", "val/search_")):
                self.assertEqual(expected[key], actual[key], key)
        self.assertEqual(actual["val/test_score/nq"], 1.0)
        self.assertEqual(actual["val/test_score/hotpotqa"], 0.0)
        self.assertEqual(actual["val_gen_timing_s"], 4.0)
        self.assertEqual(actual["val_score_timing_s"], 6.0)
        self.assertEqual(actual["val_step_timing_s"], 14.0)
        self.assertEqual(actual["val_num_samples"], 3)
        self.assertEqual(actual["val_num_batches"], 2)
        self.assertGreater(actual["val_samples_per_s"], 0)
        self.assertEqual(events, ["begin", "generate", "generate", "end"])

    def test_no_search_generation_is_timed_and_session_is_closed(self):
        trainer, events = evaluator(do_search=False)
        actual = trainer._validate()
        self.assertEqual(actual["val_gen_timing_s"], 4.0)
        self.assertEqual(events, ["begin", "generate", "generate", "end"])

    def test_scoring_failure_also_closes_session(self):
        trainer, events = evaluator()
        def fail(batch):
            raise ValueError("scoring failed")
        trainer.val_reward_fn = fail
        with self.assertRaisesRegex(ValueError, "scoring failed"):
            trainer._validate()
        self.assertEqual(events, ["begin", "generate", "end"])

    def test_empty_dataset_is_explicit_failure_and_closes_session(self):
        trainer, events = evaluator()
        trainer.val_dataloader = []
        with self.assertRaisesRegex(ValueError, "dataset is empty"):
            trainer._validate()
        self.assertEqual(events, ["begin", "end"])


class WorkerInitializationTests(unittest.TestCase):
    def test_rollout_skips_training_components_and_preserves_fsdp2_options(self):
        for is_actor, val_rollout_only in ((False, True), (True, False), (False, False)):
            with self.subTest(is_actor=is_actor, val_rollout_only=val_rollout_only):
                actor_cls = Mock()
                checkpoint_cls = Mock()
                worker_cls = load_class("workers/fsdp_workers.py", "ActorRolloutRefWorker", {"init_model"}, {
                    "__name__": "workers.fsdp_workers", "__package__": "workers",
                    "register": lambda **kwargs: lambda fn: fn,
                    "Dispatch": SimpleNamespace(ONE_TO_ALL=1),
                    "OmegaConf": OmegaConf, "open_dict": open_dict,
                    "import_external_libs": Mock(), "copy_to_local": lambda path, **kwargs: path,
                    "fsdp_version": lambda module: 1, "FlopsCounter": Mock(),
                    "FSDPCheckpointManager": checkpoint_cls,
                })
                worker = worker_cls()
                worker.config = OmegaConf.create({
                    "model": {"path": "/fake/model", "enable_gradient_checkpointing": True},
                    "rollout": {"val_rollout_only": True} if val_rollout_only else {},
                    "actor": {"optim": {"lr": 1e-6}, "checkpoint": {}, "fsdp_config": {
                        "offload_policy": False, "reshard_after_forward": True, "model_dtype": "bf16",
                    }},
                })
                worker._is_actor, worker._is_rollout, worker._is_ref = is_actor, True, False
                worker._is_offload_param = worker._is_offload_optimizer = False
                worker._get_actor_tokenizer_path = lambda path, **kwargs: path
                worker._build_model_optimizer = Mock(return_value=(
                    SimpleNamespace(_fsdp_wrapped_module=object()), None, None, object(),
                ))
                worker._build_rollout = Mock(return_value=(object(), object()))
                worker.processor = None
                worker.tokenizer = object()
                with patch.dict(sys.modules, {"workers.dp_actor": SimpleNamespace(DataParallelPPOActor=actor_cls)}):
                    worker.init_model()
                arguments = worker._build_model_optimizer.call_args.kwargs
                self.assertEqual(arguments["enable_gradient_checkpointing"], not val_rollout_only)
                expected_fsdp = worker.config.actor.fsdp_config if is_actor or val_rollout_only else {}
                self.assertEqual(arguments["fsdp_config"], expected_fsdp)
                self.assertEqual(arguments["optim_config"], worker.config.actor.optim if is_actor else None)
                self.assertEqual(actor_cls.call_count, int(is_actor))
                worker._build_rollout.assert_called_once()
                if not is_actor:
                    self.assertIsNone(checkpoint_cls.call_args.kwargs["optimizer"])


class LauncherPerformanceTests(unittest.TestCase):
    def test_four_gpu_profiles_forward_settings_and_dataset_without_launching_on_dry_run(self):
        for profile, overrides, expected in (
            ('baseline', {}, ('4', '128')),
            ('throughput', {}, ('2', '256')),
            ('gpu', {}, ('2', '256')),
            ('gpu', {'ROLLOUT_ENFORCE_EAGER': 'true', 'VAL_STOP_AT_SEARCH': 'false'}, ('2', '256')),
            ('throughput', {'TENSOR_MODEL_PARALLEL_SIZE': '4', 'VAL_BATCH_SIZE': '64'}, ('4', '64')),
        ):
            with self.subTest(profile=profile, overrides=overrides), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                target = root / 'eval model.sh'
                target.write_text('#!/bin/bash\nprintf "%s\\n" "$TENSOR_MODEL_PARALLEL_SIZE" "$VAL_BATCH_SIZE" "$TRAINER_N_GPUS_PER_NODE" "$1" "$MODEL_NAME" "$ROLLOUT_ENFORCE_EAGER" "$VAL_STOP_AT_SEARCH" "$VLLM_USE_V1" "$VLLM_ATTENTION_BACKEND" > "$PROFILE_CAPTURE"\n')
                capture = root / 'captured'
                env = {key: value for key, value in os.environ.items()
                       if key not in {'TENSOR_MODEL_PARALLEL_SIZE', 'VAL_BATCH_SIZE', 'MODEL_NAME',
                                      'ROLLOUT_ENFORCE_EAGER', 'VAL_STOP_AT_SEARCH', 'VLLM_USE_V1', 'VLLM_ATTENTION_BACKEND'}}
                env.update(CUDA_VISIBLE_DEVICES='4,5,6,7', EVAL_4GPU_PROFILE=profile,
                           PROFILE_CAPTURE=str(capture), DRY_RUN='true', **overrides)
                command = ['bash', 'eval_model/eval_4gpu_throughput.sh', str(target), 'test data.parquet']
                result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(capture.exists())
                env['DRY_RUN'] = 'false'
                result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                lines = capture.read_text().splitlines()
                self.assertEqual(tuple(lines[:2]), expected)
                self.assertEqual(lines[2], '4')
                self.assertEqual(lines[3], str(ROOT / 'test data.parquet'))
                self.assertIn(profile, lines[4])
                self.assertEqual(lines[5], overrides.get('ROLLOUT_ENFORCE_EAGER', 'false' if profile == 'gpu' else 'true'))
                self.assertEqual(lines[6], overrides.get('VAL_STOP_AT_SEARCH', 'true' if profile == 'gpu' else 'false'))
                self.assertEqual(lines[7:], ['0', 'XFORMERS'])

    def test_four_gpu_entry_rejects_invalid_gpu_layout(self):
        for visible in ('0,1', '0,1,1,3', '0,,2,3'):
            result = subprocess.run(['bash', 'eval_model/eval_4gpu_throughput.sh'], cwd=ROOT,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': visible, 'DRY_RUN': 'true'},
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)

    def test_validator_passes_defaults_and_explicit_performance_overrides(self):
        for overrides in ({}, {"VAL_KEEP_ENGINE_ACTIVE": "false", "VAL_ROLLOUT_ONLY": "false",
                               "VAL_SEARCH_CACHE_SIZE": "0", "ROLLOUT_ENFORCE_EAGER": "false",
                               "VAL_OBSERVATION_CACHE_SIZE": "0", "VAL_DISABLE_LOGPROBS": "false",
                               "VAL_FAST_PADDING": "false", "VAL_PRECOMPUTE_RAW_PROMPT_IDS": "false",
                               "VAL_RESPONSE_ONLY": "false", "VAL_STOP_AT_SEARCH": "true"}):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                binary = root / "bin"
                binary.mkdir()
                for name, content in {"sudo": "#!/bin/bash\nexit 0\n",
                                      "python3": '#!/bin/bash\nprintf "%s\\n" "$@" > "$CAPTURE"\n'}.items():
                    command = binary / name
                    command.write_text(content)
                    command.chmod(0o755)
                model, val = root / "model", root / "val.parquet"
                model.mkdir()
                val.touch()
                conda = root / "init.sh"
                conda.write_text("conda() { :; }\n")
                capture = root / "arguments"
                result = subprocess.run(["bash", "eval_model/validate_solver_only.sh", str(model), str(val)],
                    cwd=ROOT, text=True, capture_output=True, env={**os.environ,
                        "PATH": str(binary) + os.pathsep + os.environ["PATH"],
                        "CAPTURE": str(capture), "CONDA_INIT_SCRIPT": str(conda),
                        "DRY_RUN": "false", "START_RETRIEVER": "false", "CUDA_VISIBLE_DEVICES": "0,1",
                        "TEST_LOG_DIR": str(root / "logs"), **overrides})
                self.assertEqual(result.returncode, 0, result.stderr)
                arguments = capture.read_text().splitlines()
                self.assertIn("+experiment=zest_eval", arguments)
                for env_key, config_key, default in (
                    ("VAL_KEEP_ENGINE_ACTIVE", "++trainer.val_keep_engine_active", "true"),
                    ("VAL_ROLLOUT_ONLY", "++trainer.val_rollout_only", "true"),
                    ("VAL_SEARCH_CACHE_SIZE", "++retriever.search_cache_size", "4096"),
                    ("ROLLOUT_ENFORCE_EAGER", "actor_rollout_ref.rollout.enforce_eager", "true"),
                    ("VAL_OBSERVATION_CACHE_SIZE", "++trainer.val_observation_cache_size", "1024"),
                    ("VAL_DISABLE_LOGPROBS", "++trainer.val_disable_logprobs", "true"),
                    ("VAL_FAST_PADDING", "++trainer.val_fast_padding", "true"),
                    ("VAL_PRECOMPUTE_RAW_PROMPT_IDS", "++trainer.val_precompute_raw_prompt_ids", "true"),
                    ("VAL_RESPONSE_ONLY", "++trainer.val_response_only", "true"),
                    ("VAL_STOP_AT_SEARCH", "++trainer.val_stop_at_search", "false"),
                ):
                    self.assertIn(config_key + "=" + overrides.get(env_key, default), arguments)

    def test_summary_exports_new_metrics_and_still_accepts_old_logs(self):
        for performance in ("", " - val_wall_timing_s:20 - val_samples_per_s:2.5 - val_search_cache_hits:12"
                            " - val_rollout_rpc_s:15.1 - val_observation_s:0.5 - val_rollout_padding_requests:7"
                            " - val_worker_generate_s:12 - val_worker_generate_calls:3 - val_search_tail_chars:456"
                            " - val_enforce_eager:0 - val_stop_at_search:1"):
            with self.subTest(performance=performance), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                validator = root / "validate.sh"
                validator.write_text("#!/bin/bash\nprintf '%s\\n' 'retriever startup diagnostics' > \"$TEST_LOG_DIR/retriever.log\"\nprintf '%s\\n' 'step:0 - val/test_score/nq:0.75" + performance + "'\n")
                result = subprocess.run(["bash", str(ROOT / "scripts/eval.sh"), "/fake/model", "/fake/val"],
                    cwd=temporary, capture_output=True, text=True, env={**os.environ, "DRY_RUN": "false",
                        "VALIDATE_SCRIPT": str(validator), "OUTPUT_ROOT": str(root / "out"),
                        "LOCAL_OUTPUT_ROOT": str(root / "local"), "MODEL_NAME": "test"})
                self.assertEqual(result.returncode, 0, result.stderr)
                lines = (root / "out/test/test.tsv").read_text().splitlines()
                self.assertEqual((root / "out/test/test_logs/retriever.log").read_text(), 'retriever startup diagnostics\n')
                row = dict(zip(lines[0].split("\t"), lines[1].split("\t")))
                self.assertEqual(row["val_wall_timing_s"], "20" if performance else "")
                self.assertEqual(row["val_samples_per_s"], "2.5" if performance else "")
                self.assertEqual(row["val_search_cache_hits"], "12" if performance else "")
                self.assertEqual(row["val_rollout_rpc_s"], "15.1" if performance else "")
                self.assertEqual(row["val_observation_s"], "0.5" if performance else "")
                self.assertEqual(row["val_rollout_padding_requests"], "7" if performance else "")
                self.assertEqual(row["val_worker_generate_s"], "12" if performance else "")
                self.assertEqual(row["val_worker_generate_calls"], "3" if performance else "")
                self.assertEqual(row["val_search_tail_chars"], "456" if performance else "")
                self.assertEqual(row["val_enforce_eager"], "0" if performance else "")
                self.assertEqual(row["val_stop_at_search"], "1" if performance else "")


if __name__ == "__main__":
    unittest.main()
