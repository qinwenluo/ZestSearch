"""CPU tests for weight retention, RNG isolation, and worker mutation guards."""
from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from utils.rollout_lifecycle import RolloutLifecycle


ROOT = Path(__file__).resolve().parents[1]


class Device:
    def __init__(self):
        self.state = 17
        self.empty_calls = 0

    def get_rng_state(self):
        return self.state

    def set_rng_state(self, state):
        self.state = state

    def random(self):
        self.state = (1103515245 * self.state + 12345) % (2 ** 31)
        return self.state

    def empty_cache(self):
        self.empty_calls += 1


class Engine:
    def __init__(self):
        self.weights = None
        self.saved_weights = None
        self.awake = False
        self.wakes = []
        self.sleeps = []
        self.fail_sleep = False

    def wake_up(self, tags=None):
        self.wakes.append(tags)
        self.awake = True
        if tags is None or "weights" in tags:
            self.weights = self.saved_weights

    def sleep(self, level=1):
        self.sleeps.append(level)
        self.awake = False
        self.saved_weights = self.weights if level == 1 else None
        self.weights = None
        if self.fail_sleep:
            raise RuntimeError("sleep failure")


class Manager:
    """Match upstream synchronization, sleep and RNG entry/exit semantics."""
    def __init__(self, device, source, sleep_level=1, free_cache=True):
        self.device = device
        self.source = source
        self.sleep_level = sleep_level
        self.inference_engine = Engine()
        self.rollout_config = SimpleNamespace(free_cache_engine=free_cache)
        self.device_mesh = object()
        self.torch_random_states = device.get_rng_state()
        self.gen_random_states = 1000
        self.enters = 0
        self.exits = 0
        self.failure = None
        self.timing = {"reshard": 2.0}

    def __enter__(self):
        self.enters += 1
        if self.rollout_config.free_cache_engine:
            self.inference_engine.wake_up(tags=["weights"])
        self.inference_engine.weights = self.source["version"]
        if self.rollout_config.free_cache_engine:
            self.inference_engine.wake_up(tags=["kv_cache"])
        if self.failure == "early":
            raise ValueError("early entry failure")
        self.torch_random_states = self.device.get_rng_state()
        self.device.set_rng_state(self.gen_random_states)
        if self.failure == "late":
            raise ValueError("late entry failure")

    def __exit__(self, exc_type, exc_value, traceback):
        self.exits += 1
        if self.rollout_config.free_cache_engine:
            self.inference_engine.sleep(level=self.sleep_level)
        self.gen_random_states = self.device.get_rng_state()
        self.device.set_rng_state(self.torch_random_states)

    def preprocess_data(self, data):
        return ("preprocessed", data)

    def postprocess_data(self, data):
        return ("postprocessed", data)


def setup(**manager_args):
    device = Device()
    source = {"version": 0}
    manager = Manager(device, source, **manager_args)
    lifecycle = RolloutLifecycle(manager, device, lambda: source["version"])
    return lifecycle, manager, device, source


class GpuMemoryTraceTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {"AGS_GPU_MEMORY_LOG_EVERY": "10"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.lifecycle, self.manager, self.device, _ = setup()
        self.device.current_device = lambda: 0  # Ray logical device, physical GPU 5.
        self.device.get_device_properties = lambda index: SimpleNamespace(uuid="test-gpu-5")
        self.device.memory_allocated = lambda: 90 * 1024 ** 3
        self.device.memory_reserved = lambda: 110 * 1024 ** 3
        # Enabling diagnostics must not invoke any of these CUDA operations.
        self.device.synchronize = Mock(side_effect=AssertionError("unexpected synchronization"))
        self.device.reset_peak_memory_stats = Mock(side_effect=AssertionError("unexpected peak reset"))
        self.manager.model_config = SimpleNamespace(_name_or_path="test-model")
        from utils.rollout_lifecycle import _GpuMemoryTrace
        self.lifecycle._memory_trace = _GpuMemoryTrace(self.device, "test-model")
        self.physical_used = 20 * 1024 ** 3
        self.fail_wake = False

        engine = self.manager.inference_engine
        wake, sleep = engine.wake_up, engine.sleep

        def physical_wake(tags=None):
            if self.fail_wake and tags == ["kv_cache"]:
                raise RuntimeError("test CUDA out of memory")
            result = wake(tags=tags)
            self.physical_used += (10 if tags == ["weights"] else 35) * 1024 ** 3
            return result

        def physical_sleep(level=1):
            result = sleep(level=level)
            self.physical_used = 20 * 1024 ** 3
            return result

        engine.wake_up, engine.sleep = physical_wake, physical_sleep
        self.original_wake, self.original_sleep = physical_wake, physical_sleep
        self.nvml = SimpleNamespace(
            nvmlInit=Mock(),
            nvmlDeviceGetHandleByUUID=Mock(return_value="physical-5"),
            nvmlDeviceGetIndex=Mock(return_value=5),
            nvmlDeviceGetMemoryInfo=Mock(side_effect=lambda handle: SimpleNamespace(
                total=80 * 1024 ** 3, used=self.physical_used,
                free=80 * 1024 ** 3 - self.physical_used,
            )),
        )
        self.modules = patch.dict("sys.modules", {
            "pynvml": self.nvml,
            "vllm.device_allocator.cumem": SimpleNamespace(CuMemAllocator=SimpleNamespace(
                instance=SimpleNamespace(pointer_to_data={1: SimpleNamespace(
                    tag="kv_cache", handle=(0, 35 * 1024 ** 3, 123, 456),
                )}),
            )),
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def rows(self, output):
        return [json.loads(line[len("[GPU_MEM] "):]) for line in output.getvalue().splitlines()
                if line.startswith("[GPU_MEM] ")]

    def test_physical_memory_and_sleep_release_are_distinct_from_torch_accounting(self):
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            with self.lifecycle:
                pass
        rows = self.rows(output)
        self.assertEqual([row["event"] for row in rows], [
            "wake_before", "wake_after", "wake_before", "wake_after", "sleep_before", "sleep_after",
        ])
        self.assertEqual([row["used_gib"] for row in rows], [20, 30, 30, 65, 65, 20])
        self.assertEqual(rows[-1]["sampled_peak_used_gib"], 65)
        self.assertTrue(all(row["torch_reserved_gib"] == 110 for row in rows))
        self.assertTrue(all(row["gpu_index"] == 5 and row["gpu_uuid"] == "GPU-test-gpu-5" for row in rows))
        # The logical registry is retained while physical memory is released.
        self.assertTrue(all(row["kv_pool_capacity_gib"] == 35 for row in rows))
        self.nvml.nvmlInit.assert_called_once()
        self.nvml.nvmlDeviceGetHandleByUUID.assert_called_once_with("GPU-test-gpu-5")
        self.device.synchronize.assert_not_called()
        self.device.reset_peak_memory_stats.assert_not_called()
        self.assertEqual(self.device.empty_calls, 0)

    def test_persistent_session_has_no_per_turn_sampling_and_fast_wake_keeps_tag_signature(self):
        with patch("sys.stdout", new_callable=io.StringIO):
            self.lifecycle.begin()
            for _ in range(4):
                with self.lifecycle:
                    self.device.random()
            self.assertEqual(self.nvml.nvmlDeviceGetMemoryInfo.call_count, 4)
            self.lifecycle.end()
            with self.lifecycle:  # Exercise inspect.signature() on the fast path.
                self.device.random()
        self.assertEqual(self.manager.enters, 1)
        self.assertEqual(self.manager.exits, 2)
        self.assertEqual(self.manager.inference_engine.wakes,
                         [["weights"], ["kv_cache"], ["weights"], ["kv_cache"]])
        self.assertIs(self.manager.inference_engine.wake_up, self.original_wake)
        self.assertIs(self.manager.inference_engine.sleep, self.original_sleep)
        self.assertEqual(self.device.state, 17)

    def test_suppressed_scope_dumps_its_pre_wake_memory_on_oom(self):
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            with self.lifecycle:
                pass
            output.seek(0)
            output.truncate()
            self.fail_wake = True
            with self.assertRaisesRegex(RuntimeError, "test CUDA out of memory"):
                with self.lifecycle:
                    self.fail("generation must not start")
        rows = self.rows(output)
        self.assertTrue(rows)
        self.assertTrue(all(row["scope"] == 2 and row["failure_context"] for row in rows))
        before = next(row for row in rows if row["event"] == "wake_before" and row["tags"] == ["kv_cache"])
        self.assertEqual(before["free_gib"], 50)
        self.assertTrue(any(row["event"] == "wake_failed" for row in rows))

    def test_logging_interval_and_disabled_mode(self):
        trace = self.lifecycle._memory_trace
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            for _ in range(10):
                with self.lifecycle:
                    pass
        self.assertEqual({row["scope"] for row in self.rows(output)}, {1, 10})
        reads = self.nvml.nvmlDeviceGetMemoryInfo.call_count
        trace.every = 0
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            with self.lifecycle:
                pass
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(self.nvml.nvmlDeviceGetMemoryInfo.call_count, reads)

    def test_nvml_failure_disables_logging_without_failing_generation(self):
        self.nvml.nvmlInit.side_effect = RuntimeError("NVML unavailable")
        with self.assertLogs("utils.rollout_lifecycle", level="WARNING"):
            with self.lifecycle:
                self.device.random()
        self.assertEqual(self.lifecycle._memory_trace.every, 0)
        self.assertEqual(self.device.state, 17)
        self.assertEqual(self.manager.inference_engine.sleeps, [1])

    def test_failure_retains_pre_wake_records_even_if_nvml_then_fails(self):
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            with self.lifecycle:
                pass
            output.seek(0)
            output.truncate()
            self.fail_wake = True
            normal_read = self.nvml.nvmlDeviceGetMemoryInfo.side_effect

            def read_until_oom(handle):
                if self.manager.inference_engine.wakes[-1:] == [["weights"]] and len(
                    self.lifecycle._memory_trace.rows
                ) >= 3:
                    raise RuntimeError("NVML failed after CUDA error")
                return normal_read(handle)

            self.nvml.nvmlDeviceGetMemoryInfo.side_effect = read_until_oom
            with self.assertLogs("utils.rollout_lifecycle", level="WARNING"):
                with self.assertRaisesRegex(RuntimeError, "test CUDA out of memory"):
                    with self.lifecycle:
                        pass
        self.assertTrue(any(row["event"] == "wake_before" and row["tags"] == ["kv_cache"]
                            for row in self.rows(output)))

    def test_generation_error_also_dumps_unsampled_scope_without_extra_cuda_work(self):
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            with self.lifecycle:
                pass
            output.seek(0)
            output.truncate()
            with self.assertRaisesRegex(ValueError, "generation failed"):
                with self.lifecycle:
                    raise ValueError("generation failed")
        self.assertTrue(any(row["event"] == "generation_failed" for row in self.rows(output)))
        self.device.synchronize.assert_not_called()
        self.device.reset_peak_memory_stats.assert_not_called()


class RolloutLifecycleTests(unittest.TestCase):
    def test_level_one_sleep_reuses_weights_without_resynchronizing(self):
        lifecycle, manager, device, _ = setup()
        for _ in range(2):
            with lifecycle:
                self.assertEqual(manager.inference_engine.weights, 0)
                device.random()
            self.assertEqual(device.get_rng_state(), 17)
        self.assertEqual(manager.enters, 1)
        self.assertEqual(manager.exits, 2)
        self.assertEqual(manager.inference_engine.sleeps, [1, 1])
        self.assertEqual(lifecycle.timing["weight_sync_count"], 0)
        self.assertEqual(lifecycle.timing["weight_sync_skipped"], 1)
        self.assertNotIn("sleep", manager.inference_engine.__dict__)

    def test_discarded_weights_are_resynchronized_after_level_two_sleep(self):
        lifecycle, manager, _, _ = setup(sleep_level=2)
        for _ in range(2):
            with lifecycle:
                self.assertEqual(manager.inference_engine.weights, 0)
            self.assertFalse(lifecycle.weights_retained)
        self.assertEqual(manager.enters, 2)
        self.assertEqual(lifecycle.timing["weight_sync_count"], 1)

    def test_version_change_or_explicit_invalidation_forces_sync(self):
        lifecycle, manager, _, source = setup()
        with lifecycle:
            pass
        source["version"] = 1
        with lifecycle:
            self.assertEqual(manager.inference_engine.weights, 1)
        lifecycle.invalidate()
        with lifecycle:
            self.assertEqual(manager.inference_engine.weights, 1)
        self.assertEqual(manager.enters, 3)

    def test_disabled_deduplication_keeps_legacy_sync_count(self):
        lifecycle, manager, _, _ = setup()
        lifecycle.skip_redundant_sync = False
        for _ in range(2):
            with lifecycle:
                pass
        self.assertEqual(manager.enters, 2)

    def test_no_sleep_engine_can_reuse_resident_weights_across_scopes(self):
        lifecycle, manager, _, _ = setup(free_cache=False)
        for _ in range(2):
            with lifecycle:
                self.assertEqual(manager.inference_engine.weights, 0)
        self.assertEqual(manager.enters, 1)
        self.assertEqual(manager.inference_engine.wakes, [])
        self.assertEqual(manager.inference_engine.sleeps, [])

    def test_full_session_preserves_original_generation_and_caller_rng_sequences(self):
        sequences = []
        for mode in ("upstream", "dedup", "session"):
            lifecycle, manager, device, _ = setup()
            outputs, caller_outputs = [], []
            if mode == "session":
                lifecycle.begin()
            scope = manager if mode == "upstream" else lifecycle
            for _ in range(4):
                with scope:
                    outputs.append([device.random() for _ in range(3)])
                # Calls outside generation must stay on the independent caller
                # stream even while the inference engine remains resident.
                caller_outputs.append(device.random())
            if mode == "session":
                self.assertEqual(manager.enters, 1)
                self.assertEqual(manager.exits, 0)
                self.assertTrue(manager.inference_engine.awake)
                self.assertEqual(lifecycle.timing["engine_session_reuse"], 1)
                lifecycle.end()
                self.assertEqual(manager.exits, 1)
            sequences.append((outputs, caller_outputs, device.get_rng_state(), manager.gen_random_states))
        self.assertEqual(sequences[0], sequences[1])
        self.assertEqual(sequences[0], sequences[2])

    def test_empty_session_and_repeated_end_do_not_touch_engine_or_rng(self):
        lifecycle, manager, device, _ = setup()
        lifecycle.begin()
        with self.assertRaisesRegex(RuntimeError, "already active"):
            lifecycle.begin()
        lifecycle.end()
        lifecycle.end()
        self.assertEqual((manager.enters, manager.exits, device.state), (0, 0, 17))

    def test_changed_weights_inside_session_are_rejected(self):
        lifecycle, manager, _, source = setup()
        lifecycle.begin()
        with lifecycle:
            pass
        source["version"] = 1
        with self.assertRaisesRegex(RuntimeError, "weights changed"):
            with lifecycle:
                self.fail("must not generate from stale weights")
        lifecycle.end()
        self.assertFalse(lifecycle.resident)

    def test_generation_failure_restores_rng_and_invalidates_cache(self):
        lifecycle, manager, device, _ = setup()
        lifecycle.begin()
        with self.assertRaisesRegex(ValueError, "generation failure"):
            with lifecycle:
                device.random()
                raise ValueError("generation failure")
        lifecycle.end()
        self.assertEqual(device.state, 17)
        self.assertEqual(manager.exits, 1)
        self.assertFalse(lifecycle.resident)
        self.assertFalse(lifecycle.weights_retained)

    def test_cleanup_failure_restores_rng_and_preserves_primary_error(self):
        for body_error in (False, True):
            with self.subTest(body_error=body_error):
                lifecycle, manager, device, _ = setup()
                manager.inference_engine.fail_sleep = True
                if body_error:
                    with self.assertLogs("utils.rollout_lifecycle", level="ERROR"):
                        with self.assertRaisesRegex(ValueError, "generation failure"):
                            with lifecycle:
                                device.random()
                                raise ValueError("generation failure")
                else:
                    with self.assertRaisesRegex(RuntimeError, "sleep failure"):
                        with lifecycle:
                            device.random()
                self.assertEqual(device.state, 17)
                self.assertFalse(lifecycle.resident)
                self.assertFalse(lifecycle.weights_retained)

    def test_failed_entry_restores_current_caller_rng_not_previous_scope_rng(self):
        for failure in ("early", "late"):
            with self.subTest(failure=failure):
                lifecycle, manager, device, _ = setup()
                device.state = 71  # Manager still stores a stale caller state, 17.
                manager.failure = failure
                with self.assertRaisesRegex(ValueError, "entry failure"):
                    with lifecycle:
                        self.fail("body must not run")
                self.assertEqual(device.state, 71)
                self.assertEqual(manager.exits, 1)
                self.assertFalse(lifecycle.resident)
                self.assertFalse(lifecycle.weights_retained)

    def test_data_dispatch_delegates_unchanged(self):
        lifecycle, _, _, _ = setup()
        data = object()
        self.assertEqual(lifecycle.preprocess_data(data), ("preprocessed", data))
        self.assertEqual(lifecycle.postprocess_data(data), ("postprocessed", data))


def load_worker_class():
    source = ROOT / "workers/fsdp_workers.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ActorRolloutRefWorker")
    names = {"_require_rollout_idle", "_invalidate_rollout_weights", "begin_rollout_session", "end_rollout_session",
             "update_actor", "save_checkpoint", "load_checkpoint", "compute_log_prob", "compute_ref_log_prob"}
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    for method in cls.body:
        method.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    namespace = {"get_device_id": lambda: 0}
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace["ActorRolloutRefWorker"]


class WorkerLifecycleIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.lifecycle, self.manager, self.device, self.source = setup()
        self.worker = load_worker_class()()
        self.worker._rollout_lifecycle = self.lifecycle
        self.worker._rollout_weight_version = 0
        self.worker._is_actor = self.worker._is_rollout = True
        self.worker._is_offload_param = self.worker._is_offload_optimizer = False

    def test_active_session_blocks_all_training_and_checkpoint_operations(self):
        self.worker.begin_rollout_session()
        calls = [
            lambda: self.worker.update_actor(None),
            lambda: self.worker.compute_log_prob(None),
            lambda: self.worker.compute_ref_log_prob(None),
            lambda: self.worker.save_checkpoint("unused"),
            lambda: self.worker.load_checkpoint("unused"),
        ]
        for operation in calls:
            with self.assertRaisesRegex(RuntimeError, "End rollout session"):
                operation()
        self.assertEqual(self.worker._rollout_weight_version, 0)
        self.worker.end_rollout_session()
        self.worker.end_rollout_session()

    def test_checkpoint_load_invalidates_before_a_possible_failure(self):
        self.lifecycle.weights_retained = True
        self.lifecycle.loaded_version = 0
        self.worker.checkpoint_manager = SimpleNamespace(load_checkpoint=Mock(side_effect=ValueError("checkpoint failure")))
        with self.assertRaisesRegex(ValueError, "checkpoint failure"):
            self.worker.load_checkpoint("unused")
        self.assertEqual(self.worker._rollout_weight_version, 1)
        self.assertIsNone(self.lifecycle.loaded_version)
        self.assertFalse(self.lifecycle.weights_retained)

    def test_actor_update_invalidates_before_a_possible_failure(self):
        self.lifecycle.weights_retained = True
        self.lifecycle.loaded_version = 0
        data = SimpleNamespace(to=Mock(side_effect=ValueError("update failure")))
        with self.assertRaisesRegex(ValueError, "update failure"):
            self.worker.update_actor(data)
        self.assertEqual(self.worker._rollout_weight_version, 1)
        self.assertIsNone(self.lifecycle.loaded_version)
        self.assertFalse(self.lifecycle.weights_retained)


if __name__ == "__main__":
    unittest.main()
