"""Lifecycle for synchronous FSDP/vLLM rollout, independent of GPU imports.

Keep one upstream sharding-manager scope open for a multi-turn rollout. Between
RPCs restore the caller's RNG exactly as the ordinary per-call scope does.
Across scopes, reuse weights only after observing a successful level-1 sleep
(which preserves weights), or when the engine was never put to sleep.
"""

import inspect
import json
import logging
import os
import socket
import sys
import time
from collections import deque
from contextlib import contextmanager
from functools import wraps

logger = logging.getLogger(__name__)


class _GpuMemoryTrace:
    """CPU-only NVML snapshots; no synchronization, cache flush or peak reset.

    AGS_GPU_MEMORY_LOG_EVERY=0 disables tracing; default 10 prints the first
    engine scope and every tenth scope. Other scopes retain only their latest
    eight boundary snapshots, dumped if entry fails. Reported physical peaks
    are boundary-sampled peaks, not continuous measurements.
    """

    def __init__(self, device, model):
        self.device = device
        try:
            self.every = max(0, int(os.environ.get("AGS_GPU_MEMORY_LOG_EVERY", "10")))
        except ValueError:
            self.every = 10
        if not callable(getattr(device, "get_device_properties", None)):
            self.every = 0
        self.context = {"host": socket.gethostname(), "pid": os.getpid(), "model": model}
        self.scope = 0
        self.rows = deque(maxlen=8)
        self.peak_used = 0
        self.nvml = None

    def start(self):
        self.scope += 1
        self.rows.clear()

    def _initialize(self):
        import pynvml

        pynvml.nvmlInit()
        self.logical_device = self.device.current_device()
        props = self.device.get_device_properties(self.logical_device)
        # UUID mapping respects Ray/CUDA_VISIBLE_DEVICES remapping. Never
        # interpret logical cuda:0 as physical NVML index 0.
        gpu_uuid = str(props.uuid)
        if not gpu_uuid.startswith(("GPU-", "MIG-")):
            gpu_uuid = "GPU-" + gpu_uuid
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        self.context.update(gpu_uuid=gpu_uuid, gpu_index=pynvml.nvmlDeviceGetIndex(self.handle))
        self.nvml = pynvml

    def _emit(self, row):
        print("[GPU_MEM] " + json.dumps(row, separators=(",", ":")), flush=True)

    def record(self, event, **details):
        if not self.every:
            return
        try:
            if self.nvml is None:
                self._initialize()
            info = self.nvml.nvmlDeviceGetMemoryInfo(self.handle)
            self.peak_used = max(self.peak_used, info.used)
            gib = 1024 ** 3
            row = dict(self.context, scope=self.scope, time=time.time(), event=event,
                       total_gib=round(info.total / gib, 4), used_gib=round(info.used / gib, 4),
                       free_gib=round(info.free / gib, 4),
                       sampled_peak_used_gib=round(self.peak_used / gib, 4),
                       torch_allocated_gib=round(self.device.memory_allocated() / gib, 4),
                       torch_reserved_gib=round(self.device.memory_reserved() / gib, 4), **details)
            module = sys.modules.get("vllm.device_allocator.cumem")
            allocator = getattr(getattr(module, "CuMemAllocator", None), "instance", None)
            registry = getattr(allocator, "pointer_to_data", None)
            if registry is not None:
                # Registry entries survive sleep: this is the planned pool
                # capacity, not a measurement of resident physical KV memory.
                try:
                    row["kv_pool_capacity_gib"] = round(sum(
                        data.handle[1] for data in registry.values() if data.tag == "kv_cache"
                    ) / gib, 4)
                except (AttributeError, TypeError, IndexError):
                    pass  # Unknown allocator metadata must not disable physical sampling.
            self.rows.append(row)
            if self.scope == 1 or self.scope % self.every == 0:
                self._emit(row)
        except Exception as error:
            self.every = 0
            logger.warning("GPU memory tracing disabled (training continues): %s", error)

    def flush_failure(self):
        if not self.rows:
            return
        if self.every and (self.scope == 1 or self.scope % self.every == 0):
            return
        try:
            for row in self.rows:
                self._emit(dict(row, failure_context=True))
        except Exception:
            self.every = 0


class RolloutLifecycle:
    def __init__(self, manager, device, version, skip_redundant_sync=True,
                 set_expandable_segments=None):
        self.manager = manager
        self.device = device
        self.version = version
        self.skip_redundant_sync = skip_redundant_sync
        self.set_expandable_segments = set_expandable_segments
        self.session_active = False
        self.resident = False
        self.loaded_version = None
        self.weights_retained = False
        self.timing = {}
        model = getattr(getattr(manager, "model_config", None), "_name_or_path", "unknown")
        self._memory_trace = _GpuMemoryTrace(device, str(model))

    @contextmanager
    def _observe_wake(self):
        if not self._memory_trace.every:
            yield
            return
        engine = self.manager.inference_engine
        wake = engine.wake_up
        had_instance_method = "wake_up" in getattr(engine, "__dict__", {})

        @wraps(wake)  # The upstream manager inspects the tags parameter.
        def observed_wake(*args, **kwargs):
            tags = kwargs.get("tags", args[0] if args else None)
            self._memory_trace.record("wake_before", tags=tags)
            try:
                result = wake(*args, **kwargs)
            except BaseException:
                self._memory_trace.record("wake_failed", tags=tags)
                raise
            self._memory_trace.record("wake_after", tags=tags)
            return result

        try:
            engine.wake_up = observed_wake
        except (AttributeError, TypeError):
            yield
            return
        try:
            yield
        finally:
            if had_instance_method:
                engine.wake_up = wake
            else:
                del engine.wake_up

    def begin(self):
        if self.session_active or self.resident:
            raise RuntimeError("A rollout session is already active")
        # Enter lazily on the first generation RPC, so an empty rollout allocates nothing.
        self.session_active = True

    def end(self):
        self.session_active = False
        if self.resident:
            self._resume_rng()
            self._exit_manager(None, None, None)

    def require_idle(self, operation):
        if self.session_active or self.resident:
            raise RuntimeError(f"End rollout session before {operation}")

    def invalidate(self):
        self.weights_retained = False
        self.loaded_version = None

    def _manages_rng(self):
        return getattr(self.manager, "device_mesh", None) is not None

    def _pause_rng(self):
        if self._manages_rng():
            self.manager.gen_random_states = self.device.get_rng_state()
            self.device.set_rng_state(self.manager.torch_random_states)

    def _resume_rng(self):
        if self._manages_rng():
            self.manager.torch_random_states = self.device.get_rng_state()
            self.device.set_rng_state(self.manager.gen_random_states)

    def _can_reuse(self):
        m = self.manager
        return (self.skip_redundant_sync and self.weights_retained
                and self.loaded_version == self.version()
                and hasattr(m, "rollout_config") and hasattr(m, "inference_engine")
                and hasattr(m, "gen_random_states") and hasattr(m, "torch_random_states")
                and callable(getattr(m.inference_engine, "wake_up", None)))

    def _wake_without_sync(self):
        m = self.manager
        started = time.perf_counter()
        self.device.empty_cache()
        if self.set_expandable_segments is not None:
            self.set_expandable_segments(False)
        if m.rollout_config.free_cache_engine:
            wake = m.inference_engine.wake_up
            if "tags" in inspect.signature(wake).parameters:
                wake(tags=["weights"])
                wake(tags=["kv_cache"])
            else:
                wake()
        self._resume_rng()
        self.timing = {"reshard": time.perf_counter() - started,
                       "weight_sync_count": 0.0, "weight_sync_skipped": 1.0}

    def __enter__(self):
        if self.resident:
            if not self.session_active or self.loaded_version != self.version():
                raise RuntimeError("Rollout weights changed during an active session")
            self._resume_rng()
            self.timing = {"reshard": 0.0, "weight_sync_count": 0.0,
                           "weight_sync_skipped": 1.0, "engine_session_reuse": 1.0}
            return self
        reuse = self._can_reuse()
        caller_rng = self.device.get_rng_state() if self._manages_rng() else None
        self._memory_trace.start()
        try:
            with self._observe_wake():
                if reuse:
                    self._wake_without_sync()
                else:
                    self.manager.__enter__()
                    self.timing = dict(getattr(self.manager, "timing", {}))
                    self.timing.update(weight_sync_count=1.0, weight_sync_skipped=0.0)
            self.loaded_version = self.version()
            self.weights_retained = True
            self.resident = True
        except BaseException:
            self._memory_trace.record("enter_failed")
            self._memory_trace.flush_failure()
            self.invalidate()
            # __enter__ failures are not passed to __exit__ by Python.
            try:
                self.manager.__exit__(None, None, None)
            except BaseException:
                logger.exception("Failed to clean up an unsuccessful rollout entry")
            finally:
                if caller_rng is not None:
                    self.device.set_rng_state(caller_rng)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.session_active and exc_type is None:
            self._pause_rng()
            return False
        if exc_type is not None:
            self._memory_trace.record("generation_failed")
            self._memory_trace.flush_failure()
        return self._exit_manager(exc_type, exc_value, traceback)

    def _exit_manager(self, exc_type, exc_value, traceback):
        m = self.manager
        engine = getattr(m, "inference_engine", None)
        sleep = getattr(engine, "sleep", None)
        free_cache = getattr(getattr(m, "rollout_config", None), "free_cache_engine", True)
        observed_levels = []
        patched = False
        caller_rng = m.torch_random_states if self._manages_rng() else None
        had_instance_method = engine is not None and "sleep" in getattr(engine, "__dict__", {})

        def observed_sleep(*args, **kwargs):
            level = kwargs.get("level", args[0] if args else None)
            self._memory_trace.record("sleep_before", level=level)
            try:
                result = sleep(*args, **kwargs)
            except BaseException:
                self._memory_trace.record("sleep_failed", level=level)
                self._memory_trace.flush_failure()
                raise
            self._memory_trace.record("sleep_after", level=level)
            observed_levels.append(level)
            return result

        try:
            if callable(sleep):
                try:
                    engine.sleep = observed_sleep
                    patched = True
                except (AttributeError, TypeError):
                    pass  # Unknown engine API: use ordinary synchronization next time.
            self.manager.__exit__(exc_type, exc_value, traceback)
            self.weights_retained = (exc_type is None and
                ((not free_cache and not observed_levels) or
                 (bool(observed_levels) and all(level == 1 for level in observed_levels))))
        except BaseException:
            self.invalidate()
            if exc_type is None:
                raise
            logger.exception("Rollout cleanup failed while handling the original generation error")
        finally:
            self.resident = False
            if caller_rng is not None:
                self.device.set_rng_state(caller_rng)
            if patched:
                if had_instance_method:
                    engine.sleep = sleep
                else:
                    del engine.sleep
        return False

    def preprocess_data(self, *args, **kwargs):
        return self.manager.preprocess_data(*args, **kwargs)

    def postprocess_data(self, *args, **kwargs):
        return self.manager.postprocess_data(*args, **kwargs)
