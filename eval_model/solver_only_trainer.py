import os
import time
from contextlib import nullcontext
from pprint import pprint

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo.ray_trainer import ResourcePoolManager
from verl.utils.debug import marked_timer

from llm_agent.generation import (
    DEFAULT_INVALID_ACTION_FEEDBACK,
    GenerationConfig,
    LLMGenerationManager,
)
from trainer.ago_ray_trainer import Role


class SolverOnlyValTrainer:
    """Minimal validation trainer that initializes only the solver actor-rollout worker."""

    def __init__(
        self,
        config,
        solver_tokenizer,
        solver_processor,
        role_worker_mapping,
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls,
        val_reward_fn,
        val_dataset,
        collate_fn,
        device_name=None,
    ):
        self.config = config
        self.solver_tokenizer = solver_tokenizer
        self.solver_processor = solver_processor
        self.tokenizer = solver_tokenizer
        self.processor = solver_processor
        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.ray_worker_group_cls = ray_worker_group_cls
        self.val_reward_fn = val_reward_fn
        self.device_name = device_name or OmegaConf.select(self.config, "trainer.device", default="cuda")
        self.global_steps = 0

        self._validate_config()
        self._create_val_dataloader(val_dataset, collate_fn)

        sync_vllm = (
            self.config.solver_actor_rollout_ref.rollout.name == "vllm"
            and self.config.solver_actor_rollout_ref.rollout.get("mode", "sync") == "sync"
            and self.config.solver_actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}
        )

        self.gen_config = GenerationConfig(
            keep_engine_active=(
                self.config.solver_actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}
                and self.config.solver_actor_rollout_ref.rollout.name == "vllm"
                and self.config.solver_actor_rollout_ref.rollout.get("mode", "sync") == "sync"
                and self.config.solver_actor_rollout_ref.rollout.get("keep_engine_active", True)
            ),
            max_turns=self.config.max_turns,
            max_start_length=self.config.data.max_start_length,
            max_prompt_length=self.config.data.max_prompt_length,
            max_response_length=self.config.data.max_response_length,
            max_obs_length=self.config.data.max_obs_length,
            num_gpus=self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes,
            search_url=self.config.retriever.url,
            topk=self.config.retriever.topk,
            invalid_action_feedback=DEFAULT_INVALID_ACTION_FEEDBACK,
            search_cache_size=int(OmegaConf.select(self.config, "retriever.search_cache_size", default=4096)),
            observation_cache_size=int(self.config.trainer.get("val_observation_cache_size", 1024)),
            fast_padding=bool(self.config.trainer.get("val_fast_padding", True)),
            precompute_raw_prompt_ids=sync_vllm and bool(self.config.trainer.get("val_precompute_raw_prompt_ids", True)),
            response_only=sync_vllm and bool(self.config.trainer.get("val_response_only", True)),
            profile_generation=True,
        )

        self.load_log_path = self.config.trainer.get(
            "test_log_dir",
            os.path.join("test_log", str(self.config.trainer.experiment_name)),
        )
        os.makedirs(self.load_log_path, exist_ok=True)

    def _validate_config(self):
        total_gpus = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
        rollout_tp = int(self.config.solver_actor_rollout_ref.rollout.tensor_model_parallel_size)
        if total_gpus < rollout_tp:
            raise ValueError(
                f"solver-only validation needs at least rollout.tensor_model_parallel_size GPUs; "
                f"got total_gpus={total_gpus}, tensor_model_parallel_size={rollout_tp}"
            )
        if total_gpus % rollout_tp != 0:
            raise ValueError(
                f"total_gpus ({total_gpus}) must be divisible by tensor_model_parallel_size ({rollout_tp})"
            )

        if self.config.data.get("val_batch_size", None) is not None:
            print(
                "WARNING: val_batch_size is deprecated upstream, but this solver-only "
                "validation wrapper uses it as the DataLoader batch size."
            )

        val_do_sample = bool(
            OmegaConf.select(
                self.config.solver_actor_rollout_ref,
                "rollout.val_kwargs.do_sample",
                default=False,
            )
        )
        if val_do_sample:
            assert self.config.solver_actor_rollout_ref.rollout.temperature > 0, (
                "validation gen temperature should be greater than 0 when enabling do_sample"
            )

        print("[solver_only_validate_config] All configuration checks passed successfully!")
        print(f"[solver_only] GPUs={total_gpus}, TP={rollout_tp}, "
              f"rollout replicas={total_gpus // rollout_tp}, batch={self.config.data.val_batch_size}")

    def _create_val_dataloader(self, val_dataset, collate_fn):
        val_batch_size = int(self.config.data.get("val_batch_size", 512))
        num_workers = int(self.config.data.get("dataloader_num_workers", 0))
        self.val_dataloader = DataLoader(
            dataset=val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
        )

    def init_workers(self):
        started = time.perf_counter()
        self.resource_pool_manager.create_resource_pool()
        resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout_2)

        # Standalone rollout still uses the same FSDP/vLLM weight-loading path,
        # but does not construct a PPO actor, optimizer or training scheduler.
        rollout_only = (
            self.config.solver_actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}
            and self.config.trainer.get("val_rollout_only", True)
        )
        worker_role = "rollout" if rollout_only else "actor_rollout"
        print(f"[solver_only] worker role: {worker_role}")
        actor_rollout_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.ActorRollout_2],
            config=self.config.solver_actor_rollout_ref,
            role=worker_role,
            profile_option=OmegaConf.select(self.config.trainer, "npu_profile.options", default=None),
        )

        worker_dict_cls = create_colocated_worker_cls(class_dict={"actor_rollout_2": actor_rollout_cls})
        wg_kwargs = {}
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.trainer, "profile_steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.trainer, "profile_steps")
            if OmegaConf.select(self.config.trainer, "worker_nsight_options") is not None:
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.trainer, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        wg_dict = self.ray_worker_group_cls(
            resource_pool=resource_pool,
            ray_cls_with_init=worker_dict_cls,
            **wg_kwargs,
        )
        all_wg = wg_dict.spawn(prefix_set={"actor_rollout_2"})

        self.actor_rollout_wg = all_wg["actor_rollout_2"]
        self.actor_rollout_wg.init_model()
        self.generation_manager = LLMGenerationManager(
            tokenizer=self.solver_tokenizer,
            actor_rollout_wg=self.actor_rollout_wg,
            config=self.gen_config,
            is_validation=True,
        )
        self.worker_init_timing_s = time.perf_counter() - started
        print(f"[solver_only] worker initialization: {self.worker_init_timing_s:.2f}s", flush=True)

    def search_loop(self, batch: DataProto, timing_raw: dict, timer_name: str):
        first_input_ids = batch.batch["input_ids"][:, -self.gen_config.max_start_length:].clone().long()

        with marked_timer(timer_name, timing_raw, color="red"):
            self.generation_manager.timing_raw = timing_raw
            with torch.no_grad():
                final_gen_batch_output = self.generation_manager.run_llm_loop(
                    gen_batch=batch,
                    initial_input_ids=first_input_ids,
                )

            for key in final_gen_batch_output.batch.keys():
                final_gen_batch_output.batch[key] = final_gen_batch_output.batch[key].long()

        return final_gen_batch_output, timing_raw

    def _validate(self):
        started = time.perf_counter()
        manager = self.generation_manager
        hits_before = manager.search_cache_hits
        misses_before = manager.search_cache_misses
        search_time_before = manager.search_timing_s
        performance_before = dict(getattr(manager, "performance_metrics", {}))
        keep_active = self.config.trainer.get("val_keep_engine_active", True)
        session = manager.rollout_session() if keep_active else nullcontext()
        # Pure evaluation never updates weights. Keep the engine resident even
        # between DataLoader batches and release it on success or any failure.
        with session:
            metrics = self._validate_batches()
        elapsed = time.perf_counter() - started
        metrics["val_wall_timing_s"] = elapsed
        metrics["val_samples_per_s"] = metrics["val_num_samples"] / max(elapsed, 1e-9)
        metrics["val_search_timing_s"] = manager.search_timing_s - search_time_before
        metrics["val_search_cache_hits"] = manager.search_cache_hits - hits_before
        metrics["val_search_cache_misses"] = manager.search_cache_misses - misses_before
        for key, value in getattr(manager, "performance_metrics", {}).items():
            metrics[f"val_{key}"] = value - performance_before.get(key, 0.0)
        return metrics

    def _validate_batches(self):
        reward_tensor_lst = []
        data_source_lst = []
        raw_correctness_lst = []
        protocol_correctness_lst = []
        invalid_information_lst = []
        search_nums_lst = []
        timing_totals = {"val_gen": 0.0, "val_score": 0.0, "val_step": 0.0}
        lifecycle_totals = {}
        num_samples = 0
        num_batches = 0

        for batch_index, batch_dict in enumerate(self.val_dataloader, start=1):
            timing_raw = {}
            test_batch: DataProto = DataProto.from_single_dict(batch_dict)
            test_gen_batch = test_batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"])
            test_gen_batch.meta_info = {
                "eos_token_id": self.solver_tokenizer.eos_token_id,
                "pad_token_id": self.solver_tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": False,
                "validate": True,
            }

            with marked_timer("val_step", timing_raw):
                if self.config.do_search:
                    final_gen_batch_output, timing_raw = self.search_loop(
                        test_gen_batch,
                        timing_raw,
                        "val_gen",
                    )
                else:
                    with marked_timer("val_gen", timing_raw):
                        padded_batch, pad_size = pad_dataproto_to_divisor(
                            test_gen_batch,
                            self.actor_rollout_wg.world_size,
                        )
                        padded_output = self.actor_rollout_wg.generate_sequences(padded_batch)
                        final_gen_batch_output = unpad_dataproto(padded_output, pad_size=pad_size)

                test_batch = test_batch.union(final_gen_batch_output)
                for key in test_batch.batch.keys():
                    test_batch.batch[key] = test_batch.batch[key].long()

                with marked_timer("val_score", timing_raw):
                    reward_tensor = self.val_reward_fn(test_batch)
                # Keep one scalar per sample rather than all response tokens.
                reward_tensor_lst.append(reward_tensor.sum(-1).cpu())
                data_source_lst.append(
                    test_batch.non_tensor_batch.get(
                        "data_source",
                        ["unknown"] * reward_tensor.shape[0],
                    )
                )
                raw_correctness_lst.append(
                    np.asarray(
                        test_batch.non_tensor_batch.get(
                            "raw_correctness_reward",
                            np.full(reward_tensor.shape[0], np.nan, dtype=np.float32),
                        ),
                        dtype=np.float32,
                    )
                )
                protocol_correctness_lst.append(
                    np.asarray(
                        test_batch.non_tensor_batch.get(
                            "correctness_reward",
                            np.full(reward_tensor.shape[0], np.nan, dtype=np.float32),
                        ),
                        dtype=np.float32,
                    )
                )
                invalid_information_lst.append(
                    np.asarray(
                        test_batch.non_tensor_batch.get(
                            "invalid_information",
                            np.full(reward_tensor.shape[0], np.nan, dtype=np.float32),
                        ),
                        dtype=np.float32,
                    )
                )
                search_nums = test_batch.non_tensor_batch.get("search_nums", None)
                if search_nums is None:
                    search_nums = np.full(reward_tensor.shape[0], np.nan, dtype=np.float32)
                search_nums_lst.append(np.asarray(search_nums, dtype=np.float32))

            for key in timing_totals:
                timing_totals[key] += timing_raw.get(key, 0.0)
            for key in ("weight_sync_count", "weight_sync_skipped", "engine_session_reuse"):
                value = final_gen_batch_output.meta_info.get("timing", {}).get(key)
                if value is not None:
                    lifecycle_totals[key] = lifecycle_totals.get(key, 0.0) + float(value)
            num_samples += reward_tensor.shape[0]
            num_batches += 1
            print(
                f"[solver_only] batch {batch_index}/{len(self.val_dataloader)} "
                f"samples={num_samples} generation={timing_raw.get('val_gen', 0.0):.2f}s "
                f"scoring={timing_raw.get('val_score', 0.0):.2f}s",
                flush=True,
            )

        if not reward_tensor_lst:
            raise ValueError("Validation dataset is empty; no samples were evaluated")
        reward_tensor = torch.cat(reward_tensor_lst, dim=0)
        data_sources = np.concatenate(data_source_lst, axis=0)
        raw_correctness = np.concatenate(raw_correctness_lst, axis=0)
        protocol_correctness = np.concatenate(protocol_correctness_lst, axis=0)
        invalid_information = np.concatenate(invalid_information_lst, axis=0)
        search_nums = np.concatenate(search_nums_lst, axis=0)

        data_source_reward = {}
        data_source_raw_correctness = {}
        data_source_protocol_correctness = {}
        data_source_invalid_information = {}
        data_source_search_nums = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            data_source_reward.setdefault(data_source, []).append(reward_tensor[i].item())
            if np.isfinite(raw_correctness[i]):
                data_source_raw_correctness.setdefault(data_source, []).append(raw_correctness[i].item())
            if np.isfinite(protocol_correctness[i]):
                data_source_protocol_correctness.setdefault(data_source, []).append(protocol_correctness[i].item())
            if np.isfinite(invalid_information[i]):
                data_source_invalid_information.setdefault(data_source, []).append(invalid_information[i].item())
            if np.isfinite(search_nums[i]):
                data_source_search_nums.setdefault(data_source, []).append(float(search_nums[i]))

        metric_dict = {
            f"val/test_score/{data_source}": np.mean(rewards)
            for data_source, rewards in data_source_reward.items()
        }
        for data_source, rewards in data_source_raw_correctness.items():
            metric_dict[f"val/raw_correctness/{data_source}"] = np.mean(rewards)
        for data_source, rewards in data_source_protocol_correctness.items():
            metric_dict[f"val/protocol_valid_correctness/{data_source}"] = np.mean(rewards)
        for data_source, invalid_flags in data_source_invalid_information.items():
            metric_dict[f"val/invalid_information_rate/{data_source}"] = np.mean(np.asarray(invalid_flags) > 0.0)
        all_search_nums = []
        for data_source, nums in data_source_search_nums.items():
            nums = np.asarray(nums, dtype=np.float32)
            metric_dict[f"val/search_nums_total/{data_source}"] = float(np.sum(nums))
            metric_dict[f"val/search_nums_mean/{data_source}"] = float(np.mean(nums))
            metric_dict[f"val/search_rate/{data_source}"] = float(np.mean(nums > 0.0))
            all_search_nums.append(nums)
        if all_search_nums:
            all_search_nums = np.concatenate(all_search_nums, axis=0)
            metric_dict["val/search_nums_total/all"] = float(np.sum(all_search_nums))
            metric_dict["val/search_nums_mean/all"] = float(np.mean(all_search_nums))
            metric_dict["val/search_rate/all"] = float(np.mean(all_search_nums > 0.0))
        metric_dict["val_gen_timing_s"] = timing_totals["val_gen"]
        metric_dict["val_gen_total_timing_s"] = timing_totals["val_gen"]
        metric_dict["val_score_timing_s"] = timing_totals["val_score"]
        metric_dict["val_step_timing_s"] = timing_totals["val_step"]
        metric_dict["val_num_samples"] = num_samples
        metric_dict["val_num_batches"] = num_batches
        metric_dict.update({f"val_{key}": value for key, value in lifecycle_totals.items()})
        return metric_dict

    def fit(self):
        self.global_steps = 0
        val_metrics = self._validate()
        val_metrics["val_worker_init_timing_s"] = self.worker_init_timing_s
        total_gpus = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
        tp_size = int(self.config.solver_actor_rollout_ref.rollout.tensor_model_parallel_size)
        val_metrics.update(val_gpu_count=total_gpus, val_tensor_parallel_size=tp_size,
                           val_rollout_replicas=total_gpus // tp_size,
                           val_batch_size=self.config.data.val_batch_size,
                           val_enforce_eager=int(self.config.solver_actor_rollout_ref.rollout.get("enforce_eager", True)),
                           val_stop_at_search=int(self.config.solver_actor_rollout_ref.rollout.get("val_stop_at_search", False)))
        assert val_metrics, f"{val_metrics=}"
        pprint(f"Initial validation metrics: {val_metrics}")
        print("step:0 - " + " - ".join(f"{key}:{value}" for key, value in val_metrics.items()))
        return val_metrics
