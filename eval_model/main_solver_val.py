import os
import tempfile
import socket
from pprint import pprint

import hydra
import ray
from omegaconf import OmegaConf, open_dict
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.trainer.ppo.ray_trainer import ResourcePoolManager
from verl.utils.device import is_cuda_available
from verl.utils.fs import copy_to_local
from verl.utils.import_utils import load_extern_type

from main_ago import RewardManager, create_rl_dataset
from trainer.ago_ray_trainer import Role
from eval_model.solver_only_trainer import SolverOnlyValTrainer


def _build_solver_actor_rollout_ref(config):
    shared_cfg = OmegaConf.create(OmegaConf.to_container(config.actor_rollout_ref, resolve=False))
    role_cfg = config.get("solver_actor_rollout_ref", OmegaConf.create())
    role_cfg = OmegaConf.create(OmegaConf.to_container(role_cfg, resolve=True))
    merged_cfg = OmegaConf.merge(shared_cfg, role_cfg)

    with open_dict(merged_cfg):
        if merged_cfg.model.get("tokenizer_path", None) is None:
            merged_cfg.model.tokenizer_path = merged_cfg.model.path
        if OmegaConf.select(merged_cfg, "actor.strategy") in {"fsdp", "fsdp2"}:
            merged_cfg.rollout.val_rollout_only = config.trainer.get("val_rollout_only", True)
        if (config.trainer.get("val_disable_logprobs", True)
                and merged_cfg.rollout.name == "vllm"
                and merged_cfg.rollout.get("mode", "sync") == "sync"):
            # logprobs=0 still asks vLLM for the chosen token's log probability.
            # Validation scores text and never consumes rollout logprobs.
            merged_cfg.rollout.logprobs = None
            merged_cfg.rollout.prompt_logprobs = None
            merged_cfg.rollout.calculate_log_probs = False
        if config.trainer.get("val_stop_at_search", False):
            if (not config.get("do_search", True)
                    or merged_cfg.rollout.name != "vllm"
                    or merged_cfg.rollout.get("mode", "sync") != "sync"
                    or merged_cfg.actor.strategy not in {"fsdp", "fsdp2"}):
                raise ValueError("val_stop_at_search requires search evaluation with synchronous FSDP/vLLM")
            existing_stop = merged_cfg.rollout.get("stop", None)
            if existing_stop and existing_stop not in ("</search>", ["</search>"]):
                raise ValueError("val_stop_at_search cannot replace an existing different stop rule")
            # The controller always discards everything AFTER the first search
            # closing tag, even when an answer precedes it. Stopping at answer
            # would change that priority; stop ONLY at search.
            merged_cfg.rollout.stop = ["</search>"]
            merged_cfg.rollout.detokenize = True
            merged_cfg.rollout.skip_special_tokens = True
            merged_cfg.rollout.include_stop_str_in_output = True
            merged_cfg.rollout.val_stop_at_search = True
            # With detokenization enabled, the engine must use the same tokenizer
            # as the controller (merged checkpoints may have different assets).
            engine_tokenizer = OmegaConf.select(merged_cfg, "rollout.engine_kwargs.vllm.tokenizer")
            if engine_tokenizer is not None and engine_tokenizer != merged_cfg.model.tokenizer_path:
                raise ValueError("val_stop_at_search requires matching engine and solver tokenizer paths")
            OmegaConf.update(merged_cfg, "rollout.engine_kwargs.vllm.tokenizer",
                             merged_cfg.model.tokenizer_path, force_add=True)

    resolve_root = OmegaConf.create(
        {
            "data": OmegaConf.to_container(config.data, resolve=True),
            "actor_rollout_ref": merged_cfg,
            "solver_actor_rollout_ref": merged_cfg,
        }
    )
    OmegaConf.resolve(resolve_root)
    return OmegaConf.create(OmegaConf.to_container(resolve_root["solver_actor_rollout_ref"], resolve=True))


def _init_actor_model(config, config_ref):
    use_shm = config_ref.model.get("use_shm", False)
    local_path = copy_to_local(config_ref.model.path, use_shm=use_shm)
    tokenizer_path = config_ref.model.get("tokenizer_path", None) or config_ref.model.path
    tokenizer_local_path = (
        local_path if tokenizer_path == config_ref.model.path else copy_to_local(tokenizer_path, use_shm=use_shm)
    )

    from verl.utils import hf_processor, hf_tokenizer

    trust_remote_code = config_ref.model.get(
        "trust_remote_code",
        config.data.get("trust_remote_code", False),
    )
    tokenizer = hf_tokenizer(tokenizer_local_path, trust_remote_code=trust_remote_code)
    processor = hf_processor(tokenizer_local_path, trust_remote_code=trust_remote_code, use_fast=True)

    if config_ref.actor.strategy in {"fsdp", "fsdp2"}:
        from verl.single_controller.ray import RayWorkerGroup
        from workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker

        actor_rollout_cls = (
            AsyncActorRolloutRefWorker
            if config_ref.rollout.mode == "async"
            else ActorRolloutRefWorker
        )
        ray_worker_group_cls = RayWorkerGroup
    elif config_ref.actor.strategy == "megatron":
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        from verl.workers.megatron_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker

        actor_rollout_cls = (
            AsyncActorRolloutRefWorker
            if config_ref.rollout.mode == "async"
            else ActorRolloutRefWorker
        )
        ray_worker_group_cls = NVMegatronRayWorkerGroup
    else:
        raise NotImplementedError(f"Unsupported actor strategy: {config_ref.actor.strategy}")

    return {
        "tokenizer": tokenizer,
        "processor": processor,
        "actor_cls": actor_rollout_cls,
        "ray_worker_group_cls": ray_worker_group_cls,
    }


@ray.remote(num_cpus=1)
class SolverOnlyTaskRunner:
    def run(self, config):
        print(f"SolverOnlyTaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")

        with open_dict(config):
            config.solver_actor_rollout_ref = _build_solver_actor_rollout_ref(config)
            if config.trainer.get("test_log_dir", None) is None:
                config.trainer.test_log_dir = os.path.join(
                    "test_log",
                    str(config.trainer.experiment_name),
                )

        OmegaConf.resolve(config)
        pprint(OmegaConf.to_container(config, resolve=True))

        solver = _init_actor_model(config, config.solver_actor_rollout_ref)
        solver_tokenizer = solver["tokenizer"]
        solver_processor = solver["processor"]

        role_worker_mapping = {
            Role.ActorRollout_2: ray.remote(solver["actor_cls"]),
        }
        solver_pool_id = "solver_pool"
        resource_pool_spec = {
            solver_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout_2: solver_pool_id,
        }

        if config.solver_algorithm.adv_estimator == AdvantageEstimator.GAE:
            raise NotImplementedError("solver-only validation does not initialize solver critic")

        tool_reward_cfg = config.get("tool_reward", {}) or {}
        use_tool_reward = tool_reward_cfg.get("enable", True)
        if isinstance(use_tool_reward, str):
            use_tool_reward = use_tool_reward.lower() not in {"0", "false", "no", "off"}
        else:
            use_tool_reward = bool(use_tool_reward)
        tool_penalty_coef = float(tool_reward_cfg.get("penalty_coef", 0.1))
        tool_warmup_steps = int(tool_reward_cfg.get("warmup_steps", 20))
        invalid_information_penalty = float(tool_reward_cfg.get("invalid_information_penalty", -0.5))
        val_reward_fn = RewardManager(
            tokenizer=solver_tokenizer,
            num_examine=1,
            test_log_dir=config.trainer.test_log_dir,
            use_tool_reward=use_tool_reward,
            tool_penalty_coef=tool_penalty_coef,
            tool_warmup_steps=tool_warmup_steps,
            invalid_information_penalty=invalid_information_penalty,
            validation_log_decode_limit=20,
        )

        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        from verl.utils.dataset.rl_dataset import collate_fn

        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            solver_tokenizer,
            solver_processor,
            is_train=False,
        )

        trainer = SolverOnlyValTrainer(
            config=config,
            solver_tokenizer=solver_tokenizer,
            solver_processor=solver_processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=solver["ray_worker_group_cls"],
            val_reward_fn=val_reward_fn,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
        )
        trainer.init_workers()
        trainer.fit()


@hydra.main(config_path="../config", config_name="ago_trainer", version_base=None)
def main(config):
    if not OmegaConf.select(config, "data.val_files"):
        raise ValueError("Set data.val_files to your test Parquet before starting evaluation.")
    if not ray.is_initialized():
        runtime_env = get_ppo_ray_runtime_env()
        runtime_env.setdefault("env_vars", {})
        runtime_env["env_vars"]["SWANLAB_MODE"] = os.environ.get("SWANLAB_MODE", "offline")
        # Also apply explicit choices when connecting to an existing Ray cluster;
        # workers need not inherit the driver's shell environment there.
        for key in ("VLLM_ATTENTION_BACKEND", "VLLM_USE_V1", "NO_PROXY", "no_proxy"):
            if key in os.environ:
                runtime_env["env_vars"][key] = os.environ[key]
        ray_init_kwargs = {"runtime_env": runtime_env}
        address = os.environ.get("RAY_ADDRESS")
        if address and address != "local":
            ray_init_kwargs["address"] = address
        else:
            dashboard_port = os.environ.get("RAY_DASHBOARD_PORT")
            if dashboard_port:
                ray_init_kwargs.update(
                    address="local", include_dashboard=True,
                    dashboard_port=int(dashboard_port),
                    _temp_dir=tempfile.mkdtemp(prefix="zestval_", dir=os.environ.get("RAY_TMP_ROOT", "/tmp")),
                )
            ray_num_cpus = OmegaConf.select(config, "ray_init.num_cpus", default=None)
            if ray_num_cpus is not None:
                ray_init_kwargs["num_cpus"] = ray_num_cpus
        ray.init(**ray_init_kwargs)

    # The driver collects the controller's per-example logs from its local disk.
    runner_options = {"scheduling_strategy": NodeAffinitySchedulingStrategy(
        node_id=ray.get_runtime_context().get_node_id(), soft=False,
    )}
    if (
        is_cuda_available
        and config.trainer.get("profile_steps") is not None
        and len(config.trainer.get("profile_steps", [])) > 0
    ):
        nsight_options = OmegaConf.to_container(config.trainer.controller_nsight_options)
        runner_options["runtime_env"] = {"nsight": nsight_options}
    runner = SolverOnlyTaskRunner.options(**runner_options).remote()

    ray.get(runner.run.remote(config))

    timeline_json_file = OmegaConf.select(config, "ray_init.timeline_json_file", default=None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)


if __name__ == "__main__":
    main()
