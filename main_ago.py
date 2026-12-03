# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

import os
import re
import socket
from typing import List

import hydra
import ray
from omegaconf import OmegaConf
import torch
import numpy as np

import copy

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractSampler
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.ppo.reward import load_reward_manager
from verl.utils.device import is_cuda_available
from verl.utils.import_utils import load_extern_type
from verl.trainer.ppo.core_algos import AdvantageEstimator

from trainer.ago_ray_trainer import AgoRayPPOTrainer
from utils import qa_em
import swanlab


class RewardManager():
    """The reward manager.
    """

    def __init__(
        self,
        tokenizer,
        num_examine,
        format_score=0.,
        test_log_dir=None,
        use_tool_reward=True,
        tool_penalty_coef=0.1,
        tool_warmup_steps=20,
        invalid_information_penalty=-0.5,
        validation_log_decode_limit=None,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.format_score = format_score
        self.validate_times = 0
        self.test_log_dir = test_log_dir or os.path.join(".", "test_log")
        self.use_tool_reward = use_tool_reward
        self.tool_penalty_coef = float(tool_penalty_coef)
        self.tool_warmup_steps = int(tool_warmup_steps)
        self.invalid_information_penalty = float(invalid_information_penalty)
        self.validation_log_decode_limit = validation_log_decode_limit

    def __call__(self, data: DataProto) -> torch.Tensor:
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        search_nums = data.non_tensor_batch.get("search_nums", None)
        raw_correctness_rewards = np.zeros(len(data), dtype=np.float32)
        correctness_rewards = np.zeros(len(data), dtype=np.float32)
        tool_cost_rewards = np.zeros(len(data), dtype=np.float32)
        tool_cost_rates = np.zeros(len(data), dtype=np.float32)
        tool_reward_active = np.zeros(len(data), dtype=np.float32)
        invalid_information_rewards = np.zeros(len(data), dtype=np.float32)
        invalid_information_flags = np.zeros(len(data), dtype=np.float32)

        global_step = data.meta_info.get("global_steps", data.meta_info.get("global_step", None))
        if global_step is None:
            global_step = self.tool_warmup_steps + 1
        global_step = int(global_step)
        apply_tool_reward = (
            self.use_tool_reward
            and self.num_examine == 0
            and global_step > self.tool_warmup_steps
        )
        require_search_nums = self.use_tool_reward and self.num_examine == 0

        if require_search_nums:
            if search_nums is None:
                raise KeyError("search_nums is required when tool_reward.enable is true")
            assert len(search_nums) == len(reward_tensor), "search_nums length must be equal to batch size"

            # The solver assigns one uid before repeating each input for rollout.
            # Different pool questions share proposer_idx=-1, even after batch reordering.
            uids = data.non_tensor_batch.get("uid")
            if uids is None:
                uids = data.non_tensor_batch.get("proposer_idx")
                if uids is None or np.any(np.asarray(uids) < 0):
                    raise ValueError("Tool reward requires a solver uid for rows without a valid proposer_idx")
            unique_uids, group_ids = np.unique(uids, return_inverse=True)
            group_max = np.full(len(unique_uids), -np.inf)
            np.maximum.at(group_max, group_ids, search_nums)
            data.non_tensor_batch["max_search_num"] = group_max[group_ids]

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            # select rm_score
            def _select_rm_score_fn(data_source):
                if data_source in ['nq', 'triviaqa', 'popqa', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle']:
                    return qa_em.compute_score_em
                else:
                    raise NotImplementedError
            
            if 'data_source' in data_item.non_tensor_batch:
                data_source = data_item.non_tensor_batch['data_source']
            else:
                data_source = 'nq'
            compute_score_fn = _select_rm_score_fn(data_source)

            raw_correctness_score = float(
                compute_score_fn(solution_str=sequences_str, ground_truth=ground_truth, format_score=self.format_score)
            )
            correctness_score = raw_correctness_score
            score = correctness_score
            tool_cost_reward = 0.0
            tool_cost_rate = 0.0
            invalid_information_reward = 0.0
            invalid_information = 0.0

            responses_with_info_mask = data_item.batch.get("responses_with_info_mask", None)
            if responses_with_info_mask is not None:
                masked_response_ids = responses_with_info_mask[:valid_response_length]
                pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
                if pad_token_id is not None:
                    masked_response_ids = masked_response_ids[masked_response_ids != pad_token_id]
                generated_response_str = self.tokenizer.decode(masked_response_ids, skip_special_tokens=True)
                if re.search(r"</?information>", generated_response_str, re.IGNORECASE):
                    invalid_information = 1.0
                    correctness_score = 0.0
                    score = correctness_score
                    if self.num_examine == 0:
                        invalid_information_reward = self.invalid_information_penalty
                        score = invalid_information_reward

            if require_search_nums:
                assert len(search_nums) == len(data), "search_nums length must be equal to batch size when num_examine is 0"
                tool_score = 1.0 * search_nums[i] / (data.non_tensor_batch["max_search_num"][i] + 1)
                tool_cost_rate = float(tool_score)
                if apply_tool_reward and invalid_information <= 0.0:
                    tool_cost_reward = float(-self.tool_penalty_coef * correctness_score * tool_score)
                    score += tool_cost_reward

            raw_correctness_rewards[i] = raw_correctness_score
            correctness_rewards[i] = correctness_score
            tool_cost_rewards[i] = tool_cost_reward
            tool_cost_rates[i] = tool_cost_rate
            tool_reward_active[i] = float(apply_tool_reward)
            invalid_information_rewards[i] = invalid_information_reward
            invalid_information_flags[i] = invalid_information

            reward_tensor[i, valid_response_length - 1] = score
            # all_scores.append(score)

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                # print(sequences_str)

        data.non_tensor_batch["raw_correctness_reward"] = raw_correctness_rewards
        data.non_tensor_batch["correctness_reward"] = correctness_rewards
        data.non_tensor_batch["protocol_valid_correctness_reward"] = correctness_rewards
        data.non_tensor_batch["tool_cost_reward"] = tool_cost_rewards
        data.non_tensor_batch["tool_cost_rate"] = tool_cost_rates
        data.non_tensor_batch["tool_reward_active"] = tool_reward_active
        data.non_tensor_batch["invalid_information_reward"] = invalid_information_rewards
        data.non_tensor_batch["invalid_information"] = invalid_information_flags

        if self.num_examine == 1:
            # log validation prompts
            log_rows = self.validation_log_decode_limit
            prompts = self.tokenizer.batch_decode(data.batch["input_ids"][:log_rows, :4096], skip_special_tokens=True)
            # log validation response
            answers = self.tokenizer.batch_decode(data.batch["responses"][:log_rows], skip_special_tokens=True)
            rw = reward_tensor.sum(-1)

            self.validate_times += 1
            os.makedirs(self.test_log_dir, exist_ok=True)
            validate_log_path = os.path.join(self.test_log_dir, "validate.txt")
            with open(validate_log_path, 'a+') as f:
                f.write(f'{self.validate_times} Validate info: \n \n')
                for i in range(min(20, len(answers))):
                    f.write(f'No.{i}:\n \n')
                    f.write(f'Prompt: {prompts[i]}\n \n')
                    f.write(f'Answer: {answers[i]}\n \n')
                    f.write(f'Gold Answer: {data[i].non_tensor_batch["reward_model"]["ground_truth"]["target"][0]}\n \n')
                    f.write(f'Score: {rw[i].item()}\n \n')

                f.write('\n \n \n \n')

        return reward_tensor


@hydra.main(config_path="config", config_name="ago_trainer", version_base=None)
def main(config):
    """Main entry point for PPO training with Hydra configuration management.

    Args:
        config_dict: Hydra configuration dictionary containing training parameters.
    """
    run_ago(config)


# Define a function to run the PPO-like training process
def run_ago(config) -> None:
    """Initialize Ray cluster and run distributed PPO training process.

    Args:
        config: Training configuration object containing all necessary parameters
                for distributed PPO training including Ray initialization settings,
                model paths, and training hyperparameters.
    """
    # Check if Ray is not initialized
    if not ray.is_initialized():
        # Initialize Ray with a local cluster configuration
        # Set environment variables in the runtime environment to control tokenizer parallelism,
        # NCCL debug level, VLLM logging level, and allow runtime LoRA updating
        # `num_cpus` specifies the number of CPU cores Ray can use, obtained from the configuration
        runtime_env = get_ppo_ray_runtime_env()
        runtime_env.setdefault("env_vars", {})
        runtime_env["env_vars"]["SWANLAB_MODE"] = os.environ.get("SWANLAB_MODE", "offline")
        ray.init(
            runtime_env=runtime_env,
            num_cpus=config.ray_init.num_cpus,
        )
    
    # Create a remote instance of the TaskRunner class, and
    # Execute the `run` method of the TaskRunner instance remotely and wait for it to complete
    if (
        is_cuda_available
        and config.trainer.get("profile_steps") is not None
        and len(config.trainer.get("profile_steps", [])) > 0
    ):
        nsight_options = OmegaConf.to_container(config.trainer.controller_nsight_options)
        runner = TaskRunner.options(runtime_env={"nsight": nsight_options}).remote()
    else:
        runner = TaskRunner.remote()
    ray.get(runner.run.remote(config))

    # [Optional] get the path of the timeline trace file from the configuration, default to None
    # This file is used for performance analysis
    timeline_json_file = config.ray_init.get("timeline_json_file", None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)


@ray.remote(num_cpus=1)  # please make sure main_task is not scheduled on head
class TaskRunner:
    """Ray remote class for executing distributed PPO training tasks.

    This class encapsulates the main training logic and runs as a Ray remote actor
    to enable distributed execution across multiple nodes and GPUs.
    """

    def run(self, config):
        """Execute the main PPO training workflow.

        This method sets up the distributed training environment, initializes
        workers, datasets, and reward functions, then starts the training process.

        Args:
            config: Training configuration object containing all parameters needed
                   for setting up and running the PPO training process.
        """
        # Print the final configuration after role-specific actor rollout configs are materialized.
        from pprint import pprint

        from omegaconf import OmegaConf, open_dict

        from verl.utils.fs import copy_to_local

        print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")

        def build_role_actor_rollout_ref(role_key: str):
            shared_cfg = OmegaConf.create(OmegaConf.to_container(config.actor_rollout_ref, resolve=False))
            role_cfg = config.get(role_key, OmegaConf.create())
            role_cfg = OmegaConf.create(OmegaConf.to_container(role_cfg, resolve=True))
            merged_cfg = OmegaConf.merge(shared_cfg, role_cfg)

            with open_dict(merged_cfg):
                if merged_cfg.model.get("tokenizer_path", None) is None:
                    merged_cfg.model.tokenizer_path = merged_cfg.model.path

            resolve_root = OmegaConf.create(
                {
                    "data": OmegaConf.to_container(config.data, resolve=True),
                    "actor_rollout_ref": merged_cfg,
                    role_key: merged_cfg,
                }
            )
            OmegaConf.resolve(resolve_root)
            return OmegaConf.create(OmegaConf.to_container(resolve_root[role_key], resolve=True))

        with open_dict(config):
            config.proposer_actor_rollout_ref = build_role_actor_rollout_ref("proposer_actor_rollout_ref")
            config.solver_actor_rollout_ref = build_role_actor_rollout_ref("solver_actor_rollout_ref")

        with open_dict(config.trainer):
            if config.trainer.get("test_log_dir", None) is None:
                config.trainer.test_log_dir = os.path.join(
                    "test_log", str(config.trainer.experiment_name)
                )

        OmegaConf.resolve(config)
        pprint(OmegaConf.to_container(config, resolve=True))

        def init_actor_model(config_ref):
            # Download the checkpoint from HDFS to the local machine.
            # `use_shm` determines whether to use shared memory, which could lead to faster model loading if turned on
            use_shm = config_ref.model.get("use_shm", False)
            local_path = copy_to_local(
                config_ref.model.path, use_shm=use_shm
            )
            tokenizer_path = config_ref.model.get("tokenizer_path", None) or config_ref.model.path
            tokenizer_local_path = (
                local_path
                if tokenizer_path == config_ref.model.path
                else copy_to_local(tokenizer_path, use_shm=use_shm)
            )

            # Instantiate the tokenizer and processor.
            from verl.utils import hf_processor, hf_tokenizer

            trust_remote_code = config_ref.model.get(
                "trust_remote_code", config.data.get("trust_remote_code", False)
            )
            tokenizer = hf_tokenizer(tokenizer_local_path, trust_remote_code=trust_remote_code)
            # Used for multimodal LLM, could be None
            processor = hf_processor(tokenizer_local_path, trust_remote_code=trust_remote_code, use_fast=True)

            # Define worker classes based on the actor strategy.
            if config_ref.actor.strategy in {"fsdp", "fsdp2"}:
                from verl.single_controller.ray import RayWorkerGroup
                from workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker

                use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")
                if use_legacy_worker_impl in ["auto", "enable"]:
                    # import warnings
                    # warnings.warn(f"Legacy worker impl is going to be deprecated, will be removed in the future. \
                    #   Please set trainer.use_legacy_worker_impl = false to switch to the new worker implementation.")
                    from workers.fsdp_workers import CriticWorker
                elif use_legacy_worker_impl == "disable":
                    from verl.workers.roles import CriticWorker

                    print("Using new worker implementation")
                else:
                    raise ValueError(f"Invalid use_legacy_worker_impl: {use_legacy_worker_impl}")

                actor_rollout_cls = (
                    AsyncActorRolloutRefWorker
                    if config_ref.rollout.mode == "async"
                    else ActorRolloutRefWorker
                )
                ray_worker_group_cls = RayWorkerGroup
                ref_actor = ActorRolloutRefWorker
                critic = CriticWorker

            elif config_ref.actor.strategy == "megatron":
                from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
                from verl.workers.megatron_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

                actor_rollout_cls = (
                    AsyncActorRolloutRefWorker
                    if config_ref.rollout.mode == "async"
                    else ActorRolloutRefWorker
                )
                ray_worker_group_cls = NVMegatronRayWorkerGroup
                ref_actor = ActorRolloutRefWorker
                critic = CriticWorker   
            else:
                raise NotImplementedError
            
            return {
                "tokenizer": tokenizer,
                "processor": processor,
                "actor_cls": actor_rollout_cls,
                "ref_actor_cls": ref_actor,
                "critic_cls": critic,
                "ray_worker_group_cls": ray_worker_group_cls,
            }
        
        # Initialize proposer and solver
        proposer = init_actor_model(config.proposer_actor_rollout_ref)
        solver = init_actor_model(config.solver_actor_rollout_ref)

        solver_tokenizer = solver["tokenizer"]
        solver_processor = solver["processor"]
        ray_worker_group_cls = solver["ray_worker_group_cls"]
        if proposer["ray_worker_group_cls"] is not solver["ray_worker_group_cls"]:
            raise NotImplementedError("proposer and solver must use the same ray worker group class for now")

        from verl.trainer.ppo.ray_trainer import ResourcePoolManager
        from trainer.ago_ray_trainer import Role

        # Map roles to their corresponding remote worker classes.
        role_worker_mapping = {
            Role.ActorRollout_1: ray.remote(proposer["actor_cls"]),
            Role.Critic_1: ray.remote(proposer["critic_cls"]),
            Role.ActorRollout_2: ray.remote(solver["actor_cls"]),
            Role.Critic_2: ray.remote(solver["critic_cls"]),
        }

        # Define the resource pool specification.
        # Map roles to the resource pool.
        proposer_pool_id = "proposer_pool"
        solver_pool_id = "solver_pool"
        resource_pool_spec = {
            proposer_pool_id: [config.trainer.n_gpus_per_node // 2] * config.trainer.nnodes,
            solver_pool_id: [config.trainer.n_gpus_per_node // 2] * config.trainer.nnodes,
        }

        mapping = {
            Role.ActorRollout_1: proposer_pool_id,
            Role.ActorRollout_2: solver_pool_id,
        }

        if config.proposer_algorithm.adv_estimator == AdvantageEstimator.GAE:
            mapping[Role.Critic_1] = proposer_pool_id
        if config.solver_algorithm.adv_estimator == AdvantageEstimator.GAE:
            mapping[Role.Critic_2] = solver_pool_id

        # We should adopt a multi-source reward function here:
        # - for rule-based rm, we directly call a reward score
        # - for model-based rm, we call a model
        # - for code related prompt, we send to a sandbox if there are test cases
        # finally, we combine all the rewards together
        # The reward type depends on the tag of the data
        if config.reward_model.enable:  # 暂时不考虑有奖励模型的情况！！！
            config.proposer_reward_model = copy.deepcopy(config.reward_model)
            config.solver_reward_model = copy.deepcopy(config.reward_model)
            if config.reward_model.strategy in {"fsdp", "fsdp2"}:
                from workers.fsdp_workers import RewardModelWorker
            elif config.reward_model.strategy == "megatron":
                from verl.workers.megatron_workers import RewardModelWorker
            else:
                raise NotImplementedError
            role_worker_mapping[Role.RewardModel_1] = ray.remote(RewardModelWorker)
            role_worker_mapping[Role.RewardModel_1] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel_1] = proposer_pool_id
            mapping[Role.RewardModel_2] = solver_pool_id

        # Add a reference policy worker if KL loss or KL reward is used.
        if config.proposer_algorithm.use_kl_in_reward or config.proposer_actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy_1] = ray.remote(proposer["ref_actor_cls"])
            mapping[Role.RefPolicy_1] = proposer_pool_id
        if config.solver_algorithm.use_kl_in_reward or config.solver_actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy_2] = ray.remote(solver["ref_actor_cls"])
            mapping[Role.RefPolicy_2] = solver_pool_id


        # Load the reward manager for training and validation.
        tool_reward_cfg = config.get("tool_reward", {}) or {}
        use_tool_reward = tool_reward_cfg.get("enable", True)
        if isinstance(use_tool_reward, str):
            use_tool_reward = use_tool_reward.lower() not in {"0", "false", "no", "off"}
        else:
            use_tool_reward = bool(use_tool_reward)
        tool_penalty_coef = float(tool_reward_cfg.get("penalty_coef", 0.1))
        tool_warmup_steps = int(tool_reward_cfg.get("warmup_steps", 20))
        invalid_information_penalty = float(tool_reward_cfg.get("invalid_information_penalty", -0.5))
        reward_fn = RewardManager(
            tokenizer=solver_tokenizer,
            num_examine=0,
            test_log_dir=config.trainer.test_log_dir,
            use_tool_reward=use_tool_reward,
            tool_penalty_coef=tool_penalty_coef,
            tool_warmup_steps=tool_warmup_steps,
            invalid_information_penalty=invalid_information_penalty,
        )
        val_reward_fn = RewardManager(
            tokenizer=solver_tokenizer,
            num_examine=1,
            test_log_dir=config.trainer.test_log_dir,
            use_tool_reward=use_tool_reward,
            tool_penalty_coef=tool_penalty_coef,
            tool_warmup_steps=tool_warmup_steps,
            invalid_information_penalty=invalid_information_penalty,
        )
        
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        from verl.utils.dataset.rl_dataset import collate_fn

        # Create training and validation datasets.
        train_dataset = create_rl_dataset(
            config.data.train_files, config.data, solver_tokenizer, solver_processor, is_train=True
        )
        val_dataset = create_rl_dataset(
            config.data.val_files, config.data, solver_tokenizer, solver_processor, is_train=False
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        # Initialize the PPO trainer.
        trainer = AgoRayPPOTrainer(
            config=config,
            tokenizer=solver_tokenizer,
            processor=solver_processor,
            proposer_tokenizer=proposer["tokenizer"],
            proposer_processor=proposer["processor"],
            solver_tokenizer=solver_tokenizer,
            solver_processor=solver_processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn_solver=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
        )
        # Initialize the workers of the trainer.
        trainer.init_workers()
        # Start the training process.
        trainer.fit()


def create_rl_dataset(data_paths, data_config, tokenizer, processor, is_train=True):
    """Create a dataset.

    Arguments:
        data_paths: List of paths to data files.
        data_config: The data config.
        tokenizer (Tokenizer): The tokenizer.
        processor (Processor): The processor.

    Returns:
        dataset (Dataset): The dataset.
    """
    from torch.utils.data import Dataset

    from verl.utils.dataset.rl_dataset import RLHFDataset

    # Check if a custom dataset class is specified in the data configuration
    # and if the path to the custom class is provided
    if "custom_cls" in data_config and data_config.custom_cls.get("path", None) is not None:
        # Dynamically load the custom dataset class
        dataset_cls = load_extern_type(data_config.custom_cls.path, data_config.custom_cls.name)
        # Verify that the custom dataset class inherits from torch.utils.data.Dataset
        if not issubclass(dataset_cls, Dataset):
            raise TypeError(
                f"The custom dataset class '{data_config.custom_cls.name}' from "
                f"'{data_config.custom_cls.path}' must inherit from torch.utils.data.Dataset"
            )
    elif "datagen" in data_config and data_config.datagen.get("path", None) is not None and is_train:
        # If a data generation strategy is specified, use the DynamicGenDataset class
        from verl.utils.dataset.dynamicgen_dataset import DynamicGenDataset

        dataset_cls = DynamicGenDataset
        print("Using DynamicGenDataset for data generation.")

    else:
        # Use the default RLHFDataset class if no custom class is specified
        dataset_cls = RLHFDataset
    print(f"Using dataset class: {dataset_cls.__name__}")

    # Instantiate the dataset using the determined dataset class
    dataset = dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=data_config,
    )

    return dataset


def create_rl_sampler(data_config, dataset):
    """Create a sampler for the dataset.

    Arguments:
        data_config: The data config.
        dataset (Dataset): The dataset.

    Returns:
        sampler (Sampler): The sampler.
    """
    import torch
    from torch.utils.data import RandomSampler, SequentialSampler

    if data_config.sampler is not None and data_config.sampler.get("class_path", None) is not None:
        curriculum_class = load_extern_type(
            data_config.sampler.class_path,
            data_config.sampler.class_name,
        )
        sampler = curriculum_class(
            data_source=dataset,
            data_config=data_config,
        )
        assert isinstance(sampler, AbstractSampler)
        assert data_config.get("dataloader_num_workers", 8) == 0, (
            "If using curriculum, num_workers must be 0 to prevent data caching. "
            "If the dataloader caches data before the batch is done the "
            "curriculum sampler won't have the opportunity to reorder it. "
        )

    # Use a sampler to facilitate checkpoint resumption.
    # If shuffling is enabled in the data configuration, create a random sampler.
    elif data_config.shuffle:
        train_dataloader_generator = torch.Generator()
        train_dataloader_generator.manual_seed(data_config.get("seed", 1))
        sampler = RandomSampler(data_source=dataset, generator=train_dataloader_generator)
    else:
        # If shuffling is disabled, use a sequential sampler to iterate through the dataset in order.
        sampler = SequentialSampler(data_source=dataset)

    return sampler


if __name__ == "__main__":
    swanlab_mode = os.environ.get("SWANLAB_MODE", "offline").lower()
    if swanlab_mode in {"cloud", "online"}:
        swanlab.login(api_key=os.environ.get("SWANLAB_API_KEY"), save=True)
    main()
