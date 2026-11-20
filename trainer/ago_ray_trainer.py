import json
import math
import os
import random
import re
import time
import uuid
from collections import deque, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, List, Optional, Tuple

import copy

import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls

from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.debug import marked_timer
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.tracking import ValidationGenerationsLogger
import verl.utils.torch_functional as verl_F

from verl.trainer.ppo.ray_trainer import RayPPOTrainer, ResourcePoolManager, compute_advantage, compute_response_mask
from llm_agent.generation import (
    DEFAULT_INVALID_ACTION_FEEDBACK,
    LLMGenerationManager,
    GenerationConfig,
)
from utils.prompt_prefix import make_prefix_for_proposer_answer, make_prefix_for_proposer_question, make_prefix_for_solver
from utils.dataset_sampler import ValidQuestionSampler
from utils.qa_em_format import extract_solution, format_score_compute
from utils.answer_filtration import (
    answer_pre_retrieval_filter_reason,
    retrieval_filter_reason,
)
from utils.solver_audit import SolverAuditWriter, collect_solver_audit_records, snapshot_evidence
from utils.spacy_runtime import SpacyRuntimeError, get_spacy_ner_nlp
from utils.multihop_proposer import (
    DocumentPreprocessingCache,
    MultihopSharedCache,
    build_certified_multihop_context,
    build_context_from_path,
    contains_answer_surface_leak,
    extract_certified_payload,
    validate_question_against_certified_materials,
)


class DeferredProposerLogProbs:
    """Score original full rollout batches only when a proposer update is chosen.

    Stable source IDs survive filtering, concatenation and donor padding. The
    original balanced rows and tensor widths are kept, preserving eager-path
    microbatch construction. A cache is used for one global step only.
    """

    row_key = "_proposer_logprob_source_row"

    def __init__(self):
        self.batches = []
        self.row_count = 0
        self.scores = None
        self.score_meta_info = {}

    def defer(self, batch):
        if self.scores is not None:
            raise RuntimeError("Cannot defer generation after proposer logprobs were materialized")
        size = len(batch.batch)
        batch.non_tensor_batch[self.row_key] = np.arange(self.row_count, self.row_count + size, dtype=np.int64)
        # DataProto.__getstate__ consolidates self.batch during deepcopy;
        # TensorDict >= 0.10 locks that result, breaking later reward writes.
        # Clone the fields directly so the live batch stays writable and the
        # saved model inputs remain independent of filtering/padding mutations.
        self.batches.append(DataProto(
            batch=batch.batch.clone(),
            non_tensor_batch=deepcopy(batch.non_tensor_batch),
            meta_info=deepcopy(batch.meta_info),
        ))
        self.row_count += size
        return batch

    def materialize(self, batch, compute, timing, metrics):
        if self.row_key not in batch.non_tensor_batch:
            raise RuntimeError("Deferred proposer update lost its source-row IDs")
        if self.scores is None:
            scores = {}
            for original in self.batches:
                original_meta_keys = set(original.meta_info)
                scored, round_timing, round_metrics = compute(original, {}, {}, role="proposer")
                # Logprob workers return temperature in metadata, which the
                # eager union propagates to update_actor. Do not copy unrelated
                # per-round metadata (e.g. global_token_num) over the final batch.
                for key in set(scored.meta_info).difference(original_meta_keys) | {"temperature"}:
                    if key in scored.meta_info:
                        self.score_meta_info[key] = deepcopy(scored.meta_info[key])
                for key, value in round_timing.items():
                    timing[key] = timing.get(key, 0.0) + value
                metrics.update(round_metrics)
                for key in ("old_log_probs", "ref_log_prob"):
                    if key in scored.batch:
                        rows = scores.setdefault(key, {})
                        for row, source_id in enumerate(original.non_tensor_batch[self.row_key]):
                            rows[int(source_id)] = scored.batch[key][row].detach().clone()
            if "old_log_probs" not in scores:
                raise RuntimeError("Deferred proposer scoring did not return old_log_probs")
            self.scores = scores
            self.batches.clear()
        source_ids = [int(row) for row in batch.non_tensor_batch[self.row_key]]
        width = int(batch.batch["responses"].shape[-1])
        for key, scores in self.scores.items():
            rows = []
            for source_id in source_ids:
                if source_id not in scores:
                    raise RuntimeError(f"Unknown deferred proposer source row: {source_id}")
                score = scores[source_id]
                if score.ndim != 1 or score.shape[0] > width:
                    raise RuntimeError("Deferred proposer response width changed incompatibly")
                rows.append(torch.nn.functional.pad(score, (0, width - score.shape[0])))
            batch.batch[key] = torch.stack(rows)
        batch.meta_info.update(deepcopy(self.score_meta_info))
        metrics["performance/proposer_logprob_computed"] = 1
        metrics["performance/proposer_logprob_computed_rows"] = self.row_count
        return batch


WorkerType = type[Worker]

class Role(Enum):
    # The models of the proposer
    Actor_1 = 0
    Rollout_1 = 1
    ActorRollout_1 = 2
    Critic_1 = 3
    RefPolicy_1 = 4
    RewardModel_1 = 5
    ActorRolloutRef_1 = 6

    # The models of the solver
    Actor_2 = 7
    Rollout_2 = 8
    ActorRollout_2 = 9
    Critic_2 = 10
    RefPolicy_2 = 11
    RewardModel_2 = 12
    ActorRolloutRef_2 = 13


def parse_config_bool(value, default: bool = False, name: str = "config") -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1", "yes", "y", "on"}:
            return True
        if normalized in {"false", "0", "no", "n", "off", ""}:
            return False
        raise ValueError(f"{name} must be a boolean value, got {value!r}")
    return bool(value)


def check_spacy_model_loadable(spacy_model: str) -> Tuple[bool, str, str, float]:
    start = time.perf_counter()
    try:
        get_spacy_ner_nlp(spacy_model)
        import spacy

        return True, "", str(getattr(spacy, "__version__", "")), time.perf_counter() - start
    except Exception as exc:
        spacy_version = ""
        try:
            import spacy

            spacy_version = str(getattr(spacy, "__version__", ""))
        except Exception:
            pass
        return False, repr(exc), spacy_version, time.perf_counter() - start


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty='kl'):
    responses = data.batch['responses']
    response_length = responses.size(1)
    token_level_scores = data.batch['token_level_scores']
    batch_size = data.batch.batch_size[0]
    attention_mask = data.batch['info_mask'] if 'info_mask' in data.batch else data.batch['attention_mask']
    response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    if 'ref_log_prob' in data.batch.keys():
        kld = core_algos.kl_penalty(data.batch['old_log_probs'], data.batch['ref_log_prob'],
                                    kl_penalty=kl_penalty)  # (batch_size, response_length)
        kld = kld * response_mask
        beta = kl_ctrl.value
    else:
        beta = 0
        kld = torch.zeros_like(response_mask, dtype=torch.float32)

    token_level_rewards = token_level_scores - beta * kld

    current_kl = verl_F.masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch['token_level_rewards'] = token_level_rewards

    metrics = {'critic/kl': current_kl, 'critic/kl_coeff': beta}

    return data, metrics

 
import json
import random
from collections import deque
from typing import List, Union


class QABufferManager:
    """负责加载和采样QA buffer数据"""
    STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
    }

    def __init__(
        self,
        max_size: int = int(1e6),
        per_sample_nums: int = 5,
        update_from_generated_cfg=None,
        seed: int = 1,
    ):
        self.configured_max_size = int(max_size)
        self.max_size = int(max_size)
        self.per_sample_nums = per_sample_nums
        update_from_generated_cfg = update_from_generated_cfg or {}
        self.update_from_generated_enabled = parse_config_bool(
            update_from_generated_cfg.get("enable", False),
            default=False,
            name="qa_buffer.update_from_generated.enable",
        )

        # Keep the disabled path byte-for-byte close to the old behavior: a
        # maxlen deque and global random sampling. The extra indexes below are
        # only used when generated write-back is explicitly enabled.
        self.qa_data = deque(maxlen=self.max_size) if not self.update_from_generated_enabled else deque()
        self.random = random.Random(seed)

        self.extra_capacity = int(update_from_generated_cfg.get("extra_capacity", 10000))
        self.success_rate_min = float(update_from_generated_cfg.get("success_rate_min", 0.3))
        self.success_rate_max = float(update_from_generated_cfg.get("success_rate_max", 0.7))
        self.max_generated_questions_per_answer = int(
            update_from_generated_cfg.get("max_generated_questions_per_answer", 10)
        )
        self.deduplicate = parse_config_bool(
            update_from_generated_cfg.get("deduplicate", True),
            default=True,
            name="qa_buffer.update_from_generated.deduplicate",
        )
        self.fuzzy_deduplicate = parse_config_bool(
            update_from_generated_cfg.get("fuzzy_deduplicate", True),
            default=True,
            name="qa_buffer.update_from_generated.fuzzy_deduplicate",
        )
        self.duplicate_jaccard_threshold = float(
            update_from_generated_cfg.get("duplicate_jaccard_threshold", 0.80)
        )
        self.duplicate_containment_threshold = float(
            update_from_generated_cfg.get("duplicate_containment_threshold", 0.90)
        )
        self.duplicate_max_candidates = int(update_from_generated_cfg.get("duplicate_max_candidates", 128))

        self.next_sample_id = 0
        self.sample_by_id = {}
        self.question_key_counts = defaultdict(int)
        self.answer_key_counts = defaultdict(int)
        self.answer_to_ids = defaultdict(deque)
        self.generated_count_by_answer = defaultdict(int)
        self.original_size = 0
        self.generated_size = 0

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = str(text or "").lower().strip()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _normalize_question_key(cls, question: str) -> str:
        return cls._normalize_text(question)

    @classmethod
    def _normalize_answer_key(cls, answer: str) -> str:
        answer_key = cls._normalize_text(answer)
        for article in ("the ", "a ", "an "):
            if answer_key.startswith(article):
                return answer_key[len(article):].strip()
        return answer_key or "__missing_answer__"

    @classmethod
    def _question_tokens(cls, question: str):
        tokens = [
            token
            for token in cls._normalize_question_key(question).split()
            if token and token not in cls.STOPWORDS
        ]
        if not tokens:
            tokens = cls._normalize_question_key(question).split()
        return set(tokens)

    @staticmethod
    def _extract_question(sample: dict) -> str:
        if not isinstance(sample, dict):
            return ""
        return str(sample.get("Question") or sample.get("question") or "")

    @staticmethod
    def _extract_answer(sample: dict) -> str:
        if not isinstance(sample, dict):
            return ""
        return str(
            sample.get("Answer")
            or sample.get("answer")
            or sample.get("target_answer")
            or ""
        )

    def _reset_generated_indexes(self):
        self.qa_data = deque()
        self.next_sample_id = 0
        self.sample_by_id = {}
        self.question_key_counts = defaultdict(int)
        self.answer_key_counts = defaultdict(int)
        self.answer_to_ids = defaultdict(deque)
        self.generated_count_by_answer = defaultdict(int)
        self.original_size = 0
        self.generated_size = 0

    def _add_to_indexes(self, sample: dict, source: str):
        sample_id = self.next_sample_id
        self.next_sample_id += 1

        question = self._extract_question(sample)
        answer = self._extract_answer(sample)
        question_key = self._normalize_question_key(question)
        answer_key = self._normalize_answer_key(answer)

        sample["_qa_buffer_id"] = sample_id
        sample["_question_key"] = question_key
        sample["_answer_key"] = answer_key
        sample["_source"] = source
        sample["_question_tokens"] = self._question_tokens(question)

        self.sample_by_id[sample_id] = sample
        if question_key:
            self.question_key_counts[question_key] += 1
        self.answer_key_counts[answer_key] += 1
        self.answer_to_ids[answer_key].append(sample_id)

        if source == "generated":
            self.generated_size += 1
            self.generated_count_by_answer[answer_key] += 1
        else:
            self.original_size += 1

    def _remove_from_indexes(self, sample: dict):
        sample_id = sample.get("_qa_buffer_id")
        question_key = sample.get("_question_key", "")
        answer_key = sample.get("_answer_key", "__missing_answer__")
        source = sample.get("_source", "original")

        if question_key and self.question_key_counts.get(question_key, 0) > 0:
            self.question_key_counts[question_key] -= 1
            if self.question_key_counts[question_key] <= 0:
                self.question_key_counts.pop(question_key, None)
        if sample_id is not None:
            self.sample_by_id.pop(sample_id, None)
        if self.answer_key_counts.get(answer_key, 0) > 0:
            self.answer_key_counts[answer_key] -= 1
            if self.answer_key_counts[answer_key] <= 0:
                self.answer_key_counts.pop(answer_key, None)

        if source == "generated":
            self.generated_size = max(0, self.generated_size - 1)
            if self.generated_count_by_answer.get(answer_key, 0) > 0:
                self.generated_count_by_answer[answer_key] -= 1
                if self.generated_count_by_answer[answer_key] <= 0:
                    self.generated_count_by_answer.pop(answer_key, None)
        else:
            self.original_size = max(0, self.original_size - 1)

    def _append_indexed_sample(self, sample: dict, source: str) -> int:
        evicted = 0
        while self.max_size > 0 and len(self.qa_data) >= self.max_size:
            old_sample = self.qa_data.popleft()
            self._remove_from_indexes(old_sample)
            evicted += 1

        sample = deepcopy(sample)
        self.qa_data.append(sample)
        self._add_to_indexes(sample, source)
        return evicted

    def _answer_candidates(self, answer_key: str):
        ids = self.answer_to_ids.get(answer_key)
        if not ids:
            return []

        candidates = []
        for sample_id in reversed(ids):
            sample = self.sample_by_id.get(sample_id)
            if sample is None:
                continue
            candidates.append(sample)
            if len(candidates) >= self.duplicate_max_candidates:
                break

        if len(ids) > max(1024, self.duplicate_max_candidates * 4):
            self.answer_to_ids[answer_key] = deque(sample_id for sample_id in ids if sample_id in self.sample_by_id)

        return candidates

    def _duplicate_reason(self, question: str, answer_key: str) -> Optional[str]:
        if not self.deduplicate:
            return None

        question_key = self._normalize_question_key(question)
        if question_key and self.question_key_counts.get(question_key, 0) > 0:
            return "exact"

        if not self.fuzzy_deduplicate:
            return None

        new_tokens = self._question_tokens(question)
        if not new_tokens:
            return None

        for sample in self._answer_candidates(answer_key):
            old_tokens = sample.get("_question_tokens") or set()
            if not old_tokens:
                continue
            overlap = len(new_tokens & old_tokens)
            if overlap <= 0:
                continue
            union = len(new_tokens | old_tokens)
            jaccard = float(overlap) / float(union) if union else 0.0
            containment = float(overlap) / float(min(len(new_tokens), len(old_tokens)))
            if (
                jaccard >= self.duplicate_jaccard_threshold
                or containment >= self.duplicate_containment_threshold
            ):
                return "fuzzy"

        return None

    def load_dataset_data(self, file_path: str):
        with open(file_path, "r") as f:
            dataset_data = json.load(f)

        if len(dataset_data) > self.configured_max_size:
            dataset_data = random.sample(dataset_data, self.configured_max_size)

        if not self.update_from_generated_enabled:
            self.qa_data = deque(dataset_data, maxlen=self.max_size)
            return

        self._reset_generated_indexes()
        self.max_size = max(1, len(dataset_data) + max(0, self.extra_capacity))
        for sample in dataset_data:
            self._append_indexed_sample(sample, source="original")

    def load_generated_data(self, data: Union[dict, list]):
        if isinstance(data, dict) and "qa_pairs" in data:
            new_data = data["qa_pairs"]
        elif isinstance(data, list):
            new_data = data
        else:
            raise ValueError(f"Invalid QA buffer format: {type(data)}")

        if not self.update_from_generated_enabled:
            self.qa_data.extend(new_data)
            return

        self.add_generated_questions(new_data)

    def add_generated_questions(self, records: List[dict]) -> Dict[str, float]:
        if not self.update_from_generated_enabled:
            return {}

        metrics = {
            "qa_buffer/generated_candidates": 0,
            "qa_buffer/generated_inserted": 0,
            "qa_buffer/generated_skipped_invalid": 0,
            "qa_buffer/generated_skipped_quality": 0,
            "qa_buffer/generated_skipped_answer_limit": 0,
            "qa_buffer/generated_skipped_exact_duplicate": 0,
            "qa_buffer/generated_skipped_fuzzy_duplicate": 0,
            "qa_buffer/generated_evicted": 0,
        }

        for record in records:
            metrics["qa_buffer/generated_candidates"] += 1
            question = str(record.get("question") or record.get("Question") or "").strip()
            answer = str(record.get("answer") or record.get("Answer") or "").strip()
            if not question or not answer:
                metrics["qa_buffer/generated_skipped_invalid"] += 1
                continue

            try:
                success_rate = float(record.get("success_rate", record.get("quality", 1.0)))
            except (TypeError, ValueError):
                metrics["qa_buffer/generated_skipped_quality"] += 1
                continue
            if success_rate < self.success_rate_min or success_rate > self.success_rate_max:
                metrics["qa_buffer/generated_skipped_quality"] += 1
                continue

            answer_key = self._normalize_answer_key(answer)
            if (
                self.max_generated_questions_per_answer > 0
                and self.generated_count_by_answer.get(answer_key, 0) >= self.max_generated_questions_per_answer
            ):
                metrics["qa_buffer/generated_skipped_answer_limit"] += 1
                continue

            duplicate_reason = self._duplicate_reason(question, answer_key)
            if duplicate_reason == "exact":
                metrics["qa_buffer/generated_skipped_exact_duplicate"] += 1
                continue
            if duplicate_reason == "fuzzy":
                metrics["qa_buffer/generated_skipped_fuzzy_duplicate"] += 1
                continue

            sample = {
                "Question": question,
                "Answer": answer,
                "source": "generated",
                "quality": success_rate,
                "materials": record.get("materials", ""),
                "question_uid": record.get("question_uid") or str(uuid.uuid4()),
            }
            metrics["qa_buffer/generated_evicted"] += self._append_indexed_sample(sample, source="generated")
            metrics["qa_buffer/generated_inserted"] += 1

        metrics.update(self.stats())
        return metrics

    def stats(self) -> Dict[str, float]:
        if not self.update_from_generated_enabled:
            return {"qa_buffer/size": len(self.qa_data)}
        return {
            "qa_buffer/size": len(self.qa_data),
            "qa_buffer/max_size": self.max_size,
            "qa_buffer/original_size": self.original_size,
            "qa_buffer/generated_size": self.generated_size,
            "qa_buffer/unique_answer_count": len(self.answer_key_counts),
        }

    def get_samples(self) -> List:
        data = list(self.qa_data)
        if not self.update_from_generated_enabled:
            return random.sample(data, self.per_sample_nums)
        return self.random.sample(data, min(self.per_sample_nums, len(data)))


class ProblemPoolManager:
    """Store valid generated problems for reuse fallback."""

    def __init__(self, max_size: int = int(2e5), seed: int = 1):
        self.max_size = max_size
        self.random = random.Random(seed)
        self.problems = deque(maxlen=self.max_size)

    def add_many(self, problems: List[dict]):
        for problem in problems:
            item = deepcopy(problem)
            item.setdefault("problem_pool_uid", str(uuid.uuid4()))
            self.problems.append(item)

    def sample_by_success_rate(self, max_success_rate: float, count: int) -> List[dict]:
        if not self.problems or count <= 0:
            return []

        candidates = [
            problem
            for problem in self.problems
            if float(problem.get("success_rate", 1.0)) <= float(max_success_rate)
        ]
        if not candidates:
            candidates = list(self.problems)

        sample_count = min(int(count), len(candidates))
        return [deepcopy(problem) for problem in self.random.sample(candidates, k=sample_count)]

    def remove_by_uids(self, uids) -> int:
        uid_set = {str(uid).strip() for uid in uids if str(uid).strip()}
        if not uid_set or not self.problems:
            return 0

        before = len(self.problems)
        kept = [
            problem
            for problem in self.problems
            if str(problem.get("problem_pool_uid", "")).strip() not in uid_set
        ]
        self.problems = deque(kept, maxlen=self.max_size)
        return before - len(self.problems)

    def __len__(self) -> int:
        return len(self.problems)

    def has_existing_problems(self) -> bool:
        return len(self.problems) > 0

    def clear(self, keep_ratio: float):
        if not self.problems:
            return

        keep_ratio = float(max(0.0, min(1.0, keep_ratio)))
        if keep_ratio <= 0:
            self.problems.clear()
            return

        keep_count = max(1, int(round(len(self.problems) * keep_ratio)))
        kept = self.random.sample(list(self.problems), k=min(keep_count, len(self.problems)))
        self.problems = deque(kept, maxlen=self.max_size)

    def get_problem_by_success_rate(self, max_success_rate: float = 0.5) -> Optional[dict]:
        if not self.problems:
            return None

        candidates = [
            problem
            for problem in self.problems
            if float(problem.get("success_rate", 1.0)) <= float(max_success_rate)
        ]
        if not candidates:
            candidates = list(self.problems)
        return deepcopy(self.random.choice(candidates))


class AgoRayPPOTrainer(RayPPOTrainer):
    """Distributed PPO trainer using Ray for scalable reinforcement learning.

    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,
    managing actor rollouts, critic training, and reward computation with Ray backend.
    Supports various model architectures including FSDP, Megatron, and vLLM integration.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        proposer_tokenizer=None,
        proposer_processor=None,
        solver_tokenizer=None,
        solver_processor=None,
        reward_fn_solver=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            reward_fn: Function for computing rewards during training.
            val_reward_fn: Function for computing rewards during validation.
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        self.solver_tokenizer = solver_tokenizer or tokenizer
        self.solver_processor = solver_processor if solver_processor is not None else processor
        self.proposer_tokenizer = proposer_tokenizer or self.solver_tokenizer
        self.proposer_processor = (
            proposer_processor if proposer_processor is not None else self.solver_processor
        )
        self.tokenizer = self.solver_tokenizer
        self.processor = self.solver_processor
        self.config = config
        self.reward_fn_solver = reward_fn_solver
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = (config.proposer_actor_rollout_ref.hybrid_engine and config.solver_actor_rollout_ref.hybrid_engine)
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout_1 in role_worker_mapping, f"{role_worker_mapping.keys()=}"
            assert Role.ActorRollout_2 in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy_for_proposer = Role.RefPolicy_1 in role_worker_mapping
        self.use_reference_policy_for_solver = Role.RefPolicy_2 in role_worker_mapping
        self.use_reference_policy = (
            self.use_reference_policy_for_proposer or self.use_reference_policy_for_solver
        )
        # self.use_rm = Role.RewardModel in role_worker_mapping 
        self.use_rm_for_proposer = False  # 暂时不考虑具有奖励模型的情况
        self.use_rm_for_solver = False  # 暂时不考虑具有奖励模型的情况
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied 
        # self.ref_in_actor = config.actor_rollout_ref.model.get("lora_rank", 0) > 0
        self.ref_in_actor = False  # 暂时不考虑 ref_in_actor=True的情况

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.proposer_algorithm.use_kl_in_reward:
            self.proposer_kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.proposer_algorithm.kl_ctrl)
        if self.config.solver_algorithm.use_kl_in_reward:
            self.solver_kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.solver_algorithm.kl_ctrl)

        # if self.config.solver_algorithm.adv_estimator == AdvantageEstimator.GAE:  # 暂时只考虑solver可能有
        self.use_critic_for_proposer = False

        if self.config.solver_algorithm.adv_estimator == AdvantageEstimator.GAE: 
            self.use_critic_for_solver = True
        elif self.config.solver_algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.OPO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
            AdvantageEstimator.GPG,
        ]:
            self.use_critic_for_solver = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)
        self._sync_role_optimizer_training_steps()

        # Initialize QA buffer manager
        self.qa_buffer_manager = None
        self.qa_buffer_paths = None

        self.gen_config = GenerationConfig(
            max_turns=self.config.max_turns,
            max_start_length=self.config.data.max_start_length,
            max_prompt_length=self.config.data.max_prompt_length,
            max_response_length=self.config.data.max_response_length,
            max_obs_length=self.config.data.max_obs_length,
            num_gpus=self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes,
            search_url=self.config.retriever.url,
            topk=self.config.retriever.topk,
            search_timeout=float(self.config.retriever.get("timeout", 30.0)),
            search_retries=int(self.config.retriever.get("retries", 2)),
            search_backoff_factor=float(self.config.retriever.get("backoff_factor", 0.2)),
            search_pool_connections=int(self.config.retriever.get("pool_connections", 16)),
            search_pool_maxsize=int(self.config.retriever.get("pool_maxsize", 16)),
            invalid_action_feedback=DEFAULT_INVALID_ACTION_FEEDBACK,
            keep_engine_active=(
                self.config.solver_actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}
                and self.config.solver_actor_rollout_ref.rollout.name == "vllm"
                and self.config.solver_actor_rollout_ref.rollout.get("mode", "sync") == "sync"
                and parse_config_bool(
                    OmegaConf.select(self.config, "solver_actor_rollout_ref.rollout.keep_engine_active"),
                    default=True,
                    name="solver_actor_rollout_ref.rollout.keep_engine_active",
                )
            ),
        )

        self.global_question_index = 0  # 全局问题索引，还需要加上数据集的 

        self.valid_question_sampler = ValidQuestionSampler(train_dataset, config.data.get("seed", 1))

        self.load_log_path = self.config.trainer.get(
            "test_log_dir",
            os.path.join("test_log", str(self.config.trainer.experiment_name)),
        )

        os.makedirs(self.load_log_path, exist_ok=True)

        solver_audit_cfg = self.config.trainer.get("solver_audit", {}) or {}
        self.solver_audit_enabled = parse_config_bool(
            solver_audit_cfg.get("enable", True), default=True, name="trainer.solver_audit.enable"
        )
        self.solver_audit_save_freq = int(solver_audit_cfg.get("save_freq", 50))
        if self.solver_audit_enabled and self.solver_audit_save_freq <= 0:
            raise ValueError("trainer.solver_audit.save_freq must be positive")
        self.solver_audit_output_dir = solver_audit_cfg.get("output_dir") or os.path.join(
            self.load_log_path, "solver_audit"
        )
        self.solver_audit_writer = None

        self.question_generate = self.config.question_generate

        question_len_cfg = self.config.get("question_length_filter", {}) or {}
        self.question_length_filter_enabled = parse_config_bool(
            question_len_cfg.get("enable", False),
            default=False,
            name="question_length_filter.enable",
        )
        self.question_min_chars = int(question_len_cfg.get("min_chars", 0))
        self.question_max_chars = int(question_len_cfg.get("max_chars", 0))
        self.question_length_filter_penalty = float(question_len_cfg.get("penalty", -1.0))

        if self.question_min_chars < 0:
            raise ValueError("question_length_filter.min_chars must be >= 0")
        if self.question_max_chars < 0:
            raise ValueError("question_length_filter.max_chars must be >= 0")
        if self.question_max_chars > 0 and self.question_max_chars < self.question_min_chars:
            raise ValueError("question_length_filter.max_chars must be >= min_chars when max_chars > 0")

        self.apo_compat_cfg = self.config.get("apo_compat", {}) or {}
        self.apo_compat_enabled = parse_config_bool(
            self.apo_compat_cfg.get("enable", False),
            default=False,
            name="apo_compat.enable",
        )

        question_validation_cfg = self.apo_compat_cfg.get("question_validation", {}) or {}
        self.apo_question_min_chars = int(question_validation_cfg.get("min_chars", self.question_min_chars))
        self.apo_question_max_chars = int(question_validation_cfg.get("max_chars", self.question_max_chars))
        self.apo_question_min_words = int(question_validation_cfg.get("min_words", 0))
        self.apo_require_supporting_info = parse_config_bool(
            question_validation_cfg.get("require_supporting_info", False),
            default=False,
            name="apo_compat.question_validation.require_supporting_info",
        )
        self.apo_disallow_answer_in_question = parse_config_bool(
            question_validation_cfg.get("disallow_answer_in_question", True),
            default=True,
            name="apo_compat.question_validation.disallow_answer_in_question",
        )
        self.apo_require_outer_entity = parse_config_bool(
            question_validation_cfg.get("require_outer_entity", False),
            default=False,
            name="apo_compat.question_validation.require_outer_entity",
        )
        self.apo_disallow_bridge_entities = parse_config_bool(
            question_validation_cfg.get("disallow_bridge_entities", False),
            default=False,
            name="apo_compat.question_validation.disallow_bridge_entities",
        )
        self.apo_allow_multiple_question_tags = parse_config_bool(
            question_validation_cfg.get("allow_multiple_question_tags", True),
            default=True,
            name="apo_compat.question_validation.allow_multiple_question_tags",
        )

        extraction_failure_cfg = self.apo_compat_cfg.get("extraction_failure", {}) or {}
        self.apo_extraction_strategy = str(extraction_failure_cfg.get("strategy", "reuse"))
        self.apo_fallback_to_dummy = parse_config_bool(
            extraction_failure_cfg.get("fallback_to_dummy", True),
            default=True,
            name="apo_compat.extraction_failure.fallback_to_dummy",
        )
        self.apo_reuse_success_rate_threshold = float(
            extraction_failure_cfg.get("reuse_success_rate_threshold", 0.5)
        )
        self.apo_pool_min_success_rate = float(extraction_failure_cfg.get("pool_min_success_rate", 0.4))
        self.apo_pool_clear_interval = int(extraction_failure_cfg.get("pool_clear_interval", 50))
        self.apo_pool_keep_ratio = float(extraction_failure_cfg.get("keep_ratio", 0.5))
        self.apo_format_penalty = float(
            extraction_failure_cfg.get("format_penalty", self.question_length_filter_penalty)
        )

        proposer_reward_cfg = self.apo_compat_cfg.get("proposer_reward", {}) or {}
        self.apo_proposer_reward_type = str(proposer_reward_cfg.get("type", "1-acc"))
        self.apo_proposer_reward_left = float(proposer_reward_cfg.get("left", 0.0))
        self.apo_proposer_reward_right = float(proposer_reward_cfg.get("right", 1.0))
        self.apo_proposer_search_bonus_beta = float(proposer_reward_cfg.get("search_bonus_beta", 0.1))
        self.apo_terminal_proposer_policy = str(proposer_reward_cfg.get("terminal_policy", "legacy")).lower()
        valid_terminal_policies = {"legacy", "exclude", "penalize"}
        if self.apo_terminal_proposer_policy not in valid_terminal_policies:
            raise ValueError(
                "apo_compat.proposer_reward.terminal_policy must be one of "
                f"{sorted(valid_terminal_policies)}, got {self.apo_terminal_proposer_policy!r}"
            )
        self.apo_terminal_group_penalty = float(proposer_reward_cfg.get("terminal_group_penalty", -0.5))

        dynamic_sampling_cfg = self.apo_compat_cfg.get("dynamic_sampling", {}) or {}
        self.apo_dynamic_sampling_enable = parse_config_bool(
            dynamic_sampling_cfg.get("enable", False),
            default=False,
            name="apo_compat.dynamic_sampling.enable",
        )
        self.apo_dynamic_sampling_max_retry_attempts = int(dynamic_sampling_cfg.get("max_retry_attempts", 0))
        self.apo_dynamic_sampling_min_valid_ratio = float(dynamic_sampling_cfg.get("min_valid_ratio", 1.0))

        reward_dynamic_sampling_cfg = self.apo_compat_cfg.get("reward_dynamic_sampling", {}) or {}
        self.apo_reward_dynamic_sampling_enable = parse_config_bool(
            reward_dynamic_sampling_cfg.get("enable", False),
            default=False,
            name="apo_compat.reward_dynamic_sampling.enable",
        )
        self.apo_reward_dynamic_sampling_max_num_gen_batches = int(
            reward_dynamic_sampling_cfg.get("max_num_gen_batches", 1)
        )
        self.apo_reward_dynamic_sampling_max_mixed_group_batches = int(
            reward_dynamic_sampling_cfg.get("max_mixed_group_batches", 2)
        )
        self.apo_reward_dynamic_sampling_min_groups = max(
            0,
            int(reward_dynamic_sampling_cfg.get("min_mixed_groups", 32)),
        )
        self.apo_reward_dynamic_sampling_pad_to_multiple = parse_config_bool(
            reward_dynamic_sampling_cfg.get("pad_to_multiple", True),
            default=True,
            name="apo_compat.reward_dynamic_sampling.pad_to_multiple",
        )

        schedule_cfg = self.apo_compat_cfg.get("schedule", {}) or {}
        self.apo_schedule_solver_warm_up_steps = int(schedule_cfg.get("solver_warm_up_steps", 0))
        self.apo_schedule_freeze_proposer_steps = max(
            0,
            int(schedule_cfg.get("freeze_proposer_steps", 0)),
        )

        proposer_spacy_model_cfg = OmegaConf.select(self.config, "proposer_multihop.spacy_model")
        self.proposer_spacy_model = (
            str(proposer_spacy_model_cfg)
            if proposer_spacy_model_cfg is not None
            else "en_core_web_sm"
        )
        self.proposer_use_spacy_configured = parse_config_bool(
            OmegaConf.select(self.config, "proposer_multihop.use_spacy"),
            default=True,
            name="proposer_multihop.use_spacy",
        )
        self.proposer_spacy_model_available = False
        self.proposer_spacy_model_error = ""
        self.proposer_spacy_model_load_sec = 0.0
        self.proposer_spacy_version = ""
        if self.proposer_use_spacy_configured:
            (
                self.proposer_spacy_model_available,
                self.proposer_spacy_model_error,
                self.proposer_spacy_version,
                self.proposer_spacy_model_load_sec,
            ) = check_spacy_model_loadable(self.proposer_spacy_model)
        self._record_spacy_startup_check()

        self.problem_pool_manager = ProblemPoolManager(
            max_size=self.config.qa_buffer.max_size,
            seed=int(config.data.get("seed", 1)),
        )

        if self.apo_question_min_chars < 0:
            raise ValueError("apo_compat.question_validation.min_chars must be >= 0")
        if self.apo_question_max_chars < 0:
            raise ValueError("apo_compat.question_validation.max_chars must be >= 0")
        if self.apo_question_max_chars > 0 and self.apo_question_max_chars < self.apo_question_min_chars:
            raise ValueError("apo_compat.question_validation.max_chars must be >= min_chars when max_chars > 0")
        if self.apo_question_min_words < 0:
            raise ValueError("apo_compat.question_validation.min_words must be >= 0")
        if self.apo_extraction_strategy != "reuse":
            raise ValueError("apo_compat.extraction_failure.strategy must be reuse")
        if self.apo_proposer_reward_type not in {
            "1-acc",
            "1-acc-search",
            "intermediate_difficulty",
            "format_only",
            "drzero",
            "dr-zero",
        }:
            raise ValueError(
                "apo_compat.proposer_reward.type must be one of: "
                "1-acc, 1-acc-search, intermediate_difficulty, format_only, drzero, dr-zero"
            )

    def _record_spacy_startup_check(self):
        status = {
            "use_spacy": bool(self.proposer_use_spacy_configured),
            "model": self.proposer_spacy_model,
            "available": bool(self.proposer_spacy_model_available),
            "ner_smoke_test_passed": bool(self.proposer_spacy_model_available),
            "spacy_version": self.proposer_spacy_version,
            "load_sec": float(self.proposer_spacy_model_load_sec),
            "error": self.proposer_spacy_model_error,
        }
        self.spacy_startup_check = status

        if not status["use_spacy"]:
            status["error"] = "spaCy NER is required; proposer_multihop.use_spacy must be true."
            print(f"[spaCy startup check] ERROR: {status['error']}", flush=True)
        else:
            status_label = "ready" if status["available"] else "FAILED"
            print(
                f"[spaCy startup check] model={status['model']} status={status_label} "
                f"spacy_version={status['spacy_version'] or 'unknown'} "
                f"load_sec={status['load_sec']:.3f} "
                f"ner_smoke_test_passed={status['ner_smoke_test_passed']}",
                flush=True,
            )
            if not status["available"]:
                print(
                    f"[spaCy startup check] ERROR: spaCy model load or NER smoke test failed: {status['error']}. "
                    "Stopping before training or generation.",
                    flush=True,
                )

        try:
            output_path = os.path.join(self.load_log_path, "spacy_startup_check.json")
            with open(output_path, "w", encoding="utf-8") as fout:
                json.dump(status, fout, ensure_ascii=False, indent=2)
        except Exception as exc:
            print(f"[spaCy startup check] WARNING: failed to write startup check file: {exc!r}", flush=True)

        if not status["use_spacy"] or not status["available"]:
            raise SpacyRuntimeError(
                f"Required spaCy NER startup check failed for {status['model']!r}: {status['error']}"
            )

    def _validate_config(self):
        config = self.config
        actor_rollout_ref_cfg = (config.proposer_actor_rollout_ref, config.solver_actor_rollout_ref)

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            """Validate mutually exclusive micro batch size configuration options.

            Ensures that users don't set both deprecated micro_batch_size and
            the new micro_batch_size_per_gpu parameters simultaneously.

            Args:
                mbs: Deprecated micro batch size parameter value.
                mbs_per_gpu: New micro batch size per GPU parameter value.
                name (str): Configuration section name for error messages.

            Raises:
                ValueError: If both parameters are set or neither is set.
            """
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(
                        f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'."
                    )

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(
                        f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                        f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
                    )

        # number of GPUs total
        # 暂时考虑每个模型各自占一半GPU
        # n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
        n_gpus = (config.trainer.n_gpus_per_node * config.trainer.nnodes) // 2
        for role_index, cfg in enumerate(actor_rollout_ref_cfg):
            use_reference_policy = (
                self.use_reference_policy_for_proposer
                if role_index == 0
                else self.use_reference_policy_for_solver
            )
            if cfg.actor.strategy == "megatron":
                model_parallel_size = (
                    cfg.actor.megatron.tensor_model_parallel_size
                    * cfg.actor.megatron.pipeline_model_parallel_size
                )
                assert (
                    n_gpus % (model_parallel_size * cfg.actor.megatron.context_parallel_size) == 0
                ), (
                    f"n_gpus ({n_gpus}) must be divisible by model_parallel_size ({model_parallel_size}) times "
                    f"context_parallel_size ({cfg.actor.megatron.context_parallel_size})"
                )
                megatron_dp = n_gpus // (
                    model_parallel_size * cfg.actor.megatron.context_parallel_size
                )
                minimal_bsz = megatron_dp * cfg.actor.ppo_micro_batch_size_per_gpu
            else:
                minimal_bsz = n_gpus

            # 1. Check total batch size for data correctness
            real_train_batch_size = config.data.train_batch_size * cfg.rollout.n
            assert real_train_batch_size % minimal_bsz == 0, (
                f"real_train_batch_size ({real_train_batch_size}) must be divisible by minimal possible batch size "
                f"({minimal_bsz})"
            )

            if not cfg.actor.use_dynamic_bsz:
                # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    cfg.actor.ppo_micro_batch_size,
                    cfg.actor.ppo_micro_batch_size_per_gpu,
                    "actor",
                )

                if use_reference_policy:
                    # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                    check_mutually_exclusive(
                        cfg.ref.log_prob_micro_batch_size,
                        cfg.ref.log_prob_micro_batch_size_per_gpu,
                        "actor_rollout_ref.ref",
                    )

                #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    cfg.rollout.log_prob_micro_batch_size,
                    cfg.rollout.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.rollout",
                )

            # Actor
            # check if train_batch_size is larger than ppo_mini_batch_size
            # if NOT dynamic_bsz, we must ensure:
            #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
            #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
            if not cfg.actor.use_dynamic_bsz:
                assert config.data.train_batch_size >= cfg.actor.ppo_mini_batch_size
                sp_size = cfg.actor.get("ulysses_sequence_parallel_size", 1)
                if cfg.actor.ppo_micro_batch_size is not None:
                    assert (
                        cfg.actor.ppo_mini_batch_size
                        % cfg.actor.ppo_micro_batch_size
                        == 0
                    )
                    assert cfg.actor.ppo_micro_batch_size * sp_size >= n_gpus

            assert cfg.actor.loss_agg_mode in [
                "token-mean",
                "seq-mean-token-sum",
                "seq-mean-token-mean",
                "seq-mean-token-sum-norm",
            ], f"Invalid loss_agg_mode: {cfg.actor.loss_agg_mode}"

            # 删除此提醒
            # if self.config.algorithm.use_kl_in_reward and cfg.actor_rollout_ref.actor.use_kl_loss:
            #     print("NOTICE: You have both enabled in-reward kl and kl loss.")

            # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
            if cfg.actor.strategy in {"fsdp", "fsdp2"} and (
                cfg.actor.get("ulysses_sequence_parallel_size", 1) > 1
                or cfg.ref.get("ulysses_sequence_parallel_size", 1) > 1
            ):
                assert cfg.model.use_remove_padding, (
                    "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
                )

        #  暂时只考虑 solver 有 critic 和 reward model 的情况
        if self.use_critic_for_solver and not config.solver_critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(
                config.solver_critic.ppo_micro_batch_size, config.solver_critic.ppo_micro_batch_size_per_gpu, "critic"
            )

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(
                config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model"
            )

        # critic
        if self.use_critic_for_solver and not config.solver_critic.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.solver_critic.ppo_mini_batch_size
            sp_size = config.solver_critic.get("ulysses_sequence_parallel_size", 1)
            if config.solver_critic.ppo_micro_batch_size is not None:
                assert config.solver_critic.ppo_mini_batch_size % config.solver_critic.ppo_micro_batch_size == 0
                assert config.solver_critic.ppo_micro_batch_size * sp_size >= n_gpus

        if self.use_critic_for_solver and config.solver_critic.strategy in {"fsdp", "fsdp2"}:
            if config.solver_critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.solver_critic.model.use_remove_padding, (
                    "When using sequence parallelism for critic, you must enable `use_remove_padding`."
                )

        if config.data.get("val_batch_size", None) is not None:
            print(
                "WARNING: val_batch_size is deprecated."
                + " Validation datasets are sent to inference engines as a whole batch,"
                + " which will schedule the memory themselves."
            )

        # check eval config
        # 暂时只需要检查 solver 的 eval config
        if config.solver_actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.solver_actor_rollout_ref.rollout.temperature > 0, (
                "validation gen temperature should be greater than 0 when enabling do_sample"
            )

        print("[validate_config] All configuration checks passed successfully!")

    def _validate(self):
        reward_tensor_lst = []
        data_source_lst = []
        raw_correctness_lst = []
        protocol_correctness_lst = []
        invalid_information_lst = []

        if not self.config.do_search:
            raise NotImplementedError(
                "no-search validation is not implemented for AGO's dual-role trainer. "
                "Set do_search=true or add a solver-only validation path."
            )

        for batch_dict in self.val_dataloader:
            timing_raw = {}
            test_batch: DataProto = DataProto.from_single_dict(batch_dict)
            # test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n_agent, interleave=True)

            test_gen_batch = test_batch.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'])
            test_gen_batch.meta_info = {
                'eos_token_id': self.solver_tokenizer.eos_token_id,
                'pad_token_id': self.solver_tokenizer.pad_token_id,
                'recompute_log_prob': False,
                'do_sample': False,
                'validate': True,
            }
            with marked_timer('val_step', timing_raw):
                final_gen_batch_output, timing_raw = self.search_loop(test_gen_batch, timing_raw, "val_gen")
                
                test_batch = test_batch.union(final_gen_batch_output)
                
                for key in test_batch.batch.keys():
                    test_batch.batch[key] = test_batch.batch[key].long()
                
                # evaluate using reward_function
                # for certain reward function (e.g. sandbox), the generation can overlap with reward
                reward_tensor = self.val_reward_fn(test_batch)

                reward_tensor_lst.append(reward_tensor)
                data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))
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

        reward_tensor = torch.cat([rw.sum(-1) for rw in reward_tensor_lst], dim=0).cpu()  # (batch_size,)
        # reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        raw_correctness = np.concatenate(raw_correctness_lst, axis=0)
        protocol_correctness = np.concatenate(protocol_correctness_lst, axis=0)
        invalid_information = np.concatenate(invalid_information_lst, axis=0)
        # evaluate test_score based on data source
        data_source_reward = {}
        data_source_raw_correctness = {}
        data_source_protocol_correctness = {}
        data_source_invalid_information = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())
            if np.isfinite(raw_correctness[i]):
                data_source_raw_correctness.setdefault(data_source, []).append(raw_correctness[i].item())
            if np.isfinite(protocol_correctness[i]):
                data_source_protocol_correctness.setdefault(data_source, []).append(protocol_correctness[i].item())
            if np.isfinite(invalid_information[i]):
                data_source_invalid_information.setdefault(data_source, []).append(invalid_information[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'val/test_score/{data_source}'] = np.mean(rewards)
        for data_source, rewards in data_source_raw_correctness.items():
            metric_dict[f'val/raw_correctness/{data_source}'] = np.mean(rewards)
        for data_source, rewards in data_source_protocol_correctness.items():
            metric_dict[f'val/protocol_valid_correctness/{data_source}'] = np.mean(rewards)
        for data_source, invalid_flags in data_source_invalid_information.items():
            metric_dict[f'val/invalid_information_rate/{data_source}'] = np.mean(np.asarray(invalid_flags) > 0.0)

        metric_dict['val_gen_timing_s'] = timing_raw["val_gen"]

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout_1)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout_1],
                config=self.config.proposer_actor_rollout_ref,
                role="actor_rollout",
                profile_option=self.config.trainer.npu_profile.options,
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout_1"] = actor_rollout_cls

            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout_2)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout_2],
                config=self.config.solver_actor_rollout_ref,
                role="actor_rollout",
                profile_option=self.config.trainer.npu_profile.options,
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout_2"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic_for_proposer:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic_1)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic_1], config=self.config.proposer_critic)
            self.resource_pool_to_cls[resource_pool]["critic_1"] = critic_cls

        if self.use_critic_for_solver:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic_2)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic_2], config=self.config.solver_critic)
            self.resource_pool_to_cls[resource_pool]["critic_2"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy_for_proposer:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy_1)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy_1], 
                config=self.config.proposer_actor_rollout_ref, 
                role="ref",
                profile_option=self.config.trainer.npu_profile.options,
                )
            self.resource_pool_to_cls[resource_pool]["ref_1"] = ref_policy_cls

        if self.use_reference_policy_for_solver:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy_2)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy_2], 
                config=self.config.solver_actor_rollout_ref, 
                role="ref",
                profile_option=self.config.trainer.npu_profile.options,
                )
            self.resource_pool_to_cls[resource_pool]["ref_2"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm_for_proposer:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel_1)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel_1], config=self.config.proposer_reward_model)
            self.resource_pool_to_cls[resource_pool]["rm_1"] = rm_cls
        if self.use_rm_for_solver:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel_2)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel_2], config=self.config.solver_reward_model)
            self.resource_pool_to_cls[resource_pool]["rm_2"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.trainer, "profile_steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.trainer, "profile_steps")
            assert OmegaConf.select(self.config.trainer, "worker_nsight_options") is not None, (
                "worker_nsight_options must be set when profile_steps is set"
            )
            wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                OmegaConf.select(self.config.trainer, "worker_nsight_options")
            )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        # initialize workers for proposer
        if self.use_critic_for_proposer:
            proposer_critic_wg = all_wg["critic_1"]
            proposer_critic_wg.init_model()
        else:
            proposer_critic_wg = None

        if self.use_reference_policy_for_proposer and not self.ref_in_actor:
            proposer_ref_policy_wg = all_wg["ref_1"]
            proposer_ref_policy_wg.init_model()
        else:
            proposer_ref_policy_wg = None

        if self.use_rm_for_proposer:
            proposer_rm_wg = all_wg["rm_1"]
            proposer_rm_wg.init_model()
        else:
            proposer_rm_wg = None
        
        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        proposer_actor_rollout_wg = all_wg["actor_rollout_1"]
        proposer_actor_rollout_wg.init_model()

         # initialize workers for solvers
        if self.use_critic_for_solver:
            solver_critic_wg = all_wg["critic_2"]
            solver_critic_wg.init_model()
        else:
            solver_critic_wg = None

        if self.use_reference_policy_for_solver and not self.ref_in_actor:
            solver_ref_policy_wg = all_wg["ref_2"]
            solver_ref_policy_wg.init_model()
        else:
            solver_ref_policy_wg = None

        if self.use_rm_for_solver:
            solver_rm_wg = all_wg["rm_2"]
            solver_rm_wg.init_model()
        else:
            solver_rm_wg = None
        
        solver_actor_rollout_wg = all_wg["actor_rollout_2"]
        solver_actor_rollout_wg.init_model()

        self.actor_rollout_wg = (proposer_actor_rollout_wg, solver_actor_rollout_wg)
        self.critic_wg = (proposer_critic_wg, solver_critic_wg)            
        self.ref_policy_wg = (proposer_ref_policy_wg, solver_ref_policy_wg)
        self.rm_wg = (proposer_rm_wg, solver_rm_wg)
        self.gen_config.num_gpus = int(solver_actor_rollout_wg.world_size)

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.proposer_actor_rollout_ref.rollout.mode == "async" and self.config.solver_actor_rollout_ref.rollout.mode == "async":
            from verl.experimental.agent_loop import AgentLoopManager

            self.async_rollout_mode = True
            self.async_rollout_manager = (
                AgentLoopManager(
                config=self.config,
                worker_group=self.actor_rollout_wg[0],
                ),
                AgentLoopManager(
                config=self.config,
                worker_group=self.actor_rollout_wg[1],
                ),
            )

        self.generation_manager = LLMGenerationManager(
            tokenizer=self.solver_tokenizer,
            actor_rollout_wg=self.actor_rollout_wg[1],
            config=self.gen_config,
        )

    def _sync_role_optimizer_training_steps(self):
        """The parent dataloader only updates the shared actor optimizer config."""
        for role_key in ("proposer_actor_rollout_ref", "solver_actor_rollout_ref"):
            optim = self.config[role_key].actor.optim
            with open_dict(optim):
                optim.total_training_steps = int(self.total_training_steps)

    def _maybe_save_checkpoint(self, is_last_step, timing_raw):
        """Save on the global-step schedule, including steps with no solver update."""
        save_freq = int(self.config.trainer.save_freq)
        if save_freq <= 0:
            return False
        esi_close_to_expiration = should_save_ckpt_esi(
            max_steps_duration=self.max_steps_duration,
            redundant_time=self.config.trainer.esi_redundant_time,
        )
        if not (is_last_step or self.global_steps % save_freq == 0 or esi_close_to_expiration):
            return False
        if esi_close_to_expiration:
            print("Force saving checkpoint: ESI instance expiration approaching.")
        with marked_timer("save_checkpoint", timing_raw, color="green"):
            self._save_checkpoint()
        return True

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        proposer_actor_local_path = os.path.join(local_global_step_folder, "proposer_actor")

        proposer_actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "proposer_actor")
        )

        solver_actor_local_path = os.path.join(local_global_step_folder, "solver_actor")

        solver_actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "solver_actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg[0].save_checkpoint(
            proposer_actor_local_path, proposer_actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        self.actor_rollout_wg[1].save_checkpoint(
            solver_actor_local_path, solver_actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic_for_proposer:
            critic_local_path = os.path.join(local_global_step_folder, "proposer_critic")
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "proposer_critic")
            )
            self.critic_wg[0].save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )
        if self.use_critic_for_solver:
            critic_local_path = os.path.join(local_global_step_folder, "solver_critic")
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "solver_critic")
            )
            self.critic_wg[1].save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        proposer_actor_path = os.path.join(global_step_folder, "proposer_actor")
        solver_actor_path = os.path.join(global_step_folder, "solver_actor")
        # load actor
        self.actor_rollout_wg[0].load_checkpoint(
            proposer_actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        self.actor_rollout_wg[1].load_checkpoint(
            solver_actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic_for_proposer:
            proposer_critic_path = os.path.join(global_step_folder, "proposer_critic")
            self.critic_wg[0].load_checkpoint(
                proposer_critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )
        if self.use_critic_for_solver:
            solver_critic_path = os.path.join(global_step_folder, "solver_critic")
            self.critic_wg[1].load_checkpoint(
                solver_critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            for index in range(2):
                self.actor_rollout_wg[index].start_profile(role="e2e", profile_step=self.global_steps)
                if self.ref_policy_wg[index] is not None:
                    self.ref_policy_wg[index].start_profile()
                if (self.use_critic_for_proposer and index == 0) or (self.use_critic_for_solver and index == 1):
                    self.critic_wg[index].start_profile()
                if (self.use_rm_for_proposer and index == 0) or (self.use_rm_for_solver and index == 1):
                    self.rm_wg[index].start_profile()

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            for index in range(2):
                self.actor_rollout_wg[index].stop_profile()
                if self.ref_policy_wg[index] is not None:
                    self.ref_policy_wg[index].stop_profile()
                if (self.use_critic_for_proposer and index == 0) or (self.use_critic_for_solver and index == 1):
                    self.critic_wg[index].stop_profile()
                if (self.use_rm_for_proposer and index == 0) or (self.use_rm_for_solver and index == 1):
                    self.rm_wg[index].stop_profile()

    def _generate_sequences_with_temporary_padding(self, gen_batch: DataProto, role_index: int) -> DataProto:
        """Pad only for rollout dispatch, then remove generated padding rows immediately."""
        size_divisor = self.actor_rollout_wg[role_index].world_size
        gen_batch_padded, pad_size = pad_dataproto_to_divisor(gen_batch, size_divisor)

        if not self.async_rollout_mode:
            gen_batch_output_padded = self.actor_rollout_wg[role_index].generate_sequences(gen_batch_padded)
        else:
            gen_batch_output_padded = self.async_rollout_manager[role_index].generate_sequences(gen_batch_padded)

        return unpad_dataproto(gen_batch_output_padded, pad_size=pad_size)

    @staticmethod
    def _refresh_unique_row_ids(batch_slice: DataProto) -> None:
        batch_size = len(batch_slice.batch)
        if "uid" in batch_slice.non_tensor_batch:
            batch_slice.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(batch_size)],
                dtype=object,
            )
        if "question_uid" in batch_slice.non_tensor_batch:
            batch_slice.non_tensor_batch["question_uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(batch_size)],
                dtype=object,
            )

    def _oversample_real_rows_to_divisor(
        self,
        batch: DataProto,
        divisor: int,
        clear_proposer_idx: bool = False,
    ) -> Tuple[DataProto, int]:
        if batch is None or divisor <= 1:
            return batch, 0

        original_size = len(batch.batch)
        if original_size == 0:
            return batch, 0

        remainder = original_size % divisor
        if remainder == 0:
            return batch, 0

        extra_size = divisor - remainder
        donor_indices = [idx % original_size for idx in range(extra_size)]
        extra_batch = batch[donor_indices]
        self._refresh_unique_row_ids(extra_batch)
        if clear_proposer_idx and "proposer_idx" in extra_batch.non_tensor_batch:
            extra_batch.non_tensor_batch["proposer_idx"] = np.full(extra_size, -1, dtype=int)

        return DataProto.concat([batch, extra_batch]), extra_size

    @staticmethod
    def _ordered_unique(values) -> List:
        seen = set()
        unique_values = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            unique_values.append(value)
        return unique_values

    @staticmethod
    def _count_question_groups(batch: Optional[DataProto]) -> int:
        if batch is None or batch.batch is None or len(batch.batch) == 0:
            return 0
        question_uids = batch.non_tensor_batch.get("question_uid", None)
        if question_uids is not None and len(question_uids) == len(batch.batch):
            return int(len(AgoRayPPOTrainer._ordered_unique([str(uid) for uid in question_uids.tolist()])))
        return int(batch.meta_info.get("record_count", len(batch.batch)))

    @staticmethod
    def _zero_tensor_keys(batch: DataProto, keys: Tuple[str, ...]) -> None:
        if batch is None or batch.batch is None:
            return
        for key in keys:
            if key in batch.batch.keys():
                batch.batch[key].zero_()

    @staticmethod
    def _mark_zero_loss_padding(batch: DataProto, group_size: Optional[int] = None) -> None:
        if batch is None or batch.batch is None or len(batch.batch) == 0:
            return

        batch_size = len(batch.batch)
        AgoRayPPOTrainer._zero_tensor_keys(
            batch,
            (
                "rewards",
                "token_level_scores",
                "token_level_rewards",
                "advantages",
                "returns",
                "values",
                "response_mask",
                "loss_mask",
            ),
        )
        if "info_mask" in batch.batch.keys() and "responses" in batch.batch.keys():
            response_length = batch.batch["responses"].shape[-1]
            batch.batch["info_mask"][:, -response_length:] = 0

        if group_size is not None and group_size > 0:
            group_count = int(math.ceil(batch_size / group_size))
            fake_groups = [f"zero_loss_padding:{uuid.uuid4()}" for _ in range(group_count)]
            grouped_ids = []
            for group_id in fake_groups:
                grouped_ids.extend([group_id] * group_size)
            grouped_ids = grouped_ids[:batch_size]
        else:
            grouped_ids = [f"zero_loss_padding:{uuid.uuid4()}" for _ in range(batch_size)]

        if "uid" in batch.non_tensor_batch:
            batch.non_tensor_batch["uid"] = np.array(grouped_ids, dtype=object)
        if "question_uid" in batch.non_tensor_batch:
            batch.non_tensor_batch["question_uid"] = np.array(grouped_ids, dtype=object)
        if "proposer_idx" in batch.non_tensor_batch:
            batch.non_tensor_batch["proposer_idx"] = np.full(batch_size, -1, dtype=int)
        if "question_source" in batch.non_tensor_batch:
            batch.non_tensor_batch["question_source"] = np.full(batch_size, "zero_loss_padding", dtype=object)
        if "reward_dynamic_group_type" in batch.non_tensor_batch:
            batch.non_tensor_batch["reward_dynamic_group_type"] = np.full(
                batch_size,
                "zero_loss_padding",
                dtype=object,
            )
        if "search_nums" in batch.non_tensor_batch:
            batch.non_tensor_batch["search_nums"] = np.zeros(batch_size, dtype=np.float32)

        for key in (
            "raw_correctness_reward",
            "correctness_reward",
            "protocol_valid_correctness_reward",
            "tool_cost_reward",
            "tool_cost_rate",
            "tool_reward_active",
            "invalid_information_reward",
            "invalid_information",
        ):
            if key in batch.non_tensor_batch:
                batch.non_tensor_batch[key] = np.zeros(batch_size, dtype=np.float32)

    def _pad_rows_zero_loss_to_divisor(
        self,
        batch: Optional[DataProto],
        divisor: int,
    ) -> Tuple[Optional[DataProto], int]:
        if batch is None or divisor <= 1:
            return batch, 0
        original_size = len(batch.batch)
        if original_size == 0:
            return batch, 0
        remainder = original_size % divisor
        if remainder == 0:
            return batch, 0

        pad_size = divisor - remainder
        donor_indices = [idx % original_size for idx in range(pad_size)]
        pad_batch = batch[donor_indices]
        self._mark_zero_loss_padding(pad_batch)
        return DataProto.concat([batch, pad_batch]), pad_size

    @staticmethod
    def _record_zero_loss_padding_health(
        batch: Optional[DataProto],
        prefix: str,
        metrics: Dict,
    ) -> None:
        if batch is None or batch.batch is None or len(batch.batch) == 0:
            metrics[f"{prefix}/rows"] = 0
            metrics[f"{prefix}/zero_loss_rows"] = 0
            metrics[f"{prefix}/zero_loss_has_nonzero_mask_or_reward"] = 0.0
            return

        row_count = len(batch.batch)
        zero_loss_mask = np.zeros(row_count, dtype=bool)
        group_types = batch.non_tensor_batch.get("reward_dynamic_group_type", None)
        if group_types is not None and len(group_types) == row_count:
            zero_loss_mask |= np.asarray(group_types, dtype=object).astype(str) == "zero_loss_padding"
        question_sources = batch.non_tensor_batch.get("question_source", None)
        if question_sources is not None and len(question_sources) == row_count:
            zero_loss_mask |= np.asarray(question_sources, dtype=object).astype(str) == "zero_loss_padding"

        zero_loss_rows = int(np.sum(zero_loss_mask))
        metrics[f"{prefix}/rows"] = int(row_count)
        metrics[f"{prefix}/zero_loss_rows"] = zero_loss_rows
        metrics[f"{prefix}/zero_loss_rate"] = float(zero_loss_rows / row_count) if row_count > 0 else 0.0

        if zero_loss_rows <= 0:
            metrics[f"{prefix}/zero_loss_response_mask_tokens"] = 0.0
            metrics[f"{prefix}/zero_loss_loss_mask_tokens"] = 0.0
            metrics[f"{prefix}/zero_loss_reward_abs_sum"] = 0.0
            metrics[f"{prefix}/zero_loss_has_nonzero_mask_or_reward"] = 0.0
            return

        mask_indices = torch.as_tensor(zero_loss_mask, device=batch.batch["responses"].device)
        response_mask_tokens = 0.0
        loss_mask_tokens = 0.0
        reward_abs_sum = 0.0
        if "response_mask" in batch.batch.keys():
            response_mask_tokens = float(batch.batch["response_mask"][mask_indices].float().sum().item())
        if "loss_mask" in batch.batch.keys():
            loss_mask_tokens = float(batch.batch["loss_mask"][mask_indices].float().sum().item())
        if "rewards" in batch.batch.keys():
            reward_abs_sum = float(batch.batch["rewards"][mask_indices].float().abs().sum().item())

        metrics[f"{prefix}/zero_loss_response_mask_tokens"] = response_mask_tokens
        metrics[f"{prefix}/zero_loss_loss_mask_tokens"] = loss_mask_tokens
        metrics[f"{prefix}/zero_loss_reward_abs_sum"] = reward_abs_sum
        metrics[f"{prefix}/zero_loss_has_nonzero_mask_or_reward"] = (
            1.0 if response_mask_tokens > 0.0 or loss_mask_tokens > 0.0 or reward_abs_sum > 0.0 else 0.0
        )

    def _solver_group_multiple_for_reward_dynamic_sampling(self) -> int:
        solver_world_size = max(1, int(self.actor_rollout_wg[1].world_size))
        rollout_n = max(1, int(self.config.solver_actor_rollout_ref.rollout.n))
        return max(1, solver_world_size // math.gcd(solver_world_size, rollout_n))

    def _pad_solver_groups_zero_loss_to_multiple(
        self,
        batch: Optional[DataProto],
        group_multiple: int,
    ) -> Tuple[Optional[DataProto], Dict[str, float]]:
        real_groups = self._count_question_groups(batch)
        metrics = {
            "reward_dynamic_sampling/solver_group_multiple": group_multiple,
            "reward_dynamic_sampling/solver_groups_before_padding": real_groups,
            "reward_dynamic_sampling/solver_groups_after_padding": real_groups,
            "reward_dynamic_sampling/solver_zero_padded_groups": 0,
            "reward_dynamic_sampling/solver_zero_padded_trajectories": 0,
            "reward_dynamic_sampling/solver_zero_loss_padding_used": 0.0,
        }
        if batch is None or group_multiple <= 1 or real_groups == 0:
            return batch, metrics

        remainder = real_groups % group_multiple
        if remainder == 0:
            return batch, metrics

        rollout_n = max(1, int(self.config.solver_actor_rollout_ref.rollout.n))
        pad_groups = group_multiple - remainder
        pad_rows = pad_groups * rollout_n
        original_size = len(batch.batch)
        donor_indices = [idx % original_size for idx in range(pad_rows)]
        pad_batch = batch[donor_indices]
        self._mark_zero_loss_padding(pad_batch, group_size=rollout_n)

        padded_batch = DataProto.concat([batch, pad_batch])
        padded_batch.meta_info["record_count"] = real_groups
        padded_batch.meta_info["padded_record_count"] = real_groups + pad_groups

        metrics["reward_dynamic_sampling/solver_groups_after_padding"] = real_groups + pad_groups
        metrics["reward_dynamic_sampling/solver_zero_padded_groups"] = pad_groups
        metrics["reward_dynamic_sampling/solver_zero_padded_trajectories"] = pad_rows
        metrics["reward_dynamic_sampling/solver_zero_loss_padding_used"] = 1.0
        return padded_batch, metrics

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):  # 后续分析是否需要修改
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg[1].world_size  # 暂时假设proposer和solver的world_size一样
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        if parse_config_bool(
            OmegaConf.select(self.config, "qa_generation_only.enable"),
            default=False,
            name="qa_generation_only.enable",
        ):
            self._run_qa_generation_only(logger=logger)
            return

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        if self.solver_audit_enabled:
            self.solver_audit_writer = SolverAuditWriter(
                self.solver_audit_output_dir,
                save_freq=self.solver_audit_save_freq,
                start_step=self.global_steps + 1,
                run_metadata={
                    "experiment_name": self.config.trainer.experiment_name,
                    "solver_model": self.config.solver_actor_rollout_ref.model.path,
                    "proposer_model": self.config.proposer_actor_rollout_ref.model.path,
                    "resume_from_global_step": self.global_steps,
                    "solver_rollout_n": self.config.solver_actor_rollout_ref.rollout.n,
                },
            )
            print(f"Solver update audit: {self.solver_audit_writer.output_dir}")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        # Initialize proposer batch generator if not already done
        qa_buffer_path = self.config.qa_buffer.dataset_path
        self._initialize_qa_buffer_manager(qa_buffer_path=qa_buffer_path)

        defer_proposer_logprob = (
            parse_config_bool(
                OmegaConf.select(self.config, "training_performance.skip_unused_proposer_logprob"),
                default=True,
                name="training_performance.skip_unused_proposer_logprob",
            )
            and not self.use_critic_for_proposer
            and not bool(self.config.proposer_algorithm.get("use_kl_in_reward", False))
        )

        def get_index_and_cfg(role):
            is_proposer = (role == "proposer")
            role_index = 0 if is_proposer else 1
            cfg = self.config.proposer_actor_rollout_ref if is_proposer else self.config.solver_actor_rollout_ref
            return is_proposer, role_index, cfg

        def process_and_output(batch, timing_raw, metrics, role="proposer"):
            is_proposer, role_index, actor_rollout_ref_cfg = get_index_and_cfg(role)
            original_record_count = batch.meta_info.get("record_count", None)
            batch, input_oversampled_count = self._oversample_real_rows_to_divisor(
                batch,
                self.actor_rollout_wg[role_index].world_size,
                clear_proposer_idx=not is_proposer,
            )
            if original_record_count is not None:
                batch.meta_info["record_count"] = original_record_count
            if input_oversampled_count:
                metrics["real_oversampled_input_rows"] = metrics.get("real_oversampled_input_rows", 0) + input_oversampled_count

            # pop those keys for generation
            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "interaction_kwargs" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("interaction_kwargs")
            if "index" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("index")
            if "agent_name" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("agent_name")

            gen_batch = batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            # pass global_steps to trace
            gen_batch.meta_info["global_steps"] = self.global_steps
            gen_batch = gen_batch.repeat(repeat_times=actor_rollout_ref_cfg.rollout.n, interleave=True)

            with marked_timer("step", timing_raw):
                # generate a batch
                if is_proposer or (not self.config.do_search):
                    with marked_timer("gen", timing_raw, color="red"):
                        gen_batch_output = self._generate_sequences_with_temporary_padding(gen_batch, role_index)

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)
                else:
                    timer_name = "proposer_gen_with_search" if is_proposer else "solver_gen_with_search"
                    gen_batch_output, timing_raw = self.search_loop(gen_batch, timing_raw, timer_name)

                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )
                # repeat to align with repeated responses in rollout
                batch = batch.repeat(repeat_times=actor_rollout_ref_cfg.rollout.n, interleave=True)
                batch = batch.union(gen_batch_output)

            if "response_mask" not in batch.batch.keys():
                batch.batch["response_mask"] = compute_response_mask(batch)
            # Balance the number of valid tokens across DP ranks.
            # NOTE: This usually changes the order of data in the `batch`,
            # which won't affect the advantage calculation (since it's based on uid),
            # but might affect the loss calculation (due to the change of mini-batching).
            # TODO: Decouple the DP balancing and mini-batching.
            if self.config.trainer.balance_batch:
                self._balance_batch(batch, metrics=metrics)

            # compute global_valid tokens
            batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

            return batch, timing_raw, metrics

        def recompute_old_log_probs(batch, timing_raw, metrics, role="proposer"):
            is_proposer, role_index, actor_rollout_ref_cfg = get_index_and_cfg(role)

            # recompute old_log_probs
            with marked_timer("old_log_prob", timing_raw, color="blue"):
                old_log_prob = self.actor_rollout_wg[role_index].compute_log_prob(batch)
                entropys = old_log_prob.batch["entropys"]
                response_masks = batch.batch["response_mask"]

                loss_agg_mode = actor_rollout_ref_cfg.actor.loss_agg_mode

                entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                metrics.update(old_log_prob_metrics)
                old_log_prob.batch.pop("entropys")
                batch = batch.union(old_log_prob)

                if "rollout_log_probs" in batch.batch.keys():
                    # TODO: we may want to add diff of probs too.
                    rollout_old_log_probs = batch.batch["rollout_log_probs"]
                    actor_old_log_probs = batch.batch["old_log_probs"]
                    attention_mask = batch.batch["attention_mask"]
                    responses = batch.batch["responses"]
                    response_length = responses.size(1)
                    response_mask = attention_mask[:, -response_length:]

                    rollout_probs = torch.exp(rollout_old_log_probs)
                    actor_probs = torch.exp(actor_old_log_probs)
                    rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                    rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                    rollout_probs_diff_max = torch.max(rollout_probs_diff)
                    rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                    rollout_probs_diff_std = torch.std(rollout_probs_diff)
                    metrics.update(
                        {
                            "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                            "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                            "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                        }
                    )

            if self.ref_policy_wg[role_index] is not None:
                # compute reference log_prob
                with marked_timer("ref", timing_raw, color="olive"):
                    if not self.ref_in_actor:
                        ref_log_prob = self.ref_policy_wg[role_index].compute_ref_log_prob(batch)
                    else:
                        ref_log_prob = self.actor_rollout_wg[role_index].compute_ref_log_prob(batch)
                    batch = batch.union(ref_log_prob)

            # compute values
            if (self.use_critic_for_proposer and role_index == 0) or (self.use_critic_for_solver and role_index == 1):
                with marked_timer("values", timing_raw, color="cyan"):
                    values = self.critic_wg[role_index].compute_values(batch)
                    batch = batch.union(values)
            return batch, timing_raw, metrics

        def prepare_proposer_log_probs(batch, timing_raw, metrics):
            if not defer_proposer_logprob:
                return recompute_old_log_probs(batch, timing_raw, metrics)
            deferred_proposer_logprobs.defer(batch)
            return batch, timing_raw, metrics

        def should_run_solver_validation() -> bool:
            return (
                self.val_reward_fn is not None
                and self.config.trainer.test_freq > 0
                and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
            )

        def run_solver_validation(timing_raw, metrics):
            last_val_metrics = None
            if should_run_solver_validation():
                with marked_timer("testing", timing_raw, color="green"):
                    val_metrics: dict = self._validate()
                    if is_last_step:
                        last_val_metrics = val_metrics
                metrics.update(val_metrics)
                metrics["schedule/solver_validation_ran"] = 1
            return last_val_metrics

        def update(batch, timing_raw, metrics, reward_extra_infos_dict=None, role="proposer"):
            reward_tensor = batch.batch["rewards"].float()
            batch.batch["rewards"] = reward_tensor
            is_proposer, role_index, actor_rollout_ref_cfg = get_index_and_cfg(role)
            if (is_proposer and defer_proposer_logprob
                    and self.global_steps >= self.config.trainer.critic_warmup):
                batch = deferred_proposer_logprobs.materialize(
                    batch, recompute_old_log_probs, timing_raw, metrics
                )

            with marked_timer("adv", timing_raw, color="brown"):
                # we combine with rule-based rm
                reward_extra_infos_dict: dict[str, list]
                # if self.config.reward_model.launch_reward_fn_async:
                #     reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                batch.batch["token_level_scores"] = reward_tensor

                if reward_extra_infos_dict:
                    batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                # compute rewards. apply_kl_penalty if available
                alg_cfg  = self.config.proposer_algorithm if is_proposer else self.config.solver_algorithm

                if getattr(alg_cfg, "use_kl_in_reward", False):
                    kl_ctrl  = self.proposer_kl_ctrl_in_reward if is_proposer else self.solver_kl_ctrl_in_reward
                    batch, kl_metrics = apply_kl_penalty(
                        batch,
                        kl_ctrl=kl_ctrl,
                        kl_penalty=alg_cfg.kl_penalty
                    )
                    metrics.update(kl_metrics)
                else:
                    batch.batch["token_level_rewards"] = batch.batch["token_level_scores"].float()

                # compute advantages, executed on the driver process
                batch = compute_advantage(
                    batch,
                    adv_estimator=alg_cfg.adv_estimator,
                    gamma=alg_cfg.gamma,
                    lam=alg_cfg.lam,
                    num_repeat=actor_rollout_ref_cfg.rollout.n,
                    norm_adv_by_std_in_grpo=alg_cfg.get("norm_adv_by_std_in_grpo", True),
                    config=alg_cfg,
                )
                if is_proposer:
                    self._record_proposer_update_advantage_composition_metrics(batch, metrics)

            # update critic                
            if (self.use_critic_for_proposer and role_index == 0) or (self.use_critic_for_solver and role_index == 1):
                with marked_timer("update_critic", timing_raw, color="pink"):
                    critic_output = self.critic_wg[role_index].update_critic(batch)
                critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                metrics.update(critic_output_metrics)

            # implement critic warmup and optional solver warm up
            skip_actor_update = (
                self.apo_compat_enabled
                and (not is_proposer)
                and self.global_steps <= self.apo_schedule_solver_warm_up_steps
            )
            if self.config.trainer.critic_warmup <= self.global_steps and not skip_actor_update:
                with marked_timer("update_actor", timing_raw, color='red'):
                # update actor
                    if not is_proposer:
                        if self.config.do_search and actor_rollout_ref_cfg.actor.state_masking:
                            batch, metrics = self._create_loss_mask(batch, metrics)
                    batch.meta_info["is_proposer"] = is_proposer
                    batch.meta_info["multi_turn"] = actor_rollout_ref_cfg.rollout.multi_turn.enable
                    actor_output = self.actor_rollout_wg[role_index].update_actor(batch)
                    metrics["schedule/actor_update_ran"] = 1
                if not is_proposer and self.solver_audit_writer is not None:
                    with marked_timer("solver_update_audit", timing_raw):
                        audit_records = collect_solver_audit_records(
                            batch,
                            self._get_correctness_scores(batch),
                            self.global_steps,
                            decode_answer=lambda index: extract_solution(
                                self.solver_tokenizer.decode(batch.batch["responses"][index], skip_special_tokens=True),
                                target_tag="answer",
                            ),
                        )
                        self.solver_audit_writer.record_update(audit_records)
                        self.solver_audit_writer.flush(self.global_steps, force=is_last_step)
                        metrics["audit/recorded_question_groups"] = len(audit_records)
                actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                metrics.update(actor_output_metrics)
            elif skip_actor_update:
                metrics["schedule/solver_actor_update_skipped"] = 1
        
            # Log rollout generations if enabled
            rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
            if rollout_data_dir:
                with marked_timer("dump_rollout_generations", timing_raw, color="green"):
                    role_tokenizer = self.proposer_tokenizer if is_proposer else self.solver_tokenizer
                    inputs = role_tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                    outputs = role_tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                    scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                    if "request_id" in batch.non_tensor_batch:
                        reward_extra_infos_dict.setdefault(
                            "request_id",
                            batch.non_tensor_batch["request_id"].tolist(),
                        )
                    self._dump_generations(
                        inputs=inputs,
                        outputs=outputs,
                        scores=scores,
                        reward_extra_infos_dict=reward_extra_infos_dict,
                        dump_path=rollout_data_dir,
                    )

            # validate
            last_val_metrics = run_solver_validation(timing_raw, metrics) if not is_proposer else None

            # training metrics
            metrics.update(
                {
                    "training/global_step": self.global_steps,
                }
            )
            # collect metrics
            if self.use_critic_for_proposer and role_index == 0:
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic_for_proposer))
            if self.use_critic_for_solver and role_index == 1:
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic_for_solver))
            metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
            # TODO: implement actual tflpo and theoretical tflpo
            n_gpus = self.resource_pool_manager.get_n_gpus()
            metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

            return metrics, last_val_metrics

        def should_skip_proposer_update(batch: Optional[DataProto], metrics: Dict) -> bool:
            if self.apo_compat_enabled and self.global_steps <= self.apo_schedule_freeze_proposer_steps:
                metrics["schedule/proposer_actor_update_skipped"] = 1
                metrics["schedule/proposer_update_skip_warmup"] = 1
                metrics["schedule/proposer_update_skip_no_reward_rows"] = 0
                metrics["schedule/proposer_update_skip_nonpositive_rewards"] = 0
                return True

            metrics["schedule/proposer_update_skip_warmup"] = 0
            row_rewards = self._row_reward_values(batch)
            if row_rewards is None or row_rewards.size == 0:
                metrics["schedule/proposer_actor_update_skipped"] = 1
                metrics["schedule/proposer_update_skip_no_reward_rows"] = 1
                metrics["schedule/proposer_update_skip_nonpositive_rewards"] = 0
                return True

            eps = 1e-8
            positive_rows = int(np.sum(row_rewards > eps))
            metrics["schedule/proposer_update_reward_positive_rows"] = positive_rows
            metrics["schedule/proposer_update_reward_nonpositive_rows"] = int(row_rewards.size - positive_rows)
            metrics["schedule/proposer_update_reward_max"] = float(np.max(row_rewards))
            if positive_rows <= 0:
                metrics["schedule/proposer_actor_update_skipped"] = 1
                metrics["schedule/proposer_update_skip_no_reward_rows"] = 0
                metrics["schedule/proposer_update_skip_nonpositive_rewards"] = 1
                return True
            metrics["schedule/proposer_update_skip_no_reward_rows"] = 0
            metrics["schedule/proposer_update_skip_nonpositive_rewards"] = 0
            return False

        def tensor_concat_pad_value(key: str, tensor: torch.Tensor, pad_token_id: Optional[int]):
            if key in {"input_ids", "prompts", "responses"} and pad_token_id is not None:
                return int(pad_token_id)
            return 0.0 if torch.is_floating_point(tensor) else 0

        def pad_tensor_batches_for_concat(valid_batches, pad_token_id: Optional[int] = None):
            tensor_batches = [batch.batch for batch in valid_batches]
            if not tensor_batches or tensor_batches[0] is None:
                return
            if any(batch is None for batch in tensor_batches):
                return

            common_keys = set(tensor_batches[0].keys())
            for tensor_batch in tensor_batches[1:]:
                common_keys &= set(tensor_batch.keys())

            for key in sorted(common_keys):
                tensors = [tensor_batch[key] for tensor_batch in tensor_batches]
                if not all(torch.is_tensor(tensor) for tensor in tensors):
                    continue
                ndim = tensors[0].dim()
                if ndim <= 1 or any(tensor.dim() != ndim for tensor in tensors):
                    continue

                target_shape = list(tensors[0].shape)
                needs_padding = False
                for dim in range(1, ndim):
                    dim_size = max(int(tensor.shape[dim]) for tensor in tensors)
                    if any(int(tensor.shape[dim]) != dim_size for tensor in tensors):
                        needs_padding = True
                    target_shape[dim] = dim_size
                if not needs_padding:
                    continue

                for batch, tensor in zip(valid_batches, tensors):
                    if all(int(tensor.shape[dim]) == target_shape[dim] for dim in range(1, ndim)):
                        continue
                    pad = []
                    for dim in range(ndim - 1, 0, -1):
                        pad.extend([0, target_shape[dim] - int(tensor.shape[dim])])
                    batch.batch[key] = torch.nn.functional.pad(
                        tensor,
                        pad,
                        value=tensor_concat_pad_value(key, tensor, pad_token_id),
                    )

        def print_concat_debug_shapes(valid_batches):
            tensor_keys = sorted(
                {
                    key
                    for batch in valid_batches
                    if batch.batch is not None
                    for key in batch.batch.keys()
                }
            )
            print("[concat_batches] DataProto.concat failed; tensor shapes by key:")
            for key in tensor_keys:
                parts = []
                for batch_idx, batch in enumerate(valid_batches):
                    if batch.batch is None or key not in batch.batch:
                        parts.append(f"batch{batch_idx}: missing")
                        continue
                    value = batch.batch[key]
                    if torch.is_tensor(value):
                        parts.append(f"batch{batch_idx}: shape={tuple(value.shape)}, dtype={value.dtype}")
                    else:
                        parts.append(f"batch{batch_idx}: type={type(value).__name__}")
                print(f"[concat_batches] {key}: " + " | ".join(parts))

            all_keys = sorted(
                {
                    key
                    for batch in valid_batches
                    for key in batch.non_tensor_batch.keys()
                }
            )
            print("[concat_batches] DataProto.concat failed; non_tensor_batch shapes by key:")
            for key in all_keys:
                parts = []
                for batch_idx, batch in enumerate(valid_batches):
                    if key not in batch.non_tensor_batch:
                        parts.append(f"batch{batch_idx}: missing")
                        continue
                    value = np.asarray(batch.non_tensor_batch[key])
                    parts.append(
                        f"batch{batch_idx}: ndim={value.ndim}, shape={value.shape}, dtype={value.dtype}"
                    )
                print(f"[concat_batches] {key}: " + " | ".join(parts))

        def concat_batches(batch_list, pad_token_id: Optional[int] = None):
            valid_batches = [batch for batch in batch_list if batch is not None]
            if not valid_batches:
                return None
            if len(valid_batches) == 1:
                return valid_batches[0]

            try:
                pad_tensor_batches_for_concat(valid_batches, pad_token_id=pad_token_id)
                return DataProto.concat(valid_batches)
            except (RuntimeError, ValueError):
                print_concat_debug_shapes(valid_batches)
                raise


        def build_generation_round(allow_fallback: bool):
            round_proposer_metrics = {}
            round_proposer_timing = {}

            proposer_answer_batch = self._get_proposer_batch()
            proposer_answer_batch, round_proposer_timing, round_proposer_metrics = process_and_output(
                proposer_answer_batch,
                round_proposer_timing,
                round_proposer_metrics,
                role="proposer",
            )
            proposer_batch, valid_answer_nums, round_proposer_metrics = self._build_proposer_question_batch(
                proposer_answer_batch,
                round_proposer_metrics,
            )

            if valid_answer_nums <= 0 or proposer_batch is None:
                return None, None, round_proposer_metrics, round_proposer_timing

            proposer_batch, round_proposer_timing, round_proposer_metrics = process_and_output(
                proposer_batch,
                round_proposer_timing,
                round_proposer_metrics,
                role="proposer",
            )
            proposer_batch, round_proposer_timing, round_proposer_metrics = prepare_proposer_log_probs(
                proposer_batch,
                round_proposer_timing,
                round_proposer_metrics,
            )
            proposer_batch, solver_batch, round_proposer_metrics = self.construct_qa_pairs(
                proposer_batch,
                round_proposer_metrics,
                allow_fallback=allow_fallback,
            )
            return proposer_batch, solver_batch, round_proposer_metrics, round_proposer_timing

        def add_solver_fallbacks(solver_batch, target_count: int):
            current_count = 0 if solver_batch is None else int(solver_batch.meta_info.get("record_count", len(solver_batch.batch)))
            reused_count = 0
            dummy_count = 0
            dropped_count = 0
            fallback_records = []

            while current_count + len(fallback_records) < target_count:
                fallback_record = None
                if self.apo_extraction_strategy == "reuse":
                    fallback_record = self._get_reuse_problem_record()
                    if fallback_record is not None:
                        reused_count += 1
                if fallback_record is None and self.apo_fallback_to_dummy:
                    fallback_record = self._create_dummy_problem_record()
                    dummy_count += 1
                if fallback_record is None:
                    dropped_count = target_count - current_count - len(fallback_records)
                    break
                fallback_records.append(fallback_record)

            if not fallback_records:
                return solver_batch, reused_count, dummy_count, dropped_count

            fallback_batch = self._create_solver_batch_from_records(fallback_records)
            if solver_batch is None:
                return fallback_batch, reused_count, dummy_count, dropped_count

            combined_batch = DataProto.concat([solver_batch, fallback_batch])
            combined_batch.meta_info["record_count"] = current_count + len(fallback_records)
            return combined_batch, reused_count, dummy_count, dropped_count

        def merge_round_metrics(total_metrics: Dict, round_metrics: Dict):
            summable_exact_keys = {
                "generated_question_nums",
                "answer_generation_prompt_count",
                "filtered_non_entity_answer_nums",
                "filtered_retrieval_unsupported_answer_nums",
                "pre_retrieval_valid_answer_nums",
                "retrieval_supported_answer_nums",
                "sampled_answer_nums",
                "sampled_down_answer_nums",
                "valid_answer_nums",
                "reused_problem_count",
                "dummy_problem_count",
                "dropped_fallback_count",
                "invalid_without_reuse_count",
            }
            for key, value in round_metrics.items():
                if key.startswith(("invalid_question/", "filtered_answer/")) and isinstance(value, (int, float, np.integer, np.floating)):
                    total_metrics[key] = total_metrics.get(key, 0) + float(value)
                elif key in summable_exact_keys and isinstance(value, (int, float, np.integer, np.floating)):
                    total_metrics[key] = total_metrics.get(key, 0) + float(value)
                else:
                    total_metrics[key] = value

        while self.global_steps <= self.total_training_steps:
            deferred_proposer_logprobs = DeferredProposerLogProbs()
            is_last_step = self.global_steps >= self.total_training_steps
            global_step_started_at = time.perf_counter()
            
            total_timing_raw = {}
            do_profile = (
                self.global_steps in self.config.trainer.profile_steps
                if self.config.trainer.profile_steps is not None
                else False
            )
            with marked_timer("start_profile", total_timing_raw):
                self._start_profiling(do_profile)

            proposer_metrics, proposer_timing_raw = {"schedule/actor_update_ran": 0}, {}
            solver_metrics, solver_timing_raw = {"schedule/actor_update_ran": 0}, {}

            if not self.apo_compat_enabled:
                proposer_answer_batch = self._get_proposer_batch()
                proposer_answer_batch, proposer_timing_raw, proposer_metrics = process_and_output(
                    proposer_answer_batch,
                    proposer_timing_raw,
                    proposer_metrics,
                    role="proposer",
                )
                proposer_batch, valid_answer_nums, proposer_metrics = self._build_proposer_question_batch(
                    proposer_answer_batch,
                    proposer_metrics,
                )

                if valid_answer_nums > 0:
                    proposer_batch, proposer_timing_raw, proposer_metrics = process_and_output(
                        proposer_batch,
                        proposer_timing_raw,
                        proposer_metrics,
                        role="proposer",
                    )
                    proposer_batch, proposer_timing_raw, proposer_metrics = prepare_proposer_log_probs(
                        proposer_batch,
                        proposer_timing_raw,
                        proposer_metrics,
                    )

                    proposer_batch, solver_batch, proposer_metrics = self.construct_qa_pairs(
                        proposer_batch,
                        proposer_metrics,
                    )

                    if solver_batch is not None:
                        solver_batch, solver_timing_raw, solver_metrics = process_and_output(
                            solver_batch,
                            solver_timing_raw,
                            solver_metrics,
                            role="solver",
                        )

                        proposer_batch, solver_batch, acc = self.exact_match_rewards(
                            solver_batch,
                            proposer_batch,
                            proposer_metrics,
                            solver_metrics,
                        )

                        solver_metrics["training_acc"] = acc
                        solver_metrics["search_nums"] = solver_batch.non_tensor_batch["search_nums"].mean().item()

                        solver_batch, solver_timing_raw, solver_metrics = recompute_old_log_probs(
                            solver_batch,
                            solver_timing_raw,
                            solver_metrics,
                            role="solver",
                        )

                        if should_skip_proposer_update(proposer_batch, proposer_metrics):
                            proposer_metrics["dynamic_sampling/proposer_update_skipped"] = 1
                        else:
                            proposer_metrics["dynamic_sampling/proposer_update_skipped"] = 0
                            proposer_metrics, _ = update(
                                proposer_batch,
                                proposer_timing_raw,
                                proposer_metrics,
                                reward_extra_infos_dict=None,
                                role="proposer",
                            )

                        solver_metrics, last_val_metrics = update(
                            solver_batch,
                            solver_timing_raw,
                            solver_metrics,
                            reward_extra_infos_dict=None,
                            role="solver",
                        )
            else:
                if self.apo_reward_dynamic_sampling_enable:
                    configured_valid_question_rounds = max(1, self.apo_reward_dynamic_sampling_max_num_gen_batches)
                    valid_question_rounds_per_batch = 1
                    mixed_group_batches = max(1, self.apo_reward_dynamic_sampling_max_mixed_group_batches)
                    target_valid_questions = max(1, int(self.config.data.train_batch_size))
                    target_mixed_groups = target_valid_questions
                    min_mixed_groups = self.apo_reward_dynamic_sampling_min_groups

                    proposer_update_batches = []
                    solver_update_batches = []
                    reward_sampling_totals = defaultdict(float)
                    proposer_update_offset = 0
                    total_valid_questions = 0
                    total_valid_question_batches = 0
                    total_valid_question_generation_rounds = 0
                    total_underfilled_valid_question_batches = 0
                    total_mixed_groups = 0
                    total_solver_update_groups = 0
                    pre_filter_solver_totals = defaultdict(float)
                    batch_valid_groups = []
                    batch_mixed_groups = []
                    batch_all_correct_groups = []
                    batch_all_wrong_groups = []
                    batch_filtering_ratios = []
                    batch_proposer_keep_ratios = []

                    def accumulate_reward_sampling_metrics(total_metrics: Dict, round_metrics: Dict):
                        ratio_keys = {
                            "reward_dynamic_sampling/filtering_ratio",
                            "reward_dynamic_sampling/proposer_keep_ratio",
                        }
                        max_keys = {
                            "reward_dynamic_sampling/using_correctness_reward",
                            "reward_dynamic_sampling/no_solver_valid_detected",
                        }
                        for key, value in round_metrics.items():
                            if not isinstance(value, (int, float, np.integer, np.floating)):
                                continue
                            if key in ratio_keys:
                                continue
                            if key in max_keys:
                                total_metrics[key] = max(float(total_metrics.get(key, 0.0)), float(value))
                            else:
                                total_metrics[key] += float(value)

                    def offset_solver_proposer_indices(batch: Optional[DataProto], offset: int):
                        if batch is None or offset == 0 or "proposer_idx" not in batch.non_tensor_batch:
                            return
                        proposer_idx = np.asarray(batch.non_tensor_batch["proposer_idx"], dtype=int)
                        real_mask = proposer_idx >= 0
                        proposer_idx[real_mask] += offset
                        batch.non_tensor_batch["proposer_idx"] = proposer_idx

                    def count_solver_groups_with_proposer_feedback(batch: Optional[DataProto]) -> int:
                        if batch is None or "proposer_idx" not in batch.non_tensor_batch:
                            return 0
                        proposer_idx = np.asarray(batch.non_tensor_batch["proposer_idx"], dtype=int)
                        row_indices = np.where(proposer_idx >= 0)[0].tolist()
                        if not row_indices:
                            return 0
                        return self._count_question_groups(batch[row_indices])

                    def mark_proposer_rows_without_solver_feedback(batch: Optional[DataProto]) -> Dict[str, float]:
                        metrics = {
                            "reward_dynamic_sampling/no_solver_feedback_proposer_rows": 0,
                            "reward_dynamic_sampling/no_solver_feedback_invalid_rows": 0,
                            "reward_dynamic_sampling/no_solver_valid_rows": 0,
                            "reward_dynamic_sampling/no_solver_valid_detected": 0.0,
                        }
                        if batch is None or batch.batch is None or len(batch.batch) == 0:
                            return metrics

                        validated_question_text = batch.non_tensor_batch.get("validated_question_text", None)
                        group_types = []
                        invalid_rows = 0
                        no_solver_valid_rows = 0
                        for row_idx in range(len(batch.batch)):
                            question_text = ""
                            if validated_question_text is not None and row_idx < len(validated_question_text):
                                question_text = str(validated_question_text[row_idx]).strip()
                            if question_text:
                                group_types.append("no_solver_valid")
                                no_solver_valid_rows += 1
                            else:
                                group_types.append("invalid")
                                invalid_rows += 1

                        batch.non_tensor_batch["reward_dynamic_group_type"] = np.asarray(group_types, dtype=object)
                        metrics["reward_dynamic_sampling/no_solver_feedback_proposer_rows"] = len(batch.batch)
                        metrics["reward_dynamic_sampling/no_solver_feedback_invalid_rows"] = invalid_rows
                        metrics["reward_dynamic_sampling/no_solver_valid_rows"] = no_solver_valid_rows
                        metrics["reward_dynamic_sampling/no_solver_valid_detected"] = (
                            1.0 if no_solver_valid_rows > 0 else 0.0
                        )
                        return metrics

                    def add_solver_reuse_to_target(
                        solver_batch: Optional[DataProto],
                        target_count: int,
                    ) -> Tuple[Optional[DataProto], Dict[str, float]]:
                        current_count = self._count_question_groups(solver_batch)
                        requested_count = max(0, int(target_count) - current_count)
                        pool_size_before = len(self.problem_pool_manager)
                        metrics = {
                            "reward_dynamic_sampling/batch_reuse_target_groups": int(target_count),
                            "reward_dynamic_sampling/batch_reuse_candidate_groups_before": current_count,
                            "reward_dynamic_sampling/batch_reuse_requested_groups": requested_count,
                            "reward_dynamic_sampling/batch_reuse_added_groups": 0,
                            "reward_dynamic_sampling/batch_reuse_dropped_groups": 0,
                            "reward_dynamic_sampling/batch_reuse_candidate_groups_after": current_count,
                            "reward_dynamic_sampling/batch_reuse_pool_size_before": pool_size_before,
                            "reward_dynamic_sampling/batch_reuse_pool_size_after": pool_size_before,
                        }
                        if requested_count <= 0:
                            return solver_batch, metrics

                        reuse_records = self._get_reuse_problem_records(requested_count)
                        added_count = len(reuse_records)
                        metrics["reward_dynamic_sampling/batch_reuse_added_groups"] = added_count
                        metrics["reward_dynamic_sampling/batch_reuse_dropped_groups"] = requested_count - added_count
                        metrics["reward_dynamic_sampling/batch_reuse_pool_size_after"] = len(self.problem_pool_manager)

                        if not reuse_records:
                            return solver_batch, metrics

                        reuse_batch = self._create_solver_batch_from_records(reuse_records)
                        if reuse_batch is None:
                            metrics["reward_dynamic_sampling/batch_reuse_added_groups"] = 0
                            metrics["reward_dynamic_sampling/batch_reuse_dropped_groups"] = requested_count
                            return solver_batch, metrics

                        if solver_batch is None:
                            combined_batch = reuse_batch
                        else:
                            combined_batch = DataProto.concat([solver_batch, reuse_batch])
                        metrics["reward_dynamic_sampling/batch_reuse_candidate_groups_after"] = (
                            current_count + added_count
                        )
                        combined_batch.meta_info["record_count"] = current_count + added_count
                        return combined_batch, metrics

                    for _ in range(mixed_group_batches):
                        batch_proposer_round_batches = []
                        batch_solver_round_batches = []
                        batch_valid_questions = 0
                        batch_proposer_offset = 0
                        batch_generation_rounds = 0

                        for _ in range(valid_question_rounds_per_batch):
                            batch_generation_rounds += 1
                            total_valid_question_generation_rounds += 1
                            round_proposer_batch, round_solver_batch, round_proposer_metrics, round_proposer_timing = (
                                build_generation_round(allow_fallback=False)
                            )
                            merge_round_metrics(proposer_metrics, round_proposer_metrics)
                            proposer_timing_raw.update(round_proposer_timing)

                            generated_questions = int(round_proposer_metrics.get("generated_question_nums", 0))
                            batch_valid_questions += generated_questions
                            total_valid_questions += generated_questions

                            if round_proposer_batch is None:
                                if batch_valid_questions >= target_valid_questions:
                                    break
                                continue

                            offset_solver_proposer_indices(round_solver_batch, batch_proposer_offset)
                            batch_proposer_round_batches.append(round_proposer_batch)
                            batch_proposer_offset += len(round_proposer_batch.batch)

                            if round_solver_batch is not None:
                                batch_solver_round_batches.append(round_solver_batch)

                            # In the replay-clean path, all valid questions from
                            # the current generation round are sent to solver.
                            # We do not run extra rounds merely to fill
                            # target_valid_questions.
                            break

                        total_valid_question_batches += 1
                        if batch_valid_questions < target_valid_questions:
                            total_underfilled_valid_question_batches += 1

                        batch_proposer_batch = concat_batches(
                            batch_proposer_round_batches,
                            pad_token_id=self.proposer_tokenizer.pad_token_id,
                        )
                        batch_solver_batch = concat_batches(
                            batch_solver_round_batches,
                            pad_token_id=self.solver_tokenizer.pad_token_id,
                        )
                        batch_solver_batch, batch_reuse_metrics = add_solver_reuse_to_target(
                            batch_solver_batch,
                            target_valid_questions,
                        )
                        generated_solver_groups = count_solver_groups_with_proposer_feedback(batch_solver_batch)
                        solver_candidate_groups = self._count_question_groups(batch_solver_batch)
                        reuse_candidate_groups = max(0, solver_candidate_groups - generated_solver_groups)
                        if batch_solver_batch is not None:
                            batch_solver_batch.meta_info["record_count"] = solver_candidate_groups

                        if batch_proposer_batch is None:
                            if total_mixed_groups >= target_mixed_groups:
                                break
                            continue

                        filtered_proposer_batch = batch_proposer_batch
                        filtered_solver_batch = None
                        generated_mixed_solver_batch = None

                        if batch_solver_batch is not None:
                            batch_solver_metrics = {
                                "reward_dynamic_sampling/target_valid_questions": target_valid_questions,
                                "reward_dynamic_sampling/target_valid_questions_per_batch": target_valid_questions,
                                "reward_dynamic_sampling/target_mixed_groups": target_mixed_groups,
                                "reward_dynamic_sampling/min_mixed_groups": min_mixed_groups,
                                "reward_dynamic_sampling/generated_solver_groups": generated_solver_groups,
                                "reward_dynamic_sampling/reuse_candidate_groups": reuse_candidate_groups,
                                "reward_dynamic_sampling/solver_candidate_groups": solver_candidate_groups,
                                **batch_reuse_metrics,
                            }
                            accumulate_reward_sampling_metrics(
                                reward_sampling_totals,
                                {
                                    "reward_dynamic_sampling/generated_solver_groups": generated_solver_groups,
                                    "reward_dynamic_sampling/reuse_candidate_groups": reuse_candidate_groups,
                                    "reward_dynamic_sampling/solver_candidate_groups": solver_candidate_groups,
                                    **batch_reuse_metrics,
                                },
                            )
                            batch_solver_timing = {}
                            current_solver_batch, batch_solver_timing, batch_solver_metrics = process_and_output(
                                batch_solver_batch,
                                batch_solver_timing,
                                batch_solver_metrics,
                                role="solver",
                            )
                            solver_timing_raw.update(batch_solver_timing)

                            batch_proposer_batch, current_solver_batch, _ = self.exact_match_rewards(
                                current_solver_batch,
                                batch_proposer_batch,
                                proposer_metrics,
                                batch_solver_metrics,
                            )
                            self._merge_solver_batch_stats(
                                pre_filter_solver_totals,
                                self._collect_solver_batch_stats(current_solver_batch),
                            )

                            filtered_proposer_batch, generated_mixed_solver_batch, reward_sampling_metrics = (
                                self._apply_reward_dynamic_sampling_filter(batch_proposer_batch, current_solver_batch)
                            )
                            accumulate_reward_sampling_metrics(reward_sampling_totals, reward_sampling_metrics)
                            reuse_mixed_solver_batch, reuse_sampling_metrics = self._filter_reuse_solver_batch(
                                current_solver_batch
                            )
                            accumulate_reward_sampling_metrics(reward_sampling_totals, reuse_sampling_metrics)
                            filtered_solver_batch = concat_batches(
                                [generated_mixed_solver_batch, reuse_mixed_solver_batch],
                                pad_token_id=self.solver_tokenizer.pad_token_id,
                            )
                            if filtered_solver_batch is not None:
                                filtered_solver_batch.meta_info["record_count"] = self._count_question_groups(
                                    filtered_solver_batch
                                )
                            batch_valid_groups.append(
                                reward_sampling_metrics.get("reward_dynamic_sampling/original_valid_groups", 0.0)
                            )
                            batch_mixed_groups.append(
                                reward_sampling_metrics.get("reward_dynamic_sampling/mixed_groups", 0.0)
                            )
                            batch_all_correct_groups.append(
                                reward_sampling_metrics.get("reward_dynamic_sampling/all_correct_groups", 0.0)
                            )
                            batch_all_wrong_groups.append(
                                reward_sampling_metrics.get("reward_dynamic_sampling/all_wrong_groups", 0.0)
                            )
                            batch_filtering_ratios.append(
                                reward_sampling_metrics.get("reward_dynamic_sampling/filtering_ratio", 0.0)
                            )
                            batch_proposer_keep_ratios.append(
                                reward_sampling_metrics.get("reward_dynamic_sampling/proposer_keep_ratio", 0.0)
                            )
                        elif filtered_proposer_batch is not None:
                            no_solver_feedback_metrics = mark_proposer_rows_without_solver_feedback(
                                filtered_proposer_batch
                            )
                            accumulate_reward_sampling_metrics(
                                reward_sampling_totals,
                                no_solver_feedback_metrics,
                            )

                        if filtered_proposer_batch is not None:
                            offset_solver_proposer_indices(filtered_solver_batch, proposer_update_offset)
                            proposer_update_batches.append(filtered_proposer_batch)
                            proposer_update_offset += len(filtered_proposer_batch.batch)

                        if filtered_solver_batch is not None:
                            solver_update_batches.append(filtered_solver_batch)
                            total_solver_update_groups += self._count_question_groups(filtered_solver_batch)

                        if generated_mixed_solver_batch is not None:
                            total_mixed_groups += self._count_question_groups(generated_mixed_solver_batch)

                        if total_mixed_groups >= target_mixed_groups:
                            break

                    proposer_metrics["dynamic_sampling/batches_used"] = total_valid_question_generation_rounds
                    proposer_metrics["dynamic_sampling/valid_question_batches_used"] = total_valid_question_batches
                    proposer_metrics["dynamic_sampling/valid_questions"] = total_valid_questions
                    proposer_metrics["dynamic_sampling/required_valid_questions"] = target_valid_questions
                    proposer_metrics["reward_dynamic_sampling/target_valid_questions"] = target_valid_questions
                    proposer_metrics["reward_dynamic_sampling/target_valid_questions_per_batch"] = target_valid_questions
                    proposer_metrics["reward_dynamic_sampling/target_mixed_groups"] = target_mixed_groups
                    proposer_metrics["reward_dynamic_sampling/min_mixed_groups"] = min_mixed_groups
                    proposer_metrics["reward_dynamic_sampling/valid_question_rounds_per_batch"] = (
                        valid_question_rounds_per_batch
                    )
                    proposer_metrics["reward_dynamic_sampling/max_num_gen_batches"] = configured_valid_question_rounds
                    proposer_metrics["reward_dynamic_sampling/max_mixed_group_batches"] = mixed_group_batches
                    proposer_metrics["reward_dynamic_sampling/underfilled_valid_question_batches"] = (
                        total_underfilled_valid_question_batches
                    )
                    proposer_metrics["reward_dynamic_sampling/mixed_groups_collected"] = total_mixed_groups
                    proposer_metrics["reward_dynamic_sampling/solver_update_groups_collected"] = (
                        total_solver_update_groups
                    )

                    proposer_batch = concat_batches(
                        proposer_update_batches,
                        pad_token_id=self.proposer_tokenizer.pad_token_id,
                    )
                    current_solver_batch = concat_batches(
                        solver_update_batches,
                        pad_token_id=self.solver_tokenizer.pad_token_id,
                    )
                    if current_solver_batch is not None:
                        current_solver_batch.meta_info["record_count"] = self._count_question_groups(current_solver_batch)

                    current_solver_metrics = dict(reward_sampling_totals)
                    self._record_solver_batch_stats(
                        current_solver_metrics,
                        "reward_dynamic_sampling/pre_filter",
                        pre_filter_solver_totals,
                    )
                    self._record_numeric_sequence_metrics(
                        current_solver_metrics,
                        "reward_dynamic_sampling/batch_valid_groups",
                        batch_valid_groups,
                    )
                    self._record_numeric_sequence_metrics(
                        current_solver_metrics,
                        "reward_dynamic_sampling/batch_mixed_groups",
                        batch_mixed_groups,
                    )
                    self._record_numeric_sequence_metrics(
                        current_solver_metrics,
                        "reward_dynamic_sampling/batch_all_correct_groups",
                        batch_all_correct_groups,
                    )
                    self._record_numeric_sequence_metrics(
                        current_solver_metrics,
                        "reward_dynamic_sampling/batch_all_wrong_groups",
                        batch_all_wrong_groups,
                    )
                    self._record_numeric_sequence_metrics(
                        current_solver_metrics,
                        "reward_dynamic_sampling/batch_filtering_ratio",
                        batch_filtering_ratios,
                    )
                    self._record_numeric_sequence_metrics(
                        current_solver_metrics,
                        "reward_dynamic_sampling/batch_proposer_keep_ratio",
                        batch_proposer_keep_ratios,
                    )
                    original_valid_groups = current_solver_metrics.get("reward_dynamic_sampling/original_valid_groups", 0.0)
                    mixed_groups = current_solver_metrics.get("reward_dynamic_sampling/mixed_groups", 0.0)
                    all_correct_groups = current_solver_metrics.get("reward_dynamic_sampling/all_correct_groups", 0.0)
                    all_wrong_groups = current_solver_metrics.get("reward_dynamic_sampling/all_wrong_groups", 0.0)
                    if original_valid_groups > 0:
                        current_solver_metrics["reward_dynamic_sampling/filtering_ratio"] = (
                            mixed_groups / original_valid_groups
                        )
                        proposer_kept_groups = mixed_groups
                        if self.apo_proposer_reward_type in {"intermediate_difficulty", "drzero", "dr-zero"}:
                            proposer_kept_groups += all_correct_groups + all_wrong_groups
                        current_solver_metrics["reward_dynamic_sampling/proposer_keep_ratio"] = (
                            proposer_kept_groups / original_valid_groups
                        )
                    else:
                        current_solver_metrics["reward_dynamic_sampling/filtering_ratio"] = 1.0
                        current_solver_metrics["reward_dynamic_sampling/proposer_keep_ratio"] = 1.0

                    current_solver_metrics.update(
                        {
                            "reward_dynamic_sampling/target_valid_questions": target_valid_questions,
                            "reward_dynamic_sampling/target_valid_questions_per_batch": target_valid_questions,
                            "reward_dynamic_sampling/target_mixed_groups": target_mixed_groups,
                            "reward_dynamic_sampling/min_mixed_groups": min_mixed_groups,
                            "reward_dynamic_sampling/valid_question_rounds_per_batch": valid_question_rounds_per_batch,
                            "reward_dynamic_sampling/max_num_gen_batches": configured_valid_question_rounds,
                            "reward_dynamic_sampling/valid_question_batches_used": total_valid_question_batches,
                            "reward_dynamic_sampling/valid_question_generation_rounds": (
                                total_valid_question_generation_rounds
                            ),
                            "reward_dynamic_sampling/max_mixed_group_batches": mixed_group_batches,
                            "reward_dynamic_sampling/underfilled_valid_question_batches": (
                                total_underfilled_valid_question_batches
                            ),
                        }
                    )
                    current_solver_metrics["reward_dynamic_sampling/mixed_groups_collected"] = total_mixed_groups
                    current_solver_metrics["reward_dynamic_sampling/solver_update_groups_collected"] = (
                        total_solver_update_groups
                    )
                    candidate_groups = float(current_solver_metrics.get("reward_dynamic_sampling/solver_candidate_groups", 0.0))
                    generated_candidate_groups = float(
                        current_solver_metrics.get("reward_dynamic_sampling/generated_solver_groups", 0.0)
                    )
                    reuse_candidate_groups = float(
                        current_solver_metrics.get("reward_dynamic_sampling/reuse_candidate_groups", 0.0)
                    )
                    target_candidate_groups = float(target_valid_questions * max(1, total_valid_question_batches))
                    current_solver_metrics["reward_dynamic_sampling/candidate_fill_rate"] = (
                        candidate_groups / target_candidate_groups if target_candidate_groups > 0.0 else 0.0
                    )
                    current_solver_metrics["reward_dynamic_sampling/candidate_generated_group_rate"] = (
                        generated_candidate_groups / candidate_groups if candidate_groups > 0.0 else 0.0
                    )
                    current_solver_metrics["reward_dynamic_sampling/candidate_reuse_group_rate"] = (
                        reuse_candidate_groups / candidate_groups if candidate_groups > 0.0 else 0.0
                    )
                    generated_update_groups = float(total_mixed_groups)
                    reuse_update_groups = float(max(0, total_solver_update_groups - total_mixed_groups))
                    current_solver_metrics["reward_dynamic_sampling/solver_update_generated_mixed_groups"] = (
                        generated_update_groups
                    )
                    current_solver_metrics["reward_dynamic_sampling/solver_update_reuse_mixed_groups"] = (
                        reuse_update_groups
                    )
                    current_solver_metrics["reward_dynamic_sampling/solver_update_generated_mixed_group_rate"] = (
                        generated_update_groups / total_solver_update_groups if total_solver_update_groups > 0 else 0.0
                    )
                    current_solver_metrics["reward_dynamic_sampling/solver_update_reuse_mixed_group_rate"] = (
                        reuse_update_groups / total_solver_update_groups if total_solver_update_groups > 0 else 0.0
                    )

                    insufficient_generated_mixed_groups = total_mixed_groups < min_mixed_groups

                    if proposer_batch is not None:
                        self._record_reward_tensor_metrics(proposer_batch, proposer_metrics)
                        self._record_proposer_update_composition_metrics(proposer_batch, proposer_metrics)
                        proposer_metrics["reward_dynamic_sampling/proposer_rows_before_padding"] = len(
                            proposer_batch.batch
                        )
                        proposer_metrics["schedule/proposer_update_skip_insufficient_mixed_groups"] = 0
                        if insufficient_generated_mixed_groups:
                            proposer_metrics["schedule/proposer_actor_update_skipped"] = 1
                            proposer_metrics["schedule/proposer_update_skip_insufficient_mixed_groups"] = 1
                            proposer_metrics["reward_dynamic_sampling/proposer_update_skipped"] = 1
                            proposer_metrics["reward_dynamic_sampling/proposer_rows_after_padding"] = len(
                                proposer_batch.batch
                            )
                            proposer_metrics["reward_dynamic_sampling/proposer_zero_padded_trajectories"] = 0
                            proposer_metrics["reward_dynamic_sampling/proposer_zero_loss_padding_used"] = 0.0
                        elif should_skip_proposer_update(proposer_batch, proposer_metrics):
                            proposer_metrics["reward_dynamic_sampling/proposer_update_skipped"] = 1
                            proposer_metrics["reward_dynamic_sampling/proposer_rows_after_padding"] = len(
                                proposer_batch.batch
                            )
                            proposer_metrics["reward_dynamic_sampling/proposer_zero_padded_trajectories"] = 0
                            proposer_metrics["reward_dynamic_sampling/proposer_zero_loss_padding_used"] = 0.0
                        else:
                            proposer_batch, proposer_pad_size = self._pad_rows_zero_loss_to_divisor(
                                proposer_batch,
                                self.actor_rollout_wg[0].world_size,
                            )
                            proposer_metrics["reward_dynamic_sampling/proposer_update_skipped"] = 0
                            proposer_metrics["reward_dynamic_sampling/proposer_rows_after_padding"] = len(
                                proposer_batch.batch
                            )
                            proposer_metrics["reward_dynamic_sampling/proposer_zero_padded_trajectories"] = proposer_pad_size
                            proposer_metrics["reward_dynamic_sampling/proposer_zero_loss_padding_used"] = (
                                1.0 if proposer_pad_size > 0 else 0.0
                            )
                            self._record_zero_loss_padding_health(
                                proposer_batch,
                                "reward_dynamic_sampling/proposer_padding",
                                proposer_metrics,
                            )
                            proposer_metrics, _ = update(
                                proposer_batch,
                                proposer_timing_raw,
                                proposer_metrics,
                                reward_extra_infos_dict=None,
                                role="proposer",
                            )

                    no_solver_update_groups = total_solver_update_groups <= 0
                    insufficient_solver_update_groups = insufficient_generated_mixed_groups
                    if current_solver_batch is None or no_solver_update_groups or insufficient_solver_update_groups:
                        current_solver_metrics["reward_dynamic_sampling/solver_update_skipped"] = 1
                        current_solver_metrics["reward_dynamic_sampling/solver_update_skip_no_mixed_groups"] = (
                            1 if no_solver_update_groups else 0
                        )
                        current_solver_metrics["reward_dynamic_sampling/solver_update_skip_insufficient_mixed_groups"] = (
                            1 if insufficient_solver_update_groups else 0
                        )
                        current_solver_metrics["schedule/solver_actor_update_skipped"] = 1
                        solver_metrics.update(current_solver_metrics)
                        current_last_val_metrics = run_solver_validation(solver_timing_raw, solver_metrics)
                        if current_last_val_metrics is not None:
                            last_val_metrics = current_last_val_metrics
                    else:
                        current_solver_batch.meta_info["record_count"] = self._count_question_groups(current_solver_batch)
                        kept_mixed_groups = self._count_question_groups(current_solver_batch)
                        current_solver_metrics["reward_dynamic_sampling/mixed_groups_before_padding"] = kept_mixed_groups
                        current_solver_metrics["reward_dynamic_sampling/trimmed_mixed_groups"] = 0

                        current_solver_metrics["training_acc"] = self._compute_training_accuracy(current_solver_batch)
                        self._record_reward_component_metrics(current_solver_batch, current_solver_metrics)
                        self._record_solver_behavior_metrics(current_solver_batch, current_solver_metrics)
                        self._record_reward_tensor_metrics(current_solver_batch, current_solver_metrics)
                        current_solver_metrics["search_nums"] = (
                            current_solver_batch.non_tensor_batch["search_nums"].mean().item()
                            if "search_nums" in current_solver_batch.non_tensor_batch
                            else 0.0
                        )

                        if self.apo_reward_dynamic_sampling_pad_to_multiple:
                            current_solver_batch, padding_metrics = self._pad_solver_groups_zero_loss_to_multiple(
                                current_solver_batch,
                                self._solver_group_multiple_for_reward_dynamic_sampling(),
                            )
                            current_solver_metrics.update(padding_metrics)
                        self._record_zero_loss_padding_health(
                            current_solver_batch,
                            "reward_dynamic_sampling/solver_padding",
                            current_solver_metrics,
                        )

                        current_solver_timing = dict(solver_timing_raw)
                        current_solver_timing.setdefault("step", 0.0)
                        current_solver_batch, current_solver_timing, current_solver_metrics = recompute_old_log_probs(
                            current_solver_batch,
                            current_solver_timing,
                            current_solver_metrics,
                            role="solver",
                        )

                        current_solver_metrics, current_last_val_metrics = update(
                            current_solver_batch,
                            current_solver_timing,
                            current_solver_metrics,
                            reward_extra_infos_dict=None,
                            role="solver",
                        )
                        if current_last_val_metrics is not None:
                            last_val_metrics = current_last_val_metrics

                        solver_timing_raw.update(current_solver_timing)
                        solver_metrics.update(current_solver_metrics)
                else:
                    generation_rounds = 1 + self.apo_dynamic_sampling_max_retry_attempts if self.apo_dynamic_sampling_enable else 1
                    required_valid_questions = max(
                        1,
                        int(np.ceil(self.config.data.train_batch_size * self.apo_dynamic_sampling_min_valid_ratio)),
                    )
                    allow_fallback_during_generation = not self.apo_dynamic_sampling_enable

                    proposer_round_batches = []
                    solver_round_batches = []
                    total_valid_questions = 0
                    total_solver_records = 0
                    rounds_used = 0

                    for _ in range(generation_rounds):
                        rounds_used += 1
                        round_proposer_batch, round_solver_batch, round_proposer_metrics, round_proposer_timing = (
                            build_generation_round(allow_fallback=allow_fallback_during_generation)
                        )
                        merge_round_metrics(proposer_metrics, round_proposer_metrics)
                        proposer_timing_raw.update(round_proposer_timing)

                        if round_proposer_batch is not None:
                            proposer_round_batches.append(round_proposer_batch)
                        if round_solver_batch is not None:
                            solver_round_batches.append(round_solver_batch)
                            total_solver_records += int(round_solver_batch.meta_info.get("record_count", len(round_solver_batch.batch)))

                        total_valid_questions += int(round_proposer_metrics.get("generated_question_nums", 0))

                        if (not self.apo_dynamic_sampling_enable) or total_valid_questions >= required_valid_questions:
                            break

                    proposer_metrics["dynamic_sampling/batches_used"] = rounds_used
                    proposer_metrics["dynamic_sampling/valid_questions"] = total_valid_questions
                    proposer_metrics["dynamic_sampling/required_valid_questions"] = required_valid_questions

                    proposer_batch = concat_batches(
                        proposer_round_batches,
                        pad_token_id=self.proposer_tokenizer.pad_token_id,
                    )
                    solver_batch = concat_batches(
                        solver_round_batches,
                        pad_token_id=self.solver_tokenizer.pad_token_id,
                    )
                    if solver_batch is not None:
                        solver_batch.meta_info["record_count"] = total_solver_records

                    if proposer_batch is not None and self.apo_dynamic_sampling_enable:
                        solver_batch, extra_reuse_count, extra_dummy_count, extra_dropped_count = add_solver_fallbacks(
                            solver_batch,
                            self.config.data.train_batch_size,
                        )
                        proposer_metrics["reused_problem_count"] = proposer_metrics.get("reused_problem_count", 0) + extra_reuse_count
                        proposer_metrics["dummy_problem_count"] = proposer_metrics.get("dummy_problem_count", 0) + extra_dummy_count
                        proposer_metrics["dropped_fallback_count"] = proposer_metrics.get("dropped_fallback_count", 0) + extra_dropped_count

                    if proposer_batch is not None and solver_batch is None:
                        self._record_reward_tensor_metrics(proposer_batch, proposer_metrics)
                        if should_skip_proposer_update(proposer_batch, proposer_metrics):
                            proposer_metrics["dynamic_sampling/proposer_update_skipped"] = 1
                        else:
                            proposer_metrics["dynamic_sampling/proposer_update_skipped"] = 0
                            proposer_metrics, _ = update(
                                proposer_batch,
                                proposer_timing_raw,
                                proposer_metrics,
                                reward_extra_infos_dict=None,
                                role="proposer",
                            )
                    elif proposer_batch is not None and solver_batch is not None:
                        current_solver_metrics = {}
                        current_solver_timing = {}

                        current_solver_batch, current_solver_timing, current_solver_metrics = process_and_output(
                            solver_batch,
                            current_solver_timing,
                            current_solver_metrics,
                            role="solver",
                        )

                        proposer_batch, current_solver_batch, acc = self.exact_match_rewards(
                            current_solver_batch,
                            proposer_batch,
                            proposer_metrics,
                            current_solver_metrics,
                        )

                        current_solver_metrics["training_acc"] = self._compute_training_accuracy(current_solver_batch)
                        self._record_reward_tensor_metrics(current_solver_batch, current_solver_metrics)
                        self._record_reward_tensor_metrics(proposer_batch, proposer_metrics)
                        current_solver_metrics["search_nums"] = current_solver_batch.non_tensor_batch["search_nums"].mean().item()

                        current_solver_batch, current_solver_timing, current_solver_metrics = recompute_old_log_probs(
                            current_solver_batch,
                            current_solver_timing,
                            current_solver_metrics,
                            role="solver",
                        )

                        if should_skip_proposer_update(proposer_batch, proposer_metrics):
                            proposer_metrics["dynamic_sampling/proposer_update_skipped"] = 1
                        else:
                            proposer_metrics["dynamic_sampling/proposer_update_skipped"] = 0
                            proposer_metrics, _ = update(
                                proposer_batch,
                                proposer_timing_raw,
                                proposer_metrics,
                                reward_extra_infos_dict=None,
                                role="proposer",
                            )

                        current_solver_metrics, current_last_val_metrics = update(
                            current_solver_batch,
                            current_solver_timing,
                            current_solver_metrics,
                            reward_extra_infos_dict=None,
                            role="solver",
                        )
                        if current_last_val_metrics is not None:
                            last_val_metrics = current_last_val_metrics

                        solver_timing_raw.update(current_solver_timing)
                        solver_metrics.update(current_solver_metrics)

            if defer_proposer_logprob:
                computed = deferred_proposer_logprobs.scores is not None
                proposer_metrics["performance/proposer_logprob_deferred"] = 1
                proposer_metrics["performance/proposer_logprob_computed"] = int(computed)
                proposer_metrics["performance/proposer_logprob_computed_rows"] = (
                    deferred_proposer_logprobs.row_count if computed else 0
                )
                proposer_metrics["performance/proposer_logprob_skipped_rows"] = (
                    0 if computed else deferred_proposer_logprobs.row_count
                )
                # Uncomputed entropy diagnostics are absent, never synthetic zeros.
                deferred_proposer_logprobs.batches.clear()

            # Also close empty intervals when the solver update was skipped.
            if self.solver_audit_writer is not None:
                self.solver_audit_writer.flush(self.global_steps, force=is_last_step)

            self.max_steps_duration = max(
                self.max_steps_duration, time.perf_counter() - global_step_started_at
            )
            solver_metrics["schedule/checkpoint_saved"] = int(
                self._maybe_save_checkpoint(is_last_step, total_timing_raw)
            )

            with marked_timer("stop_profile", total_timing_raw):
                self._stop_profiling(do_profile)

            for k in list(proposer_metrics.keys()):
                proposer_metrics["proposer/" + k] = proposer_metrics.pop(k)

            for k in list(solver_metrics.keys()):
                solver_metrics["solver/" + k] = solver_metrics.pop(k)

            if self.apo_compat_enabled:
                proposer_metrics["proposer/problem_pool/size"] = len(self.problem_pool_manager.problems)

            # TODO: make a canonical logger that supports various backend
            logger.log(data=proposer_metrics, step=self.global_steps)
            logger.log(data=solver_metrics, step=self.global_steps)

            self._maybe_clear_problem_pool()

            progress_bar.update(1)
            self.global_steps += 1

            if is_last_step:
                pprint(f"Final validation metrics: {last_val_metrics}")
                progress_bar.close()
                return

    def search_loop(self, batch: DataProto, timing_raw: dict, timer_name: str):
        first_input_ids = batch.batch['input_ids'][:, -self.gen_config.max_start_length:].clone().long()

        with marked_timer(timer_name, timing_raw, color="red"):
            self.generation_manager.timing_raw = timing_raw
            with torch.no_grad():
                final_gen_batch_output = self.generation_manager.run_llm_loop(
                    gen_batch=batch,
                    initial_input_ids=first_input_ids
                )

            for key in final_gen_batch_output.batch.keys():
                final_gen_batch_output.batch[key] = final_gen_batch_output.batch[key].long()

        return final_gen_batch_output, timing_raw

    def _generate_role_sequences_for_qa_only(self, batch: DataProto, role: str = "proposer") -> DataProto:
        """Run model rollout without reward/logprob/update for QA-generation-only evaluation."""
        is_proposer = role == "proposer"
        role_index = 0 if is_proposer else 1
        actor_rollout_ref_cfg = (
            self.config.proposer_actor_rollout_ref if is_proposer else self.config.solver_actor_rollout_ref
        )

        batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
        non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
        for key in [
            "multi_modal_data",
            "raw_prompt",
            "tools_kwargs",
            "interaction_kwargs",
            "index",
            "agent_name",
        ]:
            if key in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append(key)

        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
        )
        gen_batch.meta_info["global_steps"] = self.global_steps
        gen_batch = gen_batch.repeat(repeat_times=actor_rollout_ref_cfg.rollout.n, interleave=True)

        with torch.no_grad():
            if is_proposer or (not self.config.do_search):
                gen_batch_output = self._generate_sequences_with_temporary_padding(gen_batch, role_index)
            else:
                first_input_ids = gen_batch.batch["input_ids"][:, -self.gen_config.max_start_length:].clone().long()
                self.generation_manager.timing_raw = {}
                gen_batch_output = self.generation_manager.run_llm_loop(
                    gen_batch=gen_batch,
                    initial_input_ids=first_input_ids,
                )

        gen_batch_output.meta_info.pop("timing", None)
        batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
        batch = batch.repeat(repeat_times=actor_rollout_ref_cfg.rollout.n, interleave=True)
        batch = batch.union(gen_batch_output)
        if "response_mask" not in batch.batch.keys():
            batch.batch["response_mask"] = compute_response_mask(batch)
        return batch

    @staticmethod
    def _json_default(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        return str(value)

    def _write_json(self, path: str, payload: dict):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=self._json_default)

    def _run_qa_generation_only(self, logger=None):
        cfg = self.config.get("qa_generation_only", {}) or {}
        max_steps = int(cfg.get("max_steps", 1))
        target_qa_pairs = cfg.get("target_qa_pairs", None)
        target_qa_pairs = int(target_qa_pairs) if target_qa_pairs is not None else None
        allow_fallback = parse_config_bool(
            cfg.get("allow_fallback", False),
            default=False,
            name="qa_generation_only.allow_fallback",
        )
        output_dir = str(
            cfg.get(
                "output_dir",
                os.path.join(self.load_log_path, "qa_generation_only"),
            )
        )
        os.makedirs(output_dir, exist_ok=True)

        self._initialize_qa_buffer_manager(qa_buffer_path=self.config.qa_buffer.dataset_path)

        summary_path = os.path.join(output_dir, "summary.json")

        summary = {
            "mode": "qa_generation_only",
            "max_steps": max_steps,
            "target_qa_pairs": target_qa_pairs,
            "data_train_batch_size": int(self.config.data.train_batch_size),
            "generated_answer_records": 0,
            "certified_prompt_records": 0,
            "valid_qa_pairs": 0,
            "invalid_question_reasons": defaultdict(int),
            "steps": [],
        }

        for local_step in range(max_steps):
            self.global_steps = local_step + 1
            step_total_start = time.perf_counter()
            step_metrics = {"step": self.global_steps}
            step_timing = {}

            stage_start = time.perf_counter()
            proposer_answer_input_batch = self._get_proposer_batch()
            step_timing["timing/prepare_answer_batch_sec"] = time.perf_counter() - stage_start
            stage_start = time.perf_counter()
            answer_batch = self._generate_role_sequences_for_qa_only(
                proposer_answer_input_batch,
                role="proposer",
            )
            step_timing["timing/answer_generation_sec"] = time.perf_counter() - stage_start
            real_answer_count = int(
                answer_batch.meta_info.get(
                    "answer_generation_prompt_count",
                    answer_batch.batch["responses"].shape[0],
                )
            )
            real_answer_count = min(real_answer_count, answer_batch.batch["responses"].shape[0])
            summary["generated_answer_records"] += real_answer_count
            step_metrics["answer_records"] = real_answer_count
            step_metrics["answer_generation_prompt_count"] = real_answer_count

            proposer_metrics = {}
            stage_start = time.perf_counter()
            question_batch, valid_answer_nums, proposer_metrics = self._build_proposer_question_batch(
                answer_batch,
                proposer_metrics,
            )
            step_timing["timing/build_question_batch_sec"] = time.perf_counter() - stage_start
            step_metrics.update({f"proposer/{k}": v for k, v in proposer_metrics.items()})
            if valid_answer_nums <= 0 or question_batch is None:
                step_timing["timing/step_total_sec"] = time.perf_counter() - step_total_start
                step_metrics.update(step_timing)
                summary["steps"].append(step_metrics)
                if logger is not None:
                    logger.log(data={f"qa_generation_only/{k}": v for k, v in step_metrics.items()}, step=self.global_steps)
                continue

            stage_start = time.perf_counter()
            question_batch = self._generate_role_sequences_for_qa_only(question_batch, role="proposer")
            step_timing["timing/question_generation_sec"] = time.perf_counter() - stage_start
            stage_start = time.perf_counter()
            question_batch, solver_batch, proposer_metrics = self.construct_qa_pairs(
                question_batch,
                proposer_metrics,
                allow_fallback=allow_fallback,
            )
            step_timing["timing/construct_qa_pairs_sec"] = time.perf_counter() - stage_start

            real_question_count = int(proposer_metrics.get("question_prompt_count", valid_answer_nums))
            valid_question_candidates = int(proposer_metrics.get("valid_question_candidate_nums", 0))
            selected_valid_qa_pairs = int(proposer_metrics.get("selected_valid_question_nums", 0))
            for key, value in proposer_metrics.items():
                if str(key).startswith("invalid_question/"):
                    reason = str(key).split("/", 1)[1]
                    summary["invalid_question_reasons"][reason] += int(value)

            summary["certified_prompt_records"] += real_question_count
            summary["valid_qa_pairs"] += selected_valid_qa_pairs
            step_metrics["certified_prompt_records"] = real_question_count
            step_metrics["valid_question_candidates"] = valid_question_candidates
            step_metrics["selected_valid_qa_pairs"] = selected_valid_qa_pairs
            step_metrics["valid_qa_pairs"] = selected_valid_qa_pairs
            step_metrics.update({f"proposer/{k}": v for k, v in proposer_metrics.items()})
            step_timing["timing/step_total_sec"] = time.perf_counter() - step_total_start
            step_metrics.update(step_timing)
            summary["steps"].append(step_metrics)

            if logger is not None:
                logger.log(data={f"qa_generation_only/{k}": v for k, v in step_metrics.items()}, step=self.global_steps)

            stage_start = time.perf_counter()
            self._write_json(
                summary_path,
                {
                    **summary,
                    "invalid_question_reasons": dict(summary["invalid_question_reasons"]),
                },
            )
            step_metrics["timing/summary_write_sec"] = time.perf_counter() - stage_start
            if target_qa_pairs is not None and summary["valid_qa_pairs"] >= target_qa_pairs:
                break

        self._write_json(
            summary_path,
            {
                **summary,
                "invalid_question_reasons": dict(summary["invalid_question_reasons"]),
            },
        )
        print(f"[qa_generation_only] output_dir={output_dir}")
        print(f"[qa_generation_only] valid_qa_pairs={summary['valid_qa_pairs']}")
        print(f"[qa_generation_only] summary={summary_path}")

    def _gpu_padding(self, batch: DataProto) -> DataProto:
        num_gpus = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes // 2
        if num_gpus <= 1:
            return batch

        batch_size = batch.batch['input_ids'].shape[0]
        remainder = batch_size % num_gpus

        if remainder == 0:
            return batch

        # Add padding sequences
        padding_size = num_gpus - remainder
        padded_batch = {}

        for k, v in batch.batch.items():
            # Use first sequence as padding template
            pad_sequence = v[0:1].repeat(padding_size, *[1] * (len(v.shape) - 1))
            padded_batch[k] = torch.cat([v, pad_sequence], dim=0)

        padded_non_tensor_batch = {}
        for k, v in batch.non_tensor_batch.items():
            pad_sequence = np.repeat(v[0:1], repeats=padding_size, axis=0)
            padded_non_tensor_batch[k] = np.concatenate([v, pad_sequence], axis=0)

        padded_active_batch = DataProto.from_dict(padded_batch)

        padded_active_batch.non_tensor_batch = padded_non_tensor_batch

        padded_active_batch.meta_info = copy.deepcopy(batch.meta_info)

        return padded_active_batch

    @staticmethod
    def _to_1d_object_array(values) -> np.ndarray:
        values = list(values)
        array = np.empty(len(values), dtype=object)
        for idx, value in enumerate(values):
            array[idx] = value
        return array

    def _prepare_generation_batch(self, 
                                  raw_prompts: List,
                                  reward_model_array: np.ndarray = None,
                                  questions: np.ndarray = None,
                                  answers: np.ndarray = None,
                                  temperature: float = 1.0,
                                  long_prompt: bool = False,
                                  tokenizer=None,
                                  max_prompt_length: Optional[int] = None,
                                  system_prompt: Optional[str] = None) -> DataProto:
        """将消息列表转换为VERL的DataProto格式"""
        tokenizer = tokenizer or self.solver_tokenizer

        # Tokenize
        messages = []
        for prompt in raw_prompts:
            prompt_messages = []
            if system_prompt:
                prompt_messages.append({'content': system_prompt, 'role': 'system'})
            prompt_messages.append({'content': prompt, 'role': 'user'})
            messages.append(prompt_messages)

        prompt_with_chat_template = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        model_inputs = tokenizer(prompt_with_chat_template, padding=True, return_tensors="pt", add_special_tokens=False)

        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        if max_prompt_length is None:
            max_length = (
                self.config.proposer_actor_rollout_ref.rollout.prompt_length
                if long_prompt
                else self.config.data.max_prompt_length
            )
        else:
            max_length = max_prompt_length

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            pad_token_id=tokenizer.pad_token_id,
            left_pad=True,
            truncation='error'
        )

        def compute_position_id_with_mask(mask):
            return torch.clip(torch.cumsum(mask, dim=-1) - 1, min=0, max=None)
        
        position_ids = compute_position_id_with_mask(attention_mask)

        # vLLM prefers raw_prompt_ids, while FSDP computes probabilities using
        # input_ids. Derive both from the same postprocessed chat-template tokens.
        # Use the attention mask: a legitimate EOS/BOS token can equal pad_token_id.
        raw_prompt_ids = [
            ids[mask.bool()].tolist() for ids, mask in zip(input_ids, attention_mask)
        ]

        if reward_model_array is not None:
            if not isinstance(reward_model_array, np.ndarray):
                reward_model_array = np.array(reward_model_array, dtype=object)
            reward_model = reward_model_array
        else:
            reward_model = np.array([{} for _ in range(len(raw_prompts))], dtype=object)

        if questions is not None:
            if not isinstance(questions, np.ndarray):
                questions_array = np.array(questions, dtype=object)
            else:
                questions_array = questions
        else:
            questions_array = np.array([[] for _ in range(len(raw_prompts))], dtype=object)

        if answers is not None:
            if not isinstance(answers, np.ndarray):
                answers_array = np.array(answers, dtype=object)
            else:
                answers_array = answers
        else:
            answers_array = np.array([[] for _ in range(len(raw_prompts))], dtype=object)

        raw_prompt_array = np.array(raw_prompts, dtype=object)

        batch_dict = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "raw_prompt_ids": self._to_1d_object_array(raw_prompt_ids),
            "raw_prompt": raw_prompt_array,
            "reward_model": reward_model,
            "questions": questions_array,
            "target_answers": answers_array
        }

        batch = DataProto.from_single_dict(batch_dict)

        batch.meta_info["temperature"] = temperature

        return batch

    def _check_question_length(self, question: str) -> Tuple[bool, int]:
        question_length = len(question.strip())
        if not self.question_length_filter_enabled:
            return True, question_length

        if question_length < self.question_min_chars:
            return False, question_length

        if self.question_max_chars > 0 and question_length > self.question_max_chars:
            return False, question_length

        return True, question_length

    @staticmethod
    def _extract_unique_tag(text: str, tag: str, allow_multiple: bool = True) -> Tuple[Optional[str], Optional[str]]:
        matches = list(re.finditer(rf"<{tag}>\s*(.*?)\s*</{tag}>", text or "", re.DOTALL | re.IGNORECASE))
        if not matches:
            return None, f"missing_{tag}"
        if len(matches) > 1:
            if not allow_multiple:
                return None, f"multiple_{tag}"
            contents = [match.group(1).strip() for match in matches]
            contents = [content for content in contents if content and content != "..."]
            if not contents:
                return None, f"empty_{tag}"
            return contents[-1], None

        content = matches[0].group(1).strip()
        if not content:
            return None, f"empty_{tag}"
        return content, None

    def _validate_generated_question(
        self,
        response_text: str,
        answer: str,
        materials: str,
    ) -> Tuple[bool, Optional[str], str, int, int]:
        question, reason = self._extract_unique_tag(
            response_text,
            "question",
            allow_multiple=self.apo_allow_multiple_question_tags if self.apo_compat_enabled else True,
        )
        if question is None:
            return False, None, reason, 0, 0

        question = question.strip()
        if question and not question.endswith("?"):
            question += "?"

        question_length = len(question.strip())
        question_word_count = len(question.strip().split())

        if self.apo_compat_enabled:
            if question_length < self.apo_question_min_chars:
                return False, question, "too_short_chars", question_length, question_word_count
            if self.apo_question_max_chars > 0 and question_length > self.apo_question_max_chars:
                return False, question, "too_long_chars", question_length, question_word_count
            if question_word_count < self.apo_question_min_words:
                return False, question, "too_short_words", question_length, question_word_count
            if self.apo_disallow_answer_in_question and answer and contains_answer_surface_leak(question, answer):
                return False, question, "answer_leak", question_length, question_word_count
            if self.apo_require_supporting_info and not str(materials or "").strip():
                return False, question, "missing_supporting_info", question_length, question_word_count
            certified_errors = validate_question_against_certified_materials(
                question,
                answer,
                materials,
                require_outer_entity=self.apo_require_outer_entity,
                disallow_bridge_entities=self.apo_disallow_bridge_entities,
                disallow_answer=self.apo_disallow_answer_in_question,
            )
            if certified_errors:
                return False, question, ",".join(certified_errors), question_length, question_word_count
            return True, question, "valid", question_length, question_word_count

        length_ok, _ = self._check_question_length(question)
        if not length_ok:
            return False, question, "length_filter_failed", question_length, question_word_count
        certified_errors = validate_question_against_certified_materials(question, answer, materials)
        if certified_errors:
            return False, question, ",".join(certified_errors), question_length, question_word_count
        return True, question, "valid", question_length, question_word_count

    def _make_solver_problem_record(
        self,
        question: str,
        answer: str,
        proposer_idx: int,
        source: str,
        materials: str = "",
        question_uid: Optional[str] = None,
        solver_audit: Optional[dict] = None,
    ) -> dict:
        return {
            "question": question,
            "answer": answer,
            "proposer_idx": proposer_idx,
            "source": source,
            "materials": materials,
            "question_uid": question_uid or str(uuid.uuid4()),
            "solver_audit": solver_audit,
            "reward_model": {"ground_truth": {"target": [answer], "style": "rule"}},
        }

    def _solver_audit_metadata(self, proposer_batch: DataProto, index: int) -> Optional[dict]:
        if not self.solver_audit_enabled:
            return None
        contexts = proposer_batch.non_tensor_batch.get("solver_audit", None)
        if contexts is None:
            return None
        metadata = dict(contexts[index] or {})
        if not metadata.get("origin_question_id"):
            question_uid = str(proposer_batch.non_tensor_batch["question_uid"][index])
            # Each response to the same proposer prompt is a distinct task. Cache
            # its identity before concatenation/reordering and problem-pool reuse.
            metadata["origin_question_id"] = f"{question_uid}:{index}"
            contexts[index] = metadata
        return metadata

    def _get_reuse_problem_record(self) -> Optional[dict]:
        reused_records = self._get_reuse_problem_records(1)
        if not reused_records:
            return None
        return reused_records[0]

    def _get_reuse_problem_records(self, count: int) -> List[dict]:
        reused_records = self.problem_pool_manager.sample_by_success_rate(
            self.apo_reuse_success_rate_threshold,
            count,
        )
        prepared_records = []
        for reused in reused_records:
            reused.setdefault("problem_pool_uid", str(uuid.uuid4()))
            reused["proposer_idx"] = -1
            reused["source"] = "reused"
            reused["question_uid"] = str(uuid.uuid4())
            prepared_records.append(reused)
        return prepared_records

    def _create_dummy_problem_record(self) -> dict:
        return self._make_solver_problem_record(
            question="This is a dummy problem. Please directly output </answer>",
            answer="dummy_answer",
            proposer_idx=-1,
            source="dummy",
            materials="",
            question_uid=str(uuid.uuid4()),
        )

    def _create_solver_batch_from_records(self, records: List[dict]) -> Optional[DataProto]:
        if not records:
            return None

        raw_prompts = [make_prefix_for_solver(record["question"]) for record in records]
        reward_models = [record["reward_model"] for record in records]
        questions = [record["question"] for record in records]
        solver_batch = self._prepare_generation_batch(
            raw_prompts,
            reward_model_array=reward_models,
            questions=questions,
            temperature=self.config.solver_actor_rollout_ref.rollout.temperature,
            tokenizer=self.solver_tokenizer,
            max_prompt_length=self.config.solver_actor_rollout_ref.rollout.prompt_length,
        )
        solver_batch_size = solver_batch.batch["input_ids"].shape[0]
        proposer_idx = np.array([record["proposer_idx"] for record in records], dtype=int)
        if proposer_idx.shape[0] < solver_batch_size:
            pad_size = solver_batch_size - proposer_idx.shape[0]
            proposer_idx = np.concatenate([proposer_idx, np.full(pad_size, -1, dtype=int)], axis=0)

        question_sources = np.array([record["source"] for record in records], dtype=object)
        question_materials = np.array([record["materials"] for record in records], dtype=object)
        question_uids = np.array([record["question_uid"] for record in records], dtype=object)
        problem_pool_uids = np.array([record.get("problem_pool_uid", "") for record in records], dtype=object)
        reward_model_array = np.array(reward_models, dtype=object)

        if question_sources.shape[0] < solver_batch_size:
            pad_size = solver_batch_size - question_sources.shape[0]
            question_sources = np.concatenate(
                [question_sources, np.full(pad_size, question_sources[0], dtype=object)], axis=0
            )
            question_materials = np.concatenate(
                [question_materials, np.full(pad_size, question_materials[0], dtype=object)], axis=0
            )
            question_uids = np.concatenate([question_uids, np.full(pad_size, question_uids[0], dtype=object)], axis=0)
            problem_pool_uids = np.concatenate(
                [problem_pool_uids, np.full(pad_size, problem_pool_uids[0], dtype=object)], axis=0
            )
            reward_model_array = np.concatenate(
                [reward_model_array, np.full(pad_size, reward_model_array[0], dtype=object)], axis=0
            )

        solver_batch.non_tensor_batch["proposer_idx"] = proposer_idx
        solver_batch.non_tensor_batch["question_source"] = question_sources
        solver_batch.non_tensor_batch["question_materials"] = question_materials
        solver_batch.non_tensor_batch["question_uid"] = question_uids
        solver_batch.non_tensor_batch["problem_pool_uid"] = problem_pool_uids
        solver_batch.non_tensor_batch["reward_model"] = reward_model_array
        if self.solver_audit_enabled:
            audit_metadata = [record.get("solver_audit") for record in records]
            audit_metadata.extend([audit_metadata[0]] * (solver_batch_size - len(audit_metadata)))
            solver_batch.non_tensor_batch["solver_audit"] = self._to_1d_object_array(audit_metadata)
        solver_batch.meta_info["record_count"] = len(records)
        return solver_batch

    def _record_problem_pool_entries(
        self,
        proposer_batch: DataProto,
        proposer_success_rates: Dict[int, float],
        proposer_metrics: Optional[Dict] = None,
    ):
        if not proposer_success_rates:
            return

        question_texts = proposer_batch.non_tensor_batch.get("validated_question_text", None)
        question_materials = proposer_batch.non_tensor_batch.get("question_materials", None)
        target_answers = proposer_batch.non_tensor_batch.get("target_answers", None)
        question_uids = proposer_batch.non_tensor_batch.get("question_uid", None)

        if question_texts is None or target_answers is None:
            return

        records = []
        for idx, success_rate in proposer_success_rates.items():
            question = question_texts[idx]
            answer = target_answers[idx]
            if not question or not answer:
                continue
            materials = question_materials[idx] if question_materials is not None else ""
            question_uid = question_uids[idx] if question_uids is not None else str(uuid.uuid4())
            records.append(
                {
                    "question": question,
                    "answer": answer,
                    "materials": materials,
                    "question_uid": question_uid,
                    "reward_model": {"ground_truth": {"target": [answer], "style": "rule"}},
                    "success_rate": float(success_rate),
                    "solver_audit": self._solver_audit_metadata(proposer_batch, idx),
                }
            )

        mixed_records = [
            record
            for record in records
            if self.apo_pool_min_success_rate <= float(record.get("success_rate", 0.0)) < 1.0
        ]
        if proposer_metrics is not None:
            proposer_metrics["problem_pool/generated_candidates"] = len(records)
            proposer_metrics["problem_pool/generated_inserted_mixed"] = len(mixed_records)
            proposer_metrics["problem_pool/generated_skipped_non_mixed"] = len(records) - len(mixed_records)

        if mixed_records:
            self.problem_pool_manager.add_many(mixed_records)
            if self.qa_buffer_manager is not None:
                qa_buffer_metrics = self.qa_buffer_manager.add_generated_questions(mixed_records)
                if proposer_metrics is not None:
                    proposer_metrics.update(qa_buffer_metrics)

    def _maybe_clear_problem_pool(self):
        if not self.apo_compat_enabled:
            return
        if self.apo_pool_clear_interval <= 0:
            return
        if self.global_steps % self.apo_pool_clear_interval == 0:
            self.problem_pool_manager.clear(self.apo_pool_keep_ratio)

    @staticmethod
    def _json_safe_for_sample_log(value, max_chars: int = 3000):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().tolist()
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (str, int, float, bool)):
            if isinstance(value, str) and len(value) > max_chars:
                return value[:max_chars] + "...[truncated]"
            return value
        if isinstance(value, dict):
            return {
                str(k): AgoRayPPOTrainer._json_safe_for_sample_log(v, max_chars=max_chars)
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [
                AgoRayPPOTrainer._json_safe_for_sample_log(v, max_chars=max_chars)
                for v in list(value)[:50]
            ]
        text = str(value)
        if len(text) > max_chars:
            return text[:max_chars] + "...[truncated]"
        return text

    def _maybe_dump_proposer_group_samples(
        self,
        proposer_batch: DataProto,
        solver_batch: DataProto,
        proposer_to_solver: Dict[int, List[int]],
        reward_per_solver: np.ndarray,
        mixed_proposer: set,
        all_correct_proposer: set,
        all_wrong_proposer: set,
        invalid_proposer: set,
        no_solver_valid_proposer: set,
    ) -> Dict[str, float]:
        metrics = {
            "reward_dynamic_sampling/proposer_sample_dumped": 0.0,
            "reward_dynamic_sampling/proposer_sample_dump_rows": 0,
            "reward_dynamic_sampling/proposer_sample_dump_error": 0.0,
        }
        try:
            test_freq = int(OmegaConf.select(self.config, "trainer.test_freq") or -1)
        except (TypeError, ValueError):
            test_freq = -1
        if test_freq <= 0 or self.global_steps <= 0 or self.global_steps % test_freq != 0:
            return metrics

        def get_non_tensor(batch: DataProto, key: str, idx: int, default=None):
            values = batch.non_tensor_batch.get(key, None)
            if values is None:
                return default
            try:
                if idx < len(values):
                    return values[idx]
            except TypeError:
                return default
            return default

        def decode_proposer_response(idx: int) -> str:
            try:
                token_ids = proposer_batch.batch["responses"][idx].detach().cpu().tolist()
                return self.proposer_tokenizer.decode(token_ids, skip_special_tokens=True)
            except Exception:
                return ""

        def solver_values(indices: List[int], key: str):
            values = solver_batch.non_tensor_batch.get(key, None)
            if values is None:
                return []
            result = []
            for solver_i in indices:
                if solver_i < len(values):
                    result.append(values[solver_i])
            return result

        sample_limit = 8
        rng = random.Random(self.global_steps * 1009 + len(proposer_batch.batch))
        categories = {
            "mixed": mixed_proposer,
            "all_correct": all_correct_proposer,
            "all_wrong": all_wrong_proposer,
            "invalid": invalid_proposer,
            "no_solver_valid": no_solver_valid_proposer,
        }
        row_rewards = self._row_reward_values(proposer_batch)
        rows = []
        for category, proposer_indices in categories.items():
            sorted_indices = sorted(int(idx) for idx in proposer_indices)
            if len(sorted_indices) > sample_limit:
                sorted_indices = sorted(rng.sample(sorted_indices, sample_limit))
            for proposer_i in sorted_indices:
                solver_indices = proposer_to_solver.get(proposer_i, [])
                solver_rewards = [
                    float(reward_per_solver[solver_i])
                    for solver_i in solver_indices
                    if solver_i < reward_per_solver.shape[0]
                ]
                row = {
                    "step": int(self.global_steps),
                    "category": category,
                    "proposer_idx": int(proposer_i),
                    "question_uid": self._json_safe_for_sample_log(
                        get_non_tensor(proposer_batch, "question_uid", proposer_i)
                    ),
                    "question_group_id": self._json_safe_for_sample_log(
                        get_non_tensor(proposer_batch, "question_group_id", proposer_i)
                    ),
                    "target_answer": self._json_safe_for_sample_log(
                        get_non_tensor(proposer_batch, "target_answers", proposer_i)
                    ),
                    "validated_question": self._json_safe_for_sample_log(
                        get_non_tensor(proposer_batch, "validated_question_text", proposer_i)
                    ),
                    "proposer_response": self._json_safe_for_sample_log(
                        decode_proposer_response(proposer_i),
                        max_chars=3000,
                    ),
                    "question_materials": self._json_safe_for_sample_log(
                        get_non_tensor(proposer_batch, "question_materials", proposer_i),
                        max_chars=3000,
                    ),
                    "proposer_row_reward": (
                        float(row_rewards[proposer_i])
                        if row_rewards is not None and proposer_i < row_rewards.shape[0]
                        else None
                    ),
                    "solver_feedback_count": int(len(solver_indices)),
                    "solver_success_rate": (
                        float(np.mean(np.asarray(solver_rewards) > 0.0)) if solver_rewards else None
                    ),
                    "solver_correctness": self._json_safe_for_sample_log(solver_rewards),
                    "solver_search_nums": self._json_safe_for_sample_log(
                        solver_values(solver_indices, "search_nums")
                    ),
                    "solver_question_sources": self._json_safe_for_sample_log(
                        solver_values(solver_indices, "question_source")
                    ),
                    "solver_questions": self._json_safe_for_sample_log(
                        solver_values(solver_indices, "questions"),
                        max_chars=1000,
                    ),
                }
                rows.append(row)

        try:
            dump_root = OmegaConf.select(self.config, "trainer.proposer_sample_dir")
            if not dump_root:
                dump_root = OmegaConf.select(self.config, "trainer.default_local_dir")
            if not dump_root:
                dump_root = os.getcwd()
            dump_dir = os.path.join(str(dump_root), "proposer_test_samples")
            os.makedirs(dump_dir, exist_ok=True)
            dump_path = os.path.join(dump_dir, f"step_{int(self.global_steps):08d}.jsonl")
            with open(dump_path, "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            metrics["reward_dynamic_sampling/proposer_sample_dumped"] = 1.0
            metrics["reward_dynamic_sampling/proposer_sample_dump_rows"] = len(rows)
        except Exception as exc:
            metrics["reward_dynamic_sampling/proposer_sample_dump_error"] = 1.0
            print(f"Warning: failed to dump proposer group samples at step {self.global_steps}: {exc}")
        return metrics

    def _apply_reward_dynamic_sampling_filter(
        self,
        proposer_batch: DataProto,
        solver_batch: DataProto,
    ) -> Tuple[Optional[DataProto], Optional[DataProto], Dict[str, float]]:
        correctness_per_solver = solver_batch.non_tensor_batch.get("correctness_reward", None)
        using_correctness_reward = 0.0
        if correctness_per_solver is not None and len(correctness_per_solver) == len(solver_batch.batch):
            reward_per_solver = np.asarray(correctness_per_solver, dtype=np.float32)
            using_correctness_reward = 1.0
        else:
            reward_per_solver = solver_batch.batch["rewards"].sum(dim=-1).detach().cpu().numpy()
        proposer_idx = np.array(solver_batch.non_tensor_batch["proposer_idx"], dtype=int)
        question_sources = solver_batch.non_tensor_batch.get("question_source", None)
        if question_sources is not None and len(question_sources) == len(solver_batch.batch):
            question_sources = np.asarray(question_sources, dtype=object).astype(str)
        else:
            question_sources = np.full(len(solver_batch.batch), "unknown", dtype=object)

        proposer_to_solver = defaultdict(list)
        for solver_i, proposer_i in enumerate(proposer_idx.tolist()):
            if proposer_i >= 0:
                proposer_to_solver[proposer_i].append(solver_i)

        mixed_proposer = set()
        all_correct_proposer = set()
        all_wrong_proposer = set()
        for proposer_i, solver_indices in proposer_to_solver.items():
            values = reward_per_solver[solver_indices]
            if values.size == 0:
                continue
            has_correct = bool(np.any(values > 0.0))
            has_wrong = bool(np.any(values <= 0.0))
            if has_correct and has_wrong:
                mixed_proposer.add(proposer_i)
            elif has_correct:
                all_correct_proposer.add(proposer_i)
            else:
                all_wrong_proposer.add(proposer_i)

        validated_question_text = proposer_batch.non_tensor_batch.get("validated_question_text", None)
        invalid_proposer = set()
        no_solver_valid_proposer = set()
        for proposer_i in range(len(proposer_batch.batch)):
            if proposer_i in proposer_to_solver:
                continue
            question_text = ""
            if validated_question_text is not None and proposer_i < len(validated_question_text):
                question_text = str(validated_question_text[proposer_i]).strip()
            if question_text:
                no_solver_valid_proposer.add(proposer_i)
            else:
                invalid_proposer.add(proposer_i)

        keep_terminal_groups_for_proposer = (
            self.apo_proposer_reward_type in {"intermediate_difficulty", "drzero", "dr-zero"}
            and self.apo_terminal_proposer_policy != "exclude"
        )
        kept_proposer_indices = []
        for proposer_i in range(len(proposer_batch.batch)):
            if (
                proposer_i in mixed_proposer
                or (keep_terminal_groups_for_proposer and proposer_i in all_correct_proposer)
                or (keep_terminal_groups_for_proposer and proposer_i in all_wrong_proposer)
                or proposer_i in invalid_proposer
            ):
                kept_proposer_indices.append(proposer_i)

        kept_solver_indices = []
        for solver_i, proposer_i in enumerate(proposer_idx.tolist()):
            if proposer_i in mixed_proposer:
                kept_solver_indices.append(solver_i)

        filtered_proposer_batch = proposer_batch[kept_proposer_indices] if kept_proposer_indices else None
        filtered_solver_batch = solver_batch[kept_solver_indices] if kept_solver_indices else None
        proposer_reindex = {old_idx: new_idx for new_idx, old_idx in enumerate(kept_proposer_indices)}
        if filtered_proposer_batch is not None:
            proposer_group_types = []
            for proposer_i in kept_proposer_indices:
                if proposer_i in mixed_proposer:
                    proposer_group_types.append("mixed")
                elif proposer_i in all_correct_proposer:
                    proposer_group_types.append("all_correct")
                elif proposer_i in all_wrong_proposer:
                    proposer_group_types.append("all_wrong")
                else:
                    proposer_group_types.append("invalid")
            filtered_proposer_batch.non_tensor_batch["reward_dynamic_group_type"] = np.array(
                proposer_group_types,
                dtype=object,
            )
        if filtered_solver_batch is not None:
            new_solver_proposer_idx = []
            for proposer_i in proposer_idx[kept_solver_indices].tolist():
                new_solver_proposer_idx.append(proposer_reindex.get(proposer_i, -1))
            filtered_solver_batch.non_tensor_batch["proposer_idx"] = np.array(new_solver_proposer_idx, dtype=int)
            filtered_solver_batch.non_tensor_batch["reward_dynamic_group_type"] = np.full(
                len(filtered_solver_batch.batch),
                "mixed",
                dtype=object,
            )
            filtered_solver_batch.meta_info["record_count"] = self._count_question_groups(filtered_solver_batch)

        metrics = {
            "reward_dynamic_sampling/original_proposer_trajectories": len(proposer_batch.batch),
            "reward_dynamic_sampling/kept_proposer_trajectories": (
                0 if filtered_proposer_batch is None else len(filtered_proposer_batch.batch)
            ),
            "reward_dynamic_sampling/original_solver_trajectories": len(solver_batch.batch),
            "reward_dynamic_sampling/original_generated_solver_trajectories": int(np.sum(proposer_idx >= 0)),
            "reward_dynamic_sampling/original_reuse_solver_trajectories": int(np.sum(question_sources == "reused")),
            "reward_dynamic_sampling/kept_solver_trajectories": (
                0 if filtered_solver_batch is None else len(filtered_solver_batch.batch)
            ),
            "reward_dynamic_sampling/original_valid_groups": len(proposer_to_solver),
            "reward_dynamic_sampling/kept_valid_groups": len(mixed_proposer),
            "reward_dynamic_sampling/mixed_groups": len(mixed_proposer),
            "reward_dynamic_sampling/all_correct_groups": len(all_correct_proposer),
            "reward_dynamic_sampling/all_wrong_groups": len(all_wrong_proposer),
            "reward_dynamic_sampling/invalid_proposer_rows": len(invalid_proposer),
            "reward_dynamic_sampling/no_solver_valid_proposer_rows": len(no_solver_valid_proposer),
            "reward_dynamic_sampling/no_solver_valid_rows": len(no_solver_valid_proposer),
            "reward_dynamic_sampling/no_solver_valid_detected": 1.0 if no_solver_valid_proposer else 0.0,
            "reward_dynamic_sampling/proposer_kept_all_correct_groups": (
                len(all_correct_proposer) if keep_terminal_groups_for_proposer else 0
            ),
            "reward_dynamic_sampling/proposer_filtered_all_correct_groups": (
                0 if keep_terminal_groups_for_proposer else len(all_correct_proposer)
            ),
            "reward_dynamic_sampling/proposer_kept_all_wrong_groups": (
                len(all_wrong_proposer) if keep_terminal_groups_for_proposer else 0
            ),
            "reward_dynamic_sampling/proposer_filtered_all_wrong_groups": (
                0 if keep_terminal_groups_for_proposer else len(all_wrong_proposer)
            ),
            "reward_dynamic_sampling/proposer_filtered_no_solver_valid_rows": len(no_solver_valid_proposer),
            "reward_dynamic_sampling/using_correctness_reward": using_correctness_reward,
        }
        if len(proposer_to_solver) > 0:
            metrics["reward_dynamic_sampling/filtering_ratio"] = len(mixed_proposer) / len(proposer_to_solver)
            proposer_kept_valid_groups = len(mixed_proposer)
            if keep_terminal_groups_for_proposer:
                proposer_kept_valid_groups += len(all_correct_proposer) + len(all_wrong_proposer)
            metrics["reward_dynamic_sampling/proposer_keep_ratio"] = (
                proposer_kept_valid_groups / len(proposer_to_solver)
            )
        else:
            metrics["reward_dynamic_sampling/filtering_ratio"] = 1.0
            metrics["reward_dynamic_sampling/proposer_keep_ratio"] = 1.0
        metrics.update(
            self._maybe_dump_proposer_group_samples(
                proposer_batch=proposer_batch,
                solver_batch=solver_batch,
                proposer_to_solver=proposer_to_solver,
                reward_per_solver=reward_per_solver,
                mixed_proposer=mixed_proposer,
                all_correct_proposer=all_correct_proposer,
                all_wrong_proposer=all_wrong_proposer,
                invalid_proposer=invalid_proposer,
                no_solver_valid_proposer=no_solver_valid_proposer,
            )
        )

        return filtered_proposer_batch, filtered_solver_batch, metrics

    def _filter_reuse_solver_batch(
        self,
        solver_batch: Optional[DataProto],
    ) -> Tuple[Optional[DataProto], Dict[str, float]]:
        pool_size_before = len(self.problem_pool_manager)
        metrics = {
            "reward_dynamic_sampling/reuse_pool_size_before": pool_size_before,
            "reward_dynamic_sampling/reuse_rows": 0,
            "reward_dynamic_sampling/reuse_groups": 0,
            "reward_dynamic_sampling/reuse_mixed_groups": 0,
            "reward_dynamic_sampling/reuse_all_correct_groups": 0,
            "reward_dynamic_sampling/reuse_all_wrong_groups": 0,
            "reward_dynamic_sampling/reuse_removed_groups": 0,
            "reward_dynamic_sampling/reuse_removed_all_correct_groups": 0,
            "reward_dynamic_sampling/reuse_removed_all_wrong_groups": 0,
            "reward_dynamic_sampling/reuse_kept_solver_trajectories": 0,
            "reward_dynamic_sampling/reuse_pool_size_after": pool_size_before,
        }
        if solver_batch is None or solver_batch.batch is None or len(solver_batch.batch) == 0:
            return None, metrics

        question_sources = solver_batch.non_tensor_batch.get("question_source", None)
        problem_pool_uids = solver_batch.non_tensor_batch.get("problem_pool_uid", None)
        if question_sources is None or problem_pool_uids is None:
            return None, metrics

        correctness_scores = self._get_correctness_scores(solver_batch)
        if correctness_scores.shape[0] != len(solver_batch.batch):
            return None, metrics

        question_sources = np.asarray(question_sources, dtype=object).astype(str)
        problem_pool_uids = np.asarray(problem_pool_uids, dtype=object).astype(str)

        reuse_indices_by_uid = defaultdict(list)
        for row_idx, (source, pool_uid) in enumerate(zip(question_sources.tolist(), problem_pool_uids.tolist())):
            pool_uid = str(pool_uid).strip()
            if source == "reused" and pool_uid:
                reuse_indices_by_uid[pool_uid].append(row_idx)

        metrics["reward_dynamic_sampling/reuse_rows"] = int(
            sum(len(indices) for indices in reuse_indices_by_uid.values())
        )
        metrics["reward_dynamic_sampling/reuse_groups"] = int(len(reuse_indices_by_uid))
        if not reuse_indices_by_uid:
            return None, metrics

        kept_solver_indices = []
        removed_uids = []
        for pool_uid, row_indices in reuse_indices_by_uid.items():
            values = correctness_scores[row_indices]
            has_correct = bool(np.any(values > 0.0))
            has_wrong = bool(np.any(values <= 0.0))
            if has_correct and has_wrong:
                metrics["reward_dynamic_sampling/reuse_mixed_groups"] += 1
                kept_solver_indices.extend(row_indices)
            else:
                if has_correct:
                    removed_uids.append(pool_uid)
                    metrics["reward_dynamic_sampling/reuse_all_correct_groups"] += 1
                else:
                    metrics["reward_dynamic_sampling/reuse_all_wrong_groups"] += 1

        removed_count = self.problem_pool_manager.remove_by_uids(removed_uids)
        metrics["reward_dynamic_sampling/reuse_removed_groups"] = int(removed_count)
        metrics["reward_dynamic_sampling/reuse_removed_all_correct_groups"] = int(
            metrics["reward_dynamic_sampling/reuse_all_correct_groups"]
        )
        metrics["reward_dynamic_sampling/reuse_removed_all_wrong_groups"] = int(
            0
        )
        metrics["reward_dynamic_sampling/reuse_pool_size_after"] = len(self.problem_pool_manager)

        if not kept_solver_indices:
            return None, metrics

        kept_solver_indices = sorted(kept_solver_indices)
        filtered_solver_batch = solver_batch[kept_solver_indices]
        filtered_solver_batch.non_tensor_batch["proposer_idx"] = np.full(
            len(filtered_solver_batch.batch),
            -1,
            dtype=int,
        )
        filtered_solver_batch.non_tensor_batch["reward_dynamic_group_type"] = np.full(
            len(filtered_solver_batch.batch),
            "reuse_mixed",
            dtype=object,
        )
        filtered_solver_batch.meta_info["record_count"] = self._count_question_groups(filtered_solver_batch)
        metrics["reward_dynamic_sampling/reuse_kept_solver_trajectories"] = len(filtered_solver_batch.batch)
        return filtered_solver_batch, metrics

    def _align_reward_dynamic_sampling_batches(
        self,
        proposer_batch: DataProto,
        solver_batch: DataProto,
    ) -> Tuple[DataProto, DataProto, Dict[str, float]]:
        divisor = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes // 2
        before_proposer_size = 0 if proposer_batch is None else len(proposer_batch.batch)
        before_solver_size = 0 if solver_batch is None else len(solver_batch.batch)
        metrics = {
            "reward_dynamic_sampling/dp_divisor": divisor,
            "reward_dynamic_sampling/dp_before_proposer_trajectories": before_proposer_size,
            "reward_dynamic_sampling/dp_before_solver_trajectories": before_solver_size,
            "reward_dynamic_sampling/dp_replicated_proposer_groups": 0,
            "reward_dynamic_sampling/dp_replicated_solver_trajectories": 0,
            "reward_dynamic_sampling/dp_real_oversampled_proposer_trajectories": 0,
            "reward_dynamic_sampling/dp_real_oversampled_solver_trajectories": 0,
            "reward_dynamic_sampling/dp_real_oversampling_used": 0.0,
            "reward_dynamic_sampling/dp_alignment_applied": 0.0,
            "reward_dynamic_sampling/dp_fallback_padding_used": 0.0,
        }

        if proposer_batch is None or solver_batch is None or divisor <= 1:
            return proposer_batch, solver_batch, metrics

        if before_proposer_size == 0 or before_solver_size == 0:
            return proposer_batch, solver_batch, metrics

        if before_proposer_size % divisor == 0 and before_solver_size % divisor == 0:
            metrics["reward_dynamic_sampling/dp_after_proposer_trajectories"] = before_proposer_size
            metrics["reward_dynamic_sampling/dp_after_solver_trajectories"] = before_solver_size
            return proposer_batch, solver_batch, metrics

        proposer_idx = np.array(solver_batch.non_tensor_batch.get("proposer_idx", []), dtype=int)
        proposer_to_solver = defaultdict(list)
        for solver_i, proposer_i in enumerate(proposer_idx.tolist()):
            if 0 <= proposer_i < before_proposer_size:
                proposer_to_solver[proposer_i].append(solver_i)

        candidate_proposer_indices = sorted(proposer_to_solver.keys())
        question_uids = solver_batch.non_tensor_batch.get("question_uid", None)
        if question_uids is not None:
            original_record_count = int(len(np.unique(question_uids)))
        else:
            original_record_count = int(solver_batch.meta_info.get("record_count", before_proposer_size))

        if candidate_proposer_indices:
            proposer_chunks = [proposer_batch]
            solver_chunks = [solver_batch]
            current_proposer_size = before_proposer_size
            current_solver_size = before_solver_size
            replicated_groups = 0
            replicated_solver_trajectories = 0
            max_replications = max(divisor * max(1, len(candidate_proposer_indices)), divisor)

            while (
                (current_proposer_size % divisor != 0 or current_solver_size % divisor != 0)
                and replicated_groups < max_replications
            ):
                donor_idx = candidate_proposer_indices[replicated_groups % len(candidate_proposer_indices)]
                donor_solver_indices = proposer_to_solver.get(donor_idx, [])
                if not donor_solver_indices:
                    break

                donor_proposer_chunk = proposer_batch[[donor_idx]]
                self._refresh_unique_row_ids(donor_proposer_chunk)
                proposer_chunks.append(donor_proposer_chunk)

                donor_solver_chunk = solver_batch[donor_solver_indices]
                self._refresh_unique_row_ids(donor_solver_chunk)
                donor_solver_size = len(donor_solver_chunk.batch)
                donor_solver_chunk.non_tensor_batch["proposer_idx"] = np.full(
                    donor_solver_size,
                    current_proposer_size,
                    dtype=int,
                )
                solver_chunks.append(donor_solver_chunk)

                current_proposer_size += 1
                current_solver_size += donor_solver_size
                replicated_groups += 1
                replicated_solver_trajectories += donor_solver_size

            if replicated_groups > 0:
                proposer_batch = DataProto.concat(proposer_chunks)
                solver_batch = DataProto.concat(solver_chunks)
                solver_batch.meta_info["record_count"] = original_record_count + replicated_groups
                metrics["reward_dynamic_sampling/dp_replicated_proposer_groups"] = replicated_groups
                metrics["reward_dynamic_sampling/dp_replicated_solver_trajectories"] = replicated_solver_trajectories

        if len(proposer_batch.batch) % divisor != 0:
            proposer_batch, extra_size = self._oversample_real_rows_to_divisor(
                proposer_batch,
                divisor,
                clear_proposer_idx=False,
            )
            metrics["reward_dynamic_sampling/dp_real_oversampled_proposer_trajectories"] = extra_size
        if len(solver_batch.batch) % divisor != 0:
            record_count = solver_batch.meta_info.get("record_count", original_record_count)
            solver_batch, extra_size = self._oversample_real_rows_to_divisor(
                solver_batch,
                divisor,
                clear_proposer_idx=True,
            )
            solver_batch.meta_info["record_count"] = record_count
            metrics["reward_dynamic_sampling/dp_real_oversampled_solver_trajectories"] = extra_size

        if (
            metrics["reward_dynamic_sampling/dp_real_oversampled_proposer_trajectories"] > 0
            or metrics["reward_dynamic_sampling/dp_real_oversampled_solver_trajectories"] > 0
        ):
            metrics["reward_dynamic_sampling/dp_real_oversampling_used"] = 1.0

        metrics["reward_dynamic_sampling/dp_after_proposer_trajectories"] = len(proposer_batch.batch)
        metrics["reward_dynamic_sampling/dp_after_solver_trajectories"] = len(solver_batch.batch)
        if (
            metrics["reward_dynamic_sampling/dp_after_proposer_trajectories"] != before_proposer_size
            or metrics["reward_dynamic_sampling/dp_after_solver_trajectories"] != before_solver_size
        ):
            metrics["reward_dynamic_sampling/dp_alignment_applied"] = 1.0

        return proposer_batch, solver_batch, metrics

    def construct_qa_pairs(
        self,
        proposer_batch: DataProto,
        proposer_metrics: Dict,
        allow_fallback: bool = True,
    ):
        if not self.apo_compat_enabled:
            return self._construct_qa_pairs_legacy(proposer_batch, proposer_metrics)
        return self._construct_qa_pairs_apo(proposer_batch, proposer_metrics, allow_fallback=allow_fallback)

    def _construct_qa_pairs_legacy(self, proposer_batch: DataProto, proposer_metrics: Dict):
        """Legacy AGO2 proposer question extraction path."""
        responses = proposer_batch.batch["responses"]

        response_texts = self.proposer_tokenizer.batch_decode(responses, skip_special_tokens=True)
        target_answers = proposer_batch.non_tensor_batch["target_answers"]
        question_materials = proposer_batch.non_tensor_batch.get("question_materials", None)
        question_group_ids = proposer_batch.non_tensor_batch.get("question_group_id", None)

        generated_questions, generated_question_nums = [], 0
        generated_answers = []
        proposer_rewards = torch.zeros_like(proposer_batch.batch["responses"], dtype=torch.float32)

        filtered_question_length_nums = 0
        filtered_certified_multihop_nums = 0
        accepted_question_lengths = []

        valid_question_idxs = []
        valid_response_lengths = []
        for i in range(len(response_texts)):
            data_item = proposer_batch[i]
            prompt_length = data_item.batch["prompts"].shape[-1]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_lengths.append(valid_response_length.item())

            format_score, question = format_score_compute(response_texts[i])
            answer = target_answers[i]
            if question and answer:
                if question[-1] != "?":
                    question += "?"

                length_ok, question_length = self._check_question_length(question)
                if not length_ok:
                    filtered_question_length_nums += 1
                    if valid_response_length > 0:
                        proposer_rewards[i, valid_response_length - 1] += self.question_length_filter_penalty
                    continue

                materials = (
                    str(question_materials[i]).strip()
                    if question_materials is not None and i < len(question_materials)
                    else ""
                )
                certified_errors = validate_question_against_certified_materials(question, answer, materials)
                if certified_errors:
                    filtered_certified_multihop_nums += 1
                    if valid_response_length > 0:
                        proposer_rewards[i, valid_response_length - 1] += self.question_length_filter_penalty
                    continue

                accepted_question_lengths.append(question_length)
                generated_questions.append(question)
                generated_answers.append({"ground_truth": {"target": [answer], "style": "rule"}})
                generated_question_nums += 1
                valid_question_idxs.append(i)
            else:
                if valid_response_length > 0:
                    proposer_rewards[i, valid_response_length - 1] += format_score

        valid_question_candidate_nums = generated_question_nums
        if generated_question_nums > 0:
            grouped_candidates = defaultdict(list)
            group_order = []
            for question, answer_payload, proposer_idx, question_length in zip(
                generated_questions,
                generated_answers,
                valid_question_idxs,
                accepted_question_lengths,
            ):
                question_group_id = (
                    str(question_group_ids[proposer_idx]).strip()
                    if question_group_ids is not None and proposer_idx < len(question_group_ids)
                    else str(proposer_idx)
                )
                if question_group_id not in group_order:
                    group_order.append(question_group_id)
                grouped_candidates[question_group_id].append(
                    (question, answer_payload, proposer_idx, question_length)
                )

            rng = random.Random(self.global_steps)
            selected_candidates = [rng.choice(grouped_candidates[group_id]) for group_id in group_order]
            generated_questions = [item[0] for item in selected_candidates]
            generated_answers = [item[1] for item in selected_candidates]
            valid_question_idxs = [item[2] for item in selected_candidates]
            accepted_question_lengths = [item[3] for item in selected_candidates]
            generated_question_nums = len(selected_candidates)

        proposer_metrics["question_length_filter_enabled"] = int(self.question_length_filter_enabled)
        proposer_metrics["filtered_question_length_nums"] = filtered_question_length_nums
        proposer_metrics["filtered_certified_multihop_nums"] = filtered_certified_multihop_nums

        if accepted_question_lengths:
            proposer_metrics["question_length_mean"] = float(np.mean(accepted_question_lengths))
            proposer_metrics["question_length_min"] = float(np.min(accepted_question_lengths))
            proposer_metrics["question_length_max"] = float(np.max(accepted_question_lengths))
        else:
            proposer_metrics["question_length_mean"] = 0.0
            proposer_metrics["question_length_min"] = 0.0
            proposer_metrics["question_length_max"] = 0.0

        if generated_question_nums == 0:
            print("Warning: No valid questions generated by proposer!")
            proposer_metrics["generated_question_nums"] = 0
            return proposer_batch, None, proposer_metrics

        proposer_batch.batch["rewards"] = proposer_rewards
        proposer_batch.non_tensor_batch["valid_length_list"] = np.array(valid_response_lengths, dtype=int)

        proposer_metrics["generated_question_nums"] = generated_question_nums
        proposer_metrics["valid_question_candidate_nums"] = valid_question_candidate_nums
        proposer_metrics["selected_valid_question_nums"] = generated_question_nums

        raw_prompts = [make_prefix_for_solver(question) for question in generated_questions]
        solver_batch = self._prepare_generation_batch(
            raw_prompts,
            reward_model_array=generated_answers,
            questions=generated_questions,
            temperature=self.config.solver_actor_rollout_ref.rollout.temperature,
            tokenizer=self.solver_tokenizer,
            max_prompt_length=self.config.solver_actor_rollout_ref.rollout.prompt_length,
        )
        solver_batch_size = solver_batch.batch["input_ids"].shape[0]
        proposer_idx = np.array(valid_question_idxs, dtype=int)
        if proposer_idx.shape[0] < solver_batch_size:
            pad_size = solver_batch_size - proposer_idx.shape[0]
            proposer_idx = np.concatenate([proposer_idx, np.full(pad_size, -1, dtype=int)], axis=0)
        solver_batch.non_tensor_batch["proposer_idx"] = proposer_idx

        if self.solver_audit_enabled:
            audit_metadata = [self._solver_audit_metadata(proposer_batch, idx) for idx in valid_question_idxs]
            materials = [question_materials[idx] if question_materials is not None else "" for idx in valid_question_idxs]
            pad_size = solver_batch_size - len(audit_metadata)
            audit_metadata.extend([audit_metadata[0]] * pad_size)
            materials.extend([materials[0]] * pad_size)
            solver_batch.non_tensor_batch["solver_audit"] = self._to_1d_object_array(audit_metadata)
            solver_batch.non_tensor_batch["question_materials"] = self._to_1d_object_array(materials)

        return proposer_batch, solver_batch, proposer_metrics

    def _construct_qa_pairs_apo(
        self,
        proposer_batch: DataProto,
        proposer_metrics: Dict,
        allow_fallback: bool = True,
    ):
        """APO-compatible stronger proposer question validation and fallback handling."""
        responses = proposer_batch.batch["responses"]
        response_texts = self.proposer_tokenizer.batch_decode(responses, skip_special_tokens=True)
        target_answers = proposer_batch.non_tensor_batch["target_answers"]
        question_materials = proposer_batch.non_tensor_batch.get("question_materials", None)
        question_uids = proposer_batch.non_tensor_batch.get("question_uid", None)
        question_group_ids = proposer_batch.non_tensor_batch.get("question_group_id", None)

        proposer_rewards = torch.zeros_like(proposer_batch.batch["responses"], dtype=torch.float32)
        valid_response_lengths = []
        accepted_question_lengths = []
        accepted_word_counts = []
        invalid_reason_counts = defaultdict(int)

        records = []
        valid_records_by_group = defaultdict(list)
        fallback_records_by_group = {}
        group_order = []
        generated_question_nums = 0
        valid_question_candidate_nums = 0
        reused_problem_count = 0
        dummy_problem_count = 0

        validated_question_text = np.array(["" for _ in range(len(response_texts))], dtype=object)

        for i, response_text in enumerate(response_texts):
            data_item = proposer_batch[i]
            prompt_length = data_item.batch["prompts"].shape[-1]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_lengths.append(valid_response_length.item())

            answer = str(target_answers[i]).strip() if i < len(target_answers) else ""
            materials = (
                str(question_materials[i]).strip()
                if question_materials is not None and i < len(question_materials)
                else ""
            )
            question_uid = (
                str(question_uids[i]).strip()
                if question_uids is not None and i < len(question_uids)
                else str(uuid.uuid4())
            )
            question_group_id = (
                str(question_group_ids[i]).strip()
                if question_group_ids is not None and i < len(question_group_ids)
                else question_uid
            )
            if question_group_id not in group_order:
                group_order.append(question_group_id)

            is_valid, question, reason, question_length, question_word_count = self._validate_generated_question(
                response_text=response_text,
                answer=answer,
                materials=materials,
            )
            if is_valid and question:
                validated_question_text[i] = question
                valid_records_by_group[question_group_id].append(
                    self._make_solver_problem_record(
                        question=question,
                        answer=answer,
                        proposer_idx=i,
                        source="generated",
                        materials=materials,
                        question_uid=question_uid,
                        solver_audit=self._solver_audit_metadata(proposer_batch, i),
                    )
                )
                valid_question_candidate_nums += 1
                continue

            invalid_reason_counts[reason] += 1
            if valid_response_length > 0:
                proposer_rewards[i, valid_response_length - 1] += self.apo_format_penalty

            if not allow_fallback:
                continue

            fallback_record = None
            if self.apo_extraction_strategy == "reuse":
                fallback_record = self._get_reuse_problem_record()
                if fallback_record is not None:
                    reused_problem_count += 1

            if fallback_record is None and self.apo_fallback_to_dummy:
                fallback_record = self._create_dummy_problem_record()
                dummy_problem_count += 1

            if fallback_record is not None:
                fallback_records_by_group.setdefault(question_group_id, fallback_record)

        for question_group_id in group_order:
            candidates = valid_records_by_group.get(question_group_id) or []
            if candidates:
                for selected_record in candidates:
                    records.append(selected_record)
                    generated_question_nums += 1
                    question_text = selected_record.get("question", "")
                    accepted_question_lengths.append(len(question_text))
                    accepted_word_counts.append(len(question_text.split()))
                continue
            fallback_record = fallback_records_by_group.get(question_group_id)
            if fallback_record is not None:
                records.append(fallback_record)

        proposer_batch.batch["rewards"] = proposer_rewards
        proposer_batch.non_tensor_batch["valid_length_list"] = np.array(valid_response_lengths, dtype=int)
        proposer_batch.non_tensor_batch["validated_question_text"] = validated_question_text

        proposer_metrics["generated_question_nums"] = generated_question_nums
        proposer_metrics["valid_question_candidate_nums"] = valid_question_candidate_nums
        proposer_metrics["selected_valid_question_nums"] = generated_question_nums
        proposer_metrics["question_length_mean"] = float(np.mean(accepted_question_lengths)) if accepted_question_lengths else 0.0
        proposer_metrics["question_length_min"] = float(np.min(accepted_question_lengths)) if accepted_question_lengths else 0.0
        proposer_metrics["question_length_max"] = float(np.max(accepted_question_lengths)) if accepted_question_lengths else 0.0
        proposer_metrics["question_word_count_mean"] = float(np.mean(accepted_word_counts)) if accepted_word_counts else 0.0
        proposer_metrics["reused_problem_count"] = reused_problem_count
        proposer_metrics["dummy_problem_count"] = dummy_problem_count
        proposer_metrics["apo_question_validation_enabled"] = 1
        for reason, count in invalid_reason_counts.items():
            proposer_metrics[f"invalid_question/{reason}"] = int(count)

        if not records:
            print("Warning: No solver records generated by proposer!")
            return proposer_batch, None, proposer_metrics

        solver_batch = self._create_solver_batch_from_records(records)
        return proposer_batch, solver_batch, proposer_metrics

    def exact_match_rewards(self, solver_batch: DataProto, proposer_batch: DataProto, proposer_metrics: Dict, solver_metrics: Dict):
        if not self.apo_compat_enabled:
            return self._exact_match_rewards_legacy(solver_batch, proposer_batch, proposer_metrics, solver_metrics)
        return self._exact_match_rewards_apo(solver_batch, proposer_batch, proposer_metrics, solver_metrics)

    def _exact_match_rewards_legacy(
        self,
        solver_batch: DataProto,
        proposer_batch: DataProto,
        proposer_metrics: Dict,
        solver_metrics: Dict,
    ):
        solver_batch.meta_info["global_steps"] = self.global_steps
        reward_tensor = self.reward_fn_solver(solver_batch)
        solver_batch.batch["rewards"] = reward_tensor
        self._record_reward_component_metrics(solver_batch, solver_metrics)
        self._record_solver_behavior_metrics(solver_batch, solver_metrics)

        correctness_scores = self._get_correctness_scores(solver_batch, reward_tensor)
        accuracy = float(np.mean(correctness_scores > 0.0)) if correctness_scores.size else 0.0
        batch_questions = solver_batch.non_tensor_batch["questions"]

        idx_list = [solver_batch.non_tensor_batch["proposer_idx"][i] for i in range(len(batch_questions))]

        proposer_scores = defaultdict(list)
        for i in range(len(batch_questions)):
            if idx_list[i] >= 0:
                proposer_scores[idx_list[i]].append(float(correctness_scores[i]))

        for idx in proposer_scores:
            proposer_valid_length = proposer_batch.non_tensor_batch["valid_length_list"][idx]
            scores = torch.tensor(
                proposer_scores[idx],
                device=proposer_batch.batch["rewards"].device,
                dtype=proposer_batch.batch["rewards"].dtype,
            )
            proposer_batch.batch["rewards"][idx, proposer_valid_length - 1] = 1 - scores.mean()

        self._record_reward_tensor_metrics(proposer_batch, proposer_metrics)
        self._record_reward_tensor_metrics(solver_batch, solver_metrics)

        return proposer_batch, solver_batch, accuracy

    def _exact_match_rewards_apo(
        self,
        solver_batch: DataProto,
        proposer_batch: DataProto,
        proposer_metrics: Dict,
        solver_metrics: Dict,
    ):
        solver_batch.meta_info["global_steps"] = self.global_steps
        reward_tensor = self.reward_fn_solver(solver_batch)
        solver_batch.batch["rewards"] = reward_tensor
        self._record_reward_component_metrics(solver_batch, solver_metrics)
        self._record_solver_behavior_metrics(solver_batch, solver_metrics)

        correctness_scores = self._get_correctness_scores(solver_batch, reward_tensor)
        accuracy = float(np.mean(correctness_scores > 0.0)) if correctness_scores.size else 0.0
        batch_questions = solver_batch.non_tensor_batch["questions"]
        search_nums = np.asarray(
            solver_batch.non_tensor_batch.get("search_nums", np.zeros(len(batch_questions))),
            dtype=np.float32,
        )
        max_search_num = max(1.0, float(self.config.max_turns))

        idx_list = [int(solver_batch.non_tensor_batch["proposer_idx"][i]) for i in range(len(batch_questions))]
        proposer_scores = defaultdict(list)
        proposer_correct_search_nums = defaultdict(list)
        for i, proposer_idx in enumerate(idx_list):
            if proposer_idx >= 0:
                correctness = float(correctness_scores[i])
                proposer_scores[proposer_idx].append(correctness)
                if correctness > 0.0:
                    proposer_correct_search_nums[proposer_idx].append(float(search_nums[i]))

        proposer_success_rates = {}
        proposer_search_need_rates = {}
        for idx, score_list in proposer_scores.items():
            proposer_valid_length = proposer_batch.non_tensor_batch["valid_length_list"][idx]
            scores = torch.tensor(
                score_list,
                device=proposer_batch.batch["rewards"].device,
                dtype=proposer_batch.batch["rewards"].dtype,
            )
            success_rate = scores.mean().item()
            proposer_success_rates[idx] = success_rate
            correct_search_nums = proposer_correct_search_nums.get(idx, [])
            if correct_search_nums:
                search_need = float(np.mean(correct_search_nums) / max_search_num)
                search_need = float(np.clip(search_need, 0.0, 1.0))
            else:
                search_need = 0.0
            proposer_search_need_rates[idx] = search_need

            if self.apo_proposer_reward_type == "intermediate_difficulty":
                reward_value = 0.0
                if 0.0 < success_rate < 1.0:
                    reward_value = (
                        4.0
                        * (self.apo_proposer_reward_left + success_rate)
                        * (self.apo_proposer_reward_right - success_rate)
                    )
                elif self.apo_terminal_proposer_policy == "penalize":
                    reward_value = self.apo_terminal_group_penalty
            elif self.apo_proposer_reward_type in {"drzero", "dr-zero"}:
                num_rollouts = len(score_list)
                num_correct = int(np.sum(np.asarray(score_list, dtype=np.float32) > 0.0))
                reward_value = 0.0
                if num_rollouts > 1 and 0 < num_correct < num_rollouts:
                    reward_value = (num_rollouts - num_correct) / float(num_rollouts - 1)
                elif self.apo_terminal_proposer_policy == "penalize":
                    reward_value = self.apo_terminal_group_penalty
            elif self.apo_proposer_reward_type == "format_only":
                reward_value = 1.0
            elif self.apo_proposer_reward_type == "1-acc-search":
                reward_value = 0.0
                if 0.0 < success_rate < 1.0:
                    reward_value = (1.0 - success_rate) * (
                        1.0 + self.apo_proposer_search_bonus_beta * search_need
                    )
            else:
                reward_value = 1.0 - success_rate

            proposer_batch.batch["rewards"][idx, proposer_valid_length - 1] = reward_value

        self._record_problem_pool_entries(proposer_batch, proposer_success_rates, proposer_metrics)

        self._record_reward_tensor_metrics(proposer_batch, proposer_metrics)
        self._record_reward_tensor_metrics(solver_batch, solver_metrics)
        proposer_metrics["success_rate_mean"] = float(np.mean(list(proposer_success_rates.values()))) if proposer_success_rates else 0.0
        proposer_metrics["success_rate_max"] = float(np.max(list(proposer_success_rates.values()))) if proposer_success_rates else 0.0
        proposer_metrics["success_rate_min"] = float(np.min(list(proposer_success_rates.values()))) if proposer_success_rates else 0.0
        proposer_metrics["correct_search_need_mean"] = (
            float(np.mean(list(proposer_search_need_rates.values()))) if proposer_search_need_rates else 0.0
        )
        proposer_metrics["correct_search_need_max"] = (
            float(np.max(list(proposer_search_need_rates.values()))) if proposer_search_need_rates else 0.0
        )
        proposer_metrics["search_bonus_beta"] = float(self.apo_proposer_search_bonus_beta)

        return proposer_batch, solver_batch, accuracy

    @staticmethod
    def _record_reward_component_metrics(batch: DataProto, metrics: Dict):
        for key, metric_name in (
            ("raw_correctness_reward", "reward_components/raw_correctness_mean"),
            ("correctness_reward", "reward_components/correctness_mean"),
            ("protocol_valid_correctness_reward", "reward_components/protocol_valid_correctness_mean"),
            ("tool_cost_reward", "reward_components/tool_cost_mean"),
            ("tool_cost_rate", "reward_components/tool_cost_rate_mean"),
            ("tool_reward_active", "reward_components/tool_reward_active_mean"),
            ("invalid_information_reward", "reward_components/invalid_information_mean"),
            ("invalid_information", "reward_components/invalid_information_rate"),
        ):
            values = batch.non_tensor_batch.get(key, None)
            if values is None:
                continue
            values = np.asarray(values, dtype=np.float32)
            if values.size == 0:
                continue
            metrics[metric_name] = float(np.mean(values))

    @staticmethod
    def _get_correctness_scores(batch: DataProto, reward_tensor: Optional[torch.Tensor] = None) -> np.ndarray:
        values = batch.non_tensor_batch.get("correctness_reward", None)
        if values is not None:
            values = np.asarray(values, dtype=np.float32)
            if values.shape[0] == len(batch.batch):
                return values
        if reward_tensor is None:
            reward_tensor = batch.batch["rewards"] if "rewards" in batch.batch.keys() else None
        if reward_tensor is None:
            return np.zeros(0, dtype=np.float32)
        rewards = reward_tensor.float()
        if rewards.numel() == 0:
            return np.zeros(0, dtype=np.float32)
        if rewards.dim() == 1:
            return (rewards > 0).float().detach().cpu().numpy().astype(np.float32)
        return (rewards > 0).any(dim=1).float().detach().cpu().numpy().astype(np.float32)

    @staticmethod
    def _compute_training_accuracy(batch: DataProto) -> float:
        if batch is None or batch.batch is None:
            return 0.0
        correctness_scores = AgoRayPPOTrainer._get_correctness_scores(batch)
        if correctness_scores.size == 0:
            return 0.0
        return float(np.mean(correctness_scores > 0.0))

    @staticmethod
    def _record_solver_behavior_metrics(batch: DataProto, metrics: Dict):
        if batch is None or batch.batch is None:
            return
        correctness_scores = AgoRayPPOTrainer._get_correctness_scores(batch)
        search_nums = batch.non_tensor_batch.get("search_nums", None)
        if search_nums is None or correctness_scores.size == 0:
            return
        search_nums = np.asarray(search_nums, dtype=np.float32)
        if search_nums.shape[0] != correctness_scores.shape[0]:
            return

        correct_mask = correctness_scores > 0.0
        search_mask = search_nums > 0.0
        wrong_mask = ~correct_mask
        no_search_mask = ~search_mask

        metrics["behavior/search_rate"] = float(np.mean(search_mask))
        metrics["behavior/acc_with_search"] = (
            float(np.mean(correctness_scores[search_mask] > 0.0)) if np.any(search_mask) else 0.0
        )
        metrics["behavior/acc_without_search"] = (
            float(np.mean(correctness_scores[no_search_mask] > 0.0)) if np.any(no_search_mask) else 0.0
        )
        metrics["behavior/correct_search_mean"] = (
            float(np.mean(search_nums[correct_mask])) if np.any(correct_mask) else 0.0
        )
        metrics["behavior/wrong_no_search_rate"] = float(np.mean(wrong_mask & no_search_mask))
        metrics["behavior/wrong_no_search_among_wrong"] = (
            float(np.mean(no_search_mask[wrong_mask])) if np.any(wrong_mask) else 0.0
        )

        raw_correctness = batch.non_tensor_batch.get("raw_correctness_reward", None)
        if raw_correctness is not None:
            raw_correctness = np.asarray(raw_correctness, dtype=np.float32)
            if raw_correctness.shape[0] == correctness_scores.shape[0]:
                metrics["behavior/raw_acc"] = float(np.mean(raw_correctness > 0.0))
                metrics["behavior/protocol_valid_acc"] = float(np.mean(correctness_scores > 0.0))

        invalid_information = batch.non_tensor_batch.get("invalid_information", None)
        if invalid_information is not None:
            invalid_information = np.asarray(invalid_information, dtype=np.float32)
            if invalid_information.shape[0] == correctness_scores.shape[0]:
                metrics["behavior/invalid_information_rate"] = float(np.mean(invalid_information > 0.0))

    @staticmethod
    def _row_reward_values(batch: DataProto) -> Optional[np.ndarray]:
        if batch is None or batch.batch is None or "rewards" not in batch.batch.keys():
            return None
        rewards = batch.batch["rewards"].float()
        if rewards.numel() == 0:
            return None
        row_rewards = rewards if rewards.dim() == 1 else rewards.sum(dim=1)
        return row_rewards.detach().cpu().numpy().astype(np.float32)

    @staticmethod
    def _record_numeric_sequence_metrics(metrics: Dict, prefix: str, values: List[float]) -> None:
        clean_values = [
            float(value)
            for value in values
            if isinstance(value, (int, float, np.integer, np.floating))
        ]
        if not clean_values:
            return
        value_array = np.asarray(clean_values, dtype=np.float32)
        metrics[f"{prefix}_count"] = int(value_array.size)
        metrics[f"{prefix}_mean"] = float(np.mean(value_array))
        metrics[f"{prefix}_min"] = float(np.min(value_array))
        metrics[f"{prefix}_max"] = float(np.max(value_array))
        metrics[f"{prefix}_last"] = float(value_array[-1])

    @staticmethod
    def _collect_solver_batch_stats(batch: Optional[DataProto]) -> Dict[str, float]:
        stats = defaultdict(float)
        if batch is None or batch.batch is None or len(batch.batch) == 0:
            return stats

        row_count = len(batch.batch)
        stats["rows"] = float(row_count)
        stats["groups"] = float(AgoRayPPOTrainer._count_question_groups(batch))

        correctness_scores = AgoRayPPOTrainer._get_correctness_scores(batch)
        if correctness_scores.shape[0] == row_count:
            stats["correct_rows"] = float(np.sum(correctness_scores > 0.0))

        search_nums = batch.non_tensor_batch.get("search_nums", None)
        if search_nums is not None:
            search_nums = np.asarray(search_nums, dtype=np.float32)
            if search_nums.shape[0] == row_count:
                stats["search_rows"] = float(np.sum(search_nums > 0.0))
                stats["search_sum"] = float(np.sum(search_nums))
                stats["search_max"] = float(np.max(search_nums)) if search_nums.size else 0.0

        invalid_information = batch.non_tensor_batch.get("invalid_information", None)
        if invalid_information is not None:
            invalid_information = np.asarray(invalid_information, dtype=np.float32)
            if invalid_information.shape[0] == row_count:
                stats["invalid_information_rows"] = float(np.sum(invalid_information > 0.0))

        row_rewards = AgoRayPPOTrainer._row_reward_values(batch)
        if row_rewards is not None and row_rewards.shape[0] == row_count:
            stats["reward_sum"] = float(np.sum(row_rewards))
            stats["reward_min"] = float(np.min(row_rewards))
            stats["reward_max"] = float(np.max(row_rewards))
            stats["reward_min_seen"] = 1.0

        return stats

    @staticmethod
    def _merge_solver_batch_stats(total_stats: Dict[str, float], batch_stats: Dict[str, float]) -> None:
        summable_keys = {
            "rows",
            "groups",
            "correct_rows",
            "search_rows",
            "search_sum",
            "invalid_information_rows",
            "reward_sum",
        }
        for key in summable_keys:
            if key in batch_stats:
                total_stats[key] = float(total_stats.get(key, 0.0)) + float(batch_stats[key])
        if "search_max" in batch_stats:
            total_stats["search_max"] = max(
                float(total_stats.get("search_max", 0.0)),
                float(batch_stats["search_max"]),
            )
        if "reward_max" in batch_stats:
            total_stats["reward_max"] = max(
                float(total_stats.get("reward_max", batch_stats["reward_max"])),
                float(batch_stats["reward_max"]),
            )
        if "reward_min" in batch_stats:
            if float(total_stats.get("reward_min_seen", 0.0)) <= 0.0:
                total_stats["reward_min"] = float(batch_stats["reward_min"])
                total_stats["reward_min_seen"] = 1.0
            else:
                total_stats["reward_min"] = min(
                    float(total_stats["reward_min"]),
                    float(batch_stats["reward_min"]),
                )

    @staticmethod
    def _record_solver_batch_stats(metrics: Dict, prefix: str, stats: Dict[str, float]) -> None:
        rows = float(stats.get("rows", 0.0))
        groups = float(stats.get("groups", 0.0))
        metrics[f"{prefix}_rows"] = rows
        metrics[f"{prefix}_groups"] = groups
        if rows <= 0:
            return

        metrics[f"{prefix}_acc"] = float(stats.get("correct_rows", 0.0) / rows)
        metrics[f"{prefix}_search_rate"] = float(stats.get("search_rows", 0.0) / rows)
        metrics[f"{prefix}_search_nums_mean"] = float(stats.get("search_sum", 0.0) / rows)
        metrics[f"{prefix}_search_nums_max"] = float(stats.get("search_max", 0.0))
        metrics[f"{prefix}_invalid_information_rate"] = float(
            stats.get("invalid_information_rows", 0.0) / rows
        )
        if "reward_sum" in stats:
            metrics[f"{prefix}_reward_mean"] = float(stats.get("reward_sum", 0.0) / rows)
            metrics[f"{prefix}_reward_min"] = float(stats.get("reward_min", 0.0))
            metrics[f"{prefix}_reward_max"] = float(stats.get("reward_max", 0.0))

    @staticmethod
    def _record_reward_tensor_metrics(batch: DataProto, metrics: Dict):
        if batch is None or batch.batch is None or "rewards" not in batch.batch.keys():
            return
        rewards = batch.batch["rewards"].float()
        if rewards.numel() == 0:
            return
        row_rewards = AgoRayPPOTrainer._row_reward_values(batch)
        if row_rewards is None or row_rewards.size == 0:
            return
        metrics["rewards_mean"] = float(np.mean(row_rewards))
        metrics["rewards_max"] = float(np.max(row_rewards))
        metrics["rewards_min"] = float(np.min(row_rewards))
        metrics["rewards_row_sum_mean"] = float(np.mean(row_rewards))
        metrics["rewards_row_sum_max"] = float(np.max(row_rewards))
        metrics["rewards_row_sum_min"] = float(np.min(row_rewards))
        eps = 1e-8
        metrics["rewards_positive_rate"] = float(np.mean(row_rewards > eps))
        metrics["rewards_zero_rate"] = float(np.mean(np.abs(row_rewards) <= eps))
        metrics["rewards_negative_rate"] = float(np.mean(row_rewards < -eps))
        metrics["rewards_nonzero_rate"] = float(np.mean(np.abs(row_rewards) > eps))
        metrics["rewards_token_max"] = rewards.max().item()
        metrics["rewards_token_min"] = rewards.min().item()

    @staticmethod
    def _record_proposer_update_composition_metrics(batch: DataProto, metrics: Dict) -> None:
        if batch is None or batch.batch is None or len(batch.batch) == 0:
            return
        group_types = batch.non_tensor_batch.get("reward_dynamic_group_type", None)
        if group_types is None:
            return
        group_types = np.asarray(group_types, dtype=object).astype(str)
        row_rewards = AgoRayPPOTrainer._row_reward_values(batch)
        if row_rewards is None or row_rewards.shape[0] != group_types.shape[0]:
            return

        total_rows = int(group_types.shape[0])
        eps = 1e-8
        metrics["update_composition/rows"] = total_rows
        metrics["update_composition/reward_mean"] = float(np.mean(row_rewards))
        metrics["update_composition/reward_positive_rate"] = float(np.mean(row_rewards > eps))
        metrics["update_composition/reward_zero_rate"] = float(np.mean(np.abs(row_rewards) <= eps))
        metrics["update_composition/reward_negative_rate"] = float(np.mean(row_rewards < -eps))

        for group_type in ("mixed", "all_correct", "all_wrong", "invalid", "no_solver_valid", "zero_loss_padding"):
            mask = group_types == group_type
            count = int(np.sum(mask))
            metrics[f"update_composition/{group_type}_rows"] = count
            metrics[f"update_composition/{group_type}_rate"] = (
                float(count / total_rows) if total_rows > 0 else 0.0
            )
            if count > 0:
                metrics[f"update_composition/{group_type}_reward_mean"] = float(np.mean(row_rewards[mask]))

    @staticmethod
    def _record_proposer_update_advantage_composition_metrics(batch: DataProto, metrics: Dict) -> None:
        if batch is None or batch.batch is None or len(batch.batch) == 0:
            return
        group_types = batch.non_tensor_batch.get("reward_dynamic_group_type", None)
        if group_types is None:
            return
        if "advantages" not in batch.batch.keys() or "response_mask" not in batch.batch.keys():
            return

        group_types = np.asarray(group_types, dtype=object).astype(str)
        if group_types.shape[0] != len(batch.batch):
            return

        advantages = batch.batch["advantages"].float()
        response_mask = batch.batch["response_mask"].bool()
        if advantages.shape != response_mask.shape or advantages.shape[0] != group_types.shape[0]:
            return

        for group_type in ("all_wrong", "all_correct", "mixed", "invalid"):
            row_mask_np = group_types == group_type
            if not np.any(row_mask_np):
                continue
            row_mask = torch.as_tensor(row_mask_np, device=advantages.device, dtype=torch.bool)
            group_advantages = advantages[row_mask]
            group_response_mask = response_mask[row_mask]
            valid_advantages = group_advantages[group_response_mask]
            if valid_advantages.numel() == 0:
                continue
            metrics[f"update_composition/{group_type}_advantage_mean"] = (
                valid_advantages.mean().detach().item()
            )

    @staticmethod
    def get_valid_length(batch: DataProto):
        valid_response_lengths = []
        for item in batch:
            prompt_length = item.batch['prompts'].shape[-1]
            valid_response_lengths.append(item.batch['attention_mask'][prompt_length:].sum().item())
        return np.array(valid_response_lengths)
        
    def _initialize_qa_buffer_manager(self, qa_buffer_path: dict):
        """Initialize QA buffer manager with data files"""
        self.qa_buffer_manager = QABufferManager(
            self.config.qa_buffer.max_size,
            self.config.qa_buffer.per_sample_nums,
            update_from_generated_cfg=self.config.qa_buffer.get("update_from_generated", {}),
            seed=int(self.config.data.get("seed", 1)),
        )

        resolved_path = self._resolve_qa_buffer_path(qa_buffer_path)
        self.qa_buffer_manager.load_dataset_data(resolved_path)
        print(f"QA buffer data loaded from: {resolved_path}")

    def _resolve_qa_buffer_path(self, qa_buffer_path: str) -> str:
        candidate_paths = []

        def add_candidate(path: Optional[str]):
            if not path:
                return
            expanded_path = os.path.abspath(os.path.expanduser(str(path)))
            if expanded_path not in candidate_paths:
                candidate_paths.append(expanded_path)

        add_candidate(qa_buffer_path)

        train_files = self.config.data.get("train_files", None)
        if train_files is not None:
            if isinstance(train_files, (list, tuple)):
                train_file_list = list(train_files)
            else:
                train_file_list = [train_files]

            for train_file in train_file_list:
                train_file_path = os.path.abspath(os.path.expanduser(str(train_file)))
                train_dir = os.path.dirname(train_file_path)
                add_candidate(os.path.join(train_dir, "train.json"))
                add_candidate(os.path.join(os.path.dirname(train_dir), "train.json"))

        add_candidate("/nfs/ofs-llm-ssd/user/luoqinwen/dataset/data/train.json")

        for candidate_path in candidate_paths:
            if os.path.exists(candidate_path):
                return candidate_path

        raise FileNotFoundError(
            "QA buffer file not found. Tried: " + ", ".join(candidate_paths)
        )

    def _get_proposer_batch(self) -> DataProto:
        """Generate proposer stage-1 batch: reference question -> analogous answer."""
        prompts = []
        target_batch_size = int(self.config.data.train_batch_size)
        answer_oversample_ratio = OmegaConf.select(self.config, "proposer_multihop.answer_oversample_ratio")
        answer_oversample_ratio = (
            float(answer_oversample_ratio)
            if answer_oversample_ratio is not None
            else 1.0
        )
        answer_oversample_ratio = max(1.0, answer_oversample_ratio)
        answer_prompt_count = max(
            target_batch_size,
            int(np.ceil(target_batch_size * answer_oversample_ratio)),
        )
        for _ in range(answer_prompt_count):
            ref_samples = self.qa_buffer_manager.get_samples()
            sample = random.choice(ref_samples)
            samples_text = sample.get("Question") or sample.get("question") or ""

            generate_answers_prompt = make_prefix_for_proposer_answer(
                samples_text,
                proposer_model_path=self.config.proposer_actor_rollout_ref.model.path,
            )

            prompts.append(generate_answers_prompt)

        proposer_batch = self._prepare_generation_batch(
            prompts,
            temperature=self.config.proposer_actor_rollout_ref.rollout.temperature,
            tokenizer=self.proposer_tokenizer,
            max_prompt_length=self.config.proposer_actor_rollout_ref.rollout.prompt_length,
        )
        proposer_batch, answer_oversampled_count = self._oversample_real_rows_to_divisor(
            proposer_batch,
            self.actor_rollout_wg[0].world_size,
        )
        proposer_batch.meta_info["answer_oversample_ratio"] = answer_oversample_ratio
        proposer_batch.meta_info["answer_generation_prompt_count"] = answer_prompt_count
        proposer_batch.meta_info["answer_generation_target_count"] = target_batch_size
        proposer_batch.meta_info["answer_generation_real_oversampled_count"] = answer_oversampled_count

        return proposer_batch

    def _record_proposer_answer_samples(self, batch, response_texts, answers, reasons, metrics):
        """Retain bounded stage-1 examples so a later entity collapse is diagnosable."""
        metrics["answer_sample_dumped"] = 0
        metrics["answer_sample_dump_error"] = 0
        interval = int(self.config.trainer.test_freq)
        if self.global_steps != 1 and (interval <= 0 or self.global_steps % interval):
            return
        try:
            per_category = defaultdict(int)
            rows = []
            prompt_width = batch.batch["prompts"].shape[-1]
            for index, (text, answer, reason) in enumerate(zip(response_texts, answers, reasons)):
                category = reason or "valid"
                if per_category[category] >= 4:
                    continue
                per_category[category] += 1
                prompt_ids = batch.batch["prompts"][index][
                    batch.batch["attention_mask"][index, :prompt_width].bool()
                ].detach().cpu().tolist()
                response_ids = batch.batch["responses"][index][
                    batch.batch["attention_mask"][index, prompt_width:].bool()
                ].detach().cpu().tolist()
                rows.append({
                    "step": int(self.global_steps), "category": category,
                    "parsed_answer": answer, "response": text,
                    "prompt": self.proposer_tokenizer.decode(prompt_ids, skip_special_tokens=False),
                    "prompt_token_ids": prompt_ids, "response_token_ids": response_ids,
                })
            output_dir = os.path.join(self.config.trainer.default_local_dir, "proposer_answer_samples")
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, f"step_{self.global_steps:08d}.jsonl"), "a", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            metrics["answer_sample_dumped"] = 1
            metrics["answer_sample_dump_rows"] = len(rows)
        except Exception as exc:
            metrics["answer_sample_dump_error"] = 1
            print(f"Warning: failed to dump proposer answer samples at step {self.global_steps}: {exc}")

    def _get_multihop_round_cache(self, share_frontier_cache, spacy_model, use_spacy):
        if not share_frontier_cache:
            return None
        enabled = parse_config_bool(
            OmegaConf.select(self.config, "training_performance.document_cache.enable"),
            default=True,
            name="training_performance.document_cache.enable",
        )
        if not enabled:
            return MultihopSharedCache()
        max_documents = OmegaConf.select(self.config, "training_performance.document_cache.max_documents")
        max_sentences = OmegaConf.select(self.config, "training_performance.document_cache.max_sentences")
        limits = (4096 if max_documents is None else int(max_documents),
                  65536 if max_sentences is None else int(max_sentences))
        nlp = get_spacy_ner_nlp(spacy_model) if use_spacy else None
        namespace = json.dumps({
            "model": spacy_model,
            "use_spacy": bool(use_spacy),
            "spacy_version": getattr(self, "proposer_spacy_version", ""),
            "model_meta": getattr(nlp, "meta", {}),
            "pipeline_config": str(getattr(nlp, "config", "")),
            "pipeline_names": list(getattr(nlp, "pipe_names", [])),
        }, sort_keys=True, default=str)
        if getattr(self, "_document_preprocessing_cache_limits", None) != limits:
            self.document_preprocessing_cache = DocumentPreprocessingCache(*limits, namespace=namespace)
            self._document_preprocessing_cache_limits = limits
        else:
            self.document_preprocessing_cache.namespace = namespace
        return self.document_preprocessing_cache.new_round_cache()

    def _build_proposer_question_batch(self, proposer_answer_batch: DataProto, proposer_metrics: Dict) -> DataProto:
        """Generate proposer stage-2 batch: target answer -> multi-hop question."""
        build_total_start = time.perf_counter()
        responses = proposer_answer_batch.batch["responses"]
        decode_start = time.perf_counter()
        response_texts = self.proposer_tokenizer.batch_decode(responses, skip_special_tokens=True)
        proposer_metrics["timing/answer_response_decode_sec"] = time.perf_counter() - decode_start
        answer_generation_prompt_count = int(
            proposer_answer_batch.meta_info.get("answer_generation_prompt_count", len(response_texts))
        )
        answer_generation_prompt_count = min(answer_generation_prompt_count, len(response_texts))
        answer_generation_target_count = int(
            proposer_answer_batch.meta_info.get("answer_generation_target_count", self.config.data.train_batch_size)
        )
        answer_oversample_ratio = float(
            proposer_answer_batch.meta_info.get("answer_oversample_ratio", 1.0)
        )
        proposer_metrics["answer_oversample_ratio"] = answer_oversample_ratio
        proposer_metrics["answer_generation_prompt_count"] = answer_generation_prompt_count
        proposer_metrics["answer_generation_target_count"] = answer_generation_target_count
        proposer_metrics["spacy/use_spacy_configured"] = int(
            getattr(self, "proposer_use_spacy_configured", False)
        )
        proposer_metrics["spacy/model_available"] = int(
            getattr(self, "proposer_spacy_model_available", False)
        )
        proposer_metrics["spacy/model_unavailable"] = int(
            getattr(self, "proposer_use_spacy_configured", False)
            and not getattr(self, "proposer_spacy_model_available", False)
        )
        proposer_metrics["spacy/use_spacy_effective"] = int(
            getattr(self, "proposer_use_spacy_configured", False)
            and getattr(self, "proposer_spacy_model_available", False)
        )
        proposer_metrics["spacy/startup_load_sec"] = float(
            getattr(self, "proposer_spacy_model_load_sec", 0.0)
        )

        prompts = []
        target_answers = []
        supporting_infos = []
        question_group_ids = []
        filtered_non_entity_answer_nums = 0
        filtered_answer_reason_counts = defaultdict(int)
        answer_filter_spacy_model = self.proposer_spacy_model
        answer_filter_use_spacy = self.proposer_use_spacy_configured
        parsed_answers = []
        answer_filter_reasons = []

        parse_start = time.perf_counter()
        for i, text in enumerate(response_texts[:answer_generation_prompt_count]):
            answer = extract_solution(text, target_tag='answer')
            filter_reason = answer_pre_retrieval_filter_reason(
                answer,
                spacy_model=answer_filter_spacy_model,
                use_spacy=answer_filter_use_spacy,
            )
            parsed_answers.append(answer)
            answer_filter_reasons.append(filter_reason)
            if filter_reason:
                filtered_answer_reason_counts[filter_reason] += 1
                if filter_reason == "non_entity_answer":
                    filtered_non_entity_answer_nums += 1
                continue
            target_answers.append(answer)
        proposer_metrics["timing/answer_parse_filter_sec"] = time.perf_counter() - parse_start
        self._record_proposer_answer_samples(
            proposer_answer_batch, response_texts[:answer_generation_prompt_count],
            parsed_answers, answer_filter_reasons, proposer_metrics,
        )

        valid_answer_nums = len(target_answers)
        proposer_metrics["filtered_non_entity_answer_nums"] = filtered_non_entity_answer_nums
        for reason, count in filtered_answer_reason_counts.items():
            proposer_metrics[f"filtered_answer/{reason}"] = int(count)
        proposer_metrics["pre_retrieval_valid_answer_nums"] = valid_answer_nums

        if valid_answer_nums == 0:
            proposer_metrics["valid_answer_nums"] = 0
            proposer_metrics["timing/build_question_batch_total_sec"] = time.perf_counter() - build_total_start
            return None, 0, proposer_metrics

        config_start = time.perf_counter()
        proposer_search_topk = OmegaConf.select(self.config, "proposer_multihop.search_topk")
        proposer_search_topk = int(proposer_search_topk) if proposer_search_topk is not None else 5
        proposer_beam_width = OmegaConf.select(self.config, "proposer_multihop.beam_width")
        proposer_beam_width = int(proposer_beam_width) if proposer_beam_width is not None else 3
        target_hops_config = OmegaConf.select(self.config, "proposer_multihop.target_hops")
        target_hops_config = target_hops_config if target_hops_config is not None else self.config.max_turns
        target_hops = max(1, min(int(target_hops_config), 3))
        proposer_spacy_model = self.proposer_spacy_model
        proposer_use_spacy = self.proposer_use_spacy_configured
        proposer_min_edge_strength = OmegaConf.select(self.config, "proposer_multihop.min_edge_strength")
        proposer_min_edge_strength = str(proposer_min_edge_strength) if proposer_min_edge_strength is not None else "weak"
        proposer_max_weak_edges = OmegaConf.select(self.config, "proposer_multihop.max_weak_edges")
        proposer_max_weak_edges = int(proposer_max_weak_edges) if proposer_max_weak_edges is not None else None
        proposer_max_candidate_paths = OmegaConf.select(self.config, "proposer_multihop.max_candidate_paths")
        proposer_max_candidate_paths = int(proposer_max_candidate_paths) if proposer_max_candidate_paths is not None else 2000
        proposer_strict_certification = OmegaConf.select(self.config, "proposer_multihop.strict_certification")
        proposer_strict_certification = parse_config_bool(
            proposer_strict_certification,
            default=False,
            name="proposer_multihop.strict_certification",
        )
        proposer_max_certify_paths = OmegaConf.select(self.config, "proposer_multihop.max_certify_paths")
        proposer_max_certify_paths = int(proposer_max_certify_paths) if proposer_max_certify_paths is not None else 200
        proposer_max_entities_per_retrieval = OmegaConf.select(self.config, "proposer_multihop.max_entities_per_retrieval")
        proposer_max_entities_per_retrieval = (
            int(proposer_max_entities_per_retrieval)
            if proposer_max_entities_per_retrieval is not None
            else None
        )
        proposer_max_frontier_entities = OmegaConf.select(self.config, "proposer_multihop.max_frontier_entities")
        proposer_max_frontier_entities = (
            int(proposer_max_frontier_entities)
            if proposer_max_frontier_entities is not None
            else None
        )
        proposer_use_path_sampling = OmegaConf.select(self.config, "proposer_multihop.use_path_sampling")
        proposer_use_path_sampling = parse_config_bool(
            proposer_use_path_sampling,
            default=False,
            name="proposer_multihop.use_path_sampling",
        )
        proposer_path_sample_width = OmegaConf.select(self.config, "proposer_multihop.path_sample_width")
        proposer_path_sample_width = int(proposer_path_sample_width) if proposer_path_sample_width is not None else 2
        proposer_path_sample_top_n = OmegaConf.select(self.config, "proposer_multihop.path_sample_top_n")
        proposer_path_sample_top_n = int(proposer_path_sample_top_n) if proposer_path_sample_top_n is not None else 8
        proposer_question_paths_per_answer = OmegaConf.select(self.config, "proposer_multihop.question_paths_per_answer")
        proposer_question_paths_per_answer = (
            int(proposer_question_paths_per_answer)
            if proposer_question_paths_per_answer is not None
            else 1
        )
        proposer_question_paths_per_answer = max(1, proposer_question_paths_per_answer)
        proposer_question_path_random_top_n = OmegaConf.select(
            self.config,
            "proposer_multihop.question_path_random_top_n",
        )
        proposer_question_path_random_top_n = (
            int(proposer_question_path_random_top_n)
            if proposer_question_path_random_top_n is not None
            else 1
        )
        proposer_question_path_random_top_n = max(1, proposer_question_path_random_top_n)
        proposer_share_frontier_cache = OmegaConf.select(self.config, "proposer_multihop.share_frontier_cache")
        proposer_share_frontier_cache = parse_config_bool(
            proposer_share_frontier_cache,
            default=True,
            name="proposer_multihop.share_frontier_cache",
        )
        proposer_solver_validation = OmegaConf.select(self.config, "proposer_multihop.solver_validation.enable")
        proposer_solver_validation = parse_config_bool(
            proposer_solver_validation,
            default=False,
            name="proposer_multihop.solver_validation.enable",
        )
        proposer_metrics["solver_validation_enabled"] = int(proposer_solver_validation)
        proposer_metrics["question_paths_per_answer"] = proposer_question_paths_per_answer
        proposer_metrics["question_path_random_top_n"] = proposer_question_path_random_top_n
        proposer_metrics["evidence_shared_frontier_cache_enabled"] = int(proposer_share_frontier_cache)
        proposer_metrics["timing/question_build_config_sec"] = time.perf_counter() - config_start

        seed_retrieval_start = time.perf_counter()
        seed_response = self.generation_manager._batch_search_with_topk(target_answers, proposer_search_topk)
        proposer_metrics["timing/seed_retrieval_sec"] = time.perf_counter() - seed_retrieval_start
        seed_result_groups = seed_response["result"]
        assert len(seed_result_groups) == valid_answer_nums

        retrieval_filter_start = time.perf_counter()
        supported_target_answers = []
        supported_seed_result_groups = []
        retrieval_filter_reason_counts = defaultdict(int)
        for answer, raw_results in zip(target_answers, seed_result_groups):
            filter_reason = retrieval_filter_reason(answer, raw_results, top_k=proposer_search_topk)
            if filter_reason:
                retrieval_filter_reason_counts[filter_reason] += 1
                continue
            supported_target_answers.append(answer)
            supported_seed_result_groups.append(raw_results)
        proposer_metrics["timing/answer_retrieval_support_filter_sec"] = (
            time.perf_counter() - retrieval_filter_start
        )
        for reason, count in retrieval_filter_reason_counts.items():
            proposer_metrics[f"filtered_answer/{reason}"] = (
                proposer_metrics.get(f"filtered_answer/{reason}", 0) + int(count)
            )
        proposer_metrics["filtered_retrieval_unsupported_answer_nums"] = int(
            sum(retrieval_filter_reason_counts.values())
        )
        target_answers = supported_target_answers
        seed_result_groups = supported_seed_result_groups
        retrieval_supported_answer_nums = len(target_answers)
        proposer_metrics["retrieval_supported_answer_nums"] = retrieval_supported_answer_nums

        answer_sample_start = time.perf_counter()
        if len(target_answers) > answer_generation_target_count:
            selection_rng = random.Random(self.global_steps)
            selected_indices = sorted(
                selection_rng.sample(range(len(target_answers)), answer_generation_target_count)
            )
            target_answers = [target_answers[index] for index in selected_indices]
            seed_result_groups = [seed_result_groups[index] for index in selected_indices]
        proposer_metrics["timing/answer_sample_filter_sec"] = time.perf_counter() - answer_sample_start
        proposer_metrics["sampled_down_answer_nums"] = (
            retrieval_supported_answer_nums - len(target_answers)
        )
        proposer_metrics["sampled_answer_nums"] = len(target_answers)
        valid_answer_nums = len(target_answers)

        if valid_answer_nums == 0:
            proposer_metrics["valid_answer_nums"] = 0
            proposer_metrics["timing/build_question_batch_total_sec"] = time.perf_counter() - build_total_start
            return None, 0, proposer_metrics

        certified_answers = []
        solver_audit_contexts = []
        certified_answer_group_count = 0
        no_certified_multihop_path_nums = 0
        evidence_timing = defaultdict(float)
        evidence_per_answer_secs = []
        shared_multihop_cache = self._get_multihop_round_cache(
            proposer_share_frontier_cache, proposer_spacy_model, proposer_use_spacy
        )

        def retrieve_for_multihop(query: str, topk: int):
            return self.generation_manager._batch_search_with_topk([query], topk)["result"][0]

        def retrieve_many_for_multihop(queries: List[str], topk: int):
            if not queries:
                return []
            return self.generation_manager._batch_search_with_topk(list(queries), topk)["result"]

        for i in range(valid_answer_nums):
            evidence_start = time.perf_counter()
            certified_context = build_certified_multihop_context(
                answer=target_answers[i],
                seed_raw_results=seed_result_groups[i],
                retrieve_fn=retrieve_for_multihop,
                retrieve_many_fn=retrieve_many_for_multihop,
                target_hops=target_hops,
                expansion_topk=proposer_search_topk,
                beam_width=proposer_beam_width,
                spacy_model=proposer_spacy_model,
                use_spacy=proposer_use_spacy,
                min_edge_strength=proposer_min_edge_strength,
                max_weak_edges=proposer_max_weak_edges,
                max_candidate_paths=proposer_max_candidate_paths,
                strict_certification=proposer_strict_certification,
                max_certify_paths=proposer_max_certify_paths,
                max_entities_per_retrieval=proposer_max_entities_per_retrieval,
                max_frontier_entities=proposer_max_frontier_entities,
                use_path_sampling=proposer_use_path_sampling,
                path_sample_width=proposer_path_sample_width,
                path_sample_top_n=proposer_path_sample_top_n,
                path_sample_seed=self.global_steps * 100000 + i,
                timing_accumulator=evidence_timing,
                shared_cache=shared_multihop_cache,
            )
            evidence_per_answer_secs.append(time.perf_counter() - evidence_start)
            if certified_context is None:
                no_certified_multihop_path_nums += 1
                continue

            answer_group_id = f"{self.global_steps}:{i}:{uuid.uuid4()}"
            ranked_paths = list(certified_context.candidate_paths or (certified_context.path,))
            if proposer_question_paths_per_answer == 1:
                candidate_paths = ranked_paths[:min(len(ranked_paths), proposer_question_path_random_top_n)]
                path_rng = random.Random(self.global_steps * 100000 + i)
                selected_paths = [path_rng.choice(candidate_paths)] if candidate_paths else []
            else:
                selected_paths = ranked_paths[:proposer_question_paths_per_answer]
            certified_answer_group_count += 1
            for path_index, path in enumerate(selected_paths):
                path_context = (
                    certified_context
                    if path_index == 0 and path.path_id == certified_context.path.path_id
                    else build_context_from_path(
                        path,
                        certified_context.documents,
                        certified_context.all_edges,
                        candidate_paths=certified_context.candidate_paths or (path,),
                    )
                )
                prompt_start = time.perf_counter()
                prompts.append(
                    make_prefix_for_proposer_question(
                        target_answers[i],
                        path_context.context_text,
                        target_hops,
                        proposer_model_path=self.config.proposer_actor_rollout_ref.model.path,
                    )
                )
                proposer_metrics["timing/question_prompt_format_sec"] = (
                    proposer_metrics.get("timing/question_prompt_format_sec", 0.0)
                    + time.perf_counter()
                    - prompt_start
                )
                supporting_infos.append(path_context.materials)
                certified_answers.append(target_answers[i])
                question_group_ids.append(answer_group_id)
                if self.solver_audit_enabled:
                    solver_audit_contexts.append({
                        "generation_step": int(self.global_steps),
                        "answer_group_id": answer_group_id,
                        "evidence": snapshot_evidence(
                            extract_certified_payload(path_context.materials), path_context.documents
                        ),
                    })

        for key, value in evidence_timing.items():
            proposer_metrics[key] = float(value)
        if getattr(self, "document_preprocessing_cache", None) is not None:
            for key, value in self.document_preprocessing_cache.stats().items():
                proposer_metrics[f"performance/document_cache/{key}"] = value
        if shared_multihop_cache is not None:
            proposer_metrics["count/evidence_shared_raw_retrieval_cache_size"] = len(
                shared_multihop_cache.raw_retrieval_by_query
            )
            proposer_metrics["count/evidence_shared_adapted_document_cache_size"] = len(
                shared_multihop_cache.adapted_documents_by_query
            )
            proposer_metrics["count/evidence_shared_document_sentence_cache_size"] = len(
                shared_multihop_cache.document_sentences
            )
            proposer_metrics["count/evidence_shared_sentence_entity_cache_size"] = len(
                shared_multihop_cache.sentence_entities
            )
            proposer_metrics["count/evidence_shared_sentence_info_cache_size"] = len(
                shared_multihop_cache.sentence_match_info
            )
            for metric_prefix, hit_key, miss_key in (
                (
                    "evidence_shared_retrieval_cache",
                    "count/evidence_shared_retrieval_cache_hit",
                    "count/evidence_shared_retrieval_cache_miss",
                ),
                (
                    "evidence_shared_adapt_cache",
                    "count/evidence_shared_adapt_cache_hit",
                    "count/evidence_shared_adapt_cache_miss",
                ),
                (
                    "evidence_shared_sentence_cache",
                    "count/evidence_shared_sentence_cache_hit",
                    "count/evidence_shared_sentence_cache_miss",
                ),
                (
                    "evidence_shared_entity_cache",
                    "count/evidence_shared_entity_cache_hit",
                    "count/evidence_shared_entity_cache_miss",
                ),
                (
                    "evidence_shared_sentence_info_cache",
                    "count/evidence_shared_sentence_info_cache_hit",
                    "count/evidence_shared_sentence_info_cache_miss",
                ),
            ):
                hits = float(evidence_timing.get(hit_key, 0.0))
                misses = float(evidence_timing.get(miss_key, 0.0))
                total = hits + misses
                proposer_metrics[f"{metric_prefix}_hit_rate"] = hits / total if total > 0 else 0.0
        if evidence_per_answer_secs:
            proposer_metrics["timing/evidence_per_answer_mean_sec"] = float(np.mean(evidence_per_answer_secs))
            proposer_metrics["timing/evidence_per_answer_max_sec"] = float(np.max(evidence_per_answer_secs))
        else:
            proposer_metrics["timing/evidence_per_answer_mean_sec"] = 0.0
            proposer_metrics["timing/evidence_per_answer_max_sec"] = 0.0

        target_answers = certified_answers
        valid_answer_nums = len(target_answers)
        proposer_metrics["valid_answer_nums"] = valid_answer_nums
        proposer_metrics["certified_answer_group_count"] = certified_answer_group_count
        proposer_metrics["question_prompt_count"] = len(prompts)
        proposer_metrics["no_certified_multihop_path_nums"] = no_certified_multihop_path_nums

        if valid_answer_nums == 0:
            proposer_metrics["timing/build_question_batch_total_sec"] = time.perf_counter() - build_total_start
            return None, 0, proposer_metrics

        batch_prepare_start = time.perf_counter()
        question_batch = self._prepare_generation_batch(
            prompts,
            answers=target_answers,
            temperature=self.config.proposer_actor_rollout_ref.rollout.temperature,
            long_prompt=True,
            tokenizer=self.proposer_tokenizer,
            max_prompt_length=self.config.proposer_actor_rollout_ref.rollout.prompt_length,
        )
        proposer_metrics["timing/question_batch_prepare_sec"] = time.perf_counter() - batch_prepare_start
        batch_size = question_batch.batch["input_ids"].shape[0]
        question_materials = np.array(supporting_infos, dtype=object)
        question_uids = np.array([str(uuid.uuid4()) for _ in range(len(target_answers))], dtype=object)
        question_group_ids = np.array(question_group_ids, dtype=object)
        if question_materials.shape[0] < batch_size:
            pad_size = batch_size - question_materials.shape[0]
            question_materials = np.concatenate(
                [question_materials, np.full(pad_size, question_materials[0], dtype=object)],
                axis=0,
            )
            question_uids = np.concatenate([question_uids, np.full(pad_size, question_uids[0], dtype=object)], axis=0)
            question_group_ids = np.concatenate(
                [question_group_ids, np.full(pad_size, question_group_ids[0], dtype=object)],
                axis=0,
            )
        question_batch.non_tensor_batch["question_materials"] = question_materials
        question_batch.non_tensor_batch["question_uid"] = question_uids
        question_batch.non_tensor_batch["question_group_id"] = question_group_ids
        if self.solver_audit_enabled:
            solver_audit_contexts.extend([solver_audit_contexts[0]] * (batch_size - len(solver_audit_contexts)))
            question_batch.non_tensor_batch["solver_audit"] = self._to_1d_object_array(solver_audit_contexts)
        question_batch, question_oversampled_count = self._oversample_real_rows_to_divisor(
            question_batch,
            self.actor_rollout_wg[0].world_size,
        )
        proposer_metrics["question_prompt_real_oversampled_count"] = question_oversampled_count

        proposer_metrics["timing/build_question_batch_total_sec"] = time.perf_counter() - build_total_start
        return question_batch, valid_answer_nums, proposer_metrics

    @staticmethod
    def _create_loss_mask(batch, metrics):
        """Create loss mask for state tokens."""
        response_length = batch.batch['responses'].shape[-1]
        response_mask = batch.batch['attention_mask'][:, -response_length:]
        
        loss_mask = batch.batch['info_mask'][:, -response_length:]
        batch.batch['loss_mask'] = loss_mask

        metrics.update({
            'state_tokens/total': loss_mask.sum().item(),
            'state_tokens/coverage': (loss_mask.sum() / response_mask.sum()).item(),
        })
        
        return batch, metrics
