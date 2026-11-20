import torch
import re
import copy
import logging
import time
from collections import defaultdict, OrderedDict
from contextlib import contextmanager
import os
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from .tensor_helper import TensorHelper, TensorConfig
from verl import DataProto
from verl.utils.tracking import Tracking
import shutil
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import numpy as np

DEFAULT_INVALID_ACTION_FEEDBACK = (
    "\nMy previous action is invalid. "
    "If I want to search, I should put the query between <search> and </search>. "
    "If I want to give the final answer, I should put the answer between <answer> and </answer>. "
    "Let me try again.\n"
)

logger = logging.getLogger(__name__)

@dataclass
class GenerationConfig:
    max_turns: int
    max_start_length: int
    max_prompt_length: int 
    max_response_length: int
    max_obs_length: int
    num_gpus: int
    no_think_rl: bool=False
    search_url: str = None
    topk: int = 3
    search_timeout: float = 30.0
    search_retries: int = 2
    search_backoff_factor: float = 0.2
    search_pool_connections: int = 16
    search_pool_maxsize: int = 16
    invalid_action_feedback: str = DEFAULT_INVALID_ACTION_FEEDBACK
    keep_engine_active: bool = True
    # Disabled in training; evaluation may cache a fixed retrieval corpus.
    search_cache_size: int = 0
    observation_cache_size: int = 0
    fast_padding: bool = False
    precompute_raw_prompt_ids: bool = False
    response_only: bool = False
    profile_generation: bool = False

class LLMGenerationManager:
    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config: GenerationConfig,
        is_validation: bool = False,
    ):
        self.tokenizer = tokenizer
        self.actor_rollout_wg = actor_rollout_wg
        self.config = config
        self.is_validation = is_validation
        self.search_session = self._create_search_session(config)
        self._search_cache = OrderedDict()
        self.search_cache_hits = 0
        self.search_cache_misses = 0
        self.search_timing_s = 0.0
        self._observation_cache = OrderedDict()
        self.performance_metrics = {}

        self.tensor_fn = TensorHelper(TensorConfig(
            pad_token_id=tokenizer.pad_token_id,
            max_prompt_length=config.max_prompt_length,
            max_obs_length=config.max_obs_length,
            max_start_length=config.max_start_length,
            fast_padding=config.fast_padding,
        ))

    @contextmanager
    def _timed_stage(self, name):
        if not getattr(self.config, "profile_generation", False):
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            self.performance_metrics[name] = self.performance_metrics.get(name, 0.0) + time.perf_counter() - started

    @staticmethod
    def _create_search_session(config: GenerationConfig) -> requests.Session:
        session = requests.Session()
        retry_count = int(getattr(config, "search_retries", 2) or 0)
        retry_kwargs = {
            "total": retry_count,
            "connect": retry_count,
            "read": retry_count,
            "status": retry_count,
            "backoff_factor": float(getattr(config, "search_backoff_factor", 0.2) or 0.0),
            "status_forcelist": (429, 500, 502, 503, 504),
            "allowed_methods": frozenset(["POST"]),
            "raise_on_status": False,
            "respect_retry_after_header": True,
        }
        try:
            retry = Retry(**retry_kwargs)
        except TypeError:
            retry_kwargs["method_whitelist"] = retry_kwargs.pop("allowed_methods")
            retry = Retry(**retry_kwargs)

        adapter = HTTPAdapter(
            max_retries=retry,
            pool_connections=int(getattr(config, "search_pool_connections", 16) or 16),
            pool_maxsize=int(getattr(config, "search_pool_maxsize", 16) or 16),
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    @staticmethod
    def _trim_padding_value(value, original_size: int, padded_size: int):
        if isinstance(value, torch.Tensor) and value.shape[:1] == (padded_size,):
            return value[:original_size]
        if isinstance(value, np.ndarray) and value.shape[:1] == (padded_size,):
            return value[:original_size]
        if isinstance(value, list) and len(value) == padded_size:
            return value[:original_size]
        if isinstance(value, tuple) and len(value) == padded_size:
            return value[:original_size]
        return value

    def _batch_tokenize(self, responses: List[str]) -> torch.Tensor:
        """Tokenize a batch of responses."""
        return self.tokenizer(
            responses, 
            add_special_tokens=False, 
            return_tensors='pt', 
            padding="longest"
        )['input_ids']

    def _postprocess_responses(self, responses: torch.Tensor) -> torch.Tensor:
        """Process responses to stop at search operation or answer operation."""
        responses_str = self.tokenizer.batch_decode(
            responses, 
            skip_special_tokens=True
        )

        if getattr(self.config, "profile_generation", False):
            # Character counts diagnose discarded continuations without another
            # tokenization pass. They are NOT GPU token counts or time savings.
            tail_lengths = [len(text) - text.index('</search>') - len('</search>')
                            for text in responses_str if '</search>' in text]
            counters = {"decoded_response_chars": sum(map(len, responses_str)),
                        "search_tail_chars": sum(tail_lengths),
                        "search_tail_responses": sum(length > 0 for length in tail_lengths)}
            for key, value in counters.items():
                self.performance_metrics[key] = self.performance_metrics.get(key, 0) + value

        responses_str = [resp.split('</search>')[0] + '</search>'
                 if '</search>' in resp 
                 else resp.split('</answer>')[0] + '</answer>'
                 if '</answer>' in resp 
                 else resp
                 for resp in responses_str]

        if self.config.no_think_rl:
            raise ValueError('stop')
            # if no_think_rl is enabled, only keep action in the str
            actions, _ = self.env.postprocess_predictions(responses_str)
            responses_str=[f"<answer>{envs[idx].ACTION_LOOKUP[action]}</answer>" for idx, action in enumerate(actions)]
            print("RESPONSES:", responses_str)
        responses = self._batch_tokenize(responses_str)
        return responses, responses_str

    def _token_count(self, text: str) -> int:
        token_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return len(token_ids)

    def _truncate_plain_observation(self, observation: str) -> str:
        token_ids = self.tokenizer(observation, add_special_tokens=False)["input_ids"]
        if len(token_ids) <= self.config.max_obs_length:
            return observation
        return self.tokenizer.decode(
            token_ids[: int(self.config.max_obs_length)],
            skip_special_tokens=True,
        )

    def _truncate_information_observation(self, observation: str) -> Tuple[str, int, bool]:
        max_obs_length = int(self.config.max_obs_length)
        original_length = self._token_count(observation)
        if original_length <= max_obs_length:
            return observation, original_length, False

        start_tag = "<information>"
        end_tag = "</information>"
        start_idx = observation.find(start_tag)
        end_idx = observation.rfind(end_tag)
        if start_idx < 0 or end_idx < start_idx:
            return observation, original_length, False

        prefix = observation[: start_idx + len(start_tag)]
        content = observation[start_idx + len(start_tag) : end_idx]
        suffix = observation[end_idx:]
        fixed_observation = prefix + suffix
        if self._token_count(fixed_observation) > max_obs_length:
            return observation, original_length, False

        content_ids = self.tokenizer(content, add_special_tokens=False)["input_ids"]
        low, high = 0, len(content_ids)
        best_observation = fixed_observation
        while low <= high:
            mid = (low + high) // 2
            truncated_content = self.tokenizer.decode(content_ids[:mid], skip_special_tokens=True)
            candidate = prefix + truncated_content + suffix
            if self._token_count(candidate) <= max_obs_length:
                best_observation = candidate
                low = mid + 1
            else:
                high = mid - 1

        return best_observation, original_length, True

    def _process_next_obs(self, next_obs: List[str]) -> torch.Tensor:
        """Process next observations from environment."""
        if getattr(self.config, "observation_cache_size", 0) > 0:
            return self._process_next_obs_cached(next_obs)
        processed_obs = []
        original_lengths = []
        preserved_information_truncations = 0
        for observation in next_obs:
            processed_observation, original_length, preserved_information = (
                self._truncate_information_observation(str(observation))
            )
            if original_length > self.config.max_obs_length and not preserved_information:
                processed_observation = self._truncate_plain_observation(processed_observation)
            processed_obs.append(processed_observation)
            original_lengths.append(original_length)
            preserved_information_truncations += int(preserved_information)
        
        next_obs_ids = self.tokenizer(
            processed_obs,
            padding='longest',
            return_tensors='pt',
            add_special_tokens=False,  # Prevents adding special tokens
        )['input_ids']

        max_original_length = max(original_lengths) if original_lengths else 0
        if max_original_length > self.config.max_obs_length:
            message = (
                "[WARNING] OBSERVATION TOO LONG, CONSIDER CHANGING YOUR CONFIG, "
                f"{max_original_length} & {self.config.max_obs_length}"
            )
            if preserved_information_truncations:
                message += (
                    ", preserved <information> tags for "
                    f"{preserved_information_truncations} observations"
                )
            print(message)

        if next_obs_ids.shape[1] > self.config.max_obs_length:
            next_obs_ids = next_obs_ids[:, :self.config.max_obs_length]

        return next_obs_ids

    def _encode_observations_batched(self, observations):
        """Run the legacy truncation search in batches, with identical midpoints.

        Token counts include exactly the same prefix/content/suffix as the
        scalar path. No estimate of boundary-token lengths is used.
        """
        def encode(texts):
            if not texts:
                return []
            return self.tokenizer(texts, add_special_tokens=False, padding=False)['input_ids']

        original_ids = encode(observations)
        results = [None] * len(observations)
        candidates, plain = [], []
        budget = int(self.config.max_obs_length)
        for index, (text, ids) in enumerate(zip(observations, original_ids)):
            if len(ids) <= budget:
                results[index] = (ids, len(ids), False)
                continue
            start, end = text.find('<information>'), text.rfind('</information>')
            if start < 0 or end < start:
                plain.append(index)
            else:
                candidates.append({
                    'index': index, 'prefix': text[:start + len('<information>')],
                    'content': text[start + len('<information>'):end], 'suffix': text[end:],
                })
        fixed_ids = encode([item['prefix'] + item['suffix'] for item in candidates])
        pending = []
        for item, ids in zip(candidates, fixed_ids):
            if len(ids) > budget:
                plain.append(item['index'])
            else:
                item['best_ids'] = ids
                pending.append(item)
        content_ids = encode([item['content'] for item in pending])
        for item, ids in zip(pending, content_ids):
            item.update(content_ids=ids, low=0, high=len(ids))
        while pending:
            texts = []
            for item in pending:
                item['mid'] = (item['low'] + item['high']) // 2
                content = self.tokenizer.decode(item['content_ids'][:item['mid']], skip_special_tokens=True)
                texts.append(item['prefix'] + content + item['suffix'])
            next_pending = []
            for item, ids in zip(pending, encode(texts)):
                if len(ids) <= budget:
                    item.update(best_ids=ids, low=item['mid'] + 1)
                else:
                    item['high'] = item['mid'] - 1
                if item['low'] <= item['high']:
                    next_pending.append(item)
                else:
                    index = item['index']
                    results[index] = (item['best_ids'], len(original_ids[index]), True)
            pending = next_pending
        # The plain fallback decodes and then re-encodes, just like the legacy
        # path; using original_ids[:budget] directly is not always equivalent.
        plain_texts = [self.tokenizer.decode(original_ids[i][:budget], skip_special_tokens=True) for i in plain]
        for index, ids in zip(plain, encode(plain_texts)):
            results[index] = (ids, len(original_ids[index]), False)
        return [(torch.tensor(ids, dtype=torch.long), length, preserved)
                for ids, length, preserved in results]

    def _process_next_obs_cached(self, next_obs: List[str]) -> torch.Tensor:
        """Cache exact token IDs; restore duplicates and the original padding."""
        observations = [str(observation) for observation in next_obs]
        unique = list(dict.fromkeys(observations))
        positions = {text: index for index, text in enumerate(unique)}
        inverse = [positions[text] for text in observations]
        keys = [(int(self.config.max_obs_length), text) for text in unique]
        resolved, missing = {}, []
        for key in keys:
            if key in self._observation_cache:
                resolved[key] = self._observation_cache[key]
                self._observation_cache.move_to_end(key)
            else:
                missing.append(key)
        if missing:
            values = self._encode_observations_batched([key[1] for key in missing])
            for key, value in zip(missing, values):
                resolved[key] = value
                self._observation_cache[key] = value
                while len(self._observation_cache) > self.config.observation_cache_size:
                    self._observation_cache.popitem(last=False)

        values = [resolved[key] for key in keys]
        # Match padding='longest' without re-tokenizing cached observations.
        width = max(tokens.numel() for tokens, _, _ in values)
        unique_ids = torch.full((len(unique), width), self.tokenizer.pad_token_id, dtype=torch.long)
        for row, (tokens, _, _) in enumerate(values):
            if tokens.numel():
                start = width - tokens.numel() if self.tokenizer.padding_side == 'left' else 0
                unique_ids[row, start:start + tokens.numel()] = tokens
        next_obs_ids = unique_ids[torch.tensor(inverse, dtype=torch.long)]
        max_original_length = max(value[1] for value in values)
        if max_original_length > self.config.max_obs_length:
            preserved_count = sum(int(values[index][2]) for index in inverse)
            message = ("[WARNING] OBSERVATION TOO LONG, CONSIDER CHANGING YOUR CONFIG, "
                       f"{max_original_length} & {self.config.max_obs_length}")
            if preserved_count:
                message += f", preserved <information> tags for {preserved_count} observations"
            print(message)
        return next_obs_ids[:, :self.config.max_obs_length]

    def _update_rolling_state(self, rollings: DataProto, cur_responses: torch.Tensor, 
                            next_obs_ids: torch.Tensor) -> Dict:
        """Update rolling state with new responses and observations."""
        # Concatenate and handle padding        
        new_input_ids = self.tensor_fn.concatenate_with_padding([
            rollings.batch['input_ids'],
            cur_responses,
            next_obs_ids
        ])
        
        # Create attention mask and position ids
        new_attention_mask = self.tensor_fn.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_fn.create_position_ids(new_attention_mask)

        # Cut to appropriate length
        effective_len = new_attention_mask.sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        new_rollings = DataProto.from_dict({
            'input_ids': new_input_ids[:, -max_len:],
            'position_ids': new_position_ids[:, -max_len:],
            'attention_mask': new_attention_mask[:, -max_len:]
        })
        new_rollings.meta_info.update(rollings.meta_info)
        
        return new_rollings

    def _info_masked_concatenate_with_padding(self, 
                prompt: torch.Tensor, 
                prompt_with_mask: torch.Tensor, 
                response: torch.Tensor, 
                info: torch.Tensor = None,
                pad_to_left: bool = True
            ) -> torch.Tensor:
        """Concatenate tensors and handle padding. Additionally, create a mask (info_mask) to cover the information block if it exists."""
        pad_id = self.tokenizer.pad_token_id
        tensors = [prompt, response]
        tensors_with_mask = [prompt_with_mask, response]
        if info is not None:
            tensors.append(info)
            info_mask = torch.full(info.size(), pad_id, dtype=info.dtype, device=info.device) # information mask
            tensors_with_mask.append(info_mask)
        
        concatenated = torch.cat(tensors, dim=1)
        concatenated_with_info = torch.cat(tensors_with_mask, dim=1)
        mask = concatenated != pad_id if pad_to_left else concatenated == pad_id
        sorted_indices = self.tensor_fn.padding_indices(mask)
        padded_tensor = concatenated.gather(1, sorted_indices)
        padded_tensor_with_info = concatenated_with_info.gather(1, sorted_indices)

        return padded_tensor, padded_tensor_with_info

    def _update_right_side(self, right_side: Dict, 
                          cur_responses: torch.Tensor,
                          next_obs_ids: torch.Tensor = None) -> Dict:
        """Update right side state."""
        if next_obs_ids != None:
            responses, responses_with_info_mask = self._info_masked_concatenate_with_padding(
                    right_side['responses'],
                    right_side['responses_with_info_mask'],
                    cur_responses,
                    next_obs_ids, 
                    pad_to_left=False
                )
        else:
            responses, responses_with_info_mask = self._info_masked_concatenate_with_padding(
                    right_side['responses'],
                    right_side['responses_with_info_mask'],
                    cur_responses,
                    pad_to_left=False
                )
        effective_len = self.tensor_fn.create_attention_mask(responses).sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)
        
        return {'responses': responses[:, :max_len], 'responses_with_info_mask': responses_with_info_mask[:, :max_len]}

    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        """
            Wrapper for generation that handles multi-GPU padding requirements.
            if num_gpus <= 1, return self.actor_rollout_wg.generate_sequences(active_batch)
            if active_batch size is not divisible by num_gpus, pad with first sequence
            then remove padding from output
        """

        with self._timed_stage("prompt_prepare_s"):
            self._prepare_generation_inputs(active_batch)
        num_gpus = self.config.num_gpus
        if getattr(self.config, "profile_generation", False):
            size = active_batch.batch['input_ids'].shape[0]
            counters = {"rollout_calls": 1, "rollout_active_requests": size,
                        "rollout_padding_requests": (-size) % max(1, num_gpus)}
            for key, value in counters.items():
                self.performance_metrics[key] = self.performance_metrics.get(key, 0) + value
        if num_gpus <= 1:
            return self.actor_rollout_wg.generate_sequences(active_batch)
                   
        batch_size = active_batch.batch['input_ids'].shape[0]
        remainder = batch_size % num_gpus

        for key in active_batch.batch.keys():
            active_batch.batch[key] = active_batch.batch[key].long()

        if remainder == 0:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        # Add padding sequences
        padding_size = num_gpus - remainder
        padded_batch = {}
        
        for k, v in active_batch.batch.items():
            # Use first sequence as padding template
            pad_sequence = v[0:1].repeat(padding_size, *[1] * (len(v.shape) - 1))
            padded_batch[k] = torch.cat([v, pad_sequence], dim=0)
        
        padded_non_tensor_batch = {}
        for k, v in active_batch.non_tensor_batch.items():
            pad_sequence = np.repeat(v[0:1], repeats=padding_size, axis=0)
            padded_non_tensor_batch[k] = np.concatenate([v, pad_sequence], axis=0)

        padded_active_batch = DataProto.from_dict(padded_batch)

        padded_active_batch.non_tensor_batch = padded_non_tensor_batch

        padded_active_batch.meta_info = copy.deepcopy(active_batch.meta_info)

        for key in padded_active_batch.batch.keys():
            padded_active_batch.batch[key] = padded_active_batch.batch[key].long()

        # Generate with padded batch
        padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)

        # Remove padding from output
        padded_size = batch_size + padding_size
        trimmed_batch = {
            k: self._trim_padding_value(v, batch_size, padded_size)
            for k, v in padded_output.batch.items()
        }
        trimmed_non_tensor_batch = {
            k: self._trim_padding_value(v, batch_size, padded_size)
            for k, v in padded_output.non_tensor_batch.items()
        }
        
        # Handle meta_info if present
        if hasattr(padded_output, 'meta_info') and padded_output.meta_info:
            trimmed_meta = {}
            for k, v in padded_output.meta_info.items():
                trimmed_meta[k] = self._trim_padding_value(v, batch_size, padded_size)
            padded_output.meta_info = trimmed_meta
            
        padded_output.batch = trimmed_batch
        padded_output.non_tensor_batch = trimmed_non_tensor_batch


        return padded_output

    def _prepare_generation_inputs(self, batch: DataProto):
        # These optimizations are requested only by solver-only validation.
        if not batch.meta_info.get("validate", False):
            return
        if getattr(self.config, "response_only", False):
            batch.meta_info["val_response_only"] = True
        if not getattr(self.config, "precompute_raw_prompt_ids", False):
            return
        ids = batch.batch["input_ids"]
        if ids.device.type != "cpu":
            return
        # Match verl's _pre_process_inputs: remove only the leading pad IDs.
        # Do not remove interior padding/EOS IDs or use a different mask rule.
        nonpad = ids != self.tokenizer.pad_token_id
        if ids.shape[1] == 0 or not bool(nonpad.any(dim=1).all()):
            raise ValueError("Generation received an empty/all-padding prompt")
        starts = nonpad.to(torch.int64).argmax(dim=1).tolist()
        raw_ids = np.empty(ids.shape[0], dtype=object)
        for i, (row, start) in enumerate(zip(ids.tolist(), starts)):
            raw_ids[i] = row[start:]
        batch.non_tensor_batch["raw_prompt_ids"] = raw_ids

    @contextmanager
    def rollout_session(self):
        """Own one worker session, allowing evaluation to span multiple batches."""
        if not self.config.keep_engine_active:
            yield
            return

        if getattr(self, "_rollout_session_depth", 0):
            self._rollout_session_depth += 1
            try:
                yield
            finally:
                self._rollout_session_depth -= 1
            return

        begin_session = getattr(self.actor_rollout_wg, "begin_rollout_session", None)
        end_session = getattr(self.actor_rollout_wg, "end_rollout_session", None)
        if not callable(begin_session) or not callable(end_session):
            raise RuntimeError(
                "keep_engine_active requires rollout workers with "
                "begin_rollout_session/end_rollout_session; deploy matching workers "
                "or disable keep_engine_active."
            )

        original_error = None
        try:
            # Include begin in the protected region: a collective can fail after
            # only some ranks have entered. End is idempotent on inactive ranks.
            begin_session()
            self._rollout_session_depth = 1
            yield
        except BaseException as exc:
            original_error = exc
            raise
        finally:
            self._rollout_session_depth = 0
            try:
                end_session()
            except BaseException as cleanup_error:
                if original_error is None:
                    raise
                # Preserve the generation/retrieval traceback as the main error
                # while retaining cleanup failure diagnostics (Python 3.9+).
                message = f"Rollout session cleanup also failed: {cleanup_error!r}"
                if hasattr(original_error, "add_note"):
                    original_error.add_note(message)
                logger.exception(message)

    def run_llm_loop(self, gen_batch, initial_input_ids: torch.Tensor, test: bool = False) -> Tuple[Dict, Dict]:
        """Keep the engine active through all turns, or reuse an outer session."""
        with self.rollout_session():
            return self._run_llm_loop(gen_batch, initial_input_ids, test=test)

    def _run_llm_loop(self, gen_batch, initial_input_ids: torch.Tensor, test: bool = False) -> Tuple[Dict, Dict]:
        """Run main LLM generation loop."""
        
        original_left_side = {'input_ids': initial_input_ids[:, -self.config.max_start_length:]}
        original_right_side = {'responses': initial_input_ids[:, []], 'responses_with_info_mask': initial_input_ids[:, []]}

        active_mask = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.bool)
        turns_stats = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        valid_action_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        valid_search_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        active_num_list = [active_mask.sum().item()]
        rollings = gen_batch
        lifecycle_counters = {}

        def record_lifecycle_counters(output):
            # Keep the historical duration keys' last-turn semantics, while
            # reporting lifecycle operations across the complete solver loop.
            timing = output.meta_info.get("timing", {})
            if getattr(self.config, "profile_generation", False) and "generate_sequences" in timing:
                # Upstream reduce_timing averages worker wall times across ranks.
                # Accumulate ALL turns, without changing the legacy last-turn key.
                for key, value in (("worker_generate_s", float(timing["generate_sequences"])),
                                   ("worker_generate_calls", 1)):
                    self.performance_metrics[key] = self.performance_metrics.get(key, 0) + value
            for key in ("weight_sync_count", "weight_sync_skipped", "engine_session_reuse"):
                if key in timing:
                    lifecycle_counters[key] = lifecycle_counters.get(key, 0.0) + float(timing[key])

        # Main generation loop
        for step in range(self.config.max_turns):
            if not active_mask.sum():
                break
            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=['input_ids', 'attention_mask', 'position_ids']
            )

            # gen_output = self.actor_rollout_wg.generate_sequences(rollings)
            # rollings_active = DataProto.from_dict({
            #     k: v[active_idx] for k, v in rollings.batch.items()
            # })

            active_idx = active_mask.nonzero(as_tuple=True)[0]
            active_idx_np = active_idx.cpu().numpy()

            rollings_active = DataProto.from_dict({
                k: v[active_idx] for k, v in rollings.batch.items()
            })

            rollings_active.non_tensor_batch = {
                k: v[active_idx_np] for k, v in rollings.non_tensor_batch.items()
            }

            rollings_active.meta_info = copy.deepcopy(rollings.meta_info)

            with self._timed_stage("rollout_rpc_s"):
                gen_output = self._generate_with_gpu_padding(rollings_active)
            record_lifecycle_counters(gen_output)

            if test and step == 0:
                direct_output = self.actor_rollout_wg.generate_sequences(rollings_active)
                record_lifecycle_counters(direct_output)
                direct_responses_ids = direct_output.batch["responses"]
                direct_texts: List[str] = self.tokenizer.batch_decode(direct_responses_ids, skip_special_tokens=True)

                gen_responses_ids = gen_output.batch["responses"]
                gen_texts: List[str] = self.tokenizer.batch_decode(gen_responses_ids, skip_special_tokens=True)

                print(f'loop comparion:')
                print(direct_texts[0])
                print(gen_texts[0])


            meta_info = gen_output.meta_info            
            with self._timed_stage("response_postprocess_s"):
                responses_ids, responses_str = self._postprocess_responses(gen_output.batch['responses'])
                responses_ids, responses_str = self.tensor_fn._example_level_pad(responses_ids, responses_str, active_mask)

            # Execute in environment and process observations
            with self._timed_stage("environment_s"):
                next_obs, dones, valid_action, is_search = self.execute_predictions(
                    responses_str, self.tokenizer.pad_token, active_mask
                )
            
            curr_active_mask = torch.tensor([not done for done in dones], dtype=torch.bool)
            active_mask = active_mask * curr_active_mask
            active_num_list.append(active_mask.sum().item())
            turns_stats[curr_active_mask] += 1
            valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            valid_search_stats += torch.tensor(is_search, dtype=torch.int)

            with self._timed_stage("observation_s"):
                next_obs_ids = self._process_next_obs(next_obs)

            with self._timed_stage("state_update_s"):
                # Standalone evaluation can skip rebuilding an unused final context.
                if not self.is_validation or active_mask.any():
                    rollings = self._update_rolling_state(rollings, responses_ids, next_obs_ids)
                original_right_side = self._update_right_side(
                    original_right_side, responses_ids, next_obs_ids
                )

        # final LLM rollout
        if active_mask.sum():
            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=['input_ids', 'attention_mask', 'position_ids']
            )

            # gen_output = self.actor_rollout_wg.generate_sequences(rollings)

            active_idx = active_mask.nonzero(as_tuple=True)[0]
            active_idx_np = active_idx.cpu().numpy()

            rollings_active = DataProto.from_dict({
                k: v[active_idx] for k, v in rollings.batch.items()
            })

            rollings_active.non_tensor_batch = {
                k: v[active_idx_np] for k, v in rollings.non_tensor_batch.items()
            }

            rollings_active.meta_info = copy.deepcopy(rollings.meta_info)
            
            with self._timed_stage("rollout_rpc_s"):
                gen_output = self._generate_with_gpu_padding(rollings_active)
            record_lifecycle_counters(gen_output)

            meta_info = gen_output.meta_info            
            with self._timed_stage("response_postprocess_s"):
                responses_ids, responses_str = self._postprocess_responses(gen_output.batch['responses'])
                responses_ids, responses_str = self.tensor_fn._example_level_pad(responses_ids, responses_str, active_mask)

            # # Execute in environment and process observations
            with self._timed_stage("environment_s"):
                _, dones, valid_action, is_search = self.execute_predictions(
                    responses_str, self.tokenizer.pad_token, active_mask, do_search=False
                )

            curr_active_mask = torch.tensor([not done for done in dones], dtype=torch.bool)
            active_mask = active_mask * curr_active_mask
            active_num_list.append(active_mask.sum().item())
            valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            valid_search_stats += torch.tensor(is_search, dtype=torch.int)

            with self._timed_stage("state_update_s"):
                original_right_side = self._update_right_side(original_right_side, responses_ids)
        
        meta_info['turns_stats'] = turns_stats.tolist()
        meta_info['active_mask'] = active_mask.tolist()
        meta_info['valid_action_stats'] = valid_action_stats.tolist()
        meta_info['valid_search_stats'] = valid_search_stats.tolist()
        if lifecycle_counters:
            meta_info.setdefault("timing", {}).update(lifecycle_counters)
        
        return self._compose_final_output(original_left_side, original_right_side, meta_info)

    def _compose_final_output(self, left_side: Dict,
                            right_side: Dict,
                            meta_info: Dict) -> Tuple[Dict, Dict]:
        """Compose final generation output."""
        final_output = right_side.copy()
        final_output['prompts'] = left_side['input_ids']
        final_output['responses'] = right_side['responses']
        
        # Combine input IDs
        final_output['input_ids'] = torch.cat([
            left_side['input_ids'],
            right_side['responses']
        ], dim=1)
        
        # Create attention mask and position ids
        final_output['attention_mask'] = torch.cat([
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses'])
        ], dim=1)
        final_output['info_mask'] = torch.cat([
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses_with_info_mask'])
        ], dim=1)
        
        final_output['position_ids'] = self.tensor_fn.create_position_ids(
            final_output['attention_mask']
        )
        
        final_output = DataProto.from_dict(final_output)
        final_output.meta_info.update(meta_info)
        final_output.non_tensor_batch["search_nums"] = np.array(meta_info['valid_search_stats'], dtype=np.int32)
        
        return final_output

    def execute_predictions(self, predictions: List[str], pad_token: str, active_mask=None, do_search=True) -> List[str]:
        """
        Execute predictions across multiple environments.
        NOTE: the function is the actual `step` function in the environment
        NOTE penalty_for_invalid is not included in observation shown to the LLM
        
        Args:
            envs: List of environment instances
            predictions: List of action predictions
            pad_token: Token to use for padding
            
        Returns:
            List of observation strings
        """
        cur_actions, contents = self.postprocess_predictions(predictions)
        next_obs, dones, valid_action, is_search = [], [], [], []
        
        active_flags = [bool(active) for active in active_mask]
        search_queries = [
            content
            for action, content, active in zip(cur_actions, contents, active_flags)
            if do_search and active and action == 'search'
        ]
        if do_search and search_queries:
            search_results = self.batch_search(search_queries)
            assert len(search_results) == len(search_queries)
        elif do_search:
            search_results = []
        else:
            search_results = [''] * len(search_queries)

        for i, (action, active) in enumerate(zip(cur_actions, active_flags)):
            
            if not active:
                next_obs.append('')
                dones.append(1)
                valid_action.append(0)
                is_search.append(0)
            else:
                if action == 'answer':
                    next_obs.append('')
                    dones.append(1)
                    valid_action.append(1)
                    is_search.append(0)
                elif action == 'search':
                    if do_search:
                        next_obs.append(f'\n\n<information>{search_results.pop(0).strip()}</information>\n\n')
                        dones.append(0)
                        valid_action.append(1)
                        is_search.append(1)
                    else:
                        next_obs.append('')
                        dones.append(1)
                        valid_action.append(0)
                        is_search.append(0)
                else:
                    next_obs.append(self.config.invalid_action_feedback)
                    dones.append(0)
                    valid_action.append(0)
                    is_search.append(0)
            
        assert len(search_results) == 0
            
        return next_obs, dones, valid_action, is_search

    def postprocess_predictions(self, predictions: List[Any]) -> Tuple[List[int], List[bool]]:
        """
        Process (text-based) predictions from llm into actions and validity flags.
        
        Args:
            predictions: List of raw predictions
            
        Returns:
            Tuple of (actions list, validity flags list)
        """
        actions = []
        contents = []
                
        for prediction in predictions:
            if isinstance(prediction, str): # for llm output
                pattern = r'<(search|answer)>(.*?)</\1>'
                match = re.search(pattern, prediction, re.DOTALL)
                if match:
                    content = match.group(2).strip()  # Return only the content inside the tags
                    action = match.group(1)
                else:
                    content = ''
                    action = None
            else:
                raise ValueError(f"Invalid prediction type: {type(prediction)}")
            
            actions.append(action)
            contents.append(content)
            
        return actions, contents
    
    def batch_search(self, queries: List[str] = None, topk: int = None) -> List[str]:
        """
        Batchified search for queries.
        Args:
            queries: queries to call the search engine
            topk: optional top-k for retrieval; use config default when not provided
        Returns:
            search results which is concatenated into a string
        """
        if isinstance(queries, str):
            queries = [queries]
        elif queries is None:
            queries = []
        if not queries:
            return []

        if topk is None:
            topk = self.config.topk
        assert topk > 0

        cache_size = int(getattr(self.config, "search_cache_size", 0))
        if cache_size <= 0:
            results = self._batch_search_with_topk(queries, topk)['result']
            return [self._passages2string(result) for result in results]

        # Keep request order and all duplicate rows. Only exact queries are
        # reused, with topk and endpoint included in the key. Never cache errors.
        keys = [(self.config.search_url, topk, query) for query in queries]
        resolved = {}
        missing = []
        for key in keys:
            if key in self._search_cache:
                resolved[key] = self._search_cache[key]
                self._search_cache.move_to_end(key)
                self.search_cache_hits += 1
            elif key in resolved:
                self.search_cache_hits += 1
            else:
                resolved[key] = None
                missing.append(key)
                self.search_cache_misses += 1

        if missing:
            results = self._batch_search_with_topk([key[2] for key in missing], topk)['result']
            if len(results) != len(missing):
                raise ValueError(f"Retriever returned {len(results)} results for {len(missing)} queries")
            # Format everything before updating the cache, so malformed results
            # do not leave a partially populated cache behind.
            passages = [self._passages2string(result) for result in results]
            for key, passage in zip(missing, passages):
                resolved[key] = passage
                self._search_cache[key] = passage
                self._search_cache.move_to_end(key)
                while len(self._search_cache) > cache_size:
                    self._search_cache.popitem(last=False)

        return [resolved[key] for key in keys]
    
    def search(self, queries: List[str] = None, topk: int = None) -> str:
        if topk is None:
            topk = self.config.topk
        assert topk > 0

        result = self._batch_search_with_topk(queries, topk)['result'][0]

        return self._passages2string(result)

    def _batch_search_with_topk(self, queries, topk):
        if isinstance(queries, str):
            queries = [queries]
        elif queries is None:
            queries = []
        if not queries:
            return {"result": []}

        payload = {
            "queries": queries,
            "topk": topk,
            "return_scores": True
        }
        session = getattr(self, "search_session", requests)
        started = time.perf_counter() if self.is_validation else None
        try:
            response = session.post(self.config.search_url, json=payload, timeout=self.config.search_timeout)
            response.raise_for_status()
            response_json = response.json()
        finally:
            if started is not None:
                self.search_timing_s += time.perf_counter() - started
        if 'result' not in response_json:
            raise KeyError(
                f"Invalid retrieval response, missing 'result'. "
                f"keys={list(response_json.keys())}, payload={payload}"
            )

        return response_json

    def _passages2string(self, retrieval_result):
        format_reference = ''
        for idx, doc_item in enumerate(retrieval_result):
            
            content = doc_item['document']['contents']
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"

        return format_reference
