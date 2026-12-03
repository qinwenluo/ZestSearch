"""Exact CPU comparisons for evaluation token preparation and transfer reductions."""
from __future__ import annotations

import ast
from collections import OrderedDict
from contextlib import contextmanager
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from omegaconf import OmegaConf, open_dict
import torch
from tensordict import TensorDict
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import PreTrainedTokenizerFast

from test_generation_session import setup, helper_namespace, Batch
from test_eval_model_performance import load_class
from utils.val_rollout import verify_search_stop_params

ROOT = Path(__file__).resolve().parents[1]
TensorHelper = helper_namespace['TensorHelper']
TensorConfig = helper_namespace['TensorConfig']
ObservationManager = load_class('llm_agent/generation.py', 'LLMGenerationManager', {
    '_token_count', '_truncate_plain_observation', '_truncate_information_observation',
    '_process_next_obs', '_process_next_obs_cached', '_encode_observations_batched',
}, {'torch': torch})


def tokenizer_fixture(padding_side='right'):
    backend = Tokenizer(models.BPE(unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator([
        'Paris is the capital of France. Doc 1(Title: Example) The answer is Paris. ' * 5,
        '<information>long evidence here</information>\n\n <search>Paris</search> <answer>Paris</answer>',
        '中文，混合 emoji 🌍 and punctuation.\nAnother paragraph, with multi-byte text.',
    ], trainer=trainers.BpeTrainer(vocab_size=350, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=['<pad>', '<eos>', '<unk>'], show_progress=False))
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='<pad>', eos_token='<eos>',
                                  unk_token='<unk>', padding_side=padding_side)


def observation_manager(tokenizer, size, budget=80):
    manager = ObservationManager()
    manager.tokenizer = tokenizer
    manager.config = SimpleNamespace(max_obs_length=budget, observation_cache_size=size)
    manager._observation_cache = OrderedDict()
    return manager


class PaddingPartitionTests(unittest.TestCase):
    def test_matches_stable_sort_for_empty_uniform_and_random_masks(self):
        rng = torch.Generator().manual_seed(23)
        for batch_size, width in [(0, 5), (3, 0), (1, 1), (7, 127), (32, 4096)]:
            for probability in (0.0, 0.2, 0.8, 1.0):
                mask = torch.rand((batch_size, width), generator=rng) < probability
                helper = TensorHelper(TensorConfig(0, 8192, 800, 2048, fast_padding=True))
                expected = mask.long().argsort(dim=1, stable=True)
                self.assertTrue(torch.equal(helper.padding_indices(mask), expected))

    def test_padding_directions_and_information_masks_keep_exact_token_order(self):
        manager, _, _, _ = setup()
        prompt = torch.tensor([[0, 7, 8, 0, 9], [4, 0, 5, 6, 0]])
        masked = prompt.clone()
        masked[:, 2] = 0
        response = torch.tensor([[10, 11, 0], [12, 0, 13]])
        info = torch.tensor([[14, 15], [0, 16]])
        for left in (False, True):
            manager.tensor_fn.config.fast_padding = False
            old = manager._info_masked_concatenate_with_padding(prompt, masked, response, info, left)
            manager.tensor_fn.config.fast_padding = True
            actual = manager._info_masked_concatenate_with_padding(prompt, masked, response, info, left)
            for before, after in zip(old, actual):
                self.assertTrue(torch.equal(before, after))


class ObservationCacheTests(unittest.TestCase):
    def test_matches_legacy_byte_for_byte_across_truncation_padding_and_eviction(self):
        for side in ('left', 'right'):
            tokenizer = tokenizer_fixture(side)
            baseline = observation_manager(tokenizer, 0)
            cached = observation_manager(tokenizer, 2)
            rows = [
                '', '\n\n<information>' + '中文，🌍 Paris evidence. ' * 80 + '</information>\n\n',
                'invalid feedback ' * 30, 'short', '',
                '\n\n<information>' + '中文，🌍 Paris evidence. ' * 80 + '</information>\n\n',
            ]
            for budget in (1, 12, 80, 200):
                baseline.config.max_obs_length = cached.config.max_obs_length = budget
                for batch in (rows, rows[::-1], [''], ['same', 'same', ''], rows):
                    self.assertTrue(torch.equal(baseline._process_next_obs(batch), cached._process_next_obs(batch)))
                    self.assertLessEqual(len(cached._observation_cache), 2)

    def test_reuses_exact_truncation_and_only_tokenizes_unique_observations(self):
        original_tokenizer = tokenizer_fixture()
        tokenizer = Mock(wraps=original_tokenizer)
        tokenizer.pad_token_id = original_tokenizer.pad_token_id
        tokenizer.padding_side = original_tokenizer.padding_side
        manager = observation_manager(tokenizer, 8)
        original = manager._encode_observations_batched
        manager._encode_observations_batched = Mock(wraps=original)
        text = '<information>' + 'Paris evidence ' * 100 + '</information>'
        rows = [text, '', text, text, '']
        first = manager._process_next_obs(rows)
        self.assertEqual(manager._encode_observations_batched.call_count, 1)
        self.assertEqual(len(manager._encode_observations_batched.call_args.args[0]), 2)
        tokenization_calls = tokenizer.call_count
        second = manager._process_next_obs(rows)
        self.assertEqual(manager._encode_observations_batched.call_count, 1)
        self.assertEqual(tokenizer.call_count, tokenization_calls)
        self.assertTrue(torch.equal(first, second))


class PromptPreparationTests(unittest.TestCase):
    def test_full_loop_preserves_prompts_outputs_metadata_and_search_counts(self):
        outcomes = []
        for enabled in (False, True):
            manager, worker, batch, events = setup()
            manager.config.precompute_raw_prompt_ids = enabled
            manager.config.response_only = enabled
            manager.config.profile_generation = enabled
            manager.performance_metrics = {}
            manager.tensor_fn.config.fast_padding = enabled
            batch.meta_info['validate'] = True
            original_generate = worker.generate_sequences
            captured = []
            def generate(current):
                if enabled:
                    raw = current.non_tensor_batch['raw_prompt_ids']
                    self.assertEqual(raw.ndim, 1)
                    for ids, expected in zip(current.batch['input_ids'].tolist(), raw):
                        start = next(i for i, token in enumerate(ids) if token != manager.tokenizer.pad_token_id)
                        self.assertEqual(ids[start:], expected)
                    self.assertTrue(current.meta_info['val_response_only'])
                captured.append(copy.deepcopy(current.non_tensor_batch))
                return original_generate(current)
            worker.generate_sequences = generate
            output = manager.run_llm_loop(batch, batch.batch['input_ids'])
            outcomes.append((output, worker.prompts, events))
            if enabled:
                self.assertEqual(manager.performance_metrics['rollout_calls'], 3)
                self.assertEqual(manager.performance_metrics['rollout_active_requests'], 6)
                self.assertEqual(manager.performance_metrics['rollout_padding_requests'], 2)
                self.assertEqual(manager.performance_metrics['worker_generate_s'], 3)
                self.assertEqual(manager.performance_metrics['worker_generate_calls'], 3)
                for stage in ('rollout_rpc_s', 'prompt_prepare_s', 'observation_s', 'state_update_s'):
                    self.assertGreaterEqual(manager.performance_metrics[stage], 0)
        before, after = outcomes
        self.assertEqual(before[2], after[2])
        for key in before[0].batch:
            self.assertTrue(torch.equal(before[0].batch[key], after[0].batch[key]), key)
        self.assertEqual(before[0].meta_info, after[0].meta_info)
        np.testing.assert_array_equal(before[0].non_tensor_batch['search_nums'], after[0].non_tensor_batch['search_nums'])
        for old, new in zip(before[1], after[1]):
            for key in old:
                self.assertTrue(torch.equal(old[key], new[key]), key)

    def test_preserves_interior_pad_ids_replaces_stale_metadata_and_rejects_empty_prompts(self):
        manager, _, batch, _ = setup()
        manager.config.precompute_raw_prompt_ids = True
        manager.config.response_only = True
        batch.meta_info['validate'] = True
        batch.batch['input_ids'] = torch.tensor([[0, 1, 0, 2], [0, 0, 3, 4], [5, 6, 0, 0]])
        batch.non_tensor_batch['raw_prompt_ids'] = np.array(['stale'] * 3)
        manager._prepare_generation_inputs(batch)
        self.assertEqual(batch.non_tensor_batch['raw_prompt_ids'].tolist(), [[1, 0, 2], [3, 4], [5, 6, 0, 0]])
        batch.batch['input_ids'][0].zero_()
        with self.assertRaisesRegex(ValueError, 'all-padding'):
            manager._prepare_generation_inputs(batch)

    def test_training_and_disabled_mode_do_not_precompute_or_request_short_output(self):
        manager, _, batch, _ = setup()
        manager.config.precompute_raw_prompt_ids = True
        manager.config.response_only = True
        manager._prepare_generation_inputs(batch)
        self.assertNotIn('raw_prompt_ids', batch.non_tensor_batch)
        self.assertNotIn('val_response_only', batch.meta_info)


@contextmanager
def timer(name, values):
    yield
    values[name] = 1.0


class TransferProto:
    def __init__(self, values):
        self.batch = TensorDict(values, batch_size=[2])
        self.non_tensor_batch = {'unused': np.array(['a', 'b'])}
        self.meta_info = {}
        self.transfers = []

    def to(self, device):
        self.transfers.append((device, set(self.batch.keys()), sum(t.numel() * t.element_size() for t in self.batch.values())))
        return self


class WorkerTransferTests(unittest.TestCase):
    def test_search_only_output_is_selected_before_cpu_transfer_and_training_keeps_full_output(self):
        for validate, requested in ((True, True), (True, False), (False, True)):
            cls = load_class('workers/fsdp_workers.py', 'ActorRolloutRefWorker', {'generate_sequences'}, {
                'register': lambda **kwargs: lambda fn: fn,
                'Dispatch': SimpleNamespace(DP_COMPUTE_PROTO=1),
                'DistProfiler': SimpleNamespace(annotate=lambda **kwargs: lambda fn: fn),
                'get_device_id': lambda: 'cuda-simulated', 'log_gpu_memory_usage': Mock(),
                'logger': Mock(), 'simple_timer': timer, 'reduce_timing': lambda values: values,
                'get_torch_device': lambda: SimpleNamespace(empty_cache=Mock()),
            })
            worker = cls()
            worker._is_rollout = True
            worker.generation_config = None
            worker.tokenizer = SimpleNamespace(eos_token_id=1, pad_token_id=0)
            worker._rollout_lifecycle = SimpleNamespace(session_active=True)
            class Sharding:
                timing = {}
                def __enter__(self): return self
                def __exit__(self, *args): pass
                def preprocess_data(self, value): return value
                def postprocess_data(self, value): return value
            worker.rollout_sharding_manager = Sharding()
            response = torch.ones((2, 1024), dtype=torch.long)
            output = TransferProto({'responses': response, 'prompts': torch.ones((2, 4096), dtype=torch.long),
                                    'input_ids': torch.ones((2, 5120), dtype=torch.long),
                                    'attention_mask': torch.ones((2, 5120), dtype=torch.long),
                                    'position_ids': torch.ones((2, 5120), dtype=torch.long)})
            full_size = sum(t.numel() * t.element_size() for t in output.batch.values())
            worker.rollout = SimpleNamespace(generate_sequences=lambda **kwargs: output)
            prompts = TransferProto({'input_ids': torch.ones((2, 16), dtype=torch.long)})
            prompts.meta_info.update(validate=validate, val_response_only=requested)
            result = worker.generate_sequences(prompts)
            expected_short = validate and requested
            self.assertEqual(set(result.batch.keys()) == {'responses'}, expected_short)
            self.assertEqual(result.transfers[-1][0], 'cpu')
            expected_size = response.numel() * response.element_size() if expected_short else full_size
            self.assertEqual(result.transfers[-1][2], expected_size)
            self.assertEqual(result.meta_info['timing']['generate_sequences'], 1.0)
            self.assertTrue(torch.equal(result.batch['responses'], response))


class SamplingConfigurationTests(unittest.TestCase):
    def test_disabled_logprobs_affect_only_merged_evaluation_config_and_can_be_restored(self):
        source = ROOT / 'eval_model/main_solver_val.py'
        fn = next(n for n in ast.parse(source.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == '_build_solver_actor_rollout_ref')
        namespace = {'OmegaConf': OmegaConf, 'open_dict': open_dict}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), namespace)
        for disabled in (False, True):
            cfg = OmegaConf.create({
                'data': {'max_response_length': 1024}, 'trainer': {'val_disable_logprobs': disabled},
                'actor_rollout_ref': {'model': {'path': 'model', 'tokenizer_path': None},
                    'rollout': {'name': 'vllm', 'mode': 'sync', 'logprobs': 0, 'calculate_log_probs': True,
                                'response_length': '${data.max_response_length}'}},
                'solver_actor_rollout_ref': {'model': {'path': 'solver'}},
            })
            result = namespace['_build_solver_actor_rollout_ref'](cfg)
            self.assertEqual(result.rollout.response_length, 1024)
            self.assertEqual(result.model.tokenizer_path, 'solver')
            self.assertEqual(result.rollout.logprobs, None if disabled else 0)
            self.assertEqual(result.rollout.calculate_log_probs, not disabled)
            self.assertEqual(cfg.actor_rollout_ref.rollout.logprobs, 0)
            self.assertTrue(cfg.actor_rollout_ref.rollout.calculate_log_probs)

    def test_search_stop_uses_solver_tokenizer_and_does_not_modify_training_config(self):
        build = self._build_function()
        cfg = self._config()
        for enabled in (False, True):
            cfg.trainer.val_stop_at_search = enabled
            result = build(cfg)
            self.assertEqual(result.rollout.get('stop'), ['</search>'] if enabled else None)
            self.assertEqual(result.rollout.response_length, 1024)
            self.assertNotIn('stop', cfg.actor_rollout_ref.rollout)
            if enabled:
                self.assertTrue(result.rollout.detokenize)
                self.assertTrue(result.rollout.skip_special_tokens)
                self.assertTrue(result.rollout.include_stop_str_in_output)
                self.assertEqual(result.rollout.engine_kwargs.vllm.tokenizer, 'solver-tokenizer')

    def test_search_stop_rejects_unsupported_backends_and_conflicting_rules(self):
        build = self._build_function()
        for path, value in (
            ('do_search', False), ('actor_rollout_ref.rollout.mode', 'async'),
            ('actor_rollout_ref.rollout.name', 'hf'), ('actor_rollout_ref.actor.strategy', 'megatron'),
            ('actor_rollout_ref.rollout.stop', ['</answer>']),
            ('actor_rollout_ref.rollout.engine_kwargs.vllm.tokenizer', 'different-tokenizer'),
        ):
            cfg = self._config()
            OmegaConf.update(cfg, path, value, force_add=True)
            with self.subTest(path=path), self.assertRaises(ValueError):
                build(cfg)

    @staticmethod
    def _config():
        return OmegaConf.create({
            'data': {'max_response_length': 1024}, 'do_search': True,
            'trainer': {'val_stop_at_search': True},
            'actor_rollout_ref': {
                'actor': {'strategy': 'fsdp'}, 'model': {'path': 'model', 'tokenizer_path': None},
                'rollout': {'name': 'vllm', 'mode': 'sync', 'response_length': '${data.max_response_length}'}},
            'solver_actor_rollout_ref': {'model': {'path': 'solver', 'tokenizer_path': 'solver-tokenizer'}},
        })

    @staticmethod
    def _build_function():
        source = ROOT / 'eval_model/main_solver_val.py'
        fn = next(n for n in ast.parse(source.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == '_build_solver_actor_rollout_ref')
        namespace = {'OmegaConf': OmegaConf, 'open_dict': open_dict}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), namespace)
        return namespace['_build_solver_actor_rollout_ref']


class SearchStopTests(unittest.TestCase):
    def test_search_stop_keeps_legacy_text_and_tokens_even_when_answer_precedes_search(self):
        cls = load_class('llm_agent/generation.py', 'LLMGenerationManager',
                         {'_batch_tokenize', '_postprocess_responses'}, {'torch': torch})
        manager = cls()
        manager.tokenizer = tokenizer_fixture()
        manager.config = SimpleNamespace(no_think_rl=False, profile_generation=True)
        manager.performance_metrics = {}
        texts = [
            '<search>Paris</search>' + 'useless generated tail ' * 40,
            '<answer>Paris</answer> trailing text',
            '<answer>Paris</answer><search>later query</search>discard',
            '<search>one</search><search>two</search><answer>Paris</answer>',
            '中文🌍 <search>Paris</search> \n\n tail',
            '<search>incomplete', 'ordinary text', '',
        ]
        original = manager.tokenizer(texts, padding=True, add_special_tokens=False, return_tensors='pt')['input_ids']
        before_ids, before_text = manager._postprocess_responses(original)
        self.assertEqual(manager.performance_metrics['search_tail_responses'], 4)
        self.assertGreater(manager.performance_metrics['search_tail_chars'], 100)
        # Emulate stop detection at token boundaries, including the whole final
        # token. Production postprocessing must still remove any text it carries
        # after the closing tag. This tests protocol semantics, not real vLLM.
        stopped = []
        for text in texts:
            ids = manager.tokenizer.encode(text, add_special_tokens=False)
            for index in range(1, len(ids) + 1):
                if '</search>' in manager.tokenizer.decode(ids[:index], skip_special_tokens=True):
                    ids = ids[:index]
                    break
            stopped.append(ids)
        after = manager.tokenizer.pad({'input_ids': stopped}, padding=True, return_tensors='pt')['input_ids']
        after_ids, after_text = manager._postprocess_responses(after)
        self.assertEqual(before_text, after_text)
        self.assertTrue(torch.equal(before_ids, after_ids))
        self.assertIn('<search>later query</search>', after_text[2])

    def test_ignored_sampling_settings_fail_explicitly(self):
        params = dict(stop=['</search>'], detokenize=True, skip_special_tokens=True,
                      include_stop_str_in_output=True)
        verify_search_stop_params(SimpleNamespace(sampling_params=SimpleNamespace(**params)))
        for name, value in (('stop', None), ('stop', ['</search>', '</answer>']),
                            ('detokenize', False), ('include_stop_str_in_output', False)):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(RuntimeError, name):
                verify_search_stop_params(SimpleNamespace(sampling_params=SimpleNamespace(**{**params, name: value})))

    def test_worker_generation_timing_sums_all_turns_and_batches(self):
        manager, worker, batch, _ = setup()
        manager.config.profile_generation = True
        manager.performance_metrics = {}
        worker.report_lifecycle_timing = True
        output = manager.run_llm_loop(copy.deepcopy(batch), batch.batch['input_ids'])
        self.assertEqual(output.meta_info['timing']['generate_sequences'], 3)
        self.assertEqual(manager.performance_metrics['worker_generate_s'], 6)
        self.assertEqual(manager.performance_metrics['worker_generate_calls'], 3)
        worker.turn = 0
        manager.run_llm_loop(copy.deepcopy(batch), batch.batch['input_ids'])
        self.assertEqual(manager.performance_metrics['worker_generate_s'], 12)
        self.assertEqual(manager.performance_metrics['worker_generate_calls'], 6)


if __name__ == '__main__':
    unittest.main()
