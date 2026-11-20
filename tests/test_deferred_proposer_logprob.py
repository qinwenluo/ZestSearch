"""CPU regressions for deferred full-batch proposer scoring and trainer cache wiring."""
from __future__ import annotations

import ast
import io
from contextlib import nullcontext
from copy import deepcopy
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import uuid
import math

import numpy as np
from omegaconf import OmegaConf
import torch
from tensordict import TensorDict

from utils.multihop_proposer import DocumentPreprocessingCache, MultihopSharedCache

SOURCE = Path(__file__).resolve().parents[1] / 'trainer/ago_ray_trainer.py'


class Batch:
    def __init__(self, responses=None, ids=None, *, batch=None, non_tensor_batch=None, meta_info=None):
        if batch is None:
            responses = torch.as_tensor(responses).clone()
            batch = TensorDict({'responses': responses}, batch_size=[len(responses)])
        self.batch = batch
        self.non_tensor_batch = (non_tensor_batch if non_tensor_batch is not None else
            {'uid': np.array(ids or [f'uid{i}' for i in range(len(self.batch))], dtype=object)})
        self.meta_info = meta_info if meta_info is not None else {'temperature': .8}

    def __getitem__(self, indices):
        if isinstance(indices, (int, np.integer)):
            return SimpleNamespace(batch=self.batch[indices])
        return type(self)(
            batch=self.batch[indices].clone(),
            non_tensor_batch={key: value[indices].copy() for key,value in self.non_tensor_batch.items()},
            meta_info=deepcopy(self.meta_info),
        )

    @classmethod
    def concat(cls, batches):
        return cls(
            batch=TensorDict(
                {key: torch.cat([b.batch[key] for b in batches]) for key in batches[0].batch.keys()},
                batch_size=[sum(len(b.batch) for b in batches)],
            ),
            non_tensor_batch={key: np.concatenate([b.non_tensor_batch[key] for b in batches]) for key in batches[0].non_tensor_batch},
            meta_info=deepcopy(batches[0].meta_info),
        )


class SerializingBatch(Batch):
    """Use verl v0.5 DataProto's serialization hook with a real TensorDict.

    https://github.com/volcengine/verl/blob/v0.5.0/verl/protocol.py
    TensorDict 0.10 locks consolidate() results; deepcopy invokes this hook and
    consequently replaces the live batch with a locked TensorDict.
    """

    def __getstate__(self):
        self.serialization_calls = getattr(self, 'serialization_calls', 0) + 1
        self.batch = self.batch.contiguous().consolidate()
        buffer = io.BytesIO()
        torch.save(self.batch, buffer)
        return buffer.getvalue(), self.non_tensor_batch, self.meta_info

    def __setstate__(self, state):
        self.batch = torch.load(io.BytesIO(state[0]), weights_only=False, map_location='cpu')
        self.non_tensor_batch, self.meta_info = state[1:]


def load_code():
    tree = ast.parse(SOURCE.read_text())
    cache = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DeferredProposerLogProbs')
    trainer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'AgoRayPPOTrainer')
    fit = next(n for n in trainer.body if isinstance(n, ast.FunctionDef) and n.name == 'fit')
    methods = {'_zero_tensor_keys', '_mark_zero_loss_padding', '_pad_rows_zero_loss_to_divisor', '_get_multihop_round_cache', '_construct_qa_pairs_apo'}
    trainer.bases = []
    trainer.body = [n for n in trainer.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    bool_parser = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_config_bool')
    nested = [n for n in fit.body if isinstance(n, ast.FunctionDef) and n.name in {'prepare_proposer_log_probs', 'should_skip_proposer_update', 'update'}]
    # Execute the actual reward-dynamic decision block, including the existing
    # insufficient-groups and freeze/zero-reward branches, without importing Ray.
    decision = next(n for n in ast.walk(fit) if isinstance(n, ast.If)
                    and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name)
                    and n.test.left.id == 'proposer_batch'
                    and any(isinstance(x, ast.Name) and x.id == 'insufficient_generated_mixed_groups' for x in ast.walk(n)))
    wrapper = ast.parse('def decide_proposer():\n    pass').body[0]
    wrapper.body = [ast.Global(names=['proposer_batch', 'proposer_metrics']), decision]
    module = ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0), cache,trainer,bool_parser,*nested,wrapper],type_ignores=[])
    ns = dict(np=np,torch=torch,deepcopy=deepcopy,uuid=uuid,math=math,json=json,OmegaConf=OmegaConf,defaultdict=defaultdict,
              DataProto=Batch,DocumentPreprocessingCache=DocumentPreprocessingCache,MultihopSharedCache=MultihopSharedCache,
              get_spacy_ner_nlp=lambda name: SimpleNamespace(meta={'version':'1'},config={'ner':True},pipe_names=['ner']))
    exec(compile(ast.fix_missing_locations(module),str(SOURCE),'exec'),ns)
    return ns


class DeferredTests(unittest.TestCase):
    def setUp(self):
        self.ns = load_code()
        self.cache = self.ns['DeferredProposerLogProbs']()
        self.calls = []

    def score(self, batch, timing, metrics, role):
        self.calls.append(deepcopy(batch))
        # The score deliberately depends on full batch shape and row order,
        # detecting an accidental forward on only selected/padded update rows.
        r = batch.batch['responses'].float()
        value = r + r.shape[0] * 100 + r.shape[1] * 10 + torch.arange(len(r))[:, None]
        batch.batch['old_log_probs'] = value
        batch.batch['ref_log_prob'] = value / 2
        batch.meta_info['temperature'] = .65
        timing['old_log_prob'] = 2.0
        timing['ref'] = 1.0
        metrics['actor/entropy'] = float(r.mean())
        return batch,timing,metrics

    def test_skip_step_does_not_compute_or_emit_fake_entropy(self):
        batch = Batch([[1,2],[3,4]])
        self.ns.update(defer_proposer_logprob=True,deferred_proposer_logprobs=self.cache,recompute_old_log_probs=self.score)
        metrics = {}
        result,_,_ = self.ns['prepare_proposer_log_probs'](batch,{},metrics)
        self.assertIs(result,batch)
        self.assertEqual(self.calls,[])
        self.assertNotIn('actor/entropy',metrics)
        self.assertIsNone(self.cache.scores)

    def test_snapshot_does_not_serialize_or_lock_live_tensordict(self):
        self.ns['DataProto'] = SerializingBatch
        batch = SerializingBatch([[1,2],[3,4]])
        batch.non_tensor_batch['payload'] = np.array([{'tags':[1]}, {'tags':[2]}], dtype=object)
        batch.meta_info['nested'] = {'values': [1]}
        live_tensors = batch.batch
        self.cache.defer(batch)
        self.assertEqual(getattr(batch, 'serialization_calls', 0), 0)
        self.assertIs(batch.batch, live_tensors)
        self.assertFalse(batch.batch.is_locked)
        # This is the new-key write that failed on the cluster.
        batch.batch['rewards'] = torch.zeros_like(batch.batch['responses'], dtype=torch.float32)
        batch.batch['responses'][0,0] = 99
        batch.non_tensor_batch['payload'][0]['tags'].append(99)
        batch.meta_info['nested']['values'].append(99)
        snapshot = self.cache.batches[0]
        self.assertFalse(snapshot.batch.is_locked)
        self.assertNotIn('rewards', snapshot.batch)
        self.assertEqual(snapshot.batch['responses'][0,0].item(), 1)
        self.assertEqual(snapshot.non_tensor_batch['payload'][0]['tags'], [1])
        self.assertEqual(snapshot.meta_info['nested']['values'], [1])

    def test_real_apo_reward_assignment_after_deferred_snapshot(self):
        self.ns['DataProto'] = SerializingBatch
        batch = SerializingBatch([[1,2,0],[3,4,5]])
        batch.batch['prompts'] = torch.tensor([[10,11],[12,13]])
        batch.batch['attention_mask'] = torch.tensor([[1,1,1,1,0],[1,1,1,1,1]])
        batch.non_tensor_batch['target_answers'] = np.array(['Paris','France'], dtype=object)
        self.cache.defer(batch)
        trainer = self.ns['AgoRayPPOTrainer']()
        trainer.proposer_tokenizer = SimpleNamespace(batch_decode=lambda *a,**k: ['bad question','bad question'])
        trainer._validate_generated_question = lambda **k: (False, '', 'format', 0, 0)
        trainer.apo_format_penalty = -.5
        result, solver_batch, _ = trainer._construct_qa_pairs_apo(batch, {}, allow_fallback=False)
        self.assertIs(result, batch)
        self.assertIsNone(solver_batch)
        torch.testing.assert_close(batch.batch['rewards'], torch.tensor([[0,-.5,0],[0,0,-.5]]))
        self.assertEqual(batch.non_tensor_batch['valid_length_list'].tolist(), [2,3])

    def test_original_batches_preserved_through_reorder_filter_and_right_padding(self):
        first = Batch([[1,2],[3,4]], ids=['same','same'])
        second = Batch([[5,6,7]])
        self.cache.defer(first)
        self.cache.defer(second)
        # Model-input mutations after registration cannot alter the original
        # scoring batches (e.g. padding/concatenation or zero-loss donor masks).
        first.batch['responses'][0,0] = 999
        final = Batch([[5,6,7],[3,4,0],[3,4,0]])
        final.meta_info['global_token_num'] = [3,2,2]
        final.non_tensor_batch[self.cache.row_key] = np.array([2,1,1])
        timing,metrics = {},{}
        self.cache.materialize(final,self.score,timing,metrics)
        self.assertEqual([tuple(c.batch['responses'].shape) for c in self.calls],[(2,2),(1,3)])
        self.assertEqual(self.calls[0].batch['responses'][0,0].item(),1)
        expected = torch.tensor([[135,136,137],[224,225,0],[224,225,0]],dtype=torch.float32)
        torch.testing.assert_close(final.batch['old_log_probs'],expected,rtol=0,atol=0)
        torch.testing.assert_close(final.batch['ref_log_prob'],expected/2,rtol=0,atol=0)
        self.assertEqual(metrics['actor/entropy'],6)
        self.assertEqual(final.meta_info['temperature'],.65)
        self.assertEqual(final.meta_info['global_token_num'],[3,2,2])
        self.assertEqual(timing,{'old_log_prob':4.0,'ref':2.0})
        # Repeated access (e.g. optimizer epochs) reuses behavior-policy scores.
        self.cache.materialize(final,self.score,timing,metrics)
        self.assertEqual(len(self.calls),2)
        with self.assertRaises(RuntimeError):
            self.cache.defer(second)

    def test_real_zero_loss_padding_preserves_source_mapping(self):
        trainer = self.ns['AgoRayPPOTrainer']()
        batch = Batch([[1,2],[3,4],[5,6]])
        batch.batch['response_mask'] = torch.ones(3,2)
        batch.batch['rewards'] = torch.ones(3,2)
        self.cache.defer(batch)
        padded,count = trainer._pad_rows_zero_loss_to_divisor(batch,4)
        self.assertEqual(count,1)
        self.assertEqual(padded.non_tensor_batch[self.cache.row_key].tolist(),[0,1,2,0])
        self.assertEqual(padded.batch['response_mask'][-1].sum(),0)
        self.cache.materialize(padded,self.score,{}, {})
        self.assertEqual(len(self.calls[0].batch),3)
        torch.testing.assert_close(padded.batch['old_log_probs'][0],padded.batch['old_log_probs'][-1])
        self.assertEqual(padded.batch['response_mask'][-1].sum(),0)

    def test_missing_source_id_fails_instead_of_silent_misalignment(self):
        batch = Batch([[1,2]])
        self.cache.defer(batch)
        batch.non_tensor_batch[self.cache.row_key][0] = 99
        with self.assertRaisesRegex(RuntimeError,'Unknown deferred'):
            self.cache.materialize(batch,self.score,{}, {})

    def test_actual_update_receives_original_scores_and_worker_temperature(self):
        batch = Batch([[1,2],[3,4]])
        batch.batch['rewards'] = torch.ones(2,2)
        self.cache.defer(batch)
        final = batch[[1,0]]
        trainer = self.ns['AgoRayPPOTrainer']()
        trainer.global_steps = 1
        trainer.config = OmegaConf.create({
            'trainer': {'critic_warmup': 0},
            'proposer_algorithm': {'adv_estimator':'grpo','gamma':1,'lam':1},
        })
        trainer.use_critic_for_proposer = trainer.use_critic_for_solver = False
        trainer.apo_compat_enabled = False
        trainer._record_proposer_update_advantage_composition_metrics = Mock()
        trainer.resource_pool_manager = SimpleNamespace(get_n_gpus=lambda: 1)
        received = []

        def actor_update(data):
            received.append(deepcopy(data))
            return SimpleNamespace(meta_info={'metrics':{}})

        trainer.actor_rollout_wg = [SimpleNamespace(update_actor=actor_update)]
        cfg = OmegaConf.create({'rollout':{'n':1,'multi_turn':{'enable':False}}})
        self.ns.update(
            self=trainer, defer_proposer_logprob=True, deferred_proposer_logprobs=self.cache,
            recompute_old_log_probs=self.score, get_index_and_cfg=lambda role: (True,0,cfg),
            marked_timer=lambda *a,**k: nullcontext(), compute_advantage=lambda data,**k: data,
            reduce_metrics=lambda value: value, compute_timing_metrics=lambda **k: {},
            compute_throughout_metrics=lambda **k: {},
        )
        metrics,_ = self.ns['update'](final,{}, {},role='proposer')
        self.assertEqual(metrics['schedule/actor_update_ran'],1)
        self.assertEqual(len(self.calls),1)
        torch.testing.assert_close(received[0].batch['old_log_probs'],torch.tensor([[224,225],[221,222.]]))
        self.assertEqual(received[0].meta_info['temperature'],.65)

    def test_actual_update_decisions_skip_scoring_when_frozen_or_insufficient(self):
        for frozen,insufficient in ((True,False),(False,True)):
            cache = self.ns['DeferredProposerLogProbs']()
            batch = Batch([[1,2],[3,4]])
            batch.batch['rewards'] = torch.ones(2,2)
            cache.defer(batch)
            trainer = self.ns['AgoRayPPOTrainer']()
            trainer.apo_compat_enabled = True
            trainer.global_steps = 1
            trainer.apo_schedule_freeze_proposer_steps = 10 if frozen else 0
            trainer._row_reward_values = lambda b: np.ones(len(b.batch))
            trainer._record_reward_tensor_metrics = Mock()
            trainer._record_proposer_update_composition_metrics = Mock()
            update = Mock(side_effect=AssertionError('skipped update executed'))
            self.ns.update(self=trainer,proposer_batch=batch,proposer_metrics={},
                           insufficient_generated_mixed_groups=insufficient,update=update)
            self.ns['decide_proposer']()
            self.assertIsNone(cache.scores)
            update.assert_not_called()


class DocumentIntegrationTests(unittest.TestCase):
    def test_round_local_retrieval_and_cross_step_document_cache(self):
        ns = load_code()
        trainer = ns['AgoRayPPOTrainer']()
        trainer.config = OmegaConf.create({'training_performance':{'document_cache':{'enable':True,'max_documents':2,'max_sentences':3}}})
        first = trainer._get_multihop_round_cache(True,'model',True)
        first.document_sentences['document-key'] = ('sentence',)
        first.raw_retrieval_by_query[('query',3)] = ['retrieved']
        second = trainer._get_multihop_round_cache(True,'model',True)
        self.assertEqual(second.document_sentences.get('document-key'),('sentence',))
        self.assertEqual(second.raw_retrieval_by_query,{})
        trainer.proposer_spacy_version = 'new-version'
        third = trainer._get_multihop_round_cache(True,'model',True)
        self.assertIsNone(third.document_sentences.get('document-key'))
        trainer.config.training_performance.document_cache.enable = False
        disabled = trainer._get_multihop_round_cache(True,'model',True)
        self.assertIsInstance(disabled,MultihopSharedCache)
        self.assertIsNone(trainer._get_multihop_round_cache(False,'model',True))


if __name__ == '__main__':
    unittest.main()
