"""Reproducible CPU-only evaluation microbenchmarks (no model inference).

Use --tokenizer for a local Hugging Face tokenizer; otherwise use a small BPE
fixture. The JSON distinguishes cold and repeated-input cache measurements.
"""
import argparse
import contextlib
import hashlib
import io
import json
import platform
from pathlib import Path
import statistics
import sys
import time

import torch
from transformers import AutoTokenizer
from test_eval_model_preprocessing import TensorHelper, TensorConfig, observation_manager, tokenizer_fixture


def median_ms(fn, count):
    times = []
    for _ in range(count):
        started = time.perf_counter()
        fn()
        times.append((time.perf_counter() - started) * 1000)
    return statistics.median(times)


def run(args):
    torch.set_num_threads(args.threads)
    tokenizer = (AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
                 if args.tokenizer else tokenizer_fixture())
    # Text-only Qwen base tokenizers may omit a padding token.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    result = {
        'scope': 'CPU microbenchmark; synthetic observations; no GPU, Ray or model generation',
        'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
        'threads': args.threads, 'iterations': args.iterations,
        'tokenizer': str(args.tokenizer) if args.tokenizer else 'locally-trained byte-level BPE fixture',
        'padding': [], 'observations': [],
    }
    if args.tokenizer:
        result['tokenizer_sha256'] = hashlib.sha256((Path(args.tokenizer) / 'tokenizer.json').read_bytes()).hexdigest()
    root = Path(__file__).resolve().parents[1]
    result['source_sha256'] = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                              for name in ['llm_agent/generation.py', 'llm_agent/tensor_helper.py']}
    generator = torch.Generator().manual_seed(17)
    legacy = TensorHelper(TensorConfig(0, 4096, 800, 2048, fast_padding=False))
    fast = TensorHelper(TensorConfig(0, 4096, 800, 2048, fast_padding=True))
    for rows, width in [(128, 4096), (128, 5900), (512, 5900)]:
        ids = torch.randint(1, 1000, (rows, width), generator=generator)
        ids[torch.rand((rows, width), generator=generator) < 0.3] = 0
        before = legacy.convert_pad_structure(ids)
        after = fast.convert_pad_structure(ids)
        assert all(torch.equal(a, b) for a, b in zip(before, after))
        for _ in range(5):
            legacy.convert_pad_structure(ids)
            fast.convert_pad_structure(ids)
        old_ms = median_ms(lambda: legacy.convert_pad_structure(ids), args.iterations * 5)
        new_ms = median_ms(lambda: fast.convert_pad_structure(ids), args.iterations * 5)
        result['padding'].append({'shape': [rows, width], 'legacy_ms': old_ms, 'optimized_ms': new_ms,
                                  'speedup': old_ms / new_ms, 'exact_match': True})
    evidence = ('Paris is the capital of France. The museum opened in 1986 beside the river. '
                'The document provides evidence for the question. ') * 75
    observations = [f'\n\n<information>Doc 1(Title: Document {i}) {evidence}</information>\n\n'
                    for i in range(128)]
    workloads = {
        '128_unique_search_results': observations,
        '32_active_searches_96_empty': observations[:32] + [''] * 96,
        '16_unique_results_repeated_4x_64_empty': observations[:16] * 4 + [''] * 64,
    }
    for name, rows in workloads.items():
        legacy = observation_manager(tokenizer, 0, budget=800)
        fast = observation_manager(tokenizer, 1024, budget=800)
        def cold():
            fast._observation_cache.clear()
            return fast._process_next_obs(rows)
        # Silence the existing length warning equally in both paths.
        with contextlib.redirect_stdout(io.StringIO()):
            expected = legacy._process_next_obs(rows)
            assert torch.equal(expected, cold())
            assert torch.equal(expected, fast._process_next_obs(rows))
            old_ms = median_ms(lambda: legacy._process_next_obs(rows), args.iterations)
            cold_ms = median_ms(cold, args.iterations)
            warm_ms = median_ms(lambda: fast._process_next_obs(rows), args.iterations)
        result['observations'].append({
            'workload': name, 'rows': len(rows), 'unique_observations': len(set(rows)),
            'legacy_ms': old_ms, 'optimized_cold_ms': cold_ms, 'optimized_warm_ms': warm_ms,
            'cold_speedup': old_ms / cold_ms, 'warm_speedup': old_ms / warm_ms,
            'exact_match': True,
        })
    batch, prompt, response = 128, 4096, 1024
    full_bytes = batch * (prompt + response + 3 * (prompt + response)) * 8
    response_bytes = batch * response * 8
    result['tensor_payload_example'] = {
        'scope': 'sum of tensor element bytes; not measured network traffic',
        'batch': batch, 'prompt_length': prompt, 'response_length': response,
        'legacy_bytes': full_bytes, 'response_only_bytes': response_bytes,
        'reduction_fraction': 1 - response_bytes / full_bytes,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--iterations', type=int, default=5)
    args = parser.parse_args()
    if args.threads < 1 or args.iterations < 1:
        parser.error('threads and iterations must be positive')
    run(args)
