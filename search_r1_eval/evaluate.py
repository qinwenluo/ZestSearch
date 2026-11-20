#!/usr/bin/env python3
"""Standalone Search-R1 evaluation with an offline vLLM model and HTTP search."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback

if __package__:
    from .core import EvalConfig, HTTPRetriever, UPSTREAM_COMMIT, load_examples, run_batch, summarize
else:
    from core import EvalConfig, HTTPRetriever, UPSTREAM_COMMIT, load_examples, run_batch, summarize


class VLLMBackend:
    def __init__(self, args, config):
        from vllm import LLM, SamplingParams
        kwargs = {
            "model": args.model, "tokenizer": args.tokenizer or args.model,
            "tensor_parallel_size": args.tensor_parallel_size,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "dtype": args.dtype, "trust_remote_code": args.trust_remote_code,
            "seed": args.seed, "enforce_eager": args.enforce_eager,
            "max_model_len": config.max_prompt_length + config.max_response_length,
            # Avoid silently inheriting model-specific temperature/top_p limits.
            "generation_config": "vllm",
        }
        self.engine = LLM(**kwargs)
        self.params = SamplingParams(
            n=1, temperature=args.temperature, top_p=args.top_p if args.temperature > 0 else 1.0, top_k=-1,
            min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0,
            repetition_penalty=1.0, max_tokens=config.max_response_length,
            ignore_eos=False,
        )

    def generate(self, prompts):
        # Token IDs preserve the uninterrupted Search-R1 assistant trajectory.
        # No per-turn chat templating or additional search/answer stop strings.
        outputs = self.engine.generate(
            [{"prompt_token_ids": ids} for ids in prompts],
            sampling_params=self.params, use_tqdm=False,
        )
        if any(len(output.outputs) != 1 for output in outputs):
            raise ValueError("Expected exactly one completion per prompt")
        return [{"token_ids": list(output.outputs[0].token_ids),
                 "finish_reason": output.outputs[0].finish_reason} for output in outputs]


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", required=True, help="Merged Hugging Face model directory or model ID")
    p.add_argument("--tokenizer", help="Defaults to exactly the model path; no base/instruct guessing")
    p.add_argument("--data", nargs="+", required=True, help="Parquet/JSONL/JSON files, in evaluation order")
    p.add_argument("--retriever-url", default="http://127.0.0.1:28711/retrieve")
    p.add_argument("--retriever-label", default="", help="Optional corpus/index/model provenance label")
    p.add_argument("--output-dir", help="New directory; existing directories are never overwritten")
    p.add_argument("--prompt-mode", choices=["search-r1", "dataset"], default="search-r1")
    p.add_argument("--data-sources", nargs="+", help="Optional exact data_source filter")
    p.add_argument("--limit", type=int, help="Evaluate the first N selected records (smoke tests)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--drop-last", action="store_true", help="Reproduce upstream DataLoader's dropped partial batch")
    p.add_argument("--temperature", type=float, default=1.0, help="Upstream search path samples; use 0 for explicit greedy evaluation")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-turns", type=int, default=4, help="Search-enabled turns; one final generation is added")
    p.add_argument("--max-prompt-length", type=int, default=4096, help="Both rolling history limit and legacy scored-response prefix limit")
    p.add_argument("--max-start-length", type=int, default=2048, help="Initial prompt suffix used by the scorer")
    p.add_argument("--max-response-length", type=int, default=500)
    p.add_argument("--max-obs-length", type=int, default=500)
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    p.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True,
                   help="Disable CUDA graphs, matching the upstream default; --no-enforce-eager enables them")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--search-timeout", type=float, default=30.0)
    p.add_argument("--search-retries", type=int, default=2)
    p.add_argument("--dry-run", action="store_true", help="Validate data/config only; no model/tokenizer download, GPU, or HTTP calls")
    return p


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    # Atomic manifest/metrics replacement inside this run's newly created folder.
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(args):
    for key in ["batch_size", "tensor_parallel_size"]:
        if getattr(args, key) < 1:
            raise ValueError(f"{key} must be positive")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if not 0 < args.top_p <= 1 or args.temperature < 0:
        raise ValueError("Require temperature >= 0 and 0 < top_p <= 1")
    if not 0 < args.gpu_memory_utilization < 1:
        raise ValueError("gpu_memory_utilization must be between 0 and 1")
    if args.search_timeout <= 0 or args.search_retries < 0:
        raise ValueError("Search timeout must be positive and retries nonnegative")
    config = EvalConfig(**{name: getattr(args, name) for name in EvalConfig.__dataclass_fields__})
    examples = load_examples(args.data, args.prompt_mode)
    loaded_count = len(examples)
    if args.data_sources:
        available = {example.data_source for example in examples}
        missing = set(args.data_sources) - available
        if missing:
            raise ValueError(f"Unknown data_sources: {sorted(missing)}; available: {sorted(available)}")
        examples = [e for e in examples if e.data_source in args.data_sources]
    if args.limit is not None:
        examples = examples[:args.limit]
    selected_count = len(examples)
    dropped = []
    if args.drop_last:
        keep = (len(examples) // args.batch_size) * args.batch_size
        examples, dropped = examples[:keep], examples[keep:]
    if not examples:
        raise ValueError("No samples remain. With --drop-last the selected set must contain at least batch-size records.")
    versions = {}
    for package in ["vllm", "torch", "transformers", "pyarrow", "requests"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    manifest = {
        "upstream_repo": "https://github.com/PeterGriffinJin/Search-R1",
        "upstream_commit": UPSTREAM_COMMIT, "status": "prepared",
        "args": vars(args), "generation": asdict(config), "python": sys.version,
        "versions": versions, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "data_files": [{"path": str(Path(p).expanduser().resolve()),
                        "sha256": sha256_file(Path(p).expanduser())} for p in args.data],
        "loaded_count": loaded_count, "selected_count": selected_count,
        "evaluated_count": len(examples), "dropped_count": len(dropped),
        "dropped_sample_ids": [e.sample_id for e in dropped],
        "counts_by_data_source": dict(Counter(e.data_source for e in examples)),
        "selected_sample_ids_sha256": hashlib.sha256("\n".join(e.sample_id for e in examples).encode()).hexdigest(),
        "sampling": {"temperature": args.temperature, "top_p": args.top_p if args.temperature > 0 else 1.0,
                     "top_k": -1, "n": 1, "seed": args.seed},
        "implementation": "standalone vLLM; source-aligned Search-R1 semantics, not bitwise legacy verl reproduction",
    }
    return config, examples, manifest


def load_tokenizer(args):
    from transformers import AutoTokenizer
    name = args.tokenizer or args.model
    kwargs = {"trust_remote_code": args.trust_remote_code}
    if "gemma-2-2b-it" in name:
        kwargs.update(eos_token="<end_of_turn>", eos_token_id=107)
    tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id")
    return tokenizer


def run(args, *, backend_factory=VLLMBackend, tokenizer_factory=load_tokenizer,
        retriever_factory=HTTPRetriever):
    config, examples, manifest = prepare(args)
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return manifest
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        name = Path(args.model.rstrip("/")).name
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output_dir = Path(__file__).resolve().parent / "outputs" / f"{name}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest.update(status="running", started_at=datetime.now(timezone.utc).isoformat(), output_dir=str(output_dir))
    package_dir = Path(__file__).resolve().parent
    manifest["implementation_sha256"] = {
        name: sha256_file(package_dir / name)
        for name in ["core.py", "evaluate.py", "vendor/qa_em.py", "UPSTREAM.json"]
    }
    write_json(output_dir / "manifest.json", manifest)
    retriever = None
    summaries = []
    try:
        retriever = retriever_factory(args.retriever_url, config.topk, args.search_timeout, args.search_retries)
        # Fail before loading a large model when the retrieval service is unavailable.
        retriever.search(["Search-R1 evaluation health check"])
        tokenizer = tokenizer_factory(args)
        manifest["tokenizer"] = {
            "path": args.tokenizer or args.model,
            "class": type(tokenizer).__name__,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "chat_template_sha256": hashlib.sha256(json.dumps(tokenizer.chat_template, sort_keys=True).encode()).hexdigest(),
        }
        write_json(output_dir / "manifest.json", manifest)
        backend = backend_factory(args, config)
        with (output_dir / "predictions.jsonl").open("x", encoding="utf-8") as handle:
            for start in range(0, len(examples), args.batch_size):
                records = run_batch(examples[start:start + args.batch_size], tokenizer, backend, retriever, config)
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    summaries.append({key: record[key] for key in (
                        "data_source", "score", "full_trace_score", "search_count",
                        "trajectory_truncated", "correct_answer_lost_to_truncation",
                        "self_generated_information", "prompt_has_answer_example", "generated_answer_present", "stop_reason",
                    )})
                handle.flush()
                done = len(summaries)
                score = sum(r["score"] for r in summaries) / done
                print(f"[{done}/{len(examples)}] Search-R1 EM: {score:.4f} ({score * 100:.2f}%)", flush=True)
        metrics = summarize(summaries)
        metrics.update(upstream_commit=UPSTREAM_COMMIT, dropped_count=manifest["dropped_count"])
        write_json(output_dir / "metrics.json", metrics)
        manifest.update(status="completed", completed_count=len(summaries), finished_at=datetime.now(timezone.utc).isoformat())
        write_json(output_dir / "manifest.json", manifest)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"Results: {output_dir}")
        return metrics
    except BaseException as error:
        manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        completed_count=len(summaries), error=f"{type(error).__name__}: {error}")
        write_json(output_dir / "manifest.json", manifest)
        raise
    finally:
        if retriever is not None:
            retriever.close()


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        run(args)
    except KeyboardInterrupt:
        return 130
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
