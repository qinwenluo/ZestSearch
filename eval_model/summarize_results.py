import math
import re
import sys
from pathlib import Path


def write_summary(
    run_log, result_file, model_name, model_path, status, exit_code,
    val_file, final_run_log, final_test_log_dir,
):
    """Write one row with scores, search totals, timings and log locations."""
    text = Path(run_log).read_text(errors="replace")

    score_names = [
        "nq",
        "triviaqa",
        "popqa",
        "hotpotqa",
        "2wikimultihopqa",
        "musique",
        "bamboogle",
    ]

    metrics = {}
    search_metrics = {}
    performance_names = [
        "val_wall_timing_s", "val_worker_init_timing_s", "val_score_timing_s", "val_search_timing_s", "val_step_timing_s",
        "val_samples_per_s", "val_num_samples", "val_num_batches",
        "val_search_cache_hits", "val_search_cache_misses",
        "val_weight_sync_count", "val_weight_sync_skipped", "val_engine_session_reuse",
        "val_rollout_rpc_s", "val_prompt_prepare_s", "val_response_postprocess_s",
        "val_environment_s", "val_observation_s", "val_state_update_s",
        "val_rollout_calls", "val_rollout_active_requests", "val_rollout_padding_requests",
        "val_gpu_count", "val_tensor_parallel_size", "val_rollout_replicas", "val_batch_size",
        "val_worker_generate_s", "val_worker_generate_calls",
        "val_decoded_response_chars", "val_search_tail_chars", "val_search_tail_responses",
        "val_enforce_eager", "val_stop_at_search",
    ]
    performance_metrics = {}
    step_lines = [line for line in text.splitlines() if "step:0 - val/test_score/" in line]
    if step_lines:
        line = step_lines[-1]
        for name, value in re.findall(r"val/test_score/([^:\s]+):\s*(?:np\.float64\()?([-+0-9.eE]+)", line):
            metrics[name] = float(value)
        for metric_name, source, value in re.findall(
            r"val/(search_nums_total|search_nums_mean|search_rate|raw_correctness|protocol_valid_correctness|invalid_information_rate)/([^:\s]+):\s*(?:np\.float64\()?([-+0-9.eE]+)",
            line,
        ):
            search_metrics[(metric_name, source)] = float(value)
        timing = re.search(r"val_gen_timing_s:([-+0-9.eE]+)", line)
        val_gen_timing_s = float(timing.group(1)) if timing else ""
        for name in performance_names:
            match = re.search(r"(?:^|\s)" + re.escape(name) + r":\s*([-+0-9.eE]+)", line)
            if match:
                performance_metrics[name] = float(match.group(1))
    else:
        val_gen_timing_s = ""

    counts = {}
    try:
        import pandas as pd

        df = pd.read_parquet(val_file, columns=["data_source"])
        counts = df["data_source"].value_counts().to_dict()
    except Exception:
        counts = {}

    # A clean process exit without usable scores must not become a successful row.
    missing_sources = set(counts) - set(metrics)
    invalid_metrics = not metrics or missing_sources or not all(math.isfinite(v) for v in metrics.values())
    if invalid_metrics:
        status = "failed"
        exit_code = exit_code if int(exit_code) else "2"
    # Keep extra dataset sources instead of silently excluding them from averages.
    score_names.extend(sorted(set(metrics) - set(score_names)))

    macro_scores = [metrics[name] for name in score_names if name in metrics]
    macro_avg = sum(macro_scores) / len(macro_scores) if macro_scores else ""

    weighted_terms = [
        (metrics[name], int(counts[name]))
        for name in score_names
        if name in metrics and name in counts
    ]
    if weighted_terms:
        total = sum(count for _, count in weighted_terms)
        weighted_avg = sum(score * count for score, count in weighted_terms) / total
    else:
        weighted_avg = ""

    search_metric_names = ["search_nums_total", "search_nums_mean", "search_rate", "raw_correctness", "protocol_valid_correctness", "invalid_information_rate"]
    search_sources = [
        source
        for source in ["all", *score_names]
        if any((metric_name, source) in search_metrics for metric_name in search_metric_names)
    ]
    extra_search_sources = sorted(
        {
            source
            for _, source in search_metrics
            if source not in set(search_sources)
        }
    )
    search_sources.extend(extra_search_sources)
    search_columns = [
        f"{metric_name}_{source.replace('/', '_')}"
        for source in search_sources
        for metric_name in search_metric_names
    ]

    columns = [
        "model_name",
        "status",
        "exit_code",
        "model_path",
        "weighted_avg",
        "macro_avg",
        *score_names,
        *search_columns,
        "val_gen_timing_s",
        *performance_names,
        "log_file",
        "test_log_dir",
    ]

    row = {
        "model_name": model_name,
        "status": status,
        "exit_code": exit_code,
        "model_path": model_path,
        "weighted_avg": weighted_avg,
        "macro_avg": macro_avg,
        "val_gen_timing_s": val_gen_timing_s,
        "log_file": final_run_log,
        "test_log_dir": final_test_log_dir,
    }
    row.update(metrics)
    row.update(performance_metrics)
    for source in search_sources:
        for metric_name in search_metric_names:
            row[f"{metric_name}_{source.replace('/', '_')}"] = search_metrics.get((metric_name, source), "")

    def fmt(value):
        if value == "":
            return ""
        if isinstance(value, float):
            return f"{value:.12g}"
        return str(value).replace("\t", " ")

    Path(result_file).write_text(
        "\t".join(columns) + "\n" + "\t".join(fmt(row.get(col, "")) for col in columns) + "\n"
    )

    if invalid_metrics:
        print(f"error: unusable or incomplete scores; missing sources: {sorted(missing_sources)}", file=sys.stderr)
        return 2
    elif not search_metrics:
        print("warning: no val/search_nums metrics found in log", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(write_summary(*sys.argv[1:]))
