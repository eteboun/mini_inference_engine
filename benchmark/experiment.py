"""Data contracts and report adapters for the serving experiment."""

from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from benchmark_framework.benchmark import BenchmarkConfig, JsonValue, ResultTable
from benchmark_framework.experiment import Experiment

from benchmark.metrics import OverallMetrics, TimedResult
from benchmark.reporting import ServeResult, build_tables
from feature_bench.html_report import render_report
from scheduler.models import GeneralStats, InitStats


@dataclass(frozen=True)
class ServingSettings:
    engine: str
    kind: str
    rate: float | str
    model: str
    n_requests: int
    repeats: int
    warmup_requests: int
    max_new_tokens: int
    n_slots: int
    page_size: int
    token_budget: int
    seed: int
    trim: float
    quantization: str | None
    vllm_gpu_memory_utilization: float | None
    vllm_max_model_len: int | None


@dataclass(frozen=True, kw_only=True)
class ServingConfig(BenchmarkConfig):
    settings: ServingSettings


@dataclass
class ServingMeasurement:
    repeat: int
    arrival_seed: int
    n_short: int
    n_long: int
    mean_prompt_tokens: float
    metrics: dict[str, JsonValue]
    init: InitStats
    run_stats: dict[str, JsonValue] | None
    requests: list[TimedResult]


@dataclass
class ServingResult:
    tables: list[ResultTable] = field(default_factory=list)
    records: list[ServingMeasurement] = field(default_factory=list)


def render_serving_report(config: dict, result: dict) -> str:
    return render_report({
        "title": config["short_title"],
        "benchmark": config["benchmark"],
        "timestamp": config["timestamp"],
        "git": config["git"],
        "env": config["environment"],
        "settings": {"note": config["note"], **config["settings"]},
        "tables": result["tables"],
    })


def open_serving_experiment(path: Path, *, title: str | None = None) -> Experiment:
    contracts = dict(
        config_contract=ServingConfig,
        result_contract=ServingResult,
        report_renderer=render_serving_report,
    )
    if title is not None and not path.exists():
        return Experiment.create(
            path,
            title=title,
            methodology="Compare serving settings. Each run contains repeats for one engine, workload, and arrival rate.",
            **contracts,
        )
    return Experiment.load(path, **contracts)


def serving_run_stats(run: GeneralStats | None) -> dict[str, JsonValue] | None:
    if run is None:
        return None

    executor = run.executor
    return {
        "executor": {
            "mixed_token_counts": {str(key): count for key, count in executor.mixed_token_counts.items()},
            "batch_sizes": {str(key): count for key, count in executor.batch_sizes.items()},
            "decode_steps": {str(key): count for key, count in executor.decode_steps.items()},
            "full_mixed_steps": [[batch, tokens, count] for (batch, tokens), count in executor.full_mixed_steps.items()],
            "piecewise_mixed_steps": {str(key): count for key, count in executor.piecewise_mixed_steps.items()},
            "tokens": executor.tokens,
            "bucket_tokens": executor.bucket_tokens,
        },
        "scheduler": {
            "preemptions": run.scheduler.preemptions,
            "recomputed_tokens": run.scheduler.recomputed_tokens,
        },
    }


def serving_tables(measurements: dict[int, tuple[OverallMetrics, ServeResult]]) -> list[ResultTable]:
    ordered = sorted(measurements.items())
    summary = ResultTable(
        "Results by repeat",
        ["Repeat", "Tokens/s", "Mean engine TTFT (ms)", "Mean send lag (ms)"],
        [[repeat, metrics.tok_per_s, metrics.means.ttft_engine * 1000, metrics.means.send_lag * 1000]
         for repeat, (metrics, _) in ordered],
    )
    return [summary, *(
        ResultTable(f"Repeat {repeat}: {table['title']}", table["columns"], table["rows"])
        for repeat, (metrics, result) in ordered for table in build_tables(metrics, result)
    )]


def write_experiment_report(experiment: Experiment) -> Path:
    return experiment.write_report(metrics={
        "Median tokens/s": lambda result: median(row["metrics"]["tok_per_s"] for row in result["records"]),
        "Median mean engine TTFT (ms)": lambda result: median(
            row["metrics"]["means"]["ttft_engine"] * 1000 for row in result["records"]
        ),
        "Median mean send lag (ms)": lambda result: median(
            row["metrics"]["means"]["send_lag"] * 1000 for row in result["records"]
        ),
    })
