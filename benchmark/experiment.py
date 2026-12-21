"""Data contracts and report adapters for the serving experiment."""

from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Literal

from benchmark_framework.benchmark import JsonValue, ResultTable
from benchmark_framework.experiment import Experiment

from benchmark.shared.config import ModelSettings
from benchmark.metrics import OverallMetrics, TimedResult
from benchmark.reporting import ServeResult, build_tables
from benchmark.html_report import render_benchmark_report
from scheduler.models import GeneralStats, InitStats, SchedulerConfig


@dataclass(frozen=True)
class SchedulerSettings:
    eos_token_ids: list[int]
    max_active_requests: int
    page_size: int
    token_budget: int
    dtype: str
    quantization: str | None
    full_graph_threshold: int
    piecewise_token_step: int
    n_slots: int
    n_pages: int
    kv_cache_capacity: int
    max_decode_batch_size: int
    min_token_bucket: int
    decode_batch_buckets: list[int]
    full_token_buckets: list[int]
    piecewise_token_buckets: list[int]

    @classmethod
    def from_config(cls, config: SchedulerConfig) -> "SchedulerSettings":
        values = asdict(config)
        del values["model_id"], values["model_revision"], values["max_new_tokens"]
        for name in ("eos_token_ids", "decode_batch_buckets", "full_token_buckets", "piecewise_token_buckets"):
            values[name] = list(values[name])
        return cls(**values)


@dataclass(frozen=True)
class VllmSettings:
    max_num_seqs: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float
    max_model_len: int
    quantization: str | None
    dtype: str
    tokenizer_revision: str | None


@dataclass(frozen=True)
class WorkloadSettings:
    kind: Literal["short", "long", "mixed"]
    n_requests: int
    prompt_seed: int
    workload_artifact: str
    warmup_requests: int
    warmup_artifact: str | None = None


@dataclass(frozen=True)
class ClientParameters:
    request_rate: float | Literal["inf"]
    arrival_policy: Literal["poisson", "all_at_once"]
    arrival_seed_base: int


@dataclass(frozen=True)
class EngineConfig:
    engine: Literal["ours", "ours-fp8", "vllm", "vllm-fp8"]
    max_new_tokens: int
    scheduler: SchedulerSettings | None = None
    vllm: VllmSettings | None = None


@dataclass(frozen=True)
class RunParameters:
    repeats: int
    repeat_in_separate_processes: bool
    effective_trim: float
    cache_state: Literal["cold", "reused", "unknown"]
    process_repeat: int | None = None


@dataclass(frozen=True)
class WorkerConfig:
    engine: str
    experiment_dir: str
    note: str
    model: str
    model_revision: str | None
    resolved_model_revision: str
    kinds: list[str]
    rates: list[float | Literal["inf"]]
    repeats: int
    warmup_requests: int
    trim: float
    n_requests: int
    seed: int
    max_new_tokens: int
    max_active_requests: int
    token_budget: int
    worker_repeat: int | None
    cache_state: Literal["cold", "reused", "unknown"]
    page_size: int | None = None
    piecewise_token_step: int | None = None
    full_graph_threshold: int | None = None
    vllm_gpu_memory_utilization: float | None = None
    vllm_max_model_len: int | None = None


@dataclass(frozen=True)
class ServingRunSettings:
    model: ModelSettings
    workload: WorkloadSettings
    client_parameters: ClientParameters
    engine_config: EngineConfig
    run_parameters: RunParameters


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


def open_serving_experiment(path: Path, *, title: str | None = None) -> Experiment:
    contracts = dict(
        settings_contract=ServingRunSettings,
        record_contract=ServingMeasurement,
        report_renderer=render_benchmark_report,
    )
    if title is not None and not path.exists():
        return Experiment.create(
            path,
            title=title,
            methodology="Compare serving settings. Each run contains repeats for one engine, workload, and arrival rate.",
            **contracts,
        )
    return Experiment.load(path, **contracts)


def serving_run_stats(
        run: GeneralStats | None
) -> dict[str, JsonValue] | None:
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


def serving_tables(
        measurements: dict[int, tuple[OverallMetrics, ServeResult]]
) -> list[ResultTable]:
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
