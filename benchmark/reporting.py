"""Serving result tables and benchmark provenance helpers."""

import dataclasses
import subprocess
from pathlib import Path

import torch

from benchmark.metrics import OverallMetrics, RequestMetrics, TimedResult
from scheduler.models import ComponentInitStats, InitStats, GeneralStats


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MIB = 2 ** 20

@dataclasses.dataclass
class ServeResult:
    output: list[TimedResult]
    init: InitStats
    run: GeneralStats | None = None


def git_state() -> dict[str, str | bool]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=RESULTS_DIR.parent,
            capture_output=True,
            text=True
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("-c", "core.autocrlf=true", "status", "--porcelain", "--untracked-files=no")),
    }


def environment(engine: str) -> dict[str, str | None]:
    env = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    if engine.startswith("vllm"):
        import vllm
        env["vllm"] = vllm.__version__
    return env


def latency_table(summary: OverallMetrics) -> dict:
    def milliseconds(metrics: RequestMetrics, name: str) -> float | None:
        value = getattr(metrics, name)
        return None if value is None else value * 1000

    return {
        "title": "Latency (ms)",
        "columns": ["metric", "mean", "p50", "p99", "max"],
        "rows": [
            [
                field.name,
                milliseconds(summary.means, field.name),
                milliseconds(summary.p50, field.name),
                milliseconds(summary.p99, field.name),
                milliseconds(summary.max, field.name),
            ]
            for field in dataclasses.fields(RequestMetrics)
        ],
    }


def throughput_table(summary: OverallMetrics) -> dict:
    return {
        "title": "Throughput",
        "columns": ["measured requests", "duration (s)", "requests/s", "tokens/s"],
        "rows": [[summary.n_measured, summary.duration, summary.req_per_s, summary.tok_per_s]],
    }


def reference_tables(summary: OverallMetrics, n_requests: int) -> list[dict]:
    match = summary.reference_match
    return [
        {
            "title": "Reference match",
            "columns": ["exact requests", "total requests", "mean match ratio"],
            "rows": [[match.n_exact, n_requests, match.mean_match_ratio]],
        },
        {
            "title": "First differing token of non-exact requests",
            "columns": ["token range start", "requests"],
            "rows": [[start, count] for start, count in match.first_diff_histogram.items()],
        },
    ]


def init_table(init: InitStats) -> dict:
    components = [
        (field.name, stats)
        for field in dataclasses.fields(InitStats)
        if isinstance(stats := getattr(init, field.name), ComponentInitStats)
    ]
    total = ["total", init.total_seconds, None, None, None, None]
    if components:
        total[-2] = max(stats.peak_memory_allocated for _, stats in components) / MIB
        total[-1] = max(stats.peak_memory_reserved for _, stats in components) / MIB
    rows = [total]
    if init.calibration_seconds is not None:
        rows.append(["calibration", init.calibration_seconds, None, None, None, None])
    rows.extend(
        [
            name, stats.seconds,
            stats.memory_allocated / MIB, stats.memory_reserved / MIB,
            stats.peak_memory_allocated / MIB, stats.peak_memory_reserved / MIB,
        ]
        for name, stats in components
    )

    return {
        "title": "Init",
        "columns": [
            "component", "seconds", "allocated after (MiB)", "reserved after (MiB)",
            "peak allocated (MiB)", "peak reserved (MiB)",
        ],
        "rows": rows,
    }


def run_tables(run: GeneralStats) -> list[dict]:
    executor = run.executor
    scheduler = run.scheduler
    steps = [
        *(["decode", str(bucket), count] for bucket, count in sorted(executor.decode_steps.items())),
        *(["full mixed", str(bucket), count] for bucket, count in sorted(executor.full_mixed_steps.items())),
        *(["piecewise mixed", str(bucket), count] for bucket, count in sorted(executor.piecewise_mixed_steps.items())),
    ]
    return [
        {
            "title": "Steps per backend bucket",
            "columns": ["backend", "bucket", "steps"],
            "rows": steps,
        },
        {
            "title": "Steps per real batch size",
            "columns": ["batch size", "steps"],
            "rows": [[size, count] for size, count in sorted(executor.batch_sizes.items())],
        },
        {
            "title": "Mixed steps by real token count",
            "columns": ["tokens", "steps"],
            "rows": sorted(executor.mixed_token_counts.items()),
        },
        {
            "title": "Scheduler counters",
            "columns": ["mixed tokens", "mixed bucket tokens", "preemptions", "recomputed tokens"],
            "rows": [[executor.tokens, executor.bucket_tokens, scheduler.preemptions, scheduler.recomputed_tokens]],
        },
    ]


def build_tables(summary: OverallMetrics, serve_result: ServeResult) -> list[dict]:
    tables = [
        throughput_table(summary),
        latency_table(summary),
        *reference_tables(summary, len(serve_result.output)),
        init_table(serve_result.init),
    ]
    if serve_result.run is not None:
        tables += run_tables(serve_result.run)
    return tables


def table_by_title(report: dict, title: str) -> dict:
    return next(table for table in report["tables"] if table["title"] == title)


def comparison_values(report: dict) -> dict[str, str]:
    measured, duration, req_per_s, tok_per_s = table_by_title(report, "Throughput")["rows"][0]
    n_exact, n_requests, match_ratio = table_by_title(report, "Reference match")["rows"][0]

    values = {
        "measured": str(measured),
        "duration (s)": f"{duration:.2f}",
        "requests/s": f"{req_per_s:.2f}",
        "tokens/s": f"{tok_per_s:.1f}",
    }
    for metric, mean, p50, p99, maximum in table_by_title(report, "Latency (ms)")["rows"]:
        for stat, value in (("mean", mean), ("p50", p50), ("p99", p99), ("max", maximum)):
            values[f"{metric} {stat}"] = "-" if value is None else f"{value:.2f}"

    values["exact"] = f"{n_exact}/{n_requests}"
    values["match ratio"] = f"{match_ratio:.3f}"
    return values
