import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
from benchmark_framework.benchmark import (BenchmarkConfig, BenchmarkResult,
                                           BenchmarkRun, ResultTable)
from benchmark_framework.experiment import Experiment

from benchmark.shared.compile_cache import isolated_compile_cache
from benchmark.shared.invocation import save_invocation
from benchmark.html_report import render_benchmark_report
from benchmark.shared.config import (
    EnvironmentMetadata,
    GitMetadata,
    ModelSettings,
    environment,
    git_state,
    resolve_model_settings
)
from common import MODEL_ID
from feature_bench.common import PAGE_SIZE, assign_pages, build_kv
from model_loader import build_model
from scheduler.graph_backend import PiecewiseGraphBackend
from scheduler.mixed_module import FullMixedModule, MixedModule
from scheduler.models import ComponentInitStats
from scheduler.setup_measurement import measure_setup_stage


RESULTS_DIR = Path(__file__).resolve().parent / "results"
WARMUP_REPLAYS = 5
MIB = 2 ** 20


@dataclass(frozen=True)
class StepTimeReplaySettings:
    token_count: int
    batch_size: int
    iters: int
    repeats: int
    warmup_replays: int


@dataclass(frozen=True)
class StepTimeSetupSettings:
    dtype: str
    context: int
    full_bucket: int
    piecewise_bucket: int
    captured_batch_sizes: list[int]
    n_slots: int
    pages_per_slot: int
    cache_state: str


@dataclass(frozen=True)
class StepTimeSettings:
    model: ModelSettings
    replay: StepTimeReplaySettings
    setup: StepTimeSetupSettings


@dataclass(frozen=True)
class StepTimeMeasurement:
    full_ms: float
    full_sd: float
    piecewise_ms: float
    piecewise_sd: float
    setup_stages: list[dict[str, str | int | float]]
    cuda_setup_peak: dict[str, int]
    graph_init_total_s: float


def timed(
        module: MixedModule,
        prompts: list[list[int]],
        slot_ids: list[int],
        iters: int,
        repeats: int
) -> tuple[float, float]:
    with torch.inference_mode():
        module.upload(prompts, slot_ids)
        for _ in range(WARMUP_REPLAYS):
            module.replay()
        torch.cuda.synchronize()

        samples = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                module.replay()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end) / iters)

    return statistics.median(samples), statistics.pstdev(samples)


def setup_record(
        stage: str,
        stats: ComponentInitStats
) -> dict[str, str | int | float]:
    return {
        "stage": stage,
        "seconds": stats.seconds,
        "start_allocated_bytes": stats.start_memory_allocated,
        "start_reserved_bytes": stats.start_memory_reserved,
        "allocated_bytes": stats.memory_allocated,
        "reserved_bytes": stats.memory_reserved,
        "peak_allocated_bytes": stats.peak_memory_allocated,
        "peak_reserved_bytes": stats.peak_memory_reserved,
    }


def run_worker(args: argparse.Namespace) -> None:
    token_count = args.worker
    full_bucket = args.full_bucket or token_count
    piecewise_bucket = (
        math.ceil(token_count / args.piecewise_bucket_step) * args.piecewise_bucket_step
        if args.piecewise_bucket_step is not None else token_count
    )
    batch_sizes = [b for b in args.batch_sizes if b <= token_count]
    n_slots = max(args.batch_sizes) + 1

    torch._dynamo.config.recompile_limit = 256

    model, model_stats = measure_setup_stage(
        lambda: build_model(
            args.model,
            torch.float16,
            revision=args.resolved_model_revision
        )
    )
    kv, kv_stats = measure_setup_stage(
        lambda: build_kv(model, n_slots=n_slots)
    )
    pool = torch.cuda.graph_pool_handle()

    piecewise, piecewise_stats = measure_setup_stage(
        lambda: PiecewiseGraphBackend(
            model=model, kv_cache=kv,
            token_counts=[piecewise_bucket], pool=pool
        ),
    )

    graph_stages = [setup_record(f"Piecewise bucket {piecewise_bucket}", piecewise_stats)]
    full = {}
    captured_batch_sizes = sorted(batch_sizes, reverse=True)
    for b in captured_batch_sizes:
        full[b], full_stats = measure_setup_stage(
            lambda: FullMixedModule(
                model=model, kv_cache=kv,
                batch_size=b, token_count=full_bucket,
                pool=pool
            ),
        )
        graph_stages.append(setup_record(
            f"Full bucket {full_bucket}, batch {b}", full_stats
        ))

    setup_stages = [
        setup_record("Model load", model_stats),
        setup_record("KV cache", kv_stats),
        *graph_stages
    ]
    graph_init_total_s = sum(point["seconds"] for point in graph_stages)
    setup_peak = {
        "peak_allocated_bytes": max(point["peak_allocated_bytes"] for point in setup_stages),
        "peak_reserved_bytes": max(point["peak_reserved_bytes"] for point in setup_stages),
    }

    pages_per_slot = math.ceil((args.context + max(args.token_counts)) / PAGE_SIZE)
    assign_pages(
        kv, slot_ids=list(range(1, n_slots)),
        pages_per_slot=pages_per_slot, context=args.context
    )
    setup = {
        "dtype": "float16",
        "context": args.context,
        "full_bucket": full_bucket,
        "piecewise_bucket": piecewise_bucket,
        "captured_batch_sizes": captured_batch_sizes,
        "n_slots": n_slots,
        "pages_per_slot": pages_per_slot,
    }

    with open(args.worker_out, "w", encoding="utf-8") as f:
        for b in batch_sizes:
            lens = [token_count // b + (1 if i < token_count % b else 0) for i in range(b)]
            prompts = [[1000 + i] * n for i, n in enumerate(lens)]
            slot_ids = list(range(1, b + 1))

            full_ms, full_sd = timed(
                full[b],
                prompts=prompts,
                slot_ids=slot_ids,
                iters=args.iters,
                repeats=args.repeats
            )

            piecewise_ms, piecewise_sd = timed(
                piecewise.get_mixed_module(piecewise_bucket),
                prompts=prompts,
                slot_ids=slot_ids,
                iters=args.iters,
                repeats=args.repeats
            )

            row = {
                "full_ms": full_ms, "full_sd": full_sd,
                "piecewise_ms": piecewise_ms, "piecewise_sd": piecewise_sd,
                "setup_stages": setup_stages,
                "cuda_setup_peak": setup_peak,
                "graph_init_total_s": graph_init_total_s,
            }

            output = {"batch_size": b, "setup": setup, "measurement": row}
            f.write(json.dumps(output) + "\n")
            print({"token_count": token_count, "batch_size": b, **row}, flush=True)


def replay_difference(row: dict) -> float:
    return 100 * (row["piecewise_ms"] / row["full_ms"] - 1)


def save_measurement(
        experiment: Experiment,
        args: argparse.Namespace,
        row: dict,
        model: ModelSettings,
        setup: StepTimeSetupSettings,
        git: GitMetadata,
        env: EnvironmentMetadata,
        *,
        token_count: int,
        batch_size: int,
) -> None:
    short_title = (
        f"step-time-t{token_count}-b{batch_size}"
        f"-fb{setup.full_bucket}-pb{setup.piecewise_bucket}-ctx{setup.context}"
    )
    config = BenchmarkConfig(
        benchmark="step_time",
        short_title=short_title,
        note=args.title,
        settings=asdict(StepTimeSettings(
            model=model,
            replay=StepTimeReplaySettings(
                token_count=token_count,
                batch_size=batch_size,
                iters=args.iters,
                repeats=args.repeats,
                warmup_replays=WARMUP_REPLAYS,
            ),
            setup=setup,
        )),
        git=asdict(git),
        environment=env.to_dict("ours"),
    )
    table = ResultTable(
        title="Replay time",
        columns=["Full (ms)", "Full SD (ms)", "Piecewise (ms)", "Piecewise SD (ms)", "Difference (%)"],
        rows=[[row["full_ms"], row["full_sd"], row["piecewise_ms"], row["piecewise_sd"], replay_difference(row)]],
    )
    setup_table = ResultTable(
        title="Worker setup duration and CUDA memory",
        columns=[
            "Stage", "Duration (s)", "Start allocated (MiB)", "Start reserved (MiB)",
            "End allocated (MiB)", "End reserved (MiB)", "Peak allocated (MiB)", "Peak reserved (MiB)",
        ],
        rows=[
            [
                point["stage"], point["seconds"],
                point["start_allocated_bytes"] / MIB, point["start_reserved_bytes"] / MIB,
                point["allocated_bytes"] / MIB, point["reserved_bytes"] / MIB,
                point["peak_allocated_bytes"] / MIB, point["peak_reserved_bytes"] / MIB,
            ]
            for point in row["setup_stages"]
        ] + [
            ["Graph init total", row["graph_init_total_s"], "", "", "", "", "", ""],
            [
                "Entire setup peak", "", "", "", "", "",
                row["cuda_setup_peak"]["peak_allocated_bytes"] / MIB,
                row["cuda_setup_peak"]["peak_reserved_bytes"] / MIB,
            ],
        ],
    )

    experiment.add_benchmark(
        BenchmarkRun(
            config,
            BenchmarkResult(
                tables=[table, setup_table],
                records=[row]
            )
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--title", default=None)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision", help="Hugging Face revision for the model.")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--token-counts", type=int, nargs="+", required=True)
    parser.add_argument("--full-bucket", type=int, help="Use this full graph bucket for every token count.")
    parser.add_argument("--piecewise-bucket-step", type=int, help="Round piecewise graph buckets up to this multiple.")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument(
        "--experiment-name", help="Prefix for the timestamped experiment folder (default: step-time)."
    )
    destination.add_argument("--experiment-dir", type=Path, help="Create or add runs to this step-time experiment.")
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--worker-out", default=None)
    args = parser.parse_args()
    if min(args.token_counts + args.batch_sizes) <= 0 or min(args.iters, args.repeats) <= 0:
        parser.error("Token counts, batch sizes, iterations, and repeats must be positive")
    if min(args.batch_sizes) > max(args.token_counts):
        parser.error("At least one batch size must fit a token count")
    if args.full_bucket is not None and args.full_bucket < max(args.token_counts):
        parser.error("--full-bucket must cover all real token counts")
    if args.piecewise_bucket_step is not None and args.piecewise_bucket_step <= 0:
        parser.error("--piecewise-bucket-step must be positive")

    if args.worker is not None:
        model_settings = resolve_model_settings(args.model, args.model_revision)
        args.resolved_model_revision = model_settings.resolved_model_revision
        run_worker(args)
        return

    if args.title is None:
        parser.error("--title is required")

    experiment_name = args.experiment_name if args.experiment_name is not None else "step-time"
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", experiment_name) is None:
        parser.error("--experiment-name must start with a letter or digit and use only letters, digits, '-' or '_'")

    model_settings = resolve_model_settings(args.model, args.model_revision)
    timestamp = datetime.now(timezone.utc)
    experiment_dir = args.experiment_dir or args.results_dir / f"{experiment_name}-{timestamp:%Y%m%d-%H%M%S-%f}Z"
    contracts = dict(
        settings_contract=StepTimeSettings,
        record_contract=StepTimeMeasurement,
        report_renderer=render_benchmark_report,
    )
    if experiment_dir.exists():
        experiment = Experiment.load(experiment_dir, **contracts)
    else:
        experiment = Experiment.create(
            experiment_dir,
            title=args.title,
            methodology="Compare full and piecewise CUDA graph replay on the same inputs. Each run is one token count and batch size pair.",
            **contracts,
        )

    invocation = {
        name: value
        for name, value in vars(args).items()
        if name not in ("worker", "worker_out")
    }

    save_invocation(experiment, invocation, timestamp=timestamp)
    git, env = git_state(), environment("ours")

    bucket_args = []
    if args.full_bucket is not None:
        bucket_args += ["--full-bucket", str(args.full_bucket)]
    if args.piecewise_bucket_step is not None:
        bucket_args += ["--piecewise-bucket-step", str(args.piecewise_bucket_step)]

    with tempfile.TemporaryDirectory() as tmp:
        worker_out = Path(tmp) / "rows.jsonl"
        for token_count in sorted(args.token_counts, reverse=True):
            if token_count < min(args.batch_sizes):
                continue

            with isolated_compile_cache(directory=tmp) as worker_env:
                subprocess.run(
                    [
                        sys.executable, "-m", "feature_bench.token_threshold.step_time",
                        "--model", args.model,
                        "--model-revision", model_settings.resolved_model_revision,
                        "--batch-sizes", *map(str, args.batch_sizes),
                        "--token-counts", *map(str, args.token_counts),
                        "--context", str(args.context),
                        "--iters", str(args.iters),
                        "--repeats", str(args.repeats),
                        "--worker", str(token_count),
                        "--worker-out", str(worker_out),
                        *bucket_args,
                    ],
                    check=True,
                    env=worker_env,
                )

            with worker_out.open(encoding="utf-8") as f:
                for line in f:
                    output = json.loads(line)
                    setup = StepTimeSetupSettings(**output["setup"], cache_state="cold")
                    save_measurement(
                        experiment, args, output["measurement"], model_settings, setup, git, env,
                        token_count=token_count, batch_size=output["batch_size"],
                    )

    path = experiment.write_report(metrics={
        "Full (ms)": lambda result: result["records"][0]["full_ms"],
        "Piecewise (ms)": lambda result: result["records"][0]["piecewise_ms"],
        "Difference (%)": lambda result: replay_difference(result["records"][0]),
    })
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
