import argparse
import itertools
import math
import random
import re
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from benchmark_framework.benchmark import BenchmarkConfig

from benchmark.experiment import (
    ServingMeasurement, ServingSettings, open_serving_experiment,
    serving_run_stats, serving_tables, write_experiment_report,
)
from benchmark.metrics import OverallMetrics, summarize
from benchmark.workload_artifacts import load_or_create_workload
from benchmark.shared.invocation import save_invocation
from benchmark.reporting import RESULTS_DIR
from benchmark.shared.config import environment, git_state, resolve_model_settings
from benchmark.serve import ENGINES, QUANTIZATION, build_server, load_eos_token_ids
from benchmark.workload import WorkloadInfo, build_workload, poisson_arrivals
from common import MODEL_ID
from scheduler.scheduler import Scheduler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--short-title", required=True, help="Title and default folder prefix for a new experiment.")
    parser.add_argument("--note", default="", help="Describe what the run measures or compares.")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision")
    parser.add_argument("--resolved-model-revision", help=argparse.SUPPRESS)
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=["ours", "vllm"])
    parser.add_argument("--kinds", nargs="+", choices=["short", "long", "mixed"], default=["short", "long", "mixed"])
    parser.add_argument("--rates", type=float, nargs="+", default=[4.0, 8.0, float("inf")])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-requests", type=int, default=16)
    parser.add_argument("--trim", type=float, default=0.05)
    parser.add_argument("--n-requests", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-active-requests", type=int, default=Scheduler.MAX_DECODE_BATCH_SIZE)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--token-budget", type=int, default=1024)
    parser.add_argument(
        "--piecewise-token-step", type=int, default=Scheduler.PIECEWISE_TOKEN_STEP,
        help="Token interval between piecewise graph buckets for ours and ours-fp8.",
    )
    parser.add_argument(
        "--full-graph-threshold", type=int, default=Scheduler.FULL_GRAPH_TOKEN_THRESHOLD,
        help="Maximum mixed tokens routed to full graphs for ours and ours-fp8. Use 0 to disable full mixed.",
    )
    parser.add_argument("--vllm-gpu-memory-utilization", type=float)
    parser.add_argument("--vllm-max-model-len", type=int)
    parser.add_argument("--worker-engine", choices=ENGINES, default=None)
    parser.add_argument("--experiment-dir", type=Path, help="Create or add runs to this serving experiment.")
    args = parser.parse_args()
    if args.max_active_requests < 1:
        parser.error("--max-active-requests must be positive")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.token_budget < 1:
        parser.error("--token-budget must be positive")
    if args.warmup_requests < 0:
        parser.error("--warmup-requests must be non-negative")

    selected_engines = [args.worker_engine] if args.worker_engine else args.engines
    if any(engine in ("ours", "ours-fp8") for engine in selected_engines):
        try:
            Scheduler.validate_config(
                max_new_tokens=args.max_new_tokens,
                max_active_requests=args.max_active_requests,
                token_budget=args.token_budget,
                full_graph_threshold=args.full_graph_threshold,
                piecewise_token_step=args.piecewise_token_step,
            )
        except ValueError as error:
            parser.error(str(error))

    if not re.fullmatch(
        r"[a-z0-9]+(?:-[a-z0-9]+)*",
        args.short_title
    ):
        parser.error("--short-title must be a lowercase slug")

    if args.repeats < 1:
        parser.error("--repeats must be positive")

    if any(
        math.isnan(rate) or
        rate <= 0
        for rate in args.rates
    ):
        parser.error("--rates must be positive or inf")

    for name in ("engines", "kinds", "rates"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            parser.error(f"--{name} must not contain duplicate values")

    if args.worker_engine and args.experiment_dir is None:
        parser.error("--worker-engine requires --experiment-dir")

    return args


def run_engine(args: argparse.Namespace) -> None:
    engine: str = args.worker_engine
    experiment = open_serving_experiment(args.experiment_dir)

    revision = args.resolved_model_revision or resolve_model_settings(args.model, args.model_revision).resolved_model_revision
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    eos_token_ids = load_eos_token_ids(args.model, tokenizer, revision=revision)

    workloads = {}
    for kind in args.kinds:
        workloads[kind] = load_or_create_workload(
            experiment,
            tokenizer=tokenizer,
            model_id=args.model,
            model_revision=revision,
            kind=kind,
            n_requests=args.n_requests,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            eos_token_ids=eos_token_ids,
        )

    server = build_server(engine, argparse.Namespace(**(vars(args) | {"model_revision": revision})), eos_token_ids)

    try:
        warmup_artifact = None
        if args.warmup_requests:
            warmup_requests, _, _, warmup_artifact = load_or_create_workload(
                experiment,
                tokenizer=tokenizer,
                model_id=args.model,
                model_revision=revision,
                kind="mixed",
                n_requests=args.warmup_requests,
                seed=args.seed,
                max_new_tokens=args.max_new_tokens,
                eos_token_ids=eos_token_ids,
                warmup=True,
            )
            server.serve(
                requests=warmup_requests,
                arrivals=[0.0] * len(warmup_requests)
            )

        provenance = git_state()
        run_environment = environment(engine)
        runs = {}
        measurements = {}

        configs = list(
            itertools.product(
                range(args.repeats), args.kinds, args.rates
            )
        )
        random.Random(args.seed).shuffle(configs)

        for repeat, kind, rate in configs:
            requests, info, references, workload_artifact = workloads[kind]
            assert references is not None

            arrival_seed = args.seed + repeat
            trim = 0.0 if math.isinf(rate) else args.trim

            serve_result = server.serve(
                requests=requests,
                arrivals=poisson_arrivals(
                    n=args.n_requests,
                    seed=arrival_seed,
                    rate=rate
                )
            )

            summary = summarize(
                output=serve_result.output,
                references=references,
                eos_token_ids=eos_token_ids,
                trim=trim
            )

            key = (kind, rate)
            if key not in runs:
                rate_label = f"{rate:g}".replace(".", "p").replace("+", "").replace("-", "m")
                config = BenchmarkConfig(
                    benchmark="serving",
                    short_title=f"{engine}-{kind}-rate-{rate_label}",
                    note=args.note,
                    settings=asdict(ServingSettings(
                        engine=engine,
                        kind=kind,
                        rate="inf" if math.isinf(rate) else rate,
                        model=args.model,
                        workload_artifact=workload_artifact,
                        warmup_artifact=warmup_artifact,
                        model_revision=args.model_revision,
                        resolved_model_revision=revision,
                        n_requests=args.n_requests,
                        repeats=args.repeats,
                        warmup_requests=args.warmup_requests,
                        max_new_tokens=args.max_new_tokens,
                        max_active_requests=args.max_active_requests,
                        page_size=args.page_size,
                        token_budget=args.token_budget,
                        seed=args.seed,
                        trim=trim,
                        quantization=QUANTIZATION.get(engine),
                        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization if engine.startswith("vllm") else None,
                        vllm_max_model_len=args.vllm_max_model_len if engine.startswith("vllm") else None,
                        full_graph_threshold=args.full_graph_threshold if engine in ("ours", "ours-fp8") else None,
                        piecewise_token_step=args.piecewise_token_step if engine in ("ours", "ours-fp8") else None,
                    )),
                    git=asdict(provenance),
                    environment=run_environment.to_dict(engine),
                )
                runs[key] = experiment.start_benchmark(config)
                measurements[key] = {}

            metrics = asdict(summary)
            metrics["reference_match"]["first_diff_histogram"] = {
                str(start): count for start, count in summary.reference_match.first_diff_histogram.items()
            }
            measurement = ServingMeasurement(
                repeat=repeat,
                arrival_seed=arrival_seed,
                n_short=info.n_short,
                n_long=info.n_long,
                mean_prompt_tokens=info.mean_tokens,
                metrics=metrics,
                init=serve_result.init,
                run_stats=serving_run_stats(serve_result.run),
                requests=serve_result.output,
            )
            experiment.update_benchmark(runs[key], records=[asdict(measurement)])
            group = measurements[key]
            group[repeat] = (summary, serve_result)
            if len(group) == args.repeats:
                experiment.finish_benchmark(runs[key], tables=serving_tables(group))
                del measurements[key]

            print(
                f"{engine} {kind} rate={rate:g} repeat={repeat} "
                f"tok/s={summary.tok_per_s:.1f} "
                f"exact={summary.reference_match.n_exact}/{args.n_requests}",
                flush=True
            )

    finally:
        server.close()


def start_gpu_log(output_path: Path) -> subprocess.Popen:
    return subprocess.Popen([
        "nvidia-smi",
        "--query-gpu=timestamp,temperature.gpu,power.draw,power.limit,clocks.sm,"
        "clocks_throttle_reasons.active,memory.used",
        "--format=csv",
        "-l", "5",
        "-f", str(output_path),
    ])


def main() -> None:
    args = parse_args()

    if args.worker_engine is not None:
        run_engine(args)
        return

    revision = resolve_model_settings(args.model, args.model_revision).resolved_model_revision
    timestamp = datetime.now(timezone.utc)
    experiment_dir = args.experiment_dir or RESULTS_DIR / f"{args.short_title}-{timestamp:%Y%m%d-%H%M%S-%f}Z"
    experiment = open_serving_experiment(experiment_dir, title=args.short_title)
    invocation = vars(args).copy()
    invocation.pop("worker_engine")
    invocation.pop("resolved_model_revision")
    invocation["rates"] = ["inf" if math.isinf(rate) else rate for rate in args.rates]
    save_invocation(experiment, invocation, timestamp=timestamp)
    with TemporaryDirectory() as temp_dir:
        gpu_path = Path(temp_dir) / f"gpu-{timestamp:%Y%m%d-%H%M%S-%f}Z.csv"
        gpu_log = start_gpu_log(gpu_path)

        try:
            for engine in args.engines:
                subprocess.run(
                    [
                        sys.executable, "-m", "benchmark", *sys.argv[1:],
                        "--worker-engine", engine,
                        "--resolved-model-revision", revision,
                        "--experiment-dir", str(experiment_dir),
                    ],
                    check=True,
                )

        finally:
            gpu_log.terminate()
            gpu_log.wait()
            if gpu_path.is_file():
                experiment.add_artifact_file(gpu_path)

    print(f"report: {write_experiment_report(experiment)}")


if __name__ == "__main__":
    main()
