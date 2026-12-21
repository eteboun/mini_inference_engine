import argparse
import itertools
import json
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

from benchmark.shared.compile_cache import isolated_compile_cache
from benchmark.shared.invocation import save_invocation
from benchmark.shared.config import ModelSettings, environment, git_state, resolve_model_settings
from benchmark.experiment import (
    ClientParameters, EngineConfig, RunParameters, SchedulerSettings, ServingMeasurement,
    ServingRunSettings, VllmSettings, WorkerConfig, WorkloadSettings,
    open_serving_experiment, serving_run_stats, serving_tables, write_experiment_report,
)
from benchmark.metrics import summarize
from benchmark.reporting import RESULTS_DIR
from benchmark.serve import ENGINES, OursServer, VllmServer, build_server, load_eos_token_ids
from benchmark.workload import poisson_arrivals
from benchmark.workload_artifacts import load_or_create_workload
from common import MODEL_ID
from scheduler.scheduler import Scheduler


def parse_main_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--short-title", required=True, help="Title and default folder prefix for a new experiment.")
    parser.add_argument("--note", default="", help="Describe what the run measures or compares.")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision", help="Hugging Face revision for the model and tokenizer.")
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=("ours", "vllm"))
    parser.add_argument("--kinds", nargs="+", choices=("short", "long", "mixed"), default=("short", "long", "mixed"))
    parser.add_argument("--rates", type=float, nargs="+", default=[4.0, 8.0, float("inf")])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--repeat-in-separate-processes", action="store_true",
        help="Start a fresh engine worker for each repeat.",
    )
    parser.add_argument("--warmup-requests", type=int, default=16)
    parser.add_argument("--trim", type=float, default=0.05)
    parser.add_argument("--n-requests", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--max-active-requests", type=int, default=Scheduler.MAX_DECODE_BATCH_SIZE,
        help="Maximum number of active requests per engine.",
    )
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

    if any(engine in ("ours", "ours-fp8") for engine in args.engines):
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

    return args


def parse_worker_args() -> WorkerConfig:
    parser = argparse.ArgumentParser(description="Run a serving benchmark worker.")
    parser.add_argument(
        "--worker-config", required=True, help="JSON worker configuration."
    )
    args = parser.parse_args()
    try:
        return WorkerConfig(**json.loads(args.worker_config))

    except (TypeError, ValueError) as error:
        parser.error(f"Invalid worker config: {error}")


def run_engine(worker: WorkerConfig) -> None:
    engine = worker.engine
    experiment = open_serving_experiment(Path(worker.experiment_dir))

    revision = worker.resolved_model_revision
    model_settings = ModelSettings(worker.model, worker.model_revision, revision)
    tokenizer = AutoTokenizer.from_pretrained(worker.model, revision=revision)
    eos_token_ids = load_eos_token_ids(
        worker.model, tokenizer, revision=revision
    )

    workloads = {}
    for kind in worker.kinds:
        workloads[kind] = load_or_create_workload(
            experiment,
            tokenizer=tokenizer,
            model_id=worker.model,
            model_revision=revision,
            kind=kind,
            n_requests=worker.n_requests,
            seed=worker.seed,
            max_new_tokens=worker.max_new_tokens,
            eos_token_ids=eos_token_ids,
        )

    engine_args = argparse.Namespace(
        **(asdict(worker) | {"model_revision": revision})
    )
    server = build_server(engine, engine_args, eos_token_ids)

    try:
        scheduler_settings = None
        if isinstance(server, OursServer):
            scheduler_settings = SchedulerSettings.from_config(
                server.engine.config
            )

        vllm_settings = None
        if isinstance(server, VllmServer):
            vllm_config = server.engine.vllm_config
            vllm_settings = VllmSettings(
                max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
                max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
                gpu_memory_utilization=vllm_config.cache_config.gpu_memory_utilization,
                max_model_len=vllm_config.model_config.max_model_len,
                quantization=vllm_config.model_config.quantization,
                dtype=str(vllm_config.model_config.dtype),
                tokenizer_revision=vllm_config.model_config.tokenizer_revision,
            )

        if (scheduler_settings is not None, vllm_settings is not None) != (
            engine.startswith("ours"), engine.startswith("vllm")
        ):
            raise RuntimeError(
                f"Engine settings do not match the selected engine {engine!r}."
            )

        engine_config = EngineConfig(
            engine=engine,
            max_new_tokens=worker.max_new_tokens,
            scheduler=scheduler_settings,
            vllm=vllm_settings,
        )

        warmup_artifact = None
        if worker.warmup_requests:
            warmup_requests, _, _, warmup_artifact = load_or_create_workload(
                experiment,
                tokenizer=tokenizer,
                model_id=worker.model,
                model_revision=revision,
                kind="mixed",
                n_requests=worker.warmup_requests,
                seed=worker.seed,
                max_new_tokens=worker.max_new_tokens,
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

        repeats = (
            range(worker.repeats)
            if worker.worker_repeat is None
            else (worker.worker_repeat,)
        )

        configs = list(
            itertools.product(repeats, worker.kinds, map(float, worker.rates))
        )

        random.Random(worker.seed).shuffle(configs)

        for repeat, kind, rate in configs:
            requests, info, references, workload_artifact = workloads[kind]
            assert references is not None

            arrival_seed = worker.seed + repeat
            trim = 0.0 if math.isinf(rate) else worker.trim

            serve_result = server.serve(
                requests=requests,
                arrivals=poisson_arrivals(
                    n=worker.n_requests,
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
                rate_label = (f"{rate:g}"
                              .replace(".", "p")
                              .replace("+", "")
                              .replace("-", "m"))
                short_title = f"{engine}-{kind}-rate-{rate_label}"
                if worker.worker_repeat is not None:
                    short_title += f"-repeat-{repeat + 1}"

                config = BenchmarkConfig(
                    benchmark="serving",
                    short_title=short_title,
                    note=worker.note,
                    settings=asdict(ServingRunSettings(
                        model=model_settings,
                        workload=WorkloadSettings(
                            kind=kind,
                            n_requests=len(requests),
                            prompt_seed=worker.seed,
                            workload_artifact=workload_artifact,
                            warmup_requests=worker.warmup_requests,
                            warmup_artifact=warmup_artifact,
                        ),
                        client_parameters=ClientParameters(
                            request_rate="inf" if math.isinf(rate) else rate,
                            arrival_policy="all_at_once" if math.isinf(rate) else "poisson",
                            arrival_seed_base=worker.seed,
                        ),
                        engine_config=engine_config,
                        run_parameters=RunParameters(
                            repeats=worker.repeats,
                            repeat_in_separate_processes=worker.worker_repeat is not None,
                            effective_trim=trim,
                            cache_state=worker.cache_state,
                            process_repeat=None if worker.worker_repeat is None else repeat + 1,
                        ),
                    )),
                    git=asdict(provenance),
                    environment=run_environment.to_dict(engine),
                )
                runs[key] = experiment.start_benchmark(config)
                measurements[key] = {}

            metrics = asdict(summary)
            metrics["reference_match"]["first_diff_histogram"] = {
                str(start): count
                for start, count in summary.reference_match.first_diff_histogram.items()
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
            experiment.update_benchmark(
                runs[key],
                records=[asdict(measurement)]
            )

            group = measurements[key]
            group[repeat] = (summary, serve_result)
            if len(group) == len(repeats):
                experiment.finish_benchmark(runs[key], tables=serving_tables(group))
                del measurements[key]

            print(
                f"{engine} {kind} rate={rate:g} repeat={repeat} "
                f"tok/s={summary.tok_per_s:.1f} "
                f"exact={summary.reference_match.n_exact}/{worker.n_requests}",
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
    if sys.argv[1:2] == ["--worker-config"]:
        run_engine(parse_worker_args())
        return

    args = parse_main_args()
    model_settings = resolve_model_settings(args.model, args.model_revision)
    revision = model_settings.resolved_model_revision

    timestamp = datetime.now(timezone.utc)
    experiment_dir = args.experiment_dir or RESULTS_DIR / f"{args.short_title}-{timestamp:%Y%m%d-%H%M%S-%f}Z"
    experiment = open_serving_experiment(experiment_dir, title=args.short_title)
    rates = ["inf" if math.isinf(rate) else rate for rate in args.rates]
    save_invocation(
        experiment,
        vars(args) | {"rates": rates},
        timestamp=timestamp
    )

    with TemporaryDirectory() as temp_dir:
        gpu_path = Path(temp_dir) / f"gpu-{timestamp:%Y%m%d-%H%M%S-%f}Z.csv"
        gpu_log = start_gpu_log(gpu_path)

        try:
            worker_repeats = range(args.repeats) if args.repeat_in_separate_processes else (None,)
            for engine in args.engines:
                with isolated_compile_cache(
                    directory=temp_dir,
                        include_vllm=engine.startswith("vllm"),
                ) as worker_env:
                    for repeat in worker_repeats:
                        ours = engine.startswith("ours")
                        worker = WorkerConfig(
                            engine=engine,
                            experiment_dir=str(experiment_dir),
                            note=args.note,
                            model=args.model,
                            model_revision=args.model_revision,
                            resolved_model_revision=revision,
                            kinds=list(args.kinds),
                            rates=rates,
                            repeats=1 if repeat is not None else args.repeats,
                            warmup_requests=args.warmup_requests,
                            trim=args.trim,
                            n_requests=args.n_requests,
                            seed=args.seed,
                            max_new_tokens=args.max_new_tokens,
                            max_active_requests=args.max_active_requests,
                            token_budget=args.token_budget,
                            worker_repeat=repeat,
                            cache_state="cold" if repeat is None or repeat == 0 else "reused",
                            page_size=args.page_size if ours else None,
                            piecewise_token_step=args.piecewise_token_step if ours else None,
                            full_graph_threshold=args.full_graph_threshold if ours else None,
                            vllm_gpu_memory_utilization=None if ours else args.vllm_gpu_memory_utilization,
                            vllm_max_model_len=None if ours else args.vllm_max_model_len,
                        )
                        command = [
                            sys.executable, "-m", "benchmark",
                            "--worker-config", json.dumps(asdict(worker), allow_nan=False),
                        ]
                        subprocess.run(command, check=True, env=worker_env)

        finally:
            gpu_log.terminate()
            gpu_log.wait()
            if gpu_path.is_file():
                experiment.add_artifact_file(gpu_path)

    print(f"report: {write_experiment_report(experiment)}")


if __name__ == "__main__":
    main()
