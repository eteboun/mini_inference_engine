import argparse
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path

import torch
import torch._dynamo.utils as dynamo_utils
from benchmark_framework.benchmark import BenchmarkConfig, BenchmarkResult, BenchmarkRun, ResultTable
from benchmark_framework.experiment import Experiment

from benchmark.html_report import render_benchmark_report
from benchmark.shared.config import ModelSettings, environment, git_state, resolve_model_settings
from benchmark.shared.invocation import save_invocation
from common import MODEL_ID
from feature_bench.common import KV_CAPACITY, PAGE_SIZE, assign_pages, build_kv
from model_loader import build_model
from scheduler.graph_backend import PiecewiseGraphBackend
from scheduler.mixed_module import FullMixedModule

RESULTS_DIR = Path(__file__).resolve().parent / "results"

CASES = {
    "B=1, 1": [[1]],
    "B=1, 31 then 32 then 33": [[31], [32], [33]],
    "B=2, 64": [[40, 24]],
    "B=2, 65": [[40, 25]],
    "B=2 then B=1 then B=2": [[16, 16], [4], [1, 8]],
    "B=3, 96": [[48, 32, 16]],
    "B=4, 128": [[40, 36, 32, 20]],
    "B=1, 129": [[129]],
    "B=4, prefill then mixed": [[16, 16, 16, 16], [1, 1, 1, 30]],
    "B=8, 160": [[20, 20, 20, 20, 20, 20, 20, 20]],
}

@dataclass(frozen=True)
class PiecewiseSettings:
    model: ModelSettings
    dtype: str
    n_slots: int
    pages_per_slot: int
    token_buckets: list[int]
    batch_buckets: list[int]
    seed: int
    cases: dict[str, list[list[int]]]


@dataclass(frozen=True)
class PiecewiseMeasurement:
    case: str
    step: int
    token_count: int
    max_logit_difference: float
    argmax_same: bool
    new_graphs: int


def unique_graphs() -> int:
    return dynamo_utils.counters["stats"]["unique_graphs"]

def step(module, prompts, slot_ids) -> torch.Tensor:
    with torch.inference_mode():
        module.upload(prompts, slot_ids)
        hidden = module.replay()
        return module._result(hidden)[:len(slot_ids)].float()


def run_steps(kv, get_module, steps, pages_per_slot: int) -> list[torch.Tensor]:
    max_batch_size = max(map(len, steps))
    assign_pages(kv, list(range(1, max_batch_size + 1)), pages_per_slot)
    results = []

    for prompts in steps:
        batch_size = len(prompts)
        slot_ids = list(range(1, batch_size + 1))
        module = get_module(batch_size, sum(map(len, prompts)))
        results.append(step(module, prompts, slot_ids))

    return results

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--title", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision")
    parser.add_argument("--pages-per-slot", type=int, required=True)
    parser.add_argument("--token-counts", type=int, nargs="+", required=True, help="Mixed graph token buckets.")
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8],
        help="Full graph batch buckets. Scenarios above the largest bucket are skipped.",
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--experiment-dir", type=Path)
    args = parser.parse_args()

    if min(args.batch_sizes) < 1 or len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error("--batch-sizes must contain distinct positive sizes")
    if min(args.token_counts) < 1 or len(set(args.token_counts)) != len(args.token_counts):
        parser.error("--token-counts must contain distinct positive sizes")
    if args.pages_per_slot < 1:
        parser.error("--pages-per-slot must be positive")

    batch_buckets = sorted(args.batch_sizes)
    token_buckets = sorted(args.token_counts)
    n_slots = batch_buckets[-1] + 1

    cases = {}
    for name, chunks in CASES.items():
        if not chunks or any(not chunk or min(chunk) <= 0 for chunk in chunks):
            parser.error(f"Scenario {name!r} must have at least one positive token count in every step")
        if max(map(len, chunks)) <= batch_buckets[-1]:
            cases[name] = chunks
    if not cases:
        parser.error("--batch-sizes must fit at least one scenario")

    if max(sum(chunk) for chunks in cases.values() for chunk in chunks) > token_buckets[-1]:
        parser.error("--token-counts must cover the largest step in the selected scenarios")

    required_tokens = max(
        sum(slot_chunks)
        for chunks in cases.values()
        for slot_chunks in zip_longest(*chunks, fillvalue=0)
    )

    if args.pages_per_slot * PAGE_SIZE < required_tokens:
        parser.error("--pages-per-slot is too small for the longest sequence in the selected scenarios")

    max_active_batch = max(
        len(chunk)
        for chunks in cases.values()
        for chunk in chunks
    )
    if max_active_batch * args.pages_per_slot >= KV_CAPACITY // PAGE_SIZE:
        parser.error("--pages-per-slot exceeds the KV pool capacity for the selected scenarios")

    full_shapes = {
        (
            next(bucket for bucket in batch_buckets if bucket >= len(chunk)),
            next(bucket for bucket in token_buckets if bucket >= sum(chunk)),
        )
        for chunks in cases.values()
        for chunk in chunks
    }

    start = datetime.now(timezone.utc)
    model_settings = resolve_model_settings(args.model, args.model_revision)
    path = args.experiment_dir or args.results_dir / f"piecewise-vs-full-{start:%Y%m%d-%H%M%S-%f}Z"
    contracts = dict(
        settings_contract=PiecewiseSettings,
        record_contract=PiecewiseMeasurement,
        report_renderer=render_benchmark_report,
    )
    if path.exists():
        experiment = Experiment.load(path, **contracts)

    else:
        experiment = Experiment.create(
            path,
            title=args.title,
            methodology="Compare full and piecewise mixed graph logits on the same synthetic token sequences.",
            **contracts,
        )

    save_invocation(
        experiment,
        vars(args),
        timestamp=start
    )

    config = BenchmarkConfig(
        benchmark="piecewise_vs_full",
        short_title="piecewise-vs-full",
        note=args.title,
        settings=asdict(
            PiecewiseSettings(
                model_settings,
                "float16",
                n_slots,
                args.pages_per_slot,
                token_buckets,
                batch_buckets,
                args.seed,
                cases,
            )
        ),
        git=asdict(git_state()),
        environment=environment("ours").to_dict("ours"),
    )

    torch._dynamo.config.recompile_limit = 64

    model = build_model(
        args.model,
        torch.float16,
        revision=model_settings.resolved_model_revision
    )

    kv = build_kv(model, n_slots)
    pool = torch.cuda.graph_pool_handle()

    piecewise = PiecewiseGraphBackend(model, kv, token_buckets, pool)
    full = {
        (batch, tokens): FullMixedModule(
            model,
            kv,
            batch_size=batch,
            token_count=tokens,
            pool=pool
        )
        for batch, tokens in sorted(full_shapes, reverse=True)
    }

    def get_full(batch_size, token_count):
        batch_bucket = next(
            bucket
            for bucket in batch_buckets
            if bucket >= batch_size
        )
        token_bucket = next(
            bucket
            for bucket in token_buckets
            if bucket >= token_count
        )
        return full[batch_bucket, token_bucket]

    def get_piecewise(_batch_size, token_count):
        return piecewise.get_mixed_module(token_count)

    rng = random.Random(args.seed)
    rows = []
    records = []
    for name, chunks in cases.items():
        steps = [
            [[rng.randrange(100, 30000) for _ in range(n)] for n in lens]
            for lens in chunks
        ]
        before = unique_graphs()
        expected = run_steps(kv, get_full, steps, args.pages_per_slot)
        actual = run_steps(kv, get_piecewise, steps, args.pages_per_slot)
        new_graphs = unique_graphs() - before

        for i, (x, y) in enumerate(zip(expected, actual, strict=True)):
            measurement = PiecewiseMeasurement(
                case=name,
                step=i,
                token_count=sum(chunks[i]),
                max_logit_difference=(x - y).abs().max().item(),
                argmax_same=torch.equal(x.argmax(-1), y.argmax(-1)),
                new_graphs=new_graphs,
            )
            records.append(asdict(measurement))
            rows.append([
                measurement.case, measurement.step, measurement.token_count,
                measurement.max_logit_difference, measurement.argmax_same, measurement.new_graphs,
            ])
            print(rows[-1], flush=True)

    kv.reset(list(range(n_slots)))

    table = ResultTable(
        title="Piecewise vs full graph logits",
        columns=["case", "step", "T", "max |dlogit|", "argmax same", "new graphs"],
        rows=rows,
    )
    experiment.add_benchmark(BenchmarkRun(config, BenchmarkResult(tables=[table], records=records)))
    path = experiment.write_report(metrics={
        "Max absolute logit difference": lambda result: max(row["max_logit_difference"] for row in result["records"]),
        "All argmax choices match": lambda result: all(row["argmax_same"] for row in result["records"]),
    })
    print("ALL ARGMAX SAME" if all(row["argmax_same"] for row in records) else "MISMATCH")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
