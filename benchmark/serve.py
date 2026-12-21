import argparse
import asyncio
import threading
import time
from typing import Protocol

import torch
from transformers import GenerationConfig

from benchmark.client import benchmark
from benchmark.reporting import ServeResult
from scheduler.models import InitStats
from scheduler.scheduler import Scheduler

ENGINES = ["ours", "ours-fp8", "vllm", "vllm-fp8"]
QUANTIZATION = {"ours-fp8": "fp8", "vllm-fp8": "fp8_per_tensor"}


def load_eos_token_ids(model_id: str, tokenizer, *, revision: str | None = None) -> set[int]:
    eos = GenerationConfig.from_pretrained(
        model_id, revision=revision
    ).eos_token_id

    if eos is None:
        eos = tokenizer.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    return set(eos)


class Server(Protocol):
    def serve(self, requests: list[list[int]], arrivals: list[float]) -> ServeResult:
        ...

    def close(self) -> None:
        ...


class OursServer:

    def __init__(self, args: argparse.Namespace, eos_token_ids: set[int], quantization: str | None) -> None:
        self.engine = Scheduler(
            model_id=args.model,
            eos_token_ids=eos_token_ids,
            max_new_tokens=args.max_new_tokens,
            max_active_requests=args.max_active_requests,
            page_size=args.page_size,
            token_budget=args.token_budget,
            dtype=torch.float16,
            quantization=quantization,
            model_revision=getattr(args, "model_revision", None),
            full_graph_threshold=getattr(args, "full_graph_threshold", Scheduler.FULL_GRAPH_TOKEN_THRESHOLD),
            piecewise_token_step=getattr(args, "piecewise_token_step", Scheduler.PIECEWISE_TOKEN_STEP),
        )
        self.thread = threading.Thread(target=self.engine.loop, daemon=True)
        self.thread.start()

    def serve(self, requests: list[list[int]], arrivals: list[float]) -> ServeResult:
        self.engine.reset_run_stats()

        output = asyncio.run(
            benchmark(
                engine=self.engine,
                requests=requests,
                arrivals=arrivals
            )
        )

        return ServeResult(
            output=output,
            init=self.engine.tracker.init,
            run=self.engine.tracker.run
        )

    def close(self) -> None:
        self.engine.stop()
        self.thread.join()


class VllmServer:

    def __init__(self, args: argparse.Namespace, eos_token_ids: set[int], quantization: str | None) -> None:
        from vllm_baseline.vllm_serve import build_async_vllm_engine

        overrides = {}
        memory_utilization = getattr(args, "vllm_gpu_memory_utilization", None)
        max_model_len = getattr(args, "vllm_max_model_len", None)
        if memory_utilization is not None:
            overrides["gpu_memory_utilization"] = memory_utilization
        if max_model_len is not None:
            overrides["max_model_len"] = max_model_len
        start = time.perf_counter()
        revision = getattr(args, "model_revision", None)
        self.engine = build_async_vllm_engine(
            model=args.model,
            revision=revision,
            tokenizer_revision=revision,
            max_num_seqs=args.max_active_requests,
            max_num_batched_tokens=args.token_budget,
            quantization=quantization,
            **overrides,
        )
        self.init = InitStats(total_seconds=time.perf_counter() - start)

        self.eos_token_ids = eos_token_ids
        self.max_new_tokens: int = args.max_new_tokens
        self.n_runs = 0
        self.runner = asyncio.Runner()

    def serve(self, requests: list[list[int]], arrivals: list[float]) -> ServeResult:
        from vllm_baseline.vllm_serve import serve_vllm

        output = self.runner.run(serve_vllm(
            engine=self.engine,
            requests=requests,
            arrivals=arrivals,
            eos_token_ids=self.eos_token_ids,
            max_new_tokens=self.max_new_tokens,
            tag=str(self.n_runs)
        ))
        self.n_runs += 1

        return ServeResult(output=output, init=self.init)

    def close(self) -> None:
        try:
            self.engine.shutdown()
        finally:
            self.runner.close()


def build_server(engine: str, args: argparse.Namespace, eos_token_ids: set[int]) -> Server:
    quantization = QUANTIZATION.get(engine)
    if engine.startswith("ours"):
        return OursServer(args, eos_token_ids, quantization)
    return VllmServer(args, eos_token_ids, quantization)
