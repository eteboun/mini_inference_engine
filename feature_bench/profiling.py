"""CUDA graph replay timing and kernel profiling for feature benchmarks."""

import collections
import json
import statistics
import tempfile
from pathlib import Path
from typing import Protocol

import torch
from torch.profiler import ProfilerActivity, profile


WARMUP_REPLAYS = 20
TIMING_ITERS = 500
TIMING_REPEATS = 7
PROFILE_ITERS = 100


class ReplayModule(Protocol):
    def replay(self) -> None: ...


def first_layer_projections(model) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
    layer = model.model.layers[0]
    attention = layer.self_attn

    return {
        "qkv": (attention.qkv.weight, attention.qkv.bias),
        "o_proj": (attention.o_proj.weight, attention.o_proj.bias),
        "gate_proj": (layer.mlp.gate_proj.weight, layer.mlp.gate_proj.bias),
        "up_proj": (layer.mlp.up_proj.weight, layer.mlp.up_proj.bias),
        "down_proj": (layer.mlp.down_proj.weight, layer.mlp.down_proj.bias),
    }


def warm_up(module: ReplayModule) -> None:
    for _ in range(WARMUP_REPLAYS):
        module.replay()
    torch.cuda.synchronize()


def measure_replay(module: ReplayModule) -> tuple[float, float]:
    with torch.inference_mode():
        warm_up(module)

        samples = []
        for _ in range(TIMING_REPEATS):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(TIMING_ITERS):
                module.replay()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / TIMING_ITERS)

    return statistics.median(samples), statistics.pstdev(samples)


def read_trace_events(prof: profile) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(trace_path))
        with open(trace_path) as f:
            return json.load(f)["traceEvents"]


def profile_kernels(module: ReplayModule) -> dict[str, dict[str, float]]:
    with torch.inference_mode():
        warm_up(module)

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(PROFILE_ITERS):
                module.replay()
            torch.cuda.synchronize()

    kernels = collections.defaultdict(lambda: {"us": 0.0, "calls": 0.0})
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernels[event.name]["us"] += event.device_time / PROFILE_ITERS
            kernels[event.name]["calls"] += 1 / PROFILE_ITERS

    for event in read_trace_events(prof):
        if event.get("cat") == "kernel" and event["name"] in kernels:
            kernels[event["name"]]["grid"] = event["args"].get("grid")
            kernels[event["name"]]["block"] = event["args"].get("block")

    return dict(kernels)
