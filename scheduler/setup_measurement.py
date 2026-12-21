from collections.abc import Callable
from time import perf_counter
from typing import TypeVar

import torch

from scheduler.models import ComponentInitStats


T = TypeVar("T")


def measure_setup_stage(setup: Callable[[], T]) -> tuple[T, ComponentInitStats]:
    torch.cuda.synchronize()
    start_allocated = torch.cuda.memory_allocated()
    start_reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()

    start = perf_counter()
    result = setup()
    torch.cuda.synchronize()
    seconds = perf_counter() - start

    return result, ComponentInitStats(
        seconds=seconds,
        start_memory_allocated=start_allocated,
        start_memory_reserved=start_reserved,
        memory_allocated=torch.cuda.memory_allocated(),
        memory_reserved=torch.cuda.memory_reserved(),
        peak_memory_allocated=torch.cuda.max_memory_allocated(),
        peak_memory_reserved=torch.cuda.max_memory_reserved(),
    )
