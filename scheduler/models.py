from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SchedulerConfig:
    model_id: str
    model_revision: str | None
    eos_token_ids: tuple[int, ...]
    max_new_tokens: int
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
    decode_batch_buckets: tuple[int, ...]
    full_token_buckets: tuple[int, ...]
    piecewise_token_buckets: tuple[int, ...]


@dataclass
class Request:
    future: Future
    prompt: list[int]
    t_arrival: float
    t_first: float = 0.0
    kv_len: int = 0
    budget: int = 0
    new_tokens: list[int] = field(default_factory=list)
    pages: set[int] = field(default_factory=set)
    prefilled: bool = False

    def requires_page(self, page_size: int) -> bool:
        return len(self.pages) * page_size == self.kv_len

    def uncached_token_count(self) -> int:
        return len(self.prompt) + len(self.new_tokens) - self.kv_len


@dataclass
class RequestResult:
    new_tokens: list[int]
    t_arrival: float
    t_first: float
    t_end: float


@dataclass
class ComponentInitStats:
    seconds: float
    memory_allocated: int
    memory_reserved: int
    peak_memory_allocated: int
    peak_memory_reserved: int
    start_memory_allocated: int
    start_memory_reserved: int


@dataclass
class InitStats:
    total_seconds: float = 0.0
    calibration_seconds: float | None = None
    model: ComponentInitStats | None = None
    kv_cache: ComponentInitStats | None = None
    piecewise_mixed: ComponentInitStats | None = None
    full_mixed: ComponentInitStats | None = None
    decode: ComponentInitStats | None = None


@dataclass
class CudaGraphExecutorStats:
    mixed_token_counts: Counter[int] = field(default_factory=Counter)
    batch_sizes: Counter[int] = field(default_factory=Counter)
    decode_steps: Counter[int] = field(default_factory=Counter)
    full_mixed_steps: Counter[tuple[int, int]] = field(default_factory=Counter)
    piecewise_mixed_steps: Counter[int] = field(default_factory=Counter)
    tokens: int = 0
    bucket_tokens: int = 0


@dataclass
class SchedulerStats:
    preemptions: int = 0
    recomputed_tokens: int = 0


@dataclass
class GeneralStats:
    executor: CudaGraphExecutorStats = field(default_factory=CudaGraphExecutorStats)
    scheduler: SchedulerStats = field(default_factory=SchedulerStats)


@dataclass
class Tracker:
    init: InitStats = field(default_factory=InitStats)
    run: GeneralStats = field(default_factory=GeneralStats)
