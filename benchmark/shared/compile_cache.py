"""Isolated on-disk compile caches for benchmark workers."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def isolated_compile_cache(
    *, directory: str | Path, include_vllm: bool = False,
) -> Iterator[dict[str, str]]:
    with TemporaryDirectory(dir=directory) as cache_dir:
        root = Path(cache_dir)
        env = os.environ.copy()

        env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor")
        env["TRITON_CACHE_DIR"] = str(root / "triton")
        if include_vllm:
            env["VLLM_CACHE_ROOT"] = str(root / "vllm")

        yield env
