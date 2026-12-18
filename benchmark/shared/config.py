"""Configuration types shared by benchmark entry points."""

import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


@dataclass(frozen=True)
class GitMetadata:
    commit: str
    dirty: bool


@dataclass(frozen=True)
class EnvironmentMetadata:
    python: str
    gpu: str | None
    gpu_driver_version: str | None
    torch: str | None
    transformers: str | None
    numpy: str | None
    benchmark_framework: str | None
    triton: str | None = None
    vllm: str | None = None

    def to_dict(self, engine: str) -> dict[str, str | None]:
        values = asdict(self)
        values["benchmark-framework"] = values.pop("benchmark_framework")
        if not engine.startswith("ours"):
            del values["triton"]
        if not engine.startswith("vllm"):
            del values["vllm"]
        return values


@dataclass(frozen=True)
class ModelSettings:
    model_id: str
    model_revision: str | None
    resolved_model_revision: str


def git_state() -> GitMetadata:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        ).stdout.strip()

    return GitMetadata(
        commit=git("rev-parse", "HEAD"),
        dirty=bool(git("-c", "core.autocrlf=true", "status", "--porcelain", "--untracked-files=no")),
    )


def gpu_driver_version() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=driver_version",
             "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )

    except (OSError, subprocess.TimeoutExpired):
        return None

    if result.returncode != 0:
        return None

    return result.stdout.partition("\n")[0].strip() or None


def environment(engine: str) -> EnvironmentMetadata:
    import torch

    def package_version(package: str) -> str | None:
        try:
            return version(package)
        except PackageNotFoundError:
            return None

    return EnvironmentMetadata(
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        gpu_driver_version=gpu_driver_version(),
        torch=package_version("torch"),
        transformers=package_version("transformers"),
        numpy=package_version("numpy"),
        benchmark_framework=package_version("benchmark-framework"),
        triton=package_version("triton") if engine.startswith("ours") else None,
        vllm=package_version("vllm") if engine.startswith("vllm") else None,
    )


def resolve_model_settings(model_id: str, revision: str | None = None) -> ModelSettings:
    if revision is not None and re.fullmatch(r"[0-9a-f]{40}", revision):
        sha = revision
    else:
        from huggingface_hub import HfApi

        sha = HfApi().model_info(model_id, revision=revision).sha
        if not sha:
            raise ValueError(
                f"Hugging Face did not return a commit SHA for {model_id!r} at {revision!r}."
            )

    return ModelSettings(
        model_id=model_id,
        model_revision=revision,
        resolved_model_revision=sha,
    )
