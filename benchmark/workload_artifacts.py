"""Store and reuse serving prompts and their reference outputs."""

import json
from dataclasses import asdict
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_framework.experiment import Experiment

from benchmark.reference import REFERENCE_DTYPE, load_references
from benchmark.workload import WorkloadInfo, build_workload


def load_or_create_workload(
    experiment: Experiment,
    tokenizer,
    *,
    model_id: str,
    model_revision: str | None,
    kind: str,
    n_requests: int,
    seed: int,
    max_new_tokens: int,
    eos_token_ids: set[int],
    warmup: bool = False,
) -> tuple[list[list[int]], WorkloadInfo, list[list[int]] | None, str]:

    metadata = {
        "model_id": model_id,
        "model_revision": model_revision,
        "max_new_tokens": max_new_tokens,
    }

    if not warmup:
        metadata["reference_dtype"] = str(REFERENCE_DTYPE).removeprefix("torch.")

    stem = "workload-warmup" if warmup else f"workload-{kind}"
    prepared = None
    for index in count(1):
        name = f"{stem}.json" if index == 1 else f"{stem}-{index}.json"
        try:
            path = experiment.get_artifact(name)

        except FileNotFoundError:
            if prepared is None:
                prompts, info = build_workload(tokenizer, kind, n_requests, seed)
                if warmup:
                    requests = [{"prompt_token_ids": prompt} for prompt in prompts]

                else:
                    references = load_references(
                        model_id, prompts, eos_token_ids, max_new_tokens, revision=model_revision,
                    )
                    requests = [
                        {"prompt_token_ids": prompt, "reference_token_ids": reference}
                        for prompt, reference in zip(prompts, references, strict=True)
                    ]

                prepared = {
                    "metadata": metadata,
                    "info": asdict(info),
                    "requests": requests,
                }

            with TemporaryDirectory() as directory:
                source = Path(directory) / name
                source.write_text(json.dumps(prepared, allow_nan=False), encoding="utf-8")
                try:
                    path = experiment.add_artifact_file(source)
                except FileExistsError:
                    path = experiment.get_artifact(name)
                else:
                    document = prepared
                    break

        document = json.loads(path.read_text(encoding="utf-8"))
        # Earlier artifacts also stored kind and seed in metadata.
        saved_metadata = {
            key: value for key, value in document["metadata"].items()
            if key not in ("kind", "seed")
        }

        if not warmup:
            saved_metadata.setdefault("reference_dtype", "float16")

        if (
            saved_metadata == metadata
            and document["info"]["kind"] == kind
            and document["info"]["seed"] == seed
            and len(document["requests"]) == n_requests
        ):
            break

    return (
        [request["prompt_token_ids"] for request in document["requests"]],
        WorkloadInfo(**document["info"]),
        None if warmup else [request["reference_token_ids"] for request in document["requests"]],
        path.relative_to(experiment.folder_path).as_posix(),
    )
