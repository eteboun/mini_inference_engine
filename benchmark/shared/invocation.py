"""Persist parsed benchmark arguments as an experiment artifact."""

import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Mapping

from benchmark_framework.experiment import Experiment


def save_invocation(
        experiment: Experiment,
        arguments: Mapping[str, object],
        *, timestamp: datetime,
) -> Path:
    payload = {
        name: str(value) if isinstance(value, Path) else value
        for name, value in arguments.items()
    }
    with TemporaryDirectory() as directory:
        source = Path(directory) / f"invocation-{timestamp:%Y%m%d-%H%M%S-%f}Z.json"
        source.write_text(
            json.dumps(payload, indent=2, allow_nan=False)
            + "\n", encoding="utf-8"
        )
        return experiment.add_artifact_file(source)
