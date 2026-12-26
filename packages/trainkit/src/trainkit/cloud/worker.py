"""Standalone worker uploaded to a cloud sandbox.

This file is intentionally independent of the optional Sandcovery SDK. The
sandbox only needs TrainKit and the dependencies selected by its config.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from trainkit.experiments.service import TrainKitService

_WORKSPACE = Path("/workspace")
_ARTIFACTS = _WORKSPACE / "artifacts"


def _json_default(value: Any) -> Any:
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return value.model_dump(mode="json")
    return str(value)


def _write_result(outcome: Any) -> dict[str, Any]:
    _ARTIFACTS.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment_id": outcome.experiment_id,
        "run_id": outcome.run_id,
        "metrics": outcome.metrics,
        "checkpoints": outcome.training.checkpoints,
        "evaluation": outcome.evaluation.to_dict(),
        "resumed_from": outcome.resumed_from,
    }
    (_ARTIFACTS / "cloud_result.json").write_text(
        json.dumps(result, indent=2, default=_json_default), encoding="utf-8"
    )
    database = _WORKSPACE / "trainkit.db"
    if database.is_file():
        shutil.copy2(database, _ARTIFACTS / "trainkit.db")
    return result


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: trainkit_cloud_worker.py CONFIG.json", file=sys.stderr)
        return 2
    try:
        config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        service = TrainKitService(_WORKSPACE)
        checkpoint = os.environ.get("TRAINKIT_RESUME_CHECKPOINT")
        if checkpoint:
            experiment_id = os.environ.get("TRAINKIT_RESUME_EXPERIMENT_ID")
            if not experiment_id:
                raise RuntimeError(
                    "TRAINKIT_RESUME_EXPERIMENT_ID is required for cloud checkpoint resume"
                )
            if not Path(checkpoint).is_file():
                raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint}")
            try:
                outcome = service.resume(experiment_id, checkpoint_name=Path(checkpoint).name)
            except KeyError as exc:
                # Restored artifact metadata may use a different checkpoint name;
                # do not hide unrelated lookup failures behind a second run.
                if "No checkpoint found" not in str(exc):
                    raise
                outcome = service.resume(experiment_id)
        else:
            outcome = service.start(config)
        result = _write_result(outcome)
        print(
            json.dumps(
                {
                    "event_type": "cloud_result",
                    "experiment_id": result["experiment_id"],
                    "run_id": result["run_id"],
                    "metrics": result["metrics"],
                },
                default=_json_default,
            )
        )
        return 0
    except Exception as exc:
        # Do not print a traceback containing configuration or provider details.
        print(
            json.dumps(
                {
                    "event_type": "cloud_error",
                    "error": {
                        "code": "cloud_training_failed",
                        "message": str(exc) or type(exc).__name__,
                    },
                }
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
