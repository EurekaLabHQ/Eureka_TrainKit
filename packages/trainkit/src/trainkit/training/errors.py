"""Structured errors raised by the local training engine."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..core.errors import TrainKitError


class TrainingError(TrainKitError):
    """A training operation failed with a stable, serializable error code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "training_error",
        stage: str = "training",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(code, message, stage=stage, details=details)


class TrainingDependencyError(TrainingError):
    def __init__(self, package: str, extra: str) -> None:
        super().__init__(
            f"{package} is required for this training path; install TrainKit with '{extra}'",
            code="dependency_missing",
            stage="training",
            details={"package": package, "extra": extra},
        )


class CheckpointError(TrainingError):
    def __init__(self, message: str, *, path: str | None = None) -> None:
        details = {"path": path} if path is not None else None
        super().__init__(message, code="checkpoint_error", stage="checkpoint", details=details)


__all__ = ["CheckpointError", "TrainingDependencyError", "TrainingError"]
