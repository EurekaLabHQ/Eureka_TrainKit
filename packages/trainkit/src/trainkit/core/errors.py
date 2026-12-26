"""Structured errors shared by configuration and pipeline APIs.

Errors are exceptions for control flow and dictionaries for serialization.
This keeps the core independent of any web or CLI framework.
"""

from collections.abc import Mapping
from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    """Stable error codes for API consumers."""

    CONFIG_LOAD = "config_load"
    CONFIG_VALIDATION = "config_validation"
    INVALID_TRANSITION = "invalid_transition"
    ADAPTER_ERROR = "adapter_error"
    PIPELINE_ERROR = "pipeline_error"
    CANCELLED = "cancelled"

    def __str__(self) -> str:
        return self.value


class TrainKitError(Exception):
    """Base exception with a stable code and serializable details."""

    def __init__(
        self,
        code: ErrorCode | str,
        message: str,
        *,
        stage: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.code = code.value if isinstance(code, ErrorCode) else str(code)
        self.message = message
        self.stage = getattr(stage, "value", stage)
        self.details = dict(details or {})
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation of the error."""
        return {
            "code": self.code,
            "message": self.message,
            "stage": self.stage,
            "details": self.details,
        }


class ConfigError(TrainKitError):
    """A configuration could not be loaded or validated."""

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode | str = ErrorCode.CONFIG_VALIDATION,
        errors: list[dict[str, Any]] | None = None,
        source: str | None = None,
    ) -> None:
        self.errors = list(errors or [])
        details: dict[str, Any] = {"errors": self.errors}
        if source is not None:
            details["source"] = source
        super().__init__(code, message, details=details)


class PipelineError(TrainKitError):
    """A pipeline operation failed with structured context."""

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode | str = ErrorCode.PIPELINE_ERROR,
        stage: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(code, message, stage=stage, details=details)


class InvalidTransitionError(PipelineError):
    """Raised when a state transition is not in the explicit transition table."""

    def __init__(self, current: str, target: str) -> None:
        super().__init__(
            f"Invalid pipeline transition: {current} -> {target}",
            code=ErrorCode.INVALID_TRANSITION,
            stage=current,
            details={"current": current, "target": target},
        )
        self.current = current
        self.target = target


class AdapterError(PipelineError):
    """An adapter failed or returned an invalid result."""

    def __init__(
        self,
        message: str,
        *,
        stage: str | None = None,
        details: Mapping[str, Any] | None = None,
        code: ErrorCode | str = ErrorCode.ADAPTER_ERROR,
    ) -> None:
        super().__init__(message, code=code, stage=stage, details=details)


class PipelineCancelledError(PipelineError):
    """Raised internally when cooperative cancellation interrupts a stage."""

    def __init__(self, stage: str) -> None:
        super().__init__(
            f"Pipeline cancelled during {stage}",
            code=ErrorCode.CANCELLED,
            stage=stage,
        )
