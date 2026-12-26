"""DataHub and DataCleaner exception types."""

from collections.abc import Mapping
from typing import Any

from ..core.errors import TrainKitError


class DataError(TrainKitError):
    """Base class for local data errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "data_error",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(code, message, details=details)


class DataValidationError(DataError):
    """A dataset is malformed, unsupported, or fails validation."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "data_validation",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class UnsupportedFormatError(DataValidationError):
    """The input format is not one of the supported initial formats."""

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message, code="unsupported_format", details=details)


class DataSafetyError(DataError):
    """An archive or filesystem operation violates a safety limit."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "data_safety",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)
