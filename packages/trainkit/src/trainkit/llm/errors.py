"""Structured errors for the optional LLM fine-tuning backend."""

from collections.abc import Mapping
from typing import Any

from trainkit.core.errors import TrainKitError


class LLMError(TrainKitError):
    """Base class for LLM configuration, data, runtime, and export errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "llm_error",
        stage: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(code, message, stage=stage, details=details)


class LLMConfigurationError(LLMError):
    """Raised when an SFT configuration is invalid or requests an unsafe download."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "llm_config_invalid",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, stage="validating", details=details)


class LLMDependencyError(LLMError):
    """Raised when an optional dependency or accelerator combination is unavailable."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "llm_dependency_missing",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, stage="preparing", details=details)


class LLMMemoryError(LLMError):
    """Raised when training memory cannot be verified or is insufficient."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "llm_memory_check_failed",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, stage="preparing", details=details)


class LLMDataError(LLMError):
    """Raised when an SFT dataset cannot be loaded or formatted safely."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "llm_data_error",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, stage="preparing", details=details)


class LLMTrainingError(LLMError):
    """Raised when the Transformers training workflow fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "llm_training_failed",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, stage="running", details=details)


class LLMExportError(LLMError):
    """Raised when an adapter export would overwrite data or is unsupported."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "llm_export_failed",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, stage="exporting", details=details)
