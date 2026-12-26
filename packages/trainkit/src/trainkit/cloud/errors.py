"""Structured errors for optional cloud execution backends."""

from __future__ import annotations

from typing import Any


class CloudError(Exception):
    """Base error with a stable code and safe, structured details."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "cloud_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class CloudConfigurationError(CloudError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="cloud_configuration", details=details)


class CloudAuthenticationError(CloudError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="cloud_authentication", details=details)


class CloudDependencyError(CloudError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="cloud_dependency_missing", details=details)


class CloudQuotaError(CloudError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="cloud_quota_exceeded", details=details)


class CloudConfirmationRequired(CloudError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="cloud_confirmation_required", details=details)


class CloudPaidFallbackError(CloudError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="cloud_paid_fallback_blocked", details=details)


class CloudExecutionError(CloudError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "cloud_execution_failed",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class CloudArtifactError(CloudError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="cloud_artifact_transfer_failed", details=details)


class CloudCleanupError(CloudError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="cloud_cleanup_failed", details=details)


__all__ = [
    "CloudArtifactError",
    "CloudAuthenticationError",
    "CloudCleanupError",
    "CloudConfirmationRequired",
    "CloudConfigurationError",
    "CloudDependencyError",
    "CloudError",
    "CloudExecutionError",
    "CloudPaidFallbackError",
    "CloudQuotaError",
]
