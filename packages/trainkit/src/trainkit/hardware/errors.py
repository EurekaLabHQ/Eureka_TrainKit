"""Structured hardware detection and selection errors."""

from __future__ import annotations

from typing import Any

from ..core.errors import AdapterError


class HardwareError(AdapterError):
    """A hardware request could not be resolved safely."""

    def __init__(
        self,
        message: str,
        *,
        device: str | None = None,
        code: str = "hardware_unavailable",
        details: dict[str, Any] | None = None,
    ) -> None:
        payload = dict(details or {})
        if device is not None:
            payload["device"] = device
        super().__init__(message, code=code, stage="hardware", details=payload)
        self.device = device


class HardwareUnavailableError(HardwareError):
    """An explicitly required accelerator failed its runtime checks."""

    def __init__(self, device: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, device=device, details=details)


DeviceUnavailableError = HardwareUnavailableError


__all__ = ["DeviceUnavailableError", "HardwareError", "HardwareUnavailableError"]
