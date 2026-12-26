"""Serialization and error helpers for the local HTTP application."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from trainkit.core.errors import TrainKitError


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    """Convert core results into JSON-compatible values without dropping metrics."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return json_safe(value.model_dump(mode="json"))
    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "item") and callable(value.item):
        try:
            return json_safe(value.item())
        except (TypeError, ValueError):
            pass
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)
    return value


def error_payload(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, TrainKitError):
        return json_safe(
            {
                "code": exc.code,
                "message": exc.message,
                "stage": exc.stage,
                "details": exc.details,
            }
        )
    if isinstance(exc, KeyError):
        return {
            "code": "not_found",
            "message": str(exc.args[0]) if exc.args else str(exc),
            "stage": None,
            "details": {},
        }
    if isinstance(exc, ImportError):
        return {
            "code": "dependency_missing",
            "message": str(exc),
            "stage": None,
            "details": {},
        }
    if isinstance(exc, (OSError, ValueError, TypeError)):
        return {
            "code": "validation_error",
            "message": str(exc),
            "stage": None,
            "details": {},
        }
    return {
        "code": "internal_error",
        "message": str(exc) or type(exc).__name__,
        "stage": None,
        "details": {"exception_type": type(exc).__name__},
    }


__all__ = ["error_payload", "json_safe", "utc_now"]
