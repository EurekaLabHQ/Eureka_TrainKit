"""Credential redaction and local path-safety helpers for cloud jobs."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

_API_KEY_PATTERN = re.compile(r"\bak_[A-Za-z0-9_-]{3,}\b")
_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|secret)\b\s*[:=]\s*[^\s,;]+"
)


def environment_secrets() -> tuple[str, ...]:
    """Return currently configured credentials for redaction, never for display."""

    return tuple(value for value in (os.environ.get("SANDCOVERY_API_KEY"),) if value)


def redact_text(value: object, secrets: tuple[str, ...] = ()) -> str:
    """Remove known keys and common credential assignments from diagnostics."""

    text = str(value)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    text = _API_KEY_PATTERN.sub("[REDACTED]", text)
    text = _BEARER_PATTERN.sub("Bearer [REDACTED]", text)
    return _SECRET_ASSIGNMENT_PATTERN.sub(r"\1=[REDACTED]", text)


def redact_mapping(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    if isinstance(value, dict):
        return {
            redact_text(str(key), secrets): redact_mapping(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_mapping(item, secrets) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return redact_text(value, secrets) if isinstance(value, str) else value
    return redact_text(value, secrets)


def contained_path(root: Path, relative: str | Path) -> Path:
    """Resolve a relative artifact path and reject escapes from ``root``."""

    root = root.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"artifact path escapes destination: {relative}") from exc
    return candidate


__all__ = ["contained_path", "environment_secrets", "redact_mapping", "redact_text"]
