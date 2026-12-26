"""Validated, provider-neutral models for cloud execution jobs."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import CloudConfigurationError
from .security import environment_secrets, redact_mapping, redact_text


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_job_id() -> str:
    return str(uuid.uuid4())


def _validate_remote_path(value: str) -> str:
    if not value or "\x00" in value or "\\" in value:
        raise ValueError("remote paths must be non-empty POSIX paths")
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe remote path: {value!r}")
    return value


class CloudResourceConfig(BaseModel):
    """Resource, routing, budget, and confirmation settings for one job.

    The defaults intentionally select a short-lived, free-hour-only CPU sandbox
    with no network egress. Dependency installation and paid routing require
    explicit opt-in; they are never inferred from a failed free create.
    """

    model_config = ConfigDict(extra="forbid")

    sandbox_size: str = "2x4"
    ttl_seconds: int = Field(default=600, ge=60, le=86400)
    execution_timeout_seconds: int = Field(default=300, ge=1, le=86400)
    cpu_cores: int | None = Field(default=None, ge=1, le=8)
    memory_gib: int | None = Field(default=None, ge=1, le=64)
    image: str = Field(default="python:3.12", min_length=1)
    provider_order: list[str] = Field(default_factory=list)
    provider_only: list[str] = Field(default_factory=list)
    provider_ignore: list[str] = Field(default_factory=list)
    provider_sort: Literal["price", "latency", "uptime"] | None = None
    allow_fallbacks: bool = False
    egress_mode: Literal["deny_all", "allow_all", "allowlist"] = "deny_all"
    egress_destinations: list[str] = Field(default_factory=list)
    setup_commands: list[str] = Field(default_factory=list)
    free_hours_only: bool = True
    allow_paid: bool = False
    allow_personal_credentials: bool = False
    cost_confirmed: bool = False
    personal_credentials_confirmed: bool = False
    budget_vcpu_hours: float = Field(default=1.0, gt=0)
    budget_usd: float = Field(default=0.0, ge=0)
    max_artifact_bytes: int = Field(default=100 * 1024 * 1024, gt=0)

    @field_validator("sandbox_size")
    @classmethod
    def validate_size(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not re.fullmatch(r"(?:\d+|n)x(?:\d+|n)", normalized):
            raise ValueError("sandbox_size must look like 2x4 or nx16")
        return normalized

    @field_validator("provider_order", "provider_only", "provider_ignore")
    @classmethod
    def validate_providers(cls, values: list[str]) -> list[str]:
        normalized = [value.strip().lower() for value in values if value.strip()]
        if len(normalized) != len(values) or len(set(normalized)) != len(normalized):
            raise ValueError("provider names must be non-empty and unique")
        return normalized

    @field_validator("egress_destinations")
    @classmethod
    def validate_destinations(cls, values: list[str]) -> list[str]:
        return [value.strip() for value in values if value.strip()]

    @field_validator("setup_commands")
    @classmethod
    def validate_setup_commands(cls, values: list[str]) -> list[str]:
        if len(values) > 20 or any(not value.strip() for value in values):
            raise ValueError("setup_commands must contain at most 20 non-empty commands")
        secrets = environment_secrets()
        if any(
            "SANDCOVERY_API_KEY" in value or any(secret in value for secret in secrets)
            for value in values
        ):
            raise ValueError("API keys must not be placed in setup commands")
        return values

    @model_validator(mode="after")
    def validate_combinations(self) -> CloudResourceConfig:
        match = re.fullmatch(r"(\d+|n)x(\d+|n)", self.sandbox_size)
        assert match is not None
        vcpu, memory = match.groups()
        if vcpu.isdigit():
            expected = int(vcpu)
            if self.cpu_cores is not None and self.cpu_cores != expected:
                raise ValueError("cpu_cores must match sandbox_size")
            self.cpu_cores = expected
        elif self.cpu_cores is None:
            raise ValueError("cpu_cores is required with an nx sandbox size")
        if memory.isdigit():
            expected_memory = int(memory)
            if self.memory_gib is not None and self.memory_gib != expected_memory:
                raise ValueError("memory_gib must match sandbox_size")
            self.memory_gib = expected_memory
        elif self.memory_gib is None:
            raise ValueError("memory_gib is required with an nx sandbox size")
        if self.execution_timeout_seconds > self.ttl_seconds:
            raise ValueError("execution_timeout_seconds cannot exceed ttl_seconds")
        if self.egress_mode == "allowlist" and not self.egress_destinations:
            raise ValueError("allowlist egress requires at least one destination")
        if self.egress_mode != "allowlist" and self.egress_destinations:
            raise ValueError("egress_destinations is only valid with allowlist egress")
        if self.free_hours_only and self.allow_paid:
            raise ValueError("free_hours_only and allow_paid are mutually exclusive")
        if self.free_hours_only and self.allow_fallbacks:
            raise ValueError("provider fallbacks are disabled for free-hour-only jobs")
        if self.allow_personal_credentials and not self.allow_paid:
            raise ValueError("personal credentials require explicit paid routing permission")
        if self.allow_personal_credentials and not self.personal_credentials_confirmed:
            raise ValueError(
                "personal provider credentials require personal_credentials_confirmed=True"
            )
        if self.free_hours_only:
            if self.sandbox_size != "2x4":
                raise ValueError("free-hour-only routing currently requires sandbox_size='2x4'")
            if self.egress_mode != "deny_all":
                raise ValueError("free-hour-only routing requires egress_mode='deny_all'")
            if self.ttl_seconds > 3600:
                raise ValueError("free-hour-only 2x4/deny_all routing is limited to 3600 seconds")
            if any(
                (
                    self.provider_order,
                    self.provider_only,
                    self.provider_ignore,
                    self.provider_sort,
                )
            ):
                raise ValueError("free-hour-only routing cannot use provider overrides")
        if not self.free_hours_only and self.budget_usd <= 0:
            raise ValueError("paid jobs require a positive budget_usd")
        return self

    @property
    def estimated_vcpu_hours(self) -> float:
        """Reserved vCPU-hours; providers may reserve the full TTL."""

        return float(self.cpu_cores or 0) * self.ttl_seconds / 3600.0

    def egress_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"mode": self.egress_mode}
        if self.egress_mode == "allowlist":
            payload["destinations"] = list(self.egress_destinations)
        return payload

    def provider_payload(self) -> dict[str, Any] | None:
        payload: dict[str, Any] = {"allow_fallbacks": self.allow_fallbacks}
        if self.provider_order:
            payload["order"] = list(self.provider_order)
        if self.provider_only:
            payload["only"] = list(self.provider_only)
        if self.provider_ignore:
            payload["ignore"] = list(self.provider_ignore)
        if self.provider_sort:
            payload["sort"] = self.provider_sort
        return payload or None


class CloudLimits(BaseModel):
    """Service-wide safety limits applied in addition to per-job budgets."""

    model_config = ConfigDict(extra="forbid")

    max_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    max_concurrent_jobs: int = Field(default=1, ge=1, le=32)
    max_budget_vcpu_hours: float = Field(default=10.0, gt=0)
    max_budget_usd: float = Field(default=0.0, ge=0)


@dataclass(frozen=True)
class CloudFile:
    """A local file to copy into an ephemeral sandbox."""

    local_path: Path
    remote_path: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "local_path", Path(self.local_path))
        _validate_remote_path(self.remote_path)


@dataclass(frozen=True)
class CloudArtifact:
    """A remote file or directory to copy to persistent local storage."""

    remote_path: str
    is_directory: bool = False

    def __post_init__(self) -> None:
        _validate_remote_path(self.remote_path)


@dataclass(frozen=True)
class CloudJob:
    """Provider-neutral job description shared by CLI, API, and runners."""

    name: str
    command: str
    config: CloudResourceConfig = field(default_factory=CloudResourceConfig)
    job_id: str = field(default_factory=_new_job_id)
    files: tuple[CloudFile, ...] = ()
    artifacts: tuple[CloudArtifact, ...] = ()
    local_directory: Path | None = field(default=None, repr=False, compare=False)
    resume_from: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.command.strip():
            raise CloudConfigurationError("cloud job name and command are required")
        secrets = environment_secrets()
        if "SANDCOVERY_API_KEY" in self.command or any(
            secret in self.command for secret in secrets
        ):
            raise CloudConfigurationError("API keys must not be placed in job commands")
        object.__setattr__(self, "files", tuple(self.files))
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        if self.local_directory is not None:
            object.__setattr__(self, "local_directory", Path(self.local_directory))
        if self.resume_from is not None:
            _validate_remote_path(self.resume_from)


@dataclass(frozen=True)
class CloudJobStatus:
    """Serializable job and provider status; never contains credentials."""

    job_id: str
    status: str = "queued"
    sandbox_id: str | None = None
    sandbox_status: str | None = None
    provider: str | None = None
    payer: str | None = None
    estimated_cost_usd: float | None = None
    estimated_vcpu_hours: float = 0.0
    exit_code: int | None = None
    timed_out: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    error: dict[str, Any] | None = None
    created_at: str = field(default_factory=_utcnow)
    updated_at: str = field(default_factory=_utcnow)
    sandbox_destroyed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return redact_mapping(
            {
                "job_id": self.job_id,
                "status": self.status,
                "sandbox_id": self.sandbox_id,
                "sandbox_status": self.sandbox_status,
                "provider": self.provider,
                "payer": self.payer,
                "estimated_cost_usd": self.estimated_cost_usd,
                "estimated_vcpu_hours": self.estimated_vcpu_hours,
                "exit_code": self.exit_code,
                "timed_out": self.timed_out,
                "metrics": dict(self.metrics),
                "artifacts": list(self.artifacts),
                "error": self.error,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "sandbox_destroyed": self.sandbox_destroyed,
            },
            environment_secrets(),
        )


@dataclass(frozen=True)
class CloudLogEvent:
    """A redacted stdout/stderr event from a cloud command."""

    stream: Literal["stdout", "stderr", "system"]
    data: str
    timestamp: str = field(default_factory=_utcnow)

    def to_dict(self) -> dict[str, str]:
        return {
            "stream": self.stream,
            "data": redact_text(self.data, environment_secrets()),
            "timestamp": self.timestamp,
        }


__all__ = [
    "CloudArtifact",
    "CloudFile",
    "CloudJob",
    "CloudJobStatus",
    "CloudLimits",
    "CloudLogEvent",
    "CloudResourceConfig",
]
