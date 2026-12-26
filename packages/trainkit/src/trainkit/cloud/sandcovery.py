"""Optional Sandcovery backend implemented with the official Python SDK."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from .errors import (
    CloudArtifactError,
    CloudAuthenticationError,
    CloudCleanupError,
    CloudConfirmationRequired,
    CloudDependencyError,
    CloudError,
    CloudExecutionError,
    CloudPaidFallbackError,
    CloudQuotaError,
)
from .models import (
    CloudArtifact,
    CloudJob,
    CloudJobStatus,
    CloudLimits,
    CloudLogEvent,
)
from .runner import CloudRunner
from .security import contained_path, environment_secrets, redact_mapping, redact_text

_TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
_ACTIVE_STATUSES = {"queued", "creating", "running"}


def _utcnow() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _value(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


@dataclass
class _RunState:
    job: CloudJob
    status: CloudJobStatus
    sandbox: Any = None
    logs: list[CloudLogEvent] = field(default_factory=list)
    condition: threading.Condition = field(default_factory=threading.Condition)
    thread: threading.Thread | None = None
    cancel_requested: bool = False
    recovered: bool = False


@dataclass(frozen=True)
class _Preflight:
    providers: tuple[str, ...]
    payers: tuple[str, ...]
    route_options: tuple[tuple[str, str], ...]
    estimated_usd: float
    list_cost_usd: float
    quota_verified: bool | None
    details: dict[str, Any]


class SandcoveryRunner(CloudRunner):
    """Run provider-neutral jobs on short-lived Sandcovery sandboxes.

    A client can be injected for tests. Production construction reads
    ``SANDCOVERY_API_KEY`` lazily and never includes it in public state.
    """

    def __init__(
        self,
        *,
        client: Any = None,
        limits: CloudLimits | None = None,
        artifact_root: Path | str | None = None,
        status_listener: Callable[[CloudJobStatus], None] | None = None,
        log_listener: Callable[[CloudLogEvent], None] | None = None,
    ) -> None:
        self._client = client
        self._limits = limits or CloudLimits()
        self._artifact_root = Path(artifact_root or Path.cwd() / "cloud_artifacts")
        self._status_listener = status_listener
        self._log_listener = log_listener
        self._states: dict[str, _RunState] = {}
        self._lock = threading.RLock()
        self._secrets = environment_secrets()

    @property
    def _sandboxes(self) -> Any:
        return self._get_client().sandboxes

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = os.environ.get("SANDCOVERY_API_KEY")
        if not api_key:
            raise CloudAuthenticationError(
                "SANDCOVERY_API_KEY is not set; cloud execution is disabled"
            )
        self._secrets = tuple(dict.fromkeys((*self._secrets, api_key)))
        if sys.version_info < (3, 12):
            raise CloudDependencyError(
                "The official Sandcovery SDK requires Python 3.12 or newer; "
                "use a Python 3.12+ environment for cloud execution"
            )
        try:
            from sandcovery import Sandcovery
        except ImportError as exc:
            raise CloudDependencyError(
                "Install the optional cloud extra with 'pip install eureka-trainkit[cloud]'"
            ) from exc
        try:
            # The SDK accepts the key positionally; it is not retained here.
            self._client = Sandcovery(api_key)
        except Exception as exc:
            raise self._translate_error(exc) from exc
        return self._client

    def _translate_error(self, exc: Exception) -> CloudError:
        provider_code = str(getattr(exc, "code", None) or "provider_error")
        raw_message = getattr(exc, "message", None) or str(exc) or type(exc).__name__
        message = redact_text(raw_message, self._secrets)
        details = {"provider_code": provider_code}
        if provider_code in {"unauthorized", "forbidden"}:
            return CloudAuthenticationError(
                f"Sandcovery authentication failed: {message}", details=details
            )
        if provider_code in {
            "insufficient_credit",
            "no_provider_available",
            "quota",
            "no_free_vcpu_hours",
        }:
            return CloudQuotaError(f"Sandcovery quota unavailable: {message}", details=details)
        return CloudExecutionError(
            f"Sandcovery provider request failed: {message}",
            code="cloud_provider_error",
            details=details,
        )

    def _call(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except CloudError:
            raise
        except Exception as exc:
            raise self._translate_error(exc) from exc

    def _state(self, job_id: str) -> _RunState:
        with self._lock:
            state = self._states.get(job_id)
        if state is None:
            raise KeyError(f"Cloud job not found: {job_id}")
        return state

    def _update(
        self,
        state: _RunState,
        **changes: Any,
    ) -> CloudJobStatus:
        with self._lock:
            state.status = replace(state.status, updated_at=_utcnow(), **changes)
            status = state.status
        if self._status_listener is not None:
            self._status_listener(status)
        with state.condition:
            state.condition.notify_all()
        return status

    def _emit(self, state: _RunState, stream: str, data: object) -> None:
        text = redact_text(data, self._secrets)
        if len(text) > 1024 * 1024:
            text = text[: 1024 * 1024] + "\n[log event truncated]"
        event = CloudLogEvent(stream=stream, data=text)  # type: ignore[arg-type]
        with state.condition:
            state.logs.append(event)
            # Bound in-memory history while retaining persistent execution.log.
            total = sum(len(item.data) for item in state.logs)
            if total > 10 * 1024 * 1024:
                del state.logs[0]
            state.condition.notify_all()
        directory = self._job_directory(state.job)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "execution.log").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.to_dict(), default=str) + "\n")
        if self._log_listener is not None:
            self._log_listener(event)

    def _job_directory(self, job: CloudJob) -> Path:
        return job.local_directory or self._artifact_root / job.job_id

    def _write_json(self, job: CloudJob, name: str, payload: Any) -> None:
        directory = self._job_directory(job)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(
            json.dumps(redact_mapping(payload, self._secrets), indent=2, default=str),
            encoding="utf-8",
        )

    def _display_preflight(self, details: dict[str, Any]) -> None:
        safe_details = redact_mapping(details, self._secrets)
        print(
            "Sandcovery preflight: " + json.dumps(safe_details, default=str),
            file=sys.stderr,
        )

    def _preflight(self, job: CloudJob, *, require_confirmation: bool = True) -> _Preflight:
        config = job.config
        if config.ttl_seconds > self._limits.max_ttl_seconds:
            raise CloudQuotaError(
                f"TTL {config.ttl_seconds}s exceeds the service maximum "
                f"{self._limits.max_ttl_seconds}s"
            )
        if config.estimated_vcpu_hours > config.budget_vcpu_hours:
            raise CloudQuotaError("estimated vCPU-hours exceed the job budget")
        if config.estimated_vcpu_hours > self._limits.max_budget_vcpu_hours:
            raise CloudQuotaError("estimated vCPU-hours exceed the service budget")
        if config.budget_usd > self._limits.max_budget_usd:
            raise CloudQuotaError("job budget exceeds the service USD budget")

        free_route = config.free_hours_only
        if free_route and (
            config.sandbox_size != "2x4"
            or config.egress_mode != "deny_all"
            or config.ttl_seconds > 3600
            or any(
                (
                    config.provider_order,
                    config.provider_only,
                    config.provider_ignore,
                    config.provider_sort,
                )
            )
        ):
            raise CloudQuotaError(
                "free/sponsored routing requires the documented 2x4, deny_all, <=3600s route",
                details={"quota_verified": False},
            )
        if not free_route and not config.allow_paid:
            raise CloudConfirmationRequired(
                "paid routing requires allow_paid=True",
                details={"free_hours_only": False, "allow_paid": False},
            )
        if config.allow_personal_credentials and not config.personal_credentials_confirmed:
            raise CloudConfirmationRequired(
                "personal provider credentials require explicit confirmation"
            )

        spec = self._create_spec(job)
        try:
            estimate_list = self._call(self._get_client().usage.estimate, **spec)
        except CloudAuthenticationError as exc:
            if free_route and exc.details.get("provider_code") == "forbidden":
                raise CloudQuotaError(
                    "free/sponsored quota routing could not be verified; no sandbox was created",
                    details={"quota_verified": False, "route": spec["slug"]},
                ) from exc
            raise
        except (CloudError, AttributeError) as exc:
            if free_route:
                raise CloudQuotaError(
                    "free/sponsored quota routing could not be verified; no sandbox was created",
                    details={"quota_verified": False, "route": spec["slug"]},
                ) from exc
            if isinstance(exc, AttributeError):
                raise CloudDependencyError(
                    "The installed Sandcovery SDK does not provide usage.estimate()"
                ) from exc
            raise

        allowed_payers = {"vcpu_hours"} if free_route else {"credits", "plan"}
        if (
            not free_route
            and config.allow_personal_credentials
            and config.personal_credentials_confirmed
        ):
            allowed_payers.add("own")
        candidates: list[tuple[float, str, tuple[str, ...]]] = []
        for estimate in _value(estimate_list, "data", []) or []:
            if _value(estimate, "slug") != spec["slug"]:
                continue
            payers = tuple(str(payer) for payer in (_value(estimate, "payer") or []) if payer)
            capacities = {
                str(capacity) for capacity in (_value(estimate, "capacity") or []) if capacity
            }
            if not payers or not set(payers).issubset(allowed_payers):
                message = "estimate contains a payer not covered by the confirmation policy"
                if free_route:
                    raise CloudQuotaError(
                        message,
                        details={
                            "quota_verified": False,
                            "route": spec["slug"],
                            "payers": list(payers),
                        },
                    )
                raise CloudConfirmationRequired(
                    message, details={"route": spec["slug"], "payers": list(payers)}
                )
            if free_route and (set(payers) != {"vcpu_hours"} or capacities != {"free"}):
                raise CloudQuotaError(
                    "free/sponsored estimate contains non-free capacity or payer",
                    details={
                        "quota_verified": False,
                        "route": spec["slug"],
                        "payers": list(payers),
                        "capacity": sorted(capacities),
                    },
                )
            ttl_micro_usd = _value(estimate, "ttl_micro_usd")
            provider = _value(estimate, "provider")
            if not isinstance(ttl_micro_usd, (int, float)) or ttl_micro_usd < 0 or not provider:
                message = "estimate is missing a verified provider or full-TTL cost"
                if free_route:
                    raise CloudQuotaError(
                        message,
                        details={"quota_verified": False, "route": spec["slug"]},
                    )
                raise CloudConfirmationRequired(message, details={"route": spec["slug"]})
            candidates.append((float(ttl_micro_usd) / 1_000_000, str(provider), payers))

        if not candidates:
            if free_route:
                raise CloudQuotaError(
                    "no free/sponsored estimate matches the requested route; no sandbox was created",
                    details={"quota_verified": False, "route": spec["slug"]},
                )
            raise CloudConfirmationRequired(
                "no eligible paid provider estimate matches the confirmation policy",
                details={"route": spec["slug"], "allow_paid": config.allow_paid},
            )
        providers = tuple(sorted({candidate[1] for candidate in candidates}))
        payers = tuple(sorted({payer for candidate in candidates for payer in candidate[2]}))
        route_options = tuple(
            sorted({(candidate[1], payer) for candidate in candidates for payer in candidate[2]})
        )
        list_cost_usd = max(candidate[0] for candidate in candidates)
        potential_cost_usd = 0.0 if free_route else list_cost_usd
        quota_verified: bool | None = None
        if free_route:
            try:
                balance = self._call(self._get_client().billing.balance)
            except CloudAuthenticationError as exc:
                if exc.details.get("provider_code") != "forbidden":
                    raise
                raise CloudQuotaError(
                    "free/sponsored quota could not be verified; no sandbox was created",
                    details={"quota_verified": False, "route": spec["slug"]},
                ) from exc
            except (CloudError, AttributeError) as exc:
                raise CloudQuotaError(
                    "free/sponsored quota could not be verified; no sandbox was created",
                    details={"quota_verified": False, "route": spec["slug"]},
                ) from exc
            remaining = _value(balance, "remaining_vcpu_hours")
            if (
                not isinstance(remaining, (int, float))
                or remaining + 1e-9 < config.estimated_vcpu_hours
            ):
                raise CloudQuotaError(
                    "insufficient free vCPU-hours for the requested TTL; no paid fallback is allowed",
                    details={
                        "quota_verified": False,
                        "remaining_vcpu_hours": remaining,
                        "required_vcpu_hours": config.estimated_vcpu_hours,
                    },
                )
            quota_verified = True

        def display_values(values: tuple[str, ...]) -> str | list[str]:
            return values[0] if len(values) == 1 else list(values)

        details = {
            "provider": display_values(providers),
            "providers": list(providers),
            "payer": display_values(payers),
            "payers": list(payers),
            "candidates": [
                {
                    "provider": candidate_provider,
                    "payers": list(candidate_payers),
                    "estimated_cost_usd": candidate_cost,
                }
                for candidate_cost, candidate_provider, candidate_payers in candidates
            ],
            "sandbox_size": config.sandbox_size,
            "ttl_seconds": config.ttl_seconds,
            "estimated_vcpu_hours": config.estimated_vcpu_hours,
            "estimated_cost_usd": list_cost_usd,
            "potential_cost_usd": potential_cost_usd,
            "quota_verified": quota_verified,
            "route": spec["slug"],
        }
        if require_confirmation and not config.cost_confirmed:
            self._display_preflight(details)
            raise CloudConfirmationRequired(
                "review the provider, payer, resource, and cost details, then set cost_confirmed=True",
                details=details,
            )
        if not free_route and list_cost_usd > config.budget_usd:
            raise CloudQuotaError("estimated cost exceeds the job USD budget")
        return _Preflight(
            providers,
            payers,
            route_options,
            potential_cost_usd,
            list_cost_usd,
            quota_verified,
            details,
        )

    def preview_job(self, job: CloudJob) -> dict[str, Any]:
        """Return read-only provider, payer, resource, quota, and cost details."""

        self._validate_files(job)
        return self._preflight(job, require_confirmation=False).details

    def _create_spec(self, job: CloudJob) -> dict[str, Any]:
        config = job.config
        provider = config.provider_payload()
        free_route = (
            config.free_hours_only
            and config.egress_mode == "deny_all"
            and not any(
                (
                    config.provider_order,
                    config.provider_only,
                    config.provider_ignore,
                    config.provider_sort,
                )
            )
        )
        # Sandworm is documented to run only on free vCPUh. Never substitute
        # the generic sandcovery route for a free-hour-only job.
        slug = (
            f"sandworm/{config.sandbox_size}" if free_route else f"sandcovery/{config.sandbox_size}"
        )
        spec: dict[str, Any] = {
            "slug": slug,
            "ttl_seconds": config.ttl_seconds,
            "image": config.image,
            "egress": config.egress_payload(),
        }
        if provider is not None:
            spec["provider"] = provider
        return spec

    def _apply_sandbox(self, state: _RunState, sandbox: Any) -> None:
        cost = _value(sandbox, "cost")
        micro_usd = _value(cost, "estimated_micro_usd")
        changes: dict[str, Any] = {
            "sandbox_id": _value(sandbox, "id", state.status.sandbox_id),
            "sandbox_status": _value(sandbox, "status", state.status.sandbox_status),
            "provider": _value(sandbox, "provider", state.status.provider),
            "payer": _value(cost, "payer", state.status.payer),
        }
        if micro_usd is not None:
            changes["estimated_cost_usd"] = micro_usd / 1_000_000
        if _value(sandbox, "status") == "destroyed":
            changes["sandbox_destroyed"] = True
        self._update(state, **changes)

    def _verify_sandbox(
        self, job: CloudJob, sandbox: Any, preflight: _Preflight | None = None
    ) -> None:
        config = job.config
        status = _value(sandbox, "status")
        if status in {"failed", "destroyed"}:
            raise CloudExecutionError(
                "sandbox creation failed before execution",
                code="cloud_sandbox_creation_failed",
                details={"end_reason": _value(sandbox, "end_reason")},
            )
        cost = _value(sandbox, "cost")
        payer = _value(cost, "payer")
        provider = _value(sandbox, "provider")
        if payer is None:
            raise CloudConfirmationRequired(
                "sandbox payer could not be verified", details={"provider": provider}
            )
        if preflight is not None and (provider, payer) not in preflight.route_options:
            raise CloudPaidFallbackError(
                "sandbox provider/payer combination differs from the confirmed estimate",
                details={
                    "expected_options": [
                        {"provider": option_provider, "payer": option_payer}
                        for option_provider, option_payer in preflight.route_options
                    ],
                    "provider": provider,
                    "payer": payer,
                },
            )
        estimated_usd = _value(cost, "estimated_micro_usd")
        estimated_usd = estimated_usd / 1_000_000 if estimated_usd is not None else None
        if config.free_hours_only and payer != "vcpu_hours":
            raise CloudPaidFallbackError(
                "sandbox payer is not free/sponsored vCPU-hours; refusing to execute",
                details={"payer": payer},
            )
        if payer == "own" and not (
            config.allow_personal_credentials and config.personal_credentials_confirmed
        ):
            raise CloudPaidFallbackError(
                "personal provider credentials require explicit confirmation",
                details={"payer": payer},
            )
        if payer in {"own", "credits", "plan"}:
            if not config.allow_paid or not config.cost_confirmed:
                raise CloudPaidFallbackError(
                    "paid sandbox routing requires explicit cost confirmation",
                    details={"payer": payer},
                )
            if estimated_usd is not None and estimated_usd > config.budget_usd:
                raise CloudQuotaError("actual sandbox estimate exceeds the job USD budget")

    def _wait_for_running(self, state: _RunState, sandbox: Any) -> Any:
        """Wait for the provider's creating state without executing commands."""

        deadline = time.monotonic() + min(60.0, float(state.job.config.ttl_seconds))
        while True:
            status = _value(sandbox, "status")
            if status == "running":
                return sandbox
            if status in {"failed", "destroyed"}:
                raise CloudExecutionError(
                    "sandbox ended before it became running",
                    code="cloud_sandbox_creation_failed",
                    details={"end_reason": _value(sandbox, "end_reason")},
                )
            if status not in {"queued", "creating", "pending"}:
                raise CloudExecutionError(
                    f"sandbox entered unsupported pre-execution state {status!r}",
                    code="cloud_sandbox_not_ready",
                )
            if time.monotonic() >= deadline:
                raise CloudExecutionError(
                    "sandbox did not become running before the creation deadline",
                    code="cloud_sandbox_creation_timeout",
                )
            time.sleep(0.1)
            sandbox = self._call(
                self._sandboxes.get,
                _value(sandbox, "id", state.status.sandbox_id),
            )
            state.sandbox = sandbox
            self._apply_sandbox(state, sandbox)

    def _validate_files(self, job: CloudJob) -> None:
        remote_paths: set[str] = set()
        for item in job.files:
            if not item.local_path.is_file():
                raise CloudExecutionError(
                    f"cloud input file does not exist: {item.local_path}",
                    code="cloud_input_missing",
                )
            if item.local_path.stat().st_size > job.config.max_artifact_bytes:
                raise CloudQuotaError("input file exceeds max_artifact_bytes")
            if item.remote_path in remote_paths:
                raise CloudExecutionError(
                    f"duplicate remote input path: {item.remote_path}",
                    code="cloud_input_invalid",
                )
            remote_paths.add(item.remote_path)

    def recover_job(self, job: CloudJob, status: CloudJobStatus) -> CloudJobStatus:
        """Reconstruct an in-memory handle from durable service metadata."""

        with self._lock:
            existing = self._states.get(job.job_id)
            if existing is not None:
                return existing.status
            state = _RunState(job=job, status=status, recovered=True)
            self._states[job.job_id] = state
        log_path = self._job_directory(job) / "execution.log"
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                try:
                    payload = json.loads(line)
                    if not isinstance(payload, dict):
                        continue
                    stream = payload.get("stream", "system")
                    if stream not in {"stdout", "stderr", "system"}:
                        stream = "system"
                    state.logs.append(
                        CloudLogEvent(
                            stream=stream,  # type: ignore[arg-type]
                            data=str(payload.get("data", "")),
                            timestamp=payload.get("timestamp")
                            or CloudLogEvent("system", "").timestamp,
                        )
                    )
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
        if status.status in _ACTIVE_STATUSES and not status.sandbox_id:
            self._update(
                state,
                status="failed",
                error={
                    "code": "cloud_recovery_required",
                    "message": "job was interrupted before a sandbox ID was persisted",
                    "details": {},
                },
            )
        return state.status

    def submit_job(self, job: CloudJob) -> CloudJobStatus:
        self._secrets = tuple(dict.fromkeys((*self._secrets, *environment_secrets())))
        self._validate_files(job)
        with self._lock:
            if job.job_id in self._states:
                raise CloudExecutionError(
                    f"Cloud job already exists: {job.job_id}", code="cloud_duplicate_job"
                )
            active = sum(
                state.status.status in _ACTIVE_STATUSES
                or (state.status.sandbox_id is not None and not state.status.sandbox_destroyed)
                for state in self._states.values()
            )
            if active >= self._limits.max_concurrent_jobs:
                raise CloudQuotaError("maximum concurrent cloud jobs reached")
            state = _RunState(
                job=job,
                status=CloudJobStatus(
                    job_id=job.job_id,
                    status="queued",
                    estimated_vcpu_hours=job.config.estimated_vcpu_hours,
                ),
            )
            self._states[job.job_id] = state
        self._write_json(
            job,
            "job-config.json",
            {
                "name": job.name,
                "command": redact_text(job.command, self._secrets),
                "config": job.config.model_dump(mode="json"),
                "resume_from": job.resume_from,
            },
        )
        sandbox: Any = None
        try:
            preflight = self._preflight(job)
            self._display_preflight(preflight.details)
            self._write_json(job, "preflight.json", preflight.details)
            self._update(state, status="creating")
            sandbox = self._call(
                self._sandboxes.create,
                idempotency_key=job.job_id,
                **self._create_spec(job),
            )
            state.sandbox = sandbox
            self._apply_sandbox(state, sandbox)
            sandbox = self._wait_for_running(state, sandbox)
            # Provider, payer, and lifecycle checks precede every command.
            self._verify_sandbox(job, sandbox, preflight)
            for item in job.files:
                self._call(
                    self._sandboxes.write_file,
                    _value(sandbox, "id"),
                    item.remote_path,
                    item.local_path.read_bytes(),
                )
            self._update(state, status="running", sandbox_status=_value(sandbox, "status"))
            state.thread = threading.Thread(
                target=self._execute,
                args=(state,),
                name=f"trainkit-cloud-{job.job_id[:8]}",
                daemon=True,
            )
            state.thread.start()
            return state.status
        except Exception as exc:
            error = (
                exc.to_dict()
                if isinstance(exc, CloudError)
                else {
                    "code": "cloud_submission_failed",
                    "message": redact_text(exc, self._secrets),
                    "details": {},
                }
            )
            error = redact_mapping(error, self._secrets)
            self._update(state, status="failed", error=error)
            if sandbox is not None:
                try:
                    self._destroy(state)
                except CloudError:
                    pass
            self._write_json(job, "failure.json", error)
            raise

    def _stream_events(self, state: _RunState, command: str) -> Iterator[Any]:
        try:
            events = self._call(
                self._sandboxes.exec_stream,
                state.status.sandbox_id,
                command,
                timeout_seconds=state.job.config.execution_timeout_seconds,
            )
            yield from events
        except CloudError:
            raise
        except Exception as exc:
            raise self._translate_error(exc) from exc

    def _capture_metrics(self, state: _RunState, data: str) -> None:
        metrics: dict[str, Any] = {}
        for line in data.splitlines():
            try:
                payload = json.loads(line)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict) and isinstance(payload.get("metrics"), dict):
                metrics.update(payload["metrics"])
        if metrics:
            metrics = redact_mapping(metrics, self._secrets)
            combined = {**state.status.metrics, **metrics}
            self._update(state, metrics=combined)
            self._write_json(state.job, "metrics.json", combined)

    def _run_command(self, state: _RunState, command: str) -> tuple[int, bool]:
        if hasattr(self._sandboxes, "exec_stream"):
            exit_code: int | None = None
            timed_out = False
            for event in self._stream_events(state, command):
                kind = _value(event, "type")
                if kind in {"stdout", "stderr"}:
                    data = str(_value(event, "data", ""))
                    self._emit(state, kind, data)
                    self._capture_metrics(state, data)
                elif kind == "exit":
                    exit_code = int(_value(event, "exit_code", 0))
                    timed_out = bool(_value(event, "timed_out", False))
                    break
                elif kind == "error":
                    raise CloudExecutionError(
                        redact_text(
                            _value(event, "message", "provider stream error"), self._secrets
                        ),
                        code="cloud_unexpected_termination",
                        details={"provider": _value(event, "provider")},
                    )
            if exit_code is None:
                raise CloudExecutionError(
                    "sandbox ended before the command reported an exit status",
                    code="cloud_unexpected_termination",
                )
            return exit_code, timed_out

        result = self._call(
            self._sandboxes.exec,
            state.status.sandbox_id,
            command,
            timeout_seconds=state.job.config.execution_timeout_seconds,
        )
        stdout = str(_value(result, "stdout", ""))
        stderr = str(_value(result, "stderr", ""))
        if stdout:
            self._emit(state, "stdout", stdout)
            self._capture_metrics(state, stdout)
        if stderr:
            self._emit(state, "stderr", stderr)
        return int(_value(result, "exit_code", 1)), bool(_value(result, "timed_out", False))

    def _execute(self, state: _RunState) -> None:
        job = state.job
        try:
            for command in job.config.setup_commands:
                if state.cancel_requested:
                    raise CloudExecutionError("job cancelled", code="cloud_cancelled")
                exit_code, timed_out = self._run_command(state, command)
                if timed_out or exit_code != 0:
                    raise CloudExecutionError(
                        f"sandbox setup command failed with exit code {exit_code}",
                        code="cloud_setup_failed",
                    )
            if state.cancel_requested:
                raise CloudExecutionError("job cancelled", code="cloud_cancelled")
            exit_code, timed_out = self._run_command(state, job.command)
            self._update(state, exit_code=exit_code, timed_out=timed_out)
            if state.cancel_requested:
                self._update(state, status="cancelled", exit_code=exit_code, timed_out=timed_out)
                return
            if timed_out:
                raise CloudExecutionError(
                    "cloud execution timeout exceeded",
                    code="cloud_execution_timeout",
                    details={"timeout_seconds": job.config.execution_timeout_seconds},
                )
            if exit_code != 0:
                raise CloudExecutionError(
                    f"cloud command failed with exit code {exit_code}",
                    code="cloud_command_failed",
                    details={"exit_code": exit_code},
                )
            self.download_artifacts(job.job_id, self._job_directory(job))
            self._update(state, status="completed", exit_code=0, timed_out=False)
            self._write_json(
                job,
                "result.json",
                {"job_id": job.job_id, "status": "completed", "metrics": state.status.metrics},
            )
        except Exception as exc:
            if state.cancel_requested:
                self._update(state, status="cancelled")
                return
            error = (
                exc.to_dict()
                if isinstance(exc, CloudError)
                else {
                    "code": "cloud_execution_failed",
                    "message": redact_text(exc, self._secrets),
                    "details": {},
                }
            )
            error = redact_mapping(error, self._secrets)
            self._update(
                state,
                status="failed",
                error=error,
                exit_code=state.status.exit_code,
                timed_out=state.status.timed_out,
            )
            self._write_json(job, "failure.json", error)
            # Preserve whatever artifacts are available before destroying the box.
            if state.sandbox is not None:
                try:
                    self.download_artifacts(job.job_id, self._job_directory(job))
                except CloudError:
                    pass
        finally:
            try:
                self.cleanup_sandbox(job.job_id)
            except CloudError as exc:
                error = redact_mapping(exc.to_dict(), self._secrets)
                self._update(state, status="failed", error=error)
                self._write_json(job, "failure.json", error)

    @staticmethod
    def _relative_artifact(remote_path: str) -> Path:
        path = PurePosixPath(remote_path)
        parts = path.parts[1:] if path.is_absolute() else path.parts
        if parts and parts[0] == "workspace":
            parts = parts[1:]
        if not parts:
            raise ValueError(f"artifact path has no relative name: {remote_path}")
        return Path(*parts)

    def download_artifacts(self, job_id: str, destination: Path) -> list[Path]:
        state = self._state(job_id)
        if not state.status.sandbox_id:
            raise CloudArtifactError("cannot download artifacts without a sandbox ID")
        destination = Path(destination).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        existing = [dict(item) for item in state.status.artifacts if isinstance(item, dict)]
        written: list[Path] = []
        maximum = state.job.config.max_artifact_bytes

        def persist(file: Path, artifact: CloudArtifact, remote_path: str | None = None) -> None:
            nonlocal existing
            size = file.stat().st_size
            other_bytes = sum(
                int(item.get("size_bytes", 0))
                for item in existing
                if item.get("local_path") != str(file)
            )
            if other_bytes + size > maximum:
                raise CloudArtifactError("artifact budget exceeded")
            info = {
                "remote_path": remote_path or artifact.remote_path,
                "local_path": str(file),
                "size_bytes": size,
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            }
            existing = [item for item in existing if item.get("local_path") != str(file)]
            existing.append(info)
            # Persist each completed file so a later failure cannot hide a
            # partial but useful transfer from restart recovery.
            self._update(state, artifacts=existing)
            self._write_json(state.job, "artifacts.json", existing)
            written.append(file)

        for artifact in state.job.artifacts:
            try:
                relative = self._relative_artifact(artifact.remote_path)
                target = contained_path(destination, relative)
            except ValueError as exc:
                raise CloudArtifactError(str(exc)) from exc
            if artifact.is_directory:
                if not hasattr(self._sandboxes, "download_dir"):
                    raise CloudArtifactError("SDK does not support directory downloads")
                before = set(target.rglob("*")) if target.exists() else set()
                try:
                    self._call(
                        self._sandboxes.download_dir,
                        state.status.sandbox_id,
                        artifact.remote_path,
                        str(target),
                    )
                except Exception as exc:
                    raise CloudArtifactError(
                        f"unable to download {artifact.remote_path}: {redact_text(exc, self._secrets)}"
                    ) from exc
                files = (
                    [item for item in target.rglob("*") if item.is_file()]
                    if target.exists()
                    else []
                )
                try:
                    for file in files:
                        relative = file.relative_to(target).as_posix()
                        remote_path = str(
                            PurePosixPath(artifact.remote_path) / PurePosixPath(relative)
                        )
                        persist(file, artifact, remote_path)
                except Exception:
                    persisted = {item.get("local_path") for item in existing}
                    for file in files:
                        if file not in before and str(file) not in persisted:
                            file.unlink(missing_ok=True)
                    raise
            else:
                other_bytes = sum(
                    int(item.get("size_bytes", 0))
                    for item in existing
                    if item.get("local_path") != str(target)
                )
                remaining = maximum - other_bytes
                if remaining <= 0:
                    raise CloudArtifactError("artifact budget exceeded")
                try:
                    data = self._call(
                        self._sandboxes.read_file,
                        state.status.sandbox_id,
                        artifact.remote_path,
                        max_bytes=remaining,
                    )
                except Exception as exc:
                    raise CloudArtifactError(
                        f"unable to download {artifact.remote_path}: {redact_text(exc, self._secrets)}"
                    ) from exc
                if isinstance(data, str):
                    data = data.encode("utf-8")
                if not isinstance(data, (bytes, bytearray)):
                    raise CloudArtifactError("artifact download returned non-byte content")
                if len(data) > remaining:
                    raise CloudArtifactError("artifact budget exceeded")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                persist(target, artifact)
        self._update(state, artifacts=existing)
        self._write_json(state.job, "artifacts.json", existing)
        return written

    def _destroy(self, state: _RunState) -> None:
        sandbox_id = state.status.sandbox_id
        if not sandbox_id or state.status.sandbox_destroyed:
            return
        try:
            self._call(self._sandboxes.destroy, sandbox_id)
        except CloudError as exc:
            if exc.details.get("provider_code") not in {"not_found", "conflict"}:
                raise CloudCleanupError(exc.message, details=exc.details) from exc
        self._update(
            state,
            sandbox_destroyed=True,
            sandbox_status="destroyed",
        )

    def cleanup_sandbox(self, job_id: str) -> None:
        state = self._state(job_id)
        if state.status.status in _ACTIVE_STATUSES:
            state.cancel_requested = True
        self._destroy(state)
        if state.status.status in _ACTIVE_STATUSES:
            self._update(state, status="cancelled")

    def cancel_job(self, job_id: str) -> CloudJobStatus:
        state = self._state(job_id)
        if state.status.status in _TERMINAL_STATUSES:
            return state.status
        state.cancel_requested = True
        try:
            self._destroy(state)
        except CloudError as exc:
            self._update(state, status="failed", error=redact_mapping(exc.to_dict(), self._secrets))
            raise
        self._emit(state, "system", "cancellation requested; sandbox destroyed")
        return self._update(state, status="cancelled")

    def get_job_status(self, job_id: str) -> CloudJobStatus:
        state = self._state(job_id)
        if not state.status.sandbox_id or state.status.status in _TERMINAL_STATUSES:
            return state.status
        try:
            sandbox = self._call(self._sandboxes.get, state.status.sandbox_id)
        except CloudError as exc:
            if exc.details.get("provider_code") in {"not_found", "conflict"}:
                error = {
                    "code": "cloud_unexpected_termination",
                    "message": "sandbox ended unexpectedly",
                    "details": exc.details,
                }
                self._update(state, status="failed", error=error)
                return state.status
            raise
        self._apply_sandbox(state, sandbox)
        provider_status = _value(sandbox, "status")
        if provider_status == "running" and state.status.status in {"queued", "creating"}:
            self._update(state, status="running", sandbox_status=provider_status)
        if provider_status in {"destroyed", "failed"} and state.status.status in _ACTIVE_STATUSES:
            self._update(
                state,
                status="failed",
                error={
                    "code": "cloud_unexpected_termination",
                    "message": f"sandbox entered provider state {provider_status}",
                    "details": {"end_reason": _value(sandbox, "end_reason")},
                },
            )
        return state.status

    def stream_logs(self, job_id: str) -> Iterator[CloudLogEvent]:
        state = self._state(job_id)
        if state.recovered:
            # A recovered process cannot attach to the old SDK stream. Replay
            # durable logs; callers can poll status for provider-side changes.
            yield from state.logs
            return
        index = 0
        while True:
            with state.condition:
                while index >= len(state.logs) and state.status.status not in _TERMINAL_STATUSES:
                    state.condition.wait(timeout=0.2)
                events = state.logs[index:]
                index = len(state.logs)
                terminal = state.status.status in _TERMINAL_STATUSES
            yield from events
            if terminal and index >= len(state.logs):
                return

    def close(self) -> None:
        for state in list(self._states.values()):
            if state.status.status in _ACTIVE_STATUSES:
                try:
                    self.cancel_job(state.job.job_id)
                except CloudError:
                    pass
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()


__all__ = ["SandcoveryRunner"]
