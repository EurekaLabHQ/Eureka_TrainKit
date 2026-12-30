"""Workspace-level cloud job orchestration and persistent artifact handling."""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from .errors import CloudArtifactError, CloudError, CloudQuotaError
from .models import (
    CloudFile,
    CloudJob,
    CloudJobStatus,
    CloudLimits,
    CloudLogEvent,
)
from .runner import CloudRunner
from .sandcovery import SandcoveryRunner
from .security import environment_secrets, redact_mapping, redact_text
from .store import CloudJobStore


def _checkpoint_priority(path: Path) -> tuple[int, int]:
    """Prefer TrainKit training snapshots without deserializing downloaded files."""
    name = path.name.lower()
    if name in {"final.pt", "final.pkl"}:
        return (2, 0)
    match = re.fullmatch(r"checkpoint_epoch_(\d+)\.(?:pt|pkl)", name)
    return (1, int(match[1])) if match else (0, 0)


class CloudJobService:
    """Share one cloud execution interface between CLI and HTTP applications."""

    def __init__(
        self,
        workspace: Path | str,
        *,
        runner: CloudRunner | None = None,
        limits: CloudLimits | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.artifact_root = self.workspace / "cloud_artifacts"
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self.store = CloudJobStore(self.workspace / "cloud_jobs.db")
        self.limits = limits or CloudLimits()
        self.runner = runner or SandcoveryRunner(
            limits=self.limits,
            artifact_root=self.artifact_root,
        )
        # Injecting a runner is useful for tests and alternate backends. The
        # service remains responsible for durable status updates in either case.
        self.runner._status_listener = self._status_changed  # type: ignore[attr-defined]
        self.runner._log_listener = self._log_changed  # type: ignore[attr-defined]

    def _status_changed(self, status: CloudJobStatus) -> None:
        self.store.update(status)

    def _log_changed(self, event: CloudLogEvent) -> None:
        # The runner writes execution.log; this hook intentionally leaves log
        # formatting to the transport and does not persist credentials.
        del event

    def _recover_runner(self, job_id: str) -> bool:
        recover = getattr(self.runner, "recover_job", None)
        if recover is None:
            return False
        recover(self.store.get_job(job_id), self.store.get_status(job_id))
        return True

    def submit_job(self, job: CloudJob) -> CloudJobStatus:
        active = [
            item
            for item in self.store.list_statuses()
            if item.status in {"queued", "creating", "running"}
            or (item.sandbox_id is not None and not item.sandbox_destroyed)
        ]
        if len(active) >= self.limits.max_concurrent_jobs:
            raise CloudQuotaError("maximum concurrent cloud jobs reached")
        job = replace(job, local_directory=self.artifact_root / job.job_id)
        self.store.create(job)
        try:
            return self.runner.submit_job(job)
        except Exception as exc:
            status = self.store.get_status(job.job_id)
            error = (
                exc.to_dict()
                if isinstance(exc, CloudError)
                else {
                    "code": "cloud_submission_failed",
                    "message": redact_text(exc, environment_secrets()),
                    "details": {},
                }
            )
            error = redact_mapping(error, environment_secrets())
            self.store.update(replace(status, status="failed", error=error))
            directory = self.artifact_root / job.job_id
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "failure.json").write_text(
                json.dumps(error, indent=2, default=str), encoding="utf-8"
            )
            raise

    def get_job(self, job_id: str) -> CloudJob:
        return self.store.get_job(job_id)

    def get_job_status(self, job_id: str) -> CloudJobStatus:
        try:
            status = self.runner.get_job_status(job_id)
        except KeyError:
            # A new runner/process can reconstruct a handle from durable state.
            persisted = self.store.get_status(job_id)
            if not self._recover_runner(job_id):
                return persisted
            status = self.runner.get_job_status(job_id)
        self.store.update(status)
        return status

    def list_jobs(self) -> list[CloudJobStatus]:
        return self.store.list_statuses()

    @staticmethod
    def _read_events(path: Path) -> Iterator[CloudLogEvent]:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    continue
                yield CloudLogEvent(
                    stream=payload.get("stream", "system"),
                    data=payload.get("data", ""),
                    timestamp=payload.get("timestamp") or CloudLogEvent("system", "").timestamp,
                )
            except (TypeError, ValueError, json.JSONDecodeError):
                continue

    def stream_logs(self, job_id: str) -> Iterator[CloudLogEvent]:
        try:
            yield from self.runner.stream_logs(job_id)
            return
        except KeyError:
            if self._recover_runner(job_id):
                yield from self.runner.stream_logs(job_id)
                return
        path = self.artifact_root / job_id / "execution.log"
        if not path.exists():
            raise KeyError(f"Cloud job logs not found: {job_id}")
        yield from self._read_events(path)

    def log_snapshot(self, job_id: str) -> list[CloudLogEvent]:
        """Read currently persisted logs without waiting for a live stream."""

        self.store.get_status(job_id)
        path = self.artifact_root / job_id / "execution.log"
        return list(self._read_events(path)) if path.exists() else []

    def cancel_job(self, job_id: str) -> CloudJobStatus:
        try:
            status = self.runner.cancel_job(job_id)
        except KeyError:
            if not self._recover_runner(job_id):
                raise
            status = self.runner.cancel_job(job_id)
        self.store.update(status)
        return status

    def download_artifacts(self, job_id: str, destination: Path | None = None) -> list[Path]:
        target = Path(destination) if destination is not None else self.artifact_root / job_id
        try:
            return self.runner.download_artifacts(job_id, target)
        except (KeyError, CloudArtifactError) as exc:
            if isinstance(exc, KeyError) and self._recover_runner(job_id):
                try:
                    return self.runner.download_artifacts(job_id, target)
                except (KeyError, CloudError):
                    pass
            # Return only artifacts with a persisted manifest. A partial transfer
            # must not be presented as a successful download after a failure.
            manifest = target / "artifacts.json"
            if manifest.exists():
                try:
                    records = json.loads(manifest.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    records = []
                files = []
                if isinstance(records, list):
                    for item in records:
                        if not isinstance(item, dict) or not item.get("local_path"):
                            continue
                        path = Path(item["local_path"])
                        if not path.is_absolute():
                            path = target / path
                        try:
                            path = path.resolve()
                            path.relative_to(target.resolve())
                        except (OSError, ValueError):
                            continue
                        if path.is_file():
                            files.append(path)
                if files:
                    return files
            if isinstance(exc, KeyError):
                raise CloudArtifactError(f"cloud artifacts not found: {job_id}") from None
            raise

    def cleanup_sandbox(self, job_id: str) -> None:
        try:
            self.runner.cleanup_sandbox(job_id)
        except KeyError:
            if self._recover_runner(job_id):
                self.runner.cleanup_sandbox(job_id)
            else:
                status = self.store.get_status(job_id)
                if not status.sandbox_destroyed:
                    raise
                return
        self.store.update(self.store.get_status(job_id))

    def resume_job(self, job_id: str, checkpoint: Path | None = None) -> CloudJobStatus:
        """Create a new job with persisted state and a checkpoint for resumption.

        TrainKit workers receive ``TRAINKIT_RESUME_CHECKPOINT`` and, when the
        persisted result contains one, ``TRAINKIT_RESUME_EXPERIMENT_ID``. Other
        runners can consume the same environment variables in their command.
        """

        original = self.store.get_job(job_id)
        status = self.store.get_status(job_id)
        if checkpoint is None:
            candidates = []
            for item in status.artifacts:
                if not item.get("local_path"):
                    continue
                path = Path(item["local_path"])
                if path.name.lower() == "best.pt" or not path.is_file():
                    continue
                if path.suffix.lower() in {
                    ".pt",
                    ".pth",
                    ".pkl",
                    ".joblib",
                    ".bin",
                    ".safetensors",
                }:
                    candidates.append(path)
            if not candidates:
                raise CloudArtifactError("no persisted checkpoint is available for resume")
            checkpoint = max(reversed(candidates), key=_checkpoint_priority)
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise CloudArtifactError(f"checkpoint does not exist: {checkpoint}")
        remote = f"/workspace/checkpoints/resume/{checkpoint.name}"

        # Restore the original artifact layout as well as the resume copy. The
        # worker uses the database and artifact records to locate its experiment.
        files_by_remote = {item.remote_path: item for item in original.files}
        experiment_id = status.metrics.get("experiment_id")
        for item in status.artifacts:
            local_path = item.get("local_path")
            remote_path = item.get("remote_path")
            if not local_path or not remote_path or not Path(local_path).is_file():
                continue
            try:
                input_file = CloudFile(Path(local_path), remote_path)
            except (TypeError, ValueError):
                continue
            # Directory downloads are recorded once per file. Restore every
            # file to its original remote path so TrainKit can find checkpoints.
            files_by_remote[remote_path] = input_file
            if Path(local_path).name == "trainkit.db":
                files_by_remote.setdefault(
                    "/workspace/trainkit.db", CloudFile(Path(local_path), "/workspace/trainkit.db")
                )
            if Path(local_path).name == "cloud_result.json":
                try:
                    payload = json.loads(Path(local_path).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    payload = {}
                if isinstance(payload, dict) and payload.get("experiment_id"):
                    experiment_id = str(payload["experiment_id"])
        files_by_remote[remote] = CloudFile(checkpoint, remote)
        environment = f"TRAINKIT_RESUME_CHECKPOINT={shlex.quote(remote)}"
        if experiment_id:
            environment = (
                f"TRAINKIT_RESUME_EXPERIMENT_ID={shlex.quote(str(experiment_id))} " + environment
            )
        command = f"{environment} {original.command}"
        resumed = CloudJob(
            name=f"{original.name}-resume",
            command=command,
            config=original.config,
            files=tuple(files_by_remote.values()),
            artifacts=original.artifacts,
            resume_from=remote,
        )
        return self.submit_job(resumed)

    def quota(self) -> dict[str, object]:
        statuses = self.list_jobs()
        active = [item for item in statuses if item.status in {"queued", "creating", "running"}]
        return {
            "limits": self.limits.model_dump(mode="json"),
            "active_jobs": len(active),
            "max_concurrent_jobs": self.limits.max_concurrent_jobs,
            "reserved_vcpu_hours": sum(item.estimated_vcpu_hours for item in active),
            "jobs": [item.to_dict() for item in statuses],
        }

    def close(self) -> None:
        close = getattr(self.runner, "close", None)
        if close is not None:
            close()


__all__ = ["CloudJobService"]
