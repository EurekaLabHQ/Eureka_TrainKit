"""Provider-neutral cloud execution interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from .models import CloudJob, CloudJobStatus, CloudLogEvent


class CloudRunner(ABC):
    """Execution backend contract shared by local applications and cloud UIs.

    Implementations may be asynchronous. ``submit_job`` returns after the
    provider job has been accepted; callers use the other methods to observe,
    cancel, retrieve, and clean up the job.
    """

    @abstractmethod
    def submit_job(self, job: CloudJob) -> CloudJobStatus:
        """Validate and submit a job without executing paid fallback routes."""

    @abstractmethod
    def get_job_status(self, job_id: str) -> CloudJobStatus:
        """Return the latest known job and sandbox status."""

    @abstractmethod
    def stream_logs(self, job_id: str) -> Iterator[CloudLogEvent]:
        """Yield redacted log events, waiting for live output when necessary."""

    @abstractmethod
    def cancel_job(self, job_id: str) -> CloudJobStatus:
        """Cancel the workload and destroy its ephemeral sandbox."""

    @abstractmethod
    def download_artifacts(self, job_id: str, destination: Path) -> list[Path]:
        """Copy job artifacts to persistent storage outside the sandbox."""

    @abstractmethod
    def cleanup_sandbox(self, job_id: str) -> None:
        """Destroy the sandbox, tolerating an already-destroyed provider box."""


__all__ = ["CloudRunner"]
