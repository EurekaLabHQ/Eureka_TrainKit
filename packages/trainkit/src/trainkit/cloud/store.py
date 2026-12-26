"""SQLite persistence for cloud execution metadata and artifact references."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .models import CloudArtifact, CloudFile, CloudJob, CloudJobStatus, CloudResourceConfig
from .security import environment_secrets, redact_mapping

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cloud_jobs (
    job_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    sandbox_id TEXT,
    sandbox_status TEXT,
    provider TEXT,
    payer TEXT,
    estimated_cost_usd REAL,
    estimated_vcpu_hours REAL NOT NULL,
    exit_code INTEGER,
    timed_out INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    artifacts_json TEXT NOT NULL DEFAULT '[]',
    error_json TEXT,
    job_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    sandbox_destroyed INTEGER NOT NULL DEFAULT 0
);
"""


def _dumps(value: Any) -> str:
    return json.dumps(value, default=str)


def _job_payload(job: CloudJob) -> dict[str, Any]:
    return redact_mapping(
        {
            "name": job.name,
            "command": job.command,
            "config": job.config.model_dump(mode="json"),
            "job_id": job.job_id,
            "files": [
                {"local_path": str(item.local_path), "remote_path": item.remote_path}
                for item in job.files
            ],
            "artifacts": [
                {"remote_path": item.remote_path, "is_directory": item.is_directory}
                for item in job.artifacts
            ],
            "local_directory": str(job.local_directory) if job.local_directory else None,
            "resume_from": job.resume_from,
        },
        environment_secrets(),
    )


def _job_from_payload(payload: dict[str, Any]) -> CloudJob:
    return CloudJob(
        name=payload["name"],
        command=payload["command"],
        config=CloudResourceConfig.model_validate(payload["config"]),
        job_id=payload["job_id"],
        files=tuple(
            CloudFile(Path(item["local_path"]), item["remote_path"])
            for item in payload.get("files", [])
        ),
        artifacts=tuple(
            CloudArtifact(item["remote_path"], item.get("is_directory", False))
            for item in payload.get("artifacts", [])
        ),
        local_directory=Path(payload["local_directory"])
        if payload.get("local_directory")
        else None,
        resume_from=payload.get("resume_from"),
    )


class CloudJobStore:
    """A small independent store; sandbox storage is never used as metadata."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(_SCHEMA)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.path))
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def create(self, job: CloudJob) -> None:
        status = CloudJobStatus(
            job_id=job.job_id,
            estimated_vcpu_hours=job.config.estimated_vcpu_hours,
        )
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO cloud_jobs
                   (job_id, name, status, estimated_vcpu_hours, job_json, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    job.job_id,
                    job.name,
                    status.status,
                    status.estimated_vcpu_hours,
                    _dumps(_job_payload(job)),
                    status.created_at,
                    status.updated_at,
                ),
            )

    def update(self, status: CloudJobStatus) -> None:
        with self._connection() as connection:
            connection.execute(
                """UPDATE cloud_jobs SET
                   status=?, sandbox_id=?, sandbox_status=?, provider=?, payer=?,
                   estimated_cost_usd=?, estimated_vcpu_hours=?, exit_code=?, timed_out=?,
                   metrics_json=?, artifacts_json=?, error_json=?, updated_at=?,
                   sandbox_destroyed=?
                   WHERE job_id=?""",
                (
                    status.status,
                    status.sandbox_id,
                    status.sandbox_status,
                    status.provider,
                    status.payer,
                    status.estimated_cost_usd,
                    status.estimated_vcpu_hours,
                    status.exit_code,
                    int(status.timed_out),
                    _dumps(redact_mapping(status.metrics, environment_secrets())),
                    _dumps(redact_mapping(status.artifacts, environment_secrets())),
                    _dumps(redact_mapping(status.error, environment_secrets()))
                    if status.error is not None
                    else None,
                    status.updated_at,
                    int(status.sandbox_destroyed),
                    status.job_id,
                ),
            )

    def get_job(self, job_id: str) -> CloudJob:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT job_json FROM cloud_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Cloud job not found: {job_id}")
        return _job_from_payload(json.loads(row["job_json"]))

    def get_status(self, job_id: str) -> CloudJobStatus:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM cloud_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Cloud job not found: {job_id}")
        return CloudJobStatus(
            job_id=row["job_id"],
            status=row["status"],
            sandbox_id=row["sandbox_id"],
            sandbox_status=row["sandbox_status"],
            provider=row["provider"],
            payer=row["payer"],
            estimated_cost_usd=row["estimated_cost_usd"],
            estimated_vcpu_hours=row["estimated_vcpu_hours"],
            exit_code=row["exit_code"],
            timed_out=bool(row["timed_out"]),
            metrics=redact_mapping(json.loads(row["metrics_json"]), environment_secrets()),
            artifacts=redact_mapping(json.loads(row["artifacts_json"]), environment_secrets()),
            error=redact_mapping(json.loads(row["error_json"]), environment_secrets())
            if row["error_json"]
            else None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            sandbox_destroyed=bool(row["sandbox_destroyed"]),
        )

    def list_statuses(self) -> list[CloudJobStatus]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT job_id FROM cloud_jobs ORDER BY created_at DESC"
            ).fetchall()
        return [self.get_status(row["job_id"]) for row in rows]


__all__ = ["CloudJobStore"]
