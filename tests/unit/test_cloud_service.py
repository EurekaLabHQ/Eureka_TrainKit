"""Persistent cloud-service tests using an in-memory runner."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from trainkit.cloud import (
    CloudArtifactError,
    CloudJob,
    CloudJobService,
    CloudJobStatus,
    CloudLimits,
    CloudLogEvent,
    CloudQuotaError,
)
from trainkit.cloud.runner import CloudRunner


class StubRunner(CloudRunner):
    def __init__(self) -> None:
        self.statuses: dict[str, CloudJobStatus] = {}
        self.submitted: list[CloudJob] = []
        self._status_listener = None
        self._log_listener = None

    def submit_job(self, job: CloudJob) -> CloudJobStatus:
        self.submitted.append(job)
        status = CloudJobStatus(
            job_id=job.job_id,
            status="completed",
            sandbox_id="sandbox-test",
            sandbox_destroyed=True,
        )
        self.statuses[job.job_id] = status
        if self._status_listener is not None:
            self._status_listener(status)
        return status

    def get_job_status(self, job_id: str) -> CloudJobStatus:
        if job_id not in self.statuses:
            raise KeyError(job_id)
        return self.statuses[job_id]

    def stream_logs(self, job_id: str):
        if job_id not in self.statuses:
            raise KeyError(job_id)
        yield CloudLogEvent("stdout", "persisted log")

    def cancel_job(self, job_id: str) -> CloudJobStatus:
        return self.get_job_status(job_id)

    def download_artifacts(self, job_id: str, destination: Path) -> list[Path]:
        raise KeyError(job_id)

    def cleanup_sandbox(self, job_id: str) -> None:
        return None


def _job() -> CloudJob:
    return CloudJob(name="persistent", command="python3 -u train.py")


def _persist_artifacts(service: CloudJobService, job_id: str) -> Path:
    directory = service.artifact_root / job_id
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoints" / "final.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"checkpoint")
    (directory / "execution.log").write_text(
        json.dumps({"stream": "stdout", "data": "persisted log"}) + "\n",
        encoding="utf-8",
    )
    records = [
        {
            "remote_path": "/workspace/artifacts/checkpoints/final.pt",
            "local_path": str(checkpoint),
            "size_bytes": checkpoint.stat().st_size,
            "sha256": "test",
        }
    ]
    (directory / "artifacts.json").write_text(json.dumps(records), encoding="utf-8")
    status = service.store.get_status(job_id)
    service.store.update(replace(status, artifacts=records))
    return checkpoint


def test_service_recovers_status_logs_and_artifacts_after_restart(tmp_path: Path) -> None:
    first = CloudJobService(tmp_path, runner=StubRunner())
    job = _job()
    first.submit_job(job)
    checkpoint = _persist_artifacts(first, job.job_id)

    restarted = CloudJobService(tmp_path, runner=StubRunner())
    assert restarted.get_job_status(job.job_id).status == "completed"
    assert [event.data for event in restarted.stream_logs(job.job_id)] == ["persisted log"]
    assert restarted.download_artifacts(job.job_id) == [checkpoint]


def test_resume_uses_persisted_checkpoint_and_quotes_remote_path(tmp_path: Path) -> None:
    service = CloudJobService(tmp_path, runner=StubRunner())
    job = _job()
    service.submit_job(job)
    checkpoint = _persist_artifacts(service, job.job_id)
    checkpoint.rename(checkpoint.with_name("final checkpoint.pt"))
    moved = checkpoint.with_name("final checkpoint.pt")
    records = service.store.get_status(job.job_id).artifacts
    records[0]["local_path"] = str(moved)
    service.store.update(replace(service.store.get_status(job.job_id), artifacts=records))
    (service.artifact_root / job.job_id / "artifacts.json").write_text(
        json.dumps(records), encoding="utf-8"
    )

    resumed = service.resume_job(job.job_id)
    submitted = service.runner.submitted[-1]
    assert resumed.job_id != job.job_id
    assert submitted.resume_from == "/workspace/checkpoints/resume/final checkpoint.pt"
    assert (
        "TRAINKIT_RESUME_CHECKPOINT='/workspace/checkpoints/resume/final checkpoint.pt'"
        in submitted.command
    )
    assert submitted.files[-1].remote_path == submitted.resume_from


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["final.pt", "checkpoint_epoch_0002.pt", "best.pt"], "final.pt"),
        (["best.pt", "final.pt", "training_log.jsonl"], "final.pt"),
        (
            ["checkpoint_epoch_0010.pt", "checkpoint_epoch_0002.pt", "best.pt"],
            "checkpoint_epoch_0010.pt",
        ),
        (["training_log.jsonl", "best.pt"], None),
    ],
)
def test_cloud_resume_selects_training_checkpoint(
    tmp_path: Path, names: list[str], expected: str | None
) -> None:
    service = CloudJobService(tmp_path, runner=StubRunner())
    job = _job()
    service.submit_job(job)
    directory = service.artifact_root / job.job_id / "checkpoints"
    directory.mkdir(parents=True)
    records = []
    for name in names:
        path = directory / name
        path.write_bytes(b"artifact")
        records.append(
            {"remote_path": f"/workspace/artifacts/checkpoints/{name}", "local_path": str(path)}
        )
    service.store.update(replace(service.store.get_status(job.job_id), artifacts=records))
    if expected is None:
        with pytest.raises(CloudArtifactError, match="no persisted checkpoint"):
            service.resume_job(job.job_id)
        assert len(service.runner.submitted) == 1
        return
    service.resume_job(job.job_id)
    submitted = service.runner.submitted[-1]
    assert submitted.resume_from == f"/workspace/checkpoints/resume/{expected}"
    assert "/workspace/artifacts/checkpoints/best.pt" in {f.remote_path for f in submitted.files}


def test_persisted_manifest_cannot_return_files_outside_job_directory(tmp_path: Path) -> None:
    service = CloudJobService(tmp_path, runner=StubRunner())
    job = _job()
    service.submit_job(job)
    directory = service.artifact_root / job.job_id
    directory.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"secret")
    (directory / "artifacts.json").write_text(
        json.dumps([{"local_path": str(outside)}]), encoding="utf-8"
    )

    with pytest.raises(CloudArtifactError):
        service.download_artifacts(job.job_id)
    assert outside.read_bytes() == b"secret"


def test_persisted_active_job_counts_toward_concurrency(tmp_path: Path) -> None:
    first = CloudJobService(tmp_path, runner=StubRunner())
    job = _job()
    first.submit_job(job)
    status = first.store.get_status(job.job_id)
    first.store.update(
        replace(status, status="running", sandbox_id="sandbox-active", sandbox_destroyed=False)
    )

    restarted = CloudJobService(
        tmp_path, runner=StubRunner(), limits=CloudLimits(max_concurrent_jobs=1)
    )
    with pytest.raises(CloudQuotaError):
        restarted.submit_job(_job())
    assert restarted.runner.submitted == []


def test_resume_restores_all_persisted_artifact_paths(tmp_path: Path) -> None:
    service = CloudJobService(tmp_path, runner=StubRunner())
    job = _job()
    service.submit_job(job)
    directory = service.artifact_root / job.job_id
    checkpoint = directory / "artifacts" / "exp-1" / "checkpoints" / "run-1" / "final.pt"
    database = directory / "artifacts" / "trainkit.db"
    result = directory / "artifacts" / "cloud_result.json"
    for path in (checkpoint, database, result):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"state")
    result.write_text('{"experiment_id": "exp-1"}', encoding="utf-8")
    records = [
        {
            "remote_path": "/workspace/artifacts/exp-1/checkpoints/run-1/final.pt",
            "local_path": str(checkpoint),
            "size_bytes": checkpoint.stat().st_size,
            "sha256": "test",
        },
        {
            "remote_path": "/workspace/artifacts/trainkit.db",
            "local_path": str(database),
            "size_bytes": database.stat().st_size,
            "sha256": "test",
        },
        {
            "remote_path": "/workspace/artifacts/cloud_result.json",
            "local_path": str(result),
            "size_bytes": result.stat().st_size,
            "sha256": "test",
        },
    ]
    service.store.update(replace(service.store.get_status(job.job_id), artifacts=records))

    resumed = service.resume_job(job.job_id)
    submitted = service.runner.submitted[-1]
    remote_files = {item.remote_path for item in submitted.files}
    assert resumed.job_id != job.job_id
    assert "/workspace/artifacts/exp-1/checkpoints/run-1/final.pt" in remote_files
    assert "/workspace/artifacts/trainkit.db" in remote_files
    assert "/workspace/trainkit.db" in remote_files
    assert "/workspace/artifacts/cloud_result.json" in remote_files
    assert "TRAINKIT_RESUME_EXPERIMENT_ID=exp-1" in submitted.command
    assert submitted.files[-1].remote_path == submitted.resume_from
