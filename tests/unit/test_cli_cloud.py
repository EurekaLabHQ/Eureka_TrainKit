"""CLI tests for the optional cloud command group."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from typer.testing import CliRunner

from trainkit.cloud import CloudJobStatus, CloudQuotaError
from trainkit_cli import cloud as cloud_cli
from trainkit_cli.app import app

runner = CliRunner()


class FakeCloudService:
    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.submitted: list[Any] = []

    def submit_job(self, job: Any) -> CloudJobStatus:
        self.submitted.append(job)
        return CloudJobStatus(job_id=job.job_id, status="queued")

    def list_jobs(self) -> list[CloudJobStatus]:
        return [CloudJobStatus(job_id="job-1", status="completed")]

    def get_job_status(self, job_id: str) -> CloudJobStatus:
        return CloudJobStatus(job_id=job_id, status="completed")

    def stream_logs(self, job_id: str):
        from trainkit.cloud import CloudLogEvent

        yield CloudLogEvent("stdout", "log line")

    def cancel_job(self, job_id: str) -> CloudJobStatus:
        return CloudJobStatus(job_id=job_id, status="cancelled")

    def download_artifacts(self, job_id: str, destination: Path | None = None) -> list[Path]:
        return []

    def cleanup_sandbox(self, job_id: str) -> None:
        return None

    def resume_job(self, job_id: str, checkpoint: Path | None = None) -> CloudJobStatus:
        return CloudJobStatus(job_id="resumed", status="queued")

    def quota(self) -> dict[str, Any]:
        return {"active_jobs": 0, "max_concurrent_jobs": 1, "reserved_vcpu_hours": 0, "limits": {}}


def test_cloud_jobs_and_run_json(monkeypatch, tmp_path: Path) -> None:
    fake = FakeCloudService(tmp_path)
    monkeypatch.setattr(cloud_cli, "_service", lambda: fake)
    result = runner.invoke(app, ["cloud", "jobs", "--json"])
    assert result.exit_code == 0, result.output
    assert "job-1" in result.output

    result = runner.invoke(
        app,
        ["cloud", "run", "echo hello", "--image", "registry.example/trainkit:cpu", "--json"],
    )
    assert result.exit_code == 0, result.output
    assert fake.submitted[-1].command == "echo hello"
    assert fake.submitted[-1].config.image == "registry.example/trainkit:cpu"
    assert "queued" in result.output


def test_cloud_structured_error(monkeypatch, tmp_path: Path) -> None:
    fake = FakeCloudService(tmp_path)

    def fail(_job):
        raise CloudQuotaError("quota exhausted")

    fake.submit_job = fail
    monkeypatch.setattr(cloud_cli, "_service", lambda: fake)
    result = runner.invoke(app, ["cloud", "run", "echo hello"])
    assert result.exit_code == 1
    assert "cloud_quota_exceeded" in result.output
    assert "quota exhausted" in result.output


def test_cloud_train_uses_shared_training_adapter(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "data.csv").write_text("x,label\n1,no\n2,yes\n", encoding="utf-8")
    config = {
        "project": {"name": "cli-cloud", "root": str(tmp_path)},
        "dataset": {
            "name": "data",
            "source_type": "csv",
            "source": "data.csv",
            "target_column": "label",
        },
        "model": {"name": "logistic_regression", "framework": "sklearn"},
        "hardware": {"device": "cpu"},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    fake = FakeCloudService(tmp_path)
    monkeypatch.setattr(cloud_cli, "_service", lambda: fake)

    result = runner.invoke(app, ["cloud", "train", "--config", str(config_path), "--json"])
    assert result.exit_code == 0, result.output
    job = fake.submitted[-1]
    assert job.config.image == "python:3.12"
    assert any(item.remote_path == "/workspace/data/dataset.csv" for item in job.files)


def test_cloud_setup_requires_explicit_opt_in(monkeypatch, tmp_path: Path) -> None:
    fake = FakeCloudService(tmp_path)
    monkeypatch.setattr(cloud_cli, "_service", lambda: fake)
    result = runner.invoke(
        app,
        ["cloud", "run", "echo hello", "--setup-command", "echo setup"],
    )
    assert result.exit_code == 1
    assert "allow-dependency-install" in result.output
    assert fake.submitted == []
