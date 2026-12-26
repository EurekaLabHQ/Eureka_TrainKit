"""Mocked HTTP/WebSocket tests for optional cloud routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from trainkit.cloud import CloudJobStatus, CloudLogEvent, CloudQuotaError
from trainkit_api.app import create_app


class FakeCloudService:
    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.jobs: dict[str, CloudJobStatus] = {}
        self.submitted: list[Any] = []
        self.logs: list[CloudLogEvent] = [CloudLogEvent("stdout", "hello")]

    def submit_job(self, job: Any) -> CloudJobStatus:
        self.submitted.append(job)
        status = CloudJobStatus(job_id=job.job_id, status="queued")
        self.jobs[job.job_id] = status
        return status

    def list_jobs(self) -> list[CloudJobStatus]:
        return list(self.jobs.values())

    def get_job_status(self, job_id: str) -> CloudJobStatus:
        if job_id not in self.jobs:
            raise KeyError(job_id)
        return self.jobs[job_id]

    def log_snapshot(self, job_id: str) -> list[CloudLogEvent]:
        self.get_job_status(job_id)
        return self.logs

    def cancel_job(self, job_id: str) -> CloudJobStatus:
        self.get_job_status(job_id)
        self.jobs[job_id] = CloudJobStatus(job_id=job_id, status="cancelled")
        return self.jobs[job_id]

    def resume_job(self, job_id: str, checkpoint: Path | None = None) -> CloudJobStatus:
        self.get_job_status(job_id)
        return CloudJobStatus(job_id="resumed-job", status="queued")

    def download_artifacts(self, job_id: str) -> list[Path]:
        self.get_job_status(job_id)
        path = self.workspace / "cloud_artifacts" / job_id / "model.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"model")
        return [path]

    def cleanup_sandbox(self, job_id: str) -> None:
        self.get_job_status(job_id)

    def quota(self) -> dict[str, Any]:
        return {
            "active_jobs": 0,
            "max_concurrent_jobs": 1,
            "reserved_vcpu_hours": 0.0,
            "limits": {},
        }


@pytest.fixture
def cloud_client(tmp_path: Path):
    workspace = tmp_path / "workspace"
    app = create_app(workspace)
    fake = FakeCloudService(workspace)
    app.state.cloud_service = fake
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, fake, workspace


def test_cloud_job_lifecycle_routes(cloud_client) -> None:
    client, fake, _workspace = cloud_client
    assert client.get("/api/cloud/jobs").json() == []
    created = client.post("/api/cloud/jobs", json={"command": "echo hello"})
    assert created.status_code == 202, created.text
    job_id = created.json()["job_id"]
    assert fake.submitted[0].command == "echo hello"
    assert client.get(f"/api/cloud/jobs/{job_id}").json()["status"] == "queued"
    assert client.get(f"/api/cloud/jobs/{job_id}/logs").json()["events"][0]["data"] == "hello"
    assert client.get(f"/api/cloud/jobs/{job_id}/artifacts").json()["artifacts"] == []
    downloaded = client.post(f"/api/cloud/jobs/{job_id}/artifacts")
    assert downloaded.status_code == 200
    assert downloaded.json()["files"][0].endswith("model.pt")
    assert client.post(f"/api/cloud/jobs/{job_id}/cancel").json()["status"] == "cancelled"
    assert (
        client.post(f"/api/cloud/jobs/{job_id}/resume", json={}).json()["job_id"] == "resumed-job"
    )
    assert client.post(f"/api/cloud/jobs/{job_id}/cleanup").json() == {"cleaned": True}
    assert client.get("/api/cloud/quota").json()["active_jobs"] == 0


def test_cloud_training_route_packages_workspace_dataset(cloud_client) -> None:
    client, fake, workspace = cloud_client
    (workspace / "data.csv").write_text("x,label\n1,no\n2,yes\n", encoding="utf-8")
    response = client.post(
        "/api/cloud/training",
        json={
            "config": {
                "project": {"name": "api-cloud", "root": str(workspace)},
                "dataset": {
                    "name": "data",
                    "source_type": "csv",
                    "source": "data.csv",
                    "target_column": "label",
                },
                "model": {"name": "logistic_regression", "framework": "sklearn"},
                "hardware": {"device": "cpu"},
            }
        },
    )
    assert response.status_code == 202, response.text
    job = fake.submitted[-1]
    assert {item.remote_path for item in job.files} >= {"/workspace/data/dataset.csv"}


def test_cloud_training_rejects_dataset_outside_workspace(cloud_client, tmp_path: Path) -> None:
    client, fake, workspace = cloud_client
    outside = tmp_path / "outside.csv"
    outside.write_text("x,label\n1,no\n2,yes\n", encoding="utf-8")
    response = client.post(
        "/api/cloud/training",
        json={
            "config": {
                "project": {"name": "api-cloud", "root": str(workspace)},
                "dataset": {"name": "data", "source_type": "csv", "source": str(outside)},
                "model": {"name": "logistic_regression", "framework": "sklearn"},
            }
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "cloud_configuration"
    assert fake.submitted == []


def test_cloud_websocket_sends_snapshot_logs_and_terminal_status(cloud_client) -> None:
    client, fake, _workspace = cloud_client
    fake.jobs["job-1"] = CloudJobStatus(job_id="job-1", status="completed")
    with client.websocket_connect("/ws/cloud/events?job_id=job-1") as socket:
        assert socket.receive_json()["type"] == "job_snapshot"
        assert socket.receive_json()["type"] == "log_event"
        assert socket.receive_json()["type"] == "job_status"


def test_cloud_errors_are_structured(cloud_client) -> None:
    client, fake, _workspace = cloud_client

    def fail(_job):
        raise CloudQuotaError("quota exhausted")

    fake.submit_job = fail
    response = client.post("/api/cloud/jobs", json={"command": "echo hello"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "cloud_quota_exceeded"
