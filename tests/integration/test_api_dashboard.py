"""Integration tests for the FastAPI dashboard transport layer."""

from __future__ import annotations

from pathlib import Path
from time import sleep

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from trainkit_api.app import create_app


@pytest.fixture
def client(tmp_path: Path):
    with TestClient(create_app(tmp_path / "workspace"), raise_server_exceptions=False) as value:
        yield value


def _write_csv(path: Path, rows: int = 30) -> Path:
    path.write_text(
        "x,target\n" + "".join(f"{index},{int(index >= rows // 2)}\n" for index in range(rows)),
        encoding="utf-8",
    )
    return path


def _import(client: TestClient, path: Path) -> dict:
    response = client.post("/api/datasets/import/path", json={"source": str(path)})
    assert response.status_code == 200, response.text
    return response.json()["dataset"]


def _launch(client: TestClient, dataset_id: str) -> dict:
    response = client.post(
        "/api/training/runs",
        json={
            "name": "api-integration",
            "dataset_id": dataset_id,
            "target_column": "target",
            "model": {"name": "logistic_regression", "framework": "sklearn"},
            "training": {"epochs": 1, "test_size": 0.25, "random_state": 42},
            "evaluation": {"metrics": ["accuracy", "f1"]},
        },
    )
    assert response.status_code == 202, response.text
    return response.json()


def test_project_dataset_upload_and_build(client: TestClient, tmp_path: Path) -> None:
    assert client.get("/api/health").json()["status"] == "ok"
    project = client.get("/api/project").json()
    assert project["counts"]["datasets"] == 0
    assert client.get("/api/models").status_code == 200
    hardware = client.get("/api/hardware").json()
    assert hardware["device"] == "cpu"
    assert hardware["available"] is True

    source = _write_csv(tmp_path / "source.csv")
    dataset = _import(client, source)
    assert Path(dataset["original_path"]).is_file()
    assert Path(source).is_file()
    assert client.get("/api/datasets").json()[0]["dataset_id"] == dataset["dataset_id"]
    details = client.get(f"/api/datasets/{dataset['dataset_id']}").json()
    assert details["inspection"]["fields"] == ["x", "target"]
    assert client.get(f"/api/datasets/{dataset['dataset_id']}/validate").json()["valid"] is True

    uploaded = client.post(
        "/api/datasets/import",
        files={"file": ("uploaded.csv", source.read_bytes(), "text/csv")},
        data={"name": "uploaded"},
    )
    assert uploaded.status_code == 200, uploaded.text
    assert uploaded.json()["dataset"]["name"] == "uploaded"

    built = client.post(
        "/api/datasets/build",
        json={
            "dataset_id": dataset["dataset_id"],
            "ratios": {"train": 0.7, "validation": 0.1, "test": 0.2},
            "random_state": 7,
        },
    )
    assert built.status_code == 200, built.text
    payload = built.json()
    assert len(payload["train"]) + len(payload["validation"]) + len(payload["test"]) == 30
    assert payload["version"]["random_state"] == 7


def test_live_training_evaluation_report_and_registry(client: TestClient, tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    dataset = _import(client, _write_csv(tmp_path / "training.csv"))
    job = _launch(client, dataset["dataset_id"])

    stream = f"/ws/events?job_id={job['job_id']}"
    with client.websocket_connect(stream) as socket:
        snapshot = socket.receive_json()
        assert snapshot["type"] == "job_snapshot"
        event_types = []
        for _ in range(100):
            message = socket.receive_json()
            event = message.get("event", {})
            event_types.append(event.get("event_type"))
            if event.get("event_type") in {"job_completed", "job_failed"}:
                break
        assert event_types[-1] == "job_completed", event_types
        close = socket.receive()
        assert close["type"] == "websocket.close" and close["code"] == 1000

    # A late subscriber should receive the same events and a clean close.
    with client.websocket_connect(stream) as socket:
        assert socket.receive_json()["type"] == "job_snapshot"
        assert [socket.receive_json()["event"]["event_type"] for _ in event_types] == event_types
        close = socket.receive()
        assert close["type"] == "websocket.close" and close["code"] == 1000

    for _ in range(100):
        current = client.get(f"/api/training/runs/{job['job_id']}").json()
        if current["status"] in {"completed", "failed"}:
            break
        sleep(0.02)
    assert current["status"] == "completed", current
    assert current["experiment_id"]
    assert current["run_id"]
    assert "accuracy" in current["metrics"]
    experiment_id = current["experiment_id"]

    experiments = client.get("/api/experiments").json()
    assert experiments[0]["id"] == experiment_id
    details = client.get(f"/api/experiments/{experiment_id}").json()
    assert details["metrics"]["accuracy"] == current["metrics"]["accuracy"]
    assert client.get(f"/api/experiments/{experiment_id}/runs").json()
    artifacts = client.get(f"/api/experiments/{experiment_id}/artifacts").json()
    assert artifacts["files"]

    evaluated = client.post(
        "/api/evaluation/runs",
        json={"experiment_id": experiment_id, "metrics": ["accuracy", "precision", "recall", "f1"]},
    )
    assert evaluated.status_code == 200, evaluated.text
    evaluation_payload = evaluated.json()
    assert "accuracy" in evaluation_payload["metrics"]

    # This flat report is consumed directly by EvaluationCenterPage. Preserve
    # all EvalLab fields without duplicating matrix-sized details in a second shape.
    evaluation = evaluation_payload["evaluation"]
    assert "details" not in evaluation
    assert {"accuracy", "precision", "recall", "f1"} <= set(evaluation)
    assert all(
        evaluation[name] == evaluation_payload["metrics"][name]
        for name in evaluation_payload["metrics"]
    )
    assert evaluation["average"]
    labels = evaluation["labels"]
    confusion_matrix = evaluation["confusion_matrix"]
    assert labels
    assert len(confusion_matrix) == len(labels)
    assert all(len(row) == len(labels) for row in confusion_matrix)
    assert set(evaluation["per_class"]) == {str(label) for label in labels}
    assert set(evaluation["support"]) == {str(label) for label in labels}
    assert all(
        {"precision", "recall", "f1"} <= set(values) for values in evaluation["per_class"].values()
    )

    assert client.get(f"/api/evaluation/{experiment_id}").json()["metrics"]

    registry = client.get("/api/models/registry").json()
    assert registry
    checkpoint = registry[0]
    exported = client.post(
        "/api/models/export",
        json={"experiment_id": experiment_id, "checkpoint": checkpoint["checkpoint"]},
    )
    assert exported.status_code == 200, exported.text
    assert Path(exported.json()["output"]).is_file()
    report = client.post(f"/api/experiments/{experiment_id}/reports")
    assert report.status_code == 200, report.text
    assert report.json()["report_artifact"]


def test_structured_errors_and_experiment_create_delete(client: TestClient) -> None:
    missing = client.get("/api/experiments/not-an-experiment")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"

    invalid = client.post("/api/training/runs", json={"name": "invalid"})
    assert invalid.status_code in {400, 422}
    assert invalid.json()["error"]["code"] in {"config_validation", "validation_error"}

    config = {
        "name": "metadata-only",
        "dataset": {
            "name": "inline",
            "source_type": "memory",
            "source": "inline",
            "options": {"records": [{"x": 1, "target": 0}, {"x": 2, "target": 1}]},
        },
        "model": {"name": "logistic_regression", "framework": "sklearn"},
    }
    created = client.post("/api/experiments", json={"config": config})
    assert created.status_code == 201, created.text
    experiment_id = created.json()["id"]
    assert client.get(f"/api/experiments/{experiment_id}").status_code == 200
    assert client.delete(f"/api/experiments/{experiment_id}").json() == {"deleted": True}
    assert client.get(f"/api/experiments/{experiment_id}").status_code == 404
