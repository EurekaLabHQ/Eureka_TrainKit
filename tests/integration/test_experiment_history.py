"""Integration tests for persistent evaluation and experiment history."""

import json
import sqlite3
from pathlib import Path

import pytest

from trainkit.core.config import DatasetConfig, ExperimentConfig
from trainkit.core.interfaces import TrainingEvent, TrainingResult
from trainkit.evaluation import EvalLab
from trainkit.experiments import ExperimentManager


def _config(name: str = "history") -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        dataset=DatasetConfig(name="memory-data", source_type="memory", source="inline"),
        training={"random_state": 17},
    )


def test_metrics_logs_and_runs_survive_restart(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    manager = ExperimentManager(workspace)
    experiment_id = manager.create(_config())
    run_id = manager.start_run(experiment_id)
    manager.record_evaluation(
        experiment_id,
        EvalLab().evaluate([0, 0, 1, 1], [0, 1, 1, 1]),
        run_id=run_id,
    )
    manager.record_log(experiment_id, "evaluation complete", run_id=run_id)
    manager.finish_run(run_id, experiment_id, "completed")

    restarted = ExperimentManager(workspace)
    details = restarted.get_details(experiment_id)
    assert details is not None
    assert details["status"] == "completed"
    assert details["metrics"]["accuracy"] == pytest.approx(0.75)
    assert details["metrics"]["f1"] == pytest.approx(0.8)
    assert [entry["message"] for entry in details["logs"]] == [
        "evaluation details",
        "evaluation complete",
    ]
    assert details["runs"][0]["id"] == run_id
    assert len(details["metric_history"]) == 4


def test_migrate_legacy_checkpoints_and_isolate_run_copies(tmp_path: Path) -> None:
    manager = ExperimentManager(tmp_path)
    experiment = manager.create(_config())
    first = manager.start_run(experiment)
    original = manager.artifacts.save_artifact(
        experiment, f"checkpoints/run-{first}/final.pt", b"old"
    )
    with sqlite3.connect(tmp_path / "trainkit.db") as db:
        db.executescript("""
            DROP TABLE run_inputs;
            DROP TABLE experiment_checkpoints;
            CREATE TABLE experiment_checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT NOT NULL REFERENCES experiments(id),
                run_id TEXT REFERENCES runs(id), name TEXT NOT NULL, path TEXT NOT NULL,
                epoch INTEGER, step INTEGER, metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL, UNIQUE (experiment_id, name));
            CREATE INDEX idx_checkpoints_experiment ON experiment_checkpoints(experiment_id);
        """)
        db.execute(
            """INSERT INTO experiment_checkpoints VALUES
            (42, ?, ?, 'final.pt', ?, 3, 12, '{"best":true}', '2026-01-01')""",
            (experiment, first, f"checkpoints/run-{first}/final.pt"),
        )

    manager = ExperimentManager(tmp_path)
    for value in (b"new", b"latest"):
        run = manager.start_run(experiment)
        external = tmp_path / "final.pt"
        external.write_bytes(value)
        manager.record_training_result(
            experiment, TrainingResult(model=None, checkpoints=[str(external)]), run_id=run
        )
    again = ExperimentManager(tmp_path)
    rows = again.get_checkpoints(experiment)
    assert len(rows) == 3
    assert rows[0]["id"] == 42 and rows[0]["metadata"] == {"best": True}
    assert rows[0]["epoch"] == 3 and rows[0]["step"] == 12
    assert rows[0]["created_at"] == "2026-01-01"
    assert original.read_bytes() == b"old"
    for row, value in zip(rows, (b"old", b"new", b"latest"), strict=True):
        assert row["path"] == f"checkpoints/run-{row['run_id']}/final.pt"
        assert again.artifacts.load_artifact(experiment, row["path"]) == value
    for _ in range(2):
        again.associate_checkpoint(experiment, "final.pt", external)
    assert len(again.get_checkpoints(experiment)) == 4
    with sqlite3.connect(tmp_path / "trainkit.db") as db:
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


def test_dataset_checkpoint_artifacts_and_report(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_text("x,y\n1,0\n", encoding="utf-8")
    original = source.read_bytes()
    checkpoint = tmp_path / "checkpoint.bin"
    checkpoint.write_bytes(b"weights")
    manager = ExperimentManager(tmp_path / "workspace")
    experiment_id = manager.create(_config())
    run_id = manager.start_run(experiment_id)

    dataset = manager.associate_dataset(
        experiment_id, "memory-data", "v1", source_path=source, metadata={"rows": 1}
    )
    saved_checkpoint = manager.associate_checkpoint(
        experiment_id, "checkpoint.bin", checkpoint, run_id=run_id, epoch=2, step=10
    )

    assert source.read_bytes() == original
    assert checkpoint.read_bytes() == b"weights"
    stored_dataset = manager.artifacts.artifact_path(str(experiment_id), dataset["artifact_path"])
    stored_checkpoint = manager.artifacts.artifact_path(
        str(experiment_id), saved_checkpoint["path"]
    )
    assert stored_dataset.read_bytes() == original
    assert stored_checkpoint.read_bytes() == b"weights"

    report = manager.generate_report(experiment_id)
    assert report["reproducibility"]["random_state"] == 17
    assert report["reproducibility"]["dataset_versions"] == [
        {"name": "memory-data", "version": "v1"}
    ]
    saved_report = json.loads(
        manager.artifacts.load_text(str(experiment_id), report["report_artifact"])
    )
    assert saved_report["experiment"]["id"] == str(experiment_id)
    assert "# Experiment history" in manager.generate_markdown_report(experiment_id)


def test_training_result_ingestion_and_comparison(tmp_path: Path) -> None:
    manager = ExperimentManager(tmp_path / "workspace")
    first = manager.create(_config("first"))
    second = manager.create(_config("second"))
    checkpoint = tmp_path / "model.bin"
    checkpoint.write_bytes(b"model")
    run_id = manager.start_run(first)
    result = TrainingResult(
        model=object(),
        history=[{"loss": 0.4}, {"loss": 0.2}],
        events=[TrainingEvent(event_type="epoch_end", epoch=1)],
        logs=[{"message": "finished", "level": "info"}],
        checkpoints=[str(checkpoint)],
    )
    manager.record_training_result(first, result, run_id=run_id)
    manager.record_metric(second, "loss", 0.5)

    details = manager.get_details(first)
    assert details["metrics"]["loss"] == 0.2
    assert len(details["checkpoints"]) == 1
    assert {entry["message"] for entry in details["logs"]} >= {
        "finished",
        "epoch_end",
    }

    comparison = manager.compare([first, second])
    assert comparison["metrics"]["loss"][str(first)] == 0.2
    assert comparison["metrics"]["loss"][str(second)] == 0.5
    assert comparison["best"]["loss"]["experiment_id"] == str(first)
    assert manager.query(dataset_version="missing") == []


def test_association_validates_experiment_and_run(tmp_path: Path) -> None:
    manager = ExperimentManager(tmp_path / "workspace")
    experiment_id = manager.create(_config())
    with pytest.raises(KeyError, match="Experiment not found"):
        manager.record_metric("missing", "accuracy", 1.0)
    with pytest.raises(KeyError, match="Run not found"):
        manager.record_metric(experiment_id, "accuracy", 1.0, run_id="missing")
