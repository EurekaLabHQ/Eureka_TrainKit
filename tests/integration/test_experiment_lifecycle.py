"""Integration tests: ExperimentManager wired to SQLite + filesystem storage.

These exercise the real storage components together (no mocks), using
temporary workspaces. No training adapters are involved.
"""

from pathlib import Path

from trainkit.core.config import DatasetConfig, ExperimentConfig, TrainingConfig
from trainkit.experiments import ExperimentManager


def make_config(name: str = "integration-exp") -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        description="Integration test experiment",
        dataset=DatasetConfig(
            name="iris",
            source_type="hf",
            source="uci-ml/iris",
            target_column="species",
        ),
        training=TrainingConfig(trainer="sklearn-random-forest", evaluator="accuracy"),
        tags=["integration"],
    )


def test_full_experiment_lifecycle(tmp_path: Path) -> None:
    manager = ExperimentManager(tmp_path / "workspace")

    experiment_id = manager.create(make_config())
    assert manager.get(experiment_id)["status"] == "pending"

    run_id = manager.start_run(experiment_id)
    assert manager.get(experiment_id)["status"] == "running"

    manager.finish_run(run_id, experiment_id, "completed", metrics={"accuracy": 0.91})
    assert manager.get(experiment_id)["status"] == "completed"

    runs = manager.list_runs(experiment_id)
    assert len(runs) == 1
    assert runs[0]["metrics"]["accuracy"] == 0.91

    # Artifact storage works against the same workspace.
    manager.artifacts.save_text(experiment_id, "reports/summary.txt", "done")
    assert manager.artifacts.load_text(experiment_id, "reports/summary.txt") == "done"

    # Config round-trips through SQLite unchanged.
    stored = manager.get(experiment_id)["config"]
    assert stored["dataset"]["source"] == "uci-ml/iris"
    assert stored["training"]["trainer"] == "sklearn-random-forest"


def test_failed_run_marks_experiment_failed(tmp_path: Path) -> None:
    manager = ExperimentManager(tmp_path / "workspace")
    experiment_id = manager.create(make_config("failure-exp"))
    run_id = manager.start_run(experiment_id)

    manager.finish_run(run_id, experiment_id, "failed", error="adapter missing")

    assert manager.get(experiment_id)["status"] == "failed"
    assert manager.get_run(run_id)["error"] == "adapter missing"


def test_experiments_isolated_per_workspace(tmp_path: Path) -> None:
    manager_a = ExperimentManager(tmp_path / "ws-a")
    manager_b = ExperimentManager(tmp_path / "ws-b")

    manager_a.create(make_config("in-a"))

    assert len(manager_a.list()) == 1
    assert len(manager_b.list()) == 0
