"""Dataset lineage and compatibility with pre-snapshot service workspaces."""

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from trainkit.core.config import CoreConfig
from trainkit.data.errors import DataValidationError
from trainkit.experiments.service import TrainKitService

pytest.importorskip("sklearn")


def _config(path: Path | None, count: int = 40) -> CoreConfig:
    records = [
        {"x": i, "colour": "red" if i % 2 else "blue", "target": i % 2} for i in range(count)
    ]
    if path:
        path.write_text(
            "x,colour,target\n"
            + "".join(f"{r['x']},{r['colour']},{r['target']}\n" for r in records),
            encoding="utf-8",
        )
    return CoreConfig(
        project={"name": "snapshots"},
        dataset={
            "name": "samples",
            "source_type": "csv" if path else "memory",
            "source": str(path) if path else "inline",
            "target_column": "target",
            "options": {} if path else {"records": records},
        },
        model={"name": "logistic_regression", "framework": "sklearn"},
        training={"random_state": 23, "test_size": 0.25},
        hardware={"device": "cpu"},
    )


@pytest.mark.parametrize("memory", [False, True])
def test_snapshot_reused_after_source_changes(
    tmp_path: Path, memory: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = None if memory else tmp_path / "samples.csv"
    config = _config(path)
    service = TrainKitService(tmp_path)
    trained = service.start(config)
    experiment = trained.experiment_id
    (dataset,) = service.manager.get_datasets(experiment)
    manifest = json.loads(service.manager.artifacts.load_text(experiment, dataset["artifact_path"]))
    assert manifest["split"]["counts"] == {"train": 30, "validation": 0, "test": 10}
    assert manifest["split"]["random_state"] == 23
    assert manifest["encoder"]["feature_columns"] == ["x", "colour"]
    assert manifest["encoder"]["target_column"] == "target"
    assert manifest["version"] == dataset["version"]
    if path:
        assert manifest["source_checksum"] == hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        config.dataset.options["records"].clear()
    replacement = _config(path, 80)
    # A later association must never change the version selected by this checkpoint.
    service.manager.associate_dataset(experiment, "samples", "zzz-unrelated")
    restarted = TrainKitService(tmp_path)
    with monkeypatch.context() as patch:

        def unexpected(*args, **kwargs):
            pytest.fail("Snapshot reuse must bypass source resolution and splitting")

        patch.setattr(restarted, "_config_records", unexpected)
        patch.setattr(restarted, "_split_records", unexpected)
        evaluated = restarted.evaluate(experiment)
        resumed = restarted.resume(experiment)
    assert evaluated.metrics == resumed.metrics == trained.evaluation.metrics
    history = restarted.manager.generate_report(experiment)
    (checkpoint,) = history["checkpoints"]
    assert checkpoint["run_id"] == trained.run_id
    assert len(history["runs"]) == 3
    for run in history["runs"]:
        assert run["dataset_version"] == dataset["version"]
        assert run["dataset_id"] == dataset["id"]
        assert run["source_checkpoint_id"] == (
            None if run["id"] == trained.run_id else checkpoint["id"]
        )
    new = restarted.start(replacement)
    (updated,) = restarted.manager.get_datasets(new.experiment_id)
    assert updated["version"] != dataset["version"]
    assert updated["metadata"]["records"] == 80
    assert updated["metadata"]["split"]["split_checksum"] != manifest["split"]["split_checksum"]
    if path:
        path.unlink()
        with pytest.raises(ValidationError, match="Dataset source file does not exist"):
            CoreConfig.model_validate(config.model_dump())
    assert TrainKitService(tmp_path).evaluate(experiment).metrics == evaluated.metrics
    assert TrainKitService(tmp_path).resume(experiment).metrics == evaluated.metrics


def test_snapshot_corruption_fails_closed(tmp_path: Path) -> None:
    service = TrainKitService(tmp_path)
    experiment = service.start(_config(tmp_path / "valid.csv")).experiment_id
    (dataset,) = service.manager.get_datasets(experiment)
    manifest = service.manager.artifacts.artifact_path(experiment, dataset["artifact_path"])
    splits = manifest.with_name("splits.json")
    original = splits.read_bytes()
    with pytest.raises(ValueError, match="Cannot replace"):
        service.manager.associate_dataset(
            experiment,
            "another",
            "v2",
            source_path=tmp_path / "valid.csv",
            artifact_path=f"datasets/{dataset['version']}/splits.json",
        )
    assert splits.read_bytes() == original
    values = json.loads(original)
    values["train"].reverse()
    splits.write_text(json.dumps(values), encoding="utf-8")
    for operation in (service.resume, service.evaluate):
        with pytest.raises(DataValidationError, match="split checksum mismatch"):
            operation(experiment)
    splits.write_bytes(original)
    with pytest.raises(ValueError, match="Cannot replace"):
        service.manager.associate_dataset(
            experiment, dataset["name"], dataset["version"], metadata={}
        )
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(DataValidationError, match="manifest checksum mismatch"):
        service.resume(experiment)
    manifest.unlink()
    with pytest.raises(DataValidationError, match="invalid dataset snapshot"):
        service.evaluate(experiment)
    assert len(service.manager.list_runs(experiment)) == 1


@pytest.mark.parametrize("memory", [False, True])
def test_migrate_and_verify_legacy_dataset(tmp_path: Path, memory: bool) -> None:
    path = None if memory else tmp_path / "data.csv"
    service = TrainKitService(tmp_path)
    trained = service.start(_config(path))
    experiment = trained.experiment_id
    (dataset,) = service.manager.get_datasets(experiment)
    metadata = dataset["metadata"]
    del metadata["manifest_sha256"]
    artifact = None
    if path:
        artifact = f"datasets/samples/{dataset['version']}/data.csv"
        saved = service.manager.artifacts.save_artifact(experiment, artifact, path.read_bytes())
        path.unlink()
    # Restore RB-04's schema and exact legacy association shape (no manifest or run binding).
    with sqlite3.connect(tmp_path / "trainkit.db") as db:
        db.execute("DROP TABLE run_inputs")
        db.execute(
            "UPDATE experiment_datasets SET artifact_path=?, metadata_json=?",
            (artifact, json.dumps(metadata)),
        )
    migrated = TrainKitService(tmp_path)
    assert migrated.manager.get_run(trained.run_id)["dataset_version"] == dataset["version"]
    assert migrated.evaluate(experiment).metrics == trained.evaluation.metrics
    assert TrainKitService(tmp_path).resume(experiment).metrics == trained.evaluation.metrics
    if path:
        _config(saved, 80)
        with pytest.raises(DataValidationError, match="checksum mismatch"):
            migrated.evaluate(experiment)
    assert migrated.manager.metadata.delete_experiment(experiment)
    with sqlite3.connect(tmp_path / "trainkit.db") as db:
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


def test_ambiguous_legacy_version_is_never_guessed(tmp_path: Path) -> None:
    service = TrainKitService(tmp_path)
    experiment = service.start(_config(None)).experiment_id
    service.manager.associate_dataset(experiment, "samples", "another")
    with sqlite3.connect(tmp_path / "trainkit.db") as db:
        db.execute("DROP TABLE run_inputs")
    with pytest.raises(DataValidationError, match="no unambiguous dataset"):
        TrainKitService(tmp_path).resume(experiment)


def test_run_cannot_mix_experiments_or_versions(tmp_path: Path) -> None:
    service = TrainKitService(tmp_path)
    manager = service.manager
    experiment = service.start(_config(None)).experiment_id
    (checkpoint,) = manager.get_checkpoints(experiment)
    other_version = manager.associate_dataset(experiment, "samples", "another")
    other_experiment = manager.create(_config(None))
    unrelated = manager.associate_dataset(other_experiment, "samples", "foreign")
    run = manager.start_run(experiment)
    with pytest.raises(ValueError, match="same experiment and version"):
        manager.metadata.bind_run_inputs(run, unrelated["id"])
    with pytest.raises(ValueError, match="same experiment and version"):
        manager.metadata.bind_run_inputs(run, other_version["id"], checkpoint["id"])
    assert manager.get_run(run)["dataset_id"] is None
