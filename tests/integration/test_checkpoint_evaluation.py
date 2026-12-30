"""CPU regressions for restoring classifiers from training checkpoints."""

from pathlib import Path

import pytest

from trainkit.core.config import CoreConfig, ModelConfig
from trainkit.core.interfaces import DatasetSplit, TrainingResult
from trainkit.evaluation import EvalLabBackend
from trainkit.experiments.service import RunOutcome, TrainKitService
from trainkit.models import PyTorchModelAdapter
from trainkit.training import TrainingEngine
from trainkit.training.checkpoints import load_checkpoint

np = pytest.importorskip("numpy")


def _config(model_type: str, hyperparameters: dict) -> CoreConfig:
    return CoreConfig(
        project={"name": "checkpoint-evaluation"},
        dataset={
            "name": "synthetic",
            "source_type": "memory",
            "source": "inline",
            "target_column": "target",
            "options": {
                "records": [{"x": float(i), "y": float(i % 3), "target": i % 3} for i in range(30)]
            },
        },
        model=ModelConfig(name=model_type, framework="pytorch", hyperparameters=hyperparameters),
        training={"epochs": 1, "batch_size": 6, "random_state": 7},
        hardware={"device": "cpu"},
        evaluation={"metrics": ["accuracy"]},
    )


def test_mlp_evaluation_after_restart(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    workspace = tmp_path / "workspace"
    service = TrainKitService(workspace)
    config = _config("mlp", {"hidden_dims": [5]})
    trained = service.start(config)

    # Use a fresh service and the persisted checkpoint, not the in-memory model.
    restored = TrainKitService(workspace).evaluate(trained.experiment_id)

    assert restored.training.metadata["evaluation_only"]
    assert restored.resumed_from is not None
    assert restored.evaluation.metrics == trained.evaluation.metrics
    for name, value in trained.training.model.state_dict().items():
        torch.testing.assert_close(restored.training.model.state_dict()[name], value)


def _final_checkpoint(service: TrainKitService, run: RunOutcome) -> tuple[dict, Path]:
    manager = service.manager
    (row,) = [
        item
        for item in manager.get_checkpoints(run.experiment_id)
        if item["run_id"] == run.run_id and item["name"] == "final.pt"
    ]
    return row, manager.artifacts.artifact_path(run.experiment_id, row["path"])


def test_persisted_pytorch_resume_matches_continuous_training(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    config = _config("mlp", {"hidden_dims": [5], "dropout": 0.25})
    config.training.hyperparameters.update(
        optimizer="adam", scheduler="step", scheduler_params={"gamma": 0.8}
    )
    config.training.epochs = 4
    continuous = TrainKitService(tmp_path / "continuous")
    full = continuous.start(config)

    workspace = tmp_path / "split"
    config.training.epochs = 2
    first = TrainKitService(workspace).start(config)
    restarted = TrainKitService(workspace)
    source, source_path = _final_checkpoint(restarted, first)
    resumed = restarted.resume(
        first.experiment_id, checkpoint_name="final.pt", checkpoint_run_id=first.run_id
    )
    assert resumed.resumed_from == str(source_path)
    assert resumed.run_id != first.run_id
    assert (source["epoch"], source["step"]) == (2, 8)
    assert (resumed.training.epochs, resumed.training.steps) == (4, 16)
    assert resumed.training.metadata["resume_mode"] == "epoch_boundary"
    assert resumed.training.metadata["resumed_from_epoch"] == source["epoch"]
    assert resumed.training.metadata["resumed_from_step"] == source["step"]

    history = first.training.history + resumed.training.history
    for actual, expected in zip(history, full.training.history, strict=True):
        assert actual == pytest.approx(expected, rel=1e-6, abs=1e-7)
    assert resumed.evaluation.metrics == pytest.approx(full.evaluation.metrics)
    torch.testing.assert_close(
        resumed.training.model.state_dict(), full.training.model.state_dict(), rtol=1e-6, atol=1e-7
    )

    # Reopen the workspace again to verify the recorded inputs and the new artifact.
    persisted = TrainKitService(workspace)
    manager = persisted.manager
    (dataset,) = manager.get_datasets(first.experiment_id)
    (reference_dataset,) = continuous.manager.get_datasets(full.experiment_id)
    split_checksum = dataset["metadata"]["split"]["split_checksum"]
    assert split_checksum == reference_dataset["metadata"]["split"]["split_checksum"]
    for run in (first, resumed):
        record = manager.get_run(run.run_id)
        assert record["status"] == "completed"
        assert record["dataset_id"] == dataset["id"]
        assert record["dataset_version"] == dataset["version"]
        assert manager.get_metrics(run.experiment_id, run_id=run.run_id) == pytest.approx(
            run.metrics
        )
    assert manager.get_run(resumed.run_id)["source_checkpoint_id"] == source["id"]

    final, path = _final_checkpoint(persisted, resumed)
    assert (final["epoch"], final["step"]) == (4, 16)
    assert path != source_path
    # Only load checkpoints created by this test in its temporary workspace.
    actual = load_checkpoint(path, trusted=True)
    expected = load_checkpoint(_final_checkpoint(continuous, full)[1], trusted=True)
    assert (actual["epoch"], actual["step"]) == (expected["epoch"], expected["step"]) == (4, 16)
    assert expected["optimizer_state_dict"]["state"] and expected["scheduler_state_dict"]
    for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-6, atol=1e-7)


def test_persisted_pytorch_resume_rejects_missing_artifact(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    first = TrainKitService(tmp_path).start(_config("mlp", {"hidden_dims": [5]}))
    restarted = TrainKitService(tmp_path)
    _, path = _final_checkpoint(restarted, first)
    path.unlink()

    with pytest.raises(FileNotFoundError, match="Checkpoint artifact does not exist"):
        restarted.resume(first.experiment_id, checkpoint_name="final.pt")
    assert [run["id"] for run in restarted.manager.list_runs(first.experiment_id)] == [first.run_id]


def test_service_resume_keeps_best_weights_from_previous_run(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    service = TrainKitService(tmp_path)
    config = _config("mlp", {"hidden_dims": [5]})
    config.training.epochs = 2
    config.training.hyperparameters["early_stopping"] = {"patience": 2, "min_delta": 100}
    first = service.start(config)
    restored = TrainKitService(tmp_path).resume(first.experiment_id)
    assert restored.training.epochs == 3 and restored.training.early_stopped
    assert restored.training.metadata["best_epoch"] == 1
    best = service.evaluate(
        first.experiment_id, checkpoint_name="best.pt", checkpoint_run_id=first.run_id
    )
    torch.testing.assert_close(
        restored.training.model.state_dict(), best.training.model.state_dict()
    )
    assert restored.evaluation.metrics == best.evaluation.metrics


def test_v1_pytorch_evaluates_and_warns_on_approximate_resume(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    service = TrainKitService(tmp_path)
    first = service.start(_config("mlp", {"hidden_dims": [5]}))
    _, path = service._checkpoint_path(first.experiment_id, "final.pt")
    payload = load_checkpoint(path, trusted=True)
    payload["format_version"] = 1
    del payload["training_state"], payload["checkpoint_kind"]
    torch.save(payload, path)
    restarted = TrainKitService(tmp_path)
    evaluated = restarted.evaluate(first.experiment_id)
    torch.testing.assert_close(
        evaluated.training.model.state_dict(), first.training.model.state_dict()
    )
    with pytest.warns(RuntimeWarning, match="resume is approximate"):
        resumed = restarted.resume(first.experiment_id)
    assert resumed.training.metadata["resume_mode"] == "legacy_approximate"
    assert resumed.training.epochs == 2


@pytest.mark.parametrize("source", ["memory", "csv"])
def test_resume_keeps_both_final_checkpoints_after_restart(tmp_path: Path, source: str) -> None:
    torch = pytest.importorskip("torch")
    service = TrainKitService(tmp_path)
    config = _config("mlp", {"hidden_dims": [5]})
    if source == "csv":
        path = tmp_path / "samples.csv"
        path.write_text(
            "x,y,target\n" + "".join(f"{i},{i % 3},{i % 3}\n" for i in range(30)), encoding="utf-8"
        )
        config.dataset = config.dataset.model_copy(
            update={"source_type": "csv", "source": str(path), "options": {}}
        )
    first = service.start(config)
    if source == "csv":
        path.write_text("other,target\n1,0\n2,1\n", encoding="utf-8")
    experiment = first.experiment_id
    _, original = service._checkpoint_path(experiment, "final.pt")
    before = original.read_bytes()
    (dataset,) = service.manager.get_datasets(experiment)
    service.manager.associate_dataset(experiment, "synthetic", "zzz-other")
    second = service.resume(experiment, checkpoint_name="final.pt")
    if source == "csv":
        path.unlink()
    assert second.run_id != first.run_id
    assert original.read_bytes() == before
    restarted = TrainKitService(tmp_path)
    finals = [
        row for row in restarted.manager.get_checkpoints(experiment) if row["name"] == "final.pt"
    ]
    assert [row["run_id"] for row in finals] == [first.run_id, second.run_id]
    assert [row["epoch"] for row in finals] == [1, 2]
    assert restarted._checkpoint_path(experiment, "final.pt")[0] == finals[-1]
    assert restarted.manager.get_run(second.run_id)["source_checkpoint_id"] == finals[0]["id"]
    for row, run in zip(finals, [first, second], strict=True):
        assert row["path"] == f"checkpoints/run-{run.run_id}/final.pt"
        restored = restarted.evaluate(
            experiment, checkpoint_run_id=run.run_id, checkpoint_name="final.pt"
        )
        assert restarted.manager.get_run(run.run_id)["dataset_version"] == dataset["version"]
        evaluation_run = restarted.manager.get_run(restored.run_id)
        assert evaluation_run["source_checkpoint_id"] == row["id"]
        assert evaluation_run["dataset_version"] == dataset["version"]
        assert restored.resumed_from == str(
            restarted.manager.artifacts.artifact_path(experiment, row["path"])
        )
        torch.testing.assert_close(
            restored.training.model.state_dict(), run.training.model.state_dict()
        )
    assert restarted.export_model(experiment, checkpoint_name=finals[0]["path"])["source"] == str(
        original
    )
    with pytest.raises(KeyError, match="No checkpoint"):
        restarted.evaluate(experiment, checkpoint_run_id="missing")


@pytest.mark.parametrize("legacy_payload", [False, True])
def test_cnn_checkpoint_restoration_and_evaluation(tmp_path: Path, legacy_payload: bool) -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    features = rng.random((12, 2, 8, 8), dtype=np.float32)
    labels = np.arange(12) % 3
    params = {"hidden_channels": [4], "dropout": 0.1}
    trained = TrainingEngine(
        model_type="cnn",
        framework="pytorch",
        epochs=1,
        batch_size=4,
        device="cpu",
        random_state=7,
        checkpoint_dir=tmp_path,
        model_params=params,
    ).train(features, labels)
    checkpoint = tmp_path / "final.pt"
    payload = load_checkpoint(checkpoint, trusted=True)
    assert payload["num_classes"] == payload["model_params"]["num_classes"] == 3
    assert payload["in_channels"] == payload["model_params"]["in_channels"] == 2

    if legacy_payload:
        # The service also supports checkpoints with dimensions stored only
        # in the nested config rather than duplicated at the top level.
        payload["config"]["model_params"] = payload.pop("model_params")
        payload.pop("num_classes")
        payload.pop("in_channels")
        torch.save(payload, checkpoint)
        payload = load_checkpoint(checkpoint, trusted=True)

    service = TrainKitService(tmp_path / "workspace")
    config = _config("cnn", params)
    adapter, model, _ = service._restore_for_evaluation(config, payload)

    for name, value in trained.model.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)
    original_adapter = PyTorchModelAdapter("cnn")
    np.testing.assert_array_equal(
        adapter.predict(model, features), original_adapter.predict(trained.model, features)
    )
    split = DatasetSplit(train=(features, labels), test=(features, labels))
    evaluator = EvalLabBackend()
    restored = evaluator.evaluate(adapter, TrainingResult(model=model), split, config.evaluation)
    original = evaluator.evaluate(original_adapter, trained, split, config.evaluation)
    assert restored.metrics == original.metrics


@pytest.mark.parametrize(
    ("model_type", "params", "explicit", "shape"),
    [
        ("mlp", {"input_dim": 2, "hidden_dims": [4]}, {"input_dim": 3}, (2, 3)),
        ("cnn", {"in_channels": 1, "hidden_channels": [4]}, {"in_channels": 2}, (2, 2, 8, 8)),
    ],
)
def test_adapter_explicit_dimensions_override_hyperparameters(
    model_type: str, params: dict, explicit: dict, shape: tuple[int, ...]
) -> None:
    torch = pytest.importorskip("torch")
    config = ModelConfig(name=model_type, hyperparameters={**params, "num_classes": 2})
    adapter = PyTorchModelAdapter(model_type)

    model = adapter.initialize(config, num_classes=3, **explicit)

    assert model(torch.zeros(shape)).shape == (2, 3)
    assert config.hyperparameters["num_classes"] == 2
