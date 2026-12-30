"""Synthetic CPU integration tests for both training paths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trainkit.core.interfaces import DatasetSplit, TrainingResult
from trainkit.models import PyTorchModelAdapter, SklearnModelAdapter
from trainkit.training import (
    EarlyStoppingConfig,
    TrainingCallback,
    TrainingEngine,
)
from trainkit.training.checkpoints import (
    load_checkpoint,
    restore_sklearn_checkpoint,
    restore_torch_checkpoint,
)

np = pytest.importorskip("numpy")


def _classification_data() -> tuple[object, object]:
    features = np.linspace(-2.0, 2.0, 40, dtype=np.float32).reshape(-1, 1)
    labels = (features[:, 0] > 0).astype(np.int64)
    return features, labels


def test_trusted_sklearn_adapter_round_trip(tmp_path: Path) -> None:
    linear = pytest.importorskip("sklearn.linear_model")
    features, labels = _classification_data()
    model = linear.LogisticRegression().fit(features, labels)
    path = tmp_path / "model.pkl"
    SklearnModelAdapter().save(path, model)
    restored = SklearnModelAdapter().load(path, trusted=True)
    np.testing.assert_array_equal(restored.predict(features), model.predict(features))


def test_trusted_torch_adapter_round_trip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    adapter = PyTorchModelAdapter()
    model = adapter.initialize(input_dim=1, num_classes=2)
    path = tmp_path / "model.pt"
    adapter.save(path, model)
    restored = PyTorchModelAdapter().load(path, trusted=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict())


class RecordingCallback(TrainingCallback):
    def __init__(self) -> None:
        self.epochs: list[int] = []
        self.batches = 0

    def on_epoch_end(self, event) -> None:
        self.epochs.append(event.epoch)

    def on_batch_end(self, event) -> None:
        self.batches += 1


def test_logistic_regression_checkpoint_events_and_logs(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    features, labels = _classification_data()
    result = TrainingEngine(
        model_type="logistic_regression",
        checkpoint_dir=tmp_path,
        random_state=7,
    ).train(features, labels, validation_data=(features, labels))

    assert isinstance(result, TrainingResult)
    assert result.epochs == 1
    assert result.steps == 1
    assert result.history[0]["accuracy"] >= 0.95
    assert result.model.predict(features).shape == labels.shape
    assert {"train_started", "epoch_end", "checkpoint_saved", "train_completed"} <= {
        event.event_type for event in result.events
    }
    assert len(result.logs) == len(result.events)
    log_records = [
        json.loads(line)
        for line in (tmp_path / "training_log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(log_records) == len(result.events)

    payload = load_checkpoint(result.checkpoints[0], trusted=True)
    assert payload["epoch"] == 1
    assert payload["step"] == 1
    assert payload["model_weights"] is not None
    assert payload["optimizer_state_dict"] is None
    assert payload["scheduler_state_dict"] is None
    assert payload["random_state"]["python"]
    assert payload["config"]["model_type"] == "logistic_regression"
    restored = restore_sklearn_checkpoint(payload)
    assert restored.predict(features).shape == labels.shape


def test_random_forest_accepts_dataset_split() -> None:
    pytest.importorskip("sklearn")
    features, labels = _classification_data()
    split = DatasetSplit(train=(features, labels), test=(features, labels))
    result = TrainingEngine(
        model_type="random_forest",
        model_params={"n_estimators": 6, "max_depth": 3},
        random_state=3,
    ).train(split)

    assert result.metadata["model_type"] == "random_forest"
    assert result.metadata["batch_mode"] == "full_batch"
    assert result.history[0]["val_accuracy"] >= 0.95
    assert result.model.predict(features).shape == labels.shape


def test_mlp_training_loop_callbacks_and_checkpoint_state(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from trainkit.models import MLP

    features, labels = _classification_data()
    callback = RecordingCallback()
    observed = []
    engine = TrainingEngine(
        model_type="mlp",
        framework="pytorch",
        epochs=3,
        batch_size=4,
        learning_rate=0.05,
        optimizer="sgd",
        scheduler="step",
        scheduler_params={"gamma": 0.9},
        early_stopping=EarlyStoppingConfig(patience=3),
        checkpoint_dir=tmp_path,
        model_params={"hidden_dims": [8]},
        device="cpu",
        callbacks=[callback],
    )
    engine.subscribe(observed.append)
    result = engine.train(features, labels, validation_data=(features, labels))

    assert result.epochs == 3
    assert result.steps == 3 * 10
    assert len(result.history) == 3
    assert callback.epochs == [1, 2, 3]
    assert callback.batches == result.steps
    assert len(observed) == len(result.events)
    assert result.metadata["optimizer"] == "sgd"
    assert result.metadata["scheduler"] == "step"
    assert (tmp_path / "final.pt").is_file()

    payload = load_checkpoint(tmp_path / "final.pt", trusted=True)
    assert payload["epoch"] == result.epochs
    assert payload["step"] == result.steps
    assert payload["model_state_dict"]
    assert payload["optimizer_state_dict"] is not None
    assert payload["scheduler_state_dict"] is not None
    assert payload["random_state"]["torch"] is not None
    assert payload["config"]["learning_rate"] == 0.05

    restored_model = MLP(input_dim=1, num_classes=2, hidden_dims=[8])
    optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.05)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    restore_torch_checkpoint(payload, restored_model, optimizer=optimizer, scheduler=scheduler)
    assert restored_model.network[0].out_features == 8


def test_cnn_training_on_cpu_and_adapter_prediction() -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    features = rng.random((12, 1, 8, 8), dtype=np.float32)
    labels = (features.mean(axis=(1, 2, 3)) > 0.5).astype(np.int64)
    result = TrainingEngine(
        model_type="cnn",
        framework="pytorch",
        epochs=2,
        batch_size=4,
        device="cpu",
        model_params={"hidden_channels": [4]},
        random_state=4,
    ).train(features, labels, validation_data=(features, labels))

    assert result.epochs == 2
    assert result.steps == 6
    assert result.history[-1]["val_loss"] >= 0
    adapter = PyTorchModelAdapter("cnn")
    predictions = adapter.predict(result.model, features[:4])
    assert predictions.shape == (4,)


def test_keyword_inputs_and_mse_loss() -> None:
    pytest.importorskip("torch")
    features = np.linspace(-1, 1, 20, dtype=np.float32).reshape(-1, 1)
    targets = (2 * features[:, 0] + 1).astype(np.float32)
    result = TrainingEngine(
        model_type="mlp",
        framework="pytorch",
        epochs=1,
        batch_size=4,
        loss="mse",
        device="cpu",
        model_params={"hidden_dims": [4]},
    ).train(
        X_train=features,
        y_train=targets,
        X_val=features,
        y_val=targets,
    )

    assert result.metadata["loss"] == "mse"
    assert result.steps == 5
    assert result.history[0]["val_loss"] >= 0


def test_pytorch_seed_reproduces_training() -> None:
    pytest.importorskip("torch")
    features, labels = _classification_data()

    def run() -> TrainingResult:
        return TrainingEngine(
            model_type="mlp",
            framework="pytorch",
            epochs=2,
            batch_size=4,
            random_state=123,
            device="cpu",
            model_params={"hidden_dims": [4]},
        ).train(features, labels)

    assert run().history == run().history
