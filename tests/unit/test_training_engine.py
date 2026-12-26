"""Dependency-light tests for training configuration and callbacks."""

from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from trainkit.core.config import TrainingConfig
from trainkit.core.interfaces import TrainingResult
from trainkit.training import EarlyStopping, EarlyStoppingConfig, TrainingEngineConfig
from trainkit.training.checkpoints import capture_random_state, restore_random_state
from trainkit.training.runtime import TrainingRun


def test_engine_config_accepts_core_training_config() -> None:
    config = TrainingEngineConfig.from_value(
        TrainingConfig(
            epochs=4,
            batch_size=8,
            learning_rate=0.2,
            hyperparameters={"optimizer": "sgd", "n_estimators": 5},
        )
    )
    assert config.epochs == 4
    assert config.batch_size == 8
    assert config.learning_rate == 0.2
    assert config.optimizer == "sgd"
    assert config.model_params == {"n_estimators": 5}


def test_engine_config_infers_framework_and_validates_combinations() -> None:
    assert TrainingEngineConfig(framework="pytorch").model_type == "mlp"
    assert TrainingEngineConfig(model_type="cnn").framework == "pytorch"
    with pytest.raises(ValidationError):
        TrainingEngineConfig(model_type="mlp", framework="sklearn")
    with pytest.raises(ValidationError):
        TrainingEngineConfig(epochs=0)


def test_early_stopping_patience_and_best_epoch() -> None:
    early_stopping = EarlyStopping(patience=1)
    assert not early_stopping.update({"loss": 1.0}, epoch=1)
    assert early_stopping.best_epoch == 1
    assert early_stopping.update({"loss": 1.0}, epoch=2)
    assert early_stopping.should_stop
    assert early_stopping.best_epoch == 1

    immediate = EarlyStopping(patience=0)
    assert not immediate.update({"loss": 1.0}, epoch=1)
    assert immediate.update({"loss": 2.0}, epoch=2)


def test_disabled_early_stopping_config_is_inactive() -> None:
    config = TrainingEngineConfig(
        early_stopping=EarlyStoppingConfig(enabled=False),
    )
    assert TrainingRun(config).early_stopping is None


def test_early_stopping_callback_can_be_configured_directly() -> None:
    callback = EarlyStopping(patience=1)
    config = TrainingEngineConfig(early_stopping=callback)
    assert TrainingRun(config).early_stopping is callback
    assert config.model_dump(mode="json")["early_stopping"]["patience"] == 1


def test_training_result_remains_backward_compatible() -> None:
    result = TrainingResult(model="fitted")
    assert result.model == "fitted"
    assert result.history == []
    assert result.final_metrics == {}
    assert result.epochs == 0
    assert result.steps == 0
    assert not result.early_stopped


def test_random_state_round_trip() -> None:
    state = capture_random_state()
    expected = random.random()
    restore_random_state(state)
    assert random.random() == expected
