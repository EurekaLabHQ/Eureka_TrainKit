"""Native scikit-learn training backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.config import CoreConfig
from ..core.interfaces import (
    DatasetSplit,
    HardwareContext,
    ModelAdapter,
    TrainingBackend,
    TrainingResult,
)
from ..models.common import as_numpy
from .config import TrainingEngineConfig
from .errors import TrainingError
from .runtime import EventListener, TrainingRun


class SklearnTrainer:
    """Fit a scikit-learn classifier and produce the unified training result.

    scikit-learn estimators own their native optimization loop. This backend
    records one full-batch fit as epoch/step 1 rather than simulating epochs or
    mini-batches that the estimator did not perform.
    """

    def __init__(
        self,
        config: TrainingEngineConfig,
        *,
        callbacks: list[Any] | None = None,
        listeners: list[EventListener] | None = None,
        checkpoint_dir: str | Path | None = None,
        log_file: str | Path | None = None,
    ) -> None:
        self.config = config
        self.run = TrainingRun(
            config,
            callbacks=callbacks,
            listeners=listeners,
            checkpoint_dir=checkpoint_dir,
            log_file=log_file,
        )

    @staticmethod
    def _metrics(model: Any, features: Any, targets: Any, prefix: str = "") -> dict[str, float]:
        from sklearn.metrics import accuracy_score, log_loss

        predictions = model.predict(features)
        metrics = {f"{prefix}accuracy": float(accuracy_score(targets, predictions))}
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)
            labels = getattr(model, "classes_", None)
            kwargs = {"labels": labels} if labels is not None else {}
            metrics[f"{prefix}loss"] = float(log_loss(targets, probabilities, **kwargs))
        else:
            metrics[f"{prefix}loss"] = 0.0
        return metrics

    def train(
        self,
        model: Any,
        features: Any,
        targets: Any,
        *,
        validation_data: tuple[Any, Any] | None = None,
        model_type: str = "logistic_regression",
    ) -> TrainingResult:
        try:
            x_train = as_numpy(features)
            y_train = as_numpy(targets).reshape(-1)
            if x_train.ndim == 1:
                x_train = x_train.reshape(-1, 1)
            if x_train.shape[0] == 0 or x_train.shape[0] != y_train.shape[0]:
                raise ValueError("Training features and targets must have the same non-zero length")
            if len(set(y_train.tolist())) < 2:
                raise ValueError("Classification training requires at least two classes")
            x_validation = y_validation = None
            if validation_data is not None:
                x_validation, y_validation = validation_data
                x_validation = as_numpy(x_validation)
                y_validation = as_numpy(y_validation).reshape(-1)
                if x_validation.ndim == 1:
                    x_validation = x_validation.reshape(-1, 1)
                if x_validation.shape[0] == 0 or x_validation.shape[0] != y_validation.shape[0]:
                    raise ValueError(
                        "Validation features and targets must have the same non-zero length"
                    )

            self.run.emit(
                "train_started",
                details={"framework": "sklearn", "model_type": model_type, "device": "cpu"},
                hook="on_train_begin",
            )
            self.run.emit("epoch_started", epoch=1, step=0, hook="on_epoch_begin")
            model.fit(x_train, y_train)
            step = 1
            # A native estimator fit consumes the complete training set in one
            # full-batch call; no fictitious mini-batch events are generated.
            self.run.emit(
                "batch_end",
                epoch=1,
                step=step,
                details={"batch": 1, "batches": 1, "mode": "full_batch"},
                hook="on_batch_end",
            )
            metrics = self._metrics(model, x_train, y_train)
            if validation_data is not None:
                metrics.update(self._metrics(model, x_validation, y_validation, prefix="val_"))
            record = {"epoch": 1, "step": step, **metrics}
            self.run.history.append(record)
            self.run.emit(
                "epoch_end",
                epoch=1,
                step=step,
                metrics=metrics,
                details={"batches": 1, "mode": "full_batch"},
                hook="on_epoch_end",
            )
            if self.run.early_stopping is not None:
                stopped = self.run.early_stopping.update(metrics, 1, model=model)
                if stopped:
                    self.run.stop_training = True
                    self.run.emit(
                        "early_stopping",
                        epoch=1,
                        step=step,
                        metrics=metrics,
                        details={"best_epoch": self.run.early_stopping.best_epoch},
                    )
            self.run.checkpoint(
                model,
                framework="sklearn",
                model_type=model_type,
                epoch=1,
                step=step,
                metrics=metrics,
            )
            self.run.emit(
                "train_completed",
                epoch=1,
                step=step,
                metrics=metrics,
                details={
                    "native_fit": True,
                    "requested_epochs": self.config.epochs,
                    "best_epoch": self.run.early_stopping.best_epoch
                    if self.run.early_stopping is not None
                    else 1,
                },
                hook="on_train_end",
            )
            return self.run.result(
                model,
                framework="sklearn",
                model_type=model_type,
                epochs=1,
                steps=1,
                metadata={
                    "native_fit": True,
                    "requested_epochs": self.config.epochs,
                    "batch_mode": "full_batch",
                    "best_epoch": self.run.early_stopping.best_epoch
                    if self.run.early_stopping is not None
                    else 1,
                },
            )
        except Exception as exc:
            error = (
                exc
                if isinstance(exc, TrainingError)
                else TrainingError(str(exc), details={"exception_type": type(exc).__name__})
            )
            self.run.emit(
                "train_failed",
                details={"error": error.to_dict()},
                hook="on_train_failed",
            )
            raise error from (exc if error is not exc else None)


class SklearnTrainingBackend(TrainingBackend):
    """Core ``TrainingBackend`` adapter backed by :class:`TrainingEngine`."""

    @property
    def name(self) -> str:
        return "sklearn"

    def train(
        self,
        model: ModelAdapter,
        split: DatasetSplit,
        config: CoreConfig,
        hardware: HardwareContext,
    ) -> TrainingResult:
        from .engine import TrainingEngine

        engine = TrainingEngine(config=config, model=model, device=hardware.device)
        return engine.train(split, hardware=hardware)


TraditionalTrainer = SklearnTrainer
SklearnTrainerBackend = SklearnTrainingBackend


__all__ = [
    "SklearnTrainer",
    "SklearnTrainerBackend",
    "SklearnTrainingBackend",
    "TraditionalTrainer",
]
