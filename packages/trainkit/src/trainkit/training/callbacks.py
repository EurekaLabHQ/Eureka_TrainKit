"""Training callbacks and validation-based early stopping."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from ..core.interfaces import TrainingEvent
from .config import EarlyStoppingConfig


class TrainingCallback:
    """Base class for callbacks; all hooks are optional.

    Hooks receive a :class:`TrainingEvent`. A callback can set
    ``stop_training = True`` in ``on_epoch_end`` to request a cooperative stop.
    """

    stop_training = False

    def on_train_begin(self, event: TrainingEvent) -> None:
        pass

    def on_epoch_begin(self, event: TrainingEvent) -> None:
        pass

    def on_batch_end(self, event: TrainingEvent) -> None:
        pass

    def on_epoch_end(self, event: TrainingEvent) -> None:
        pass

    def on_checkpoint(self, event: TrainingEvent) -> None:
        pass

    def on_train_end(self, event: TrainingEvent) -> None:
        pass

    def on_train_failed(self, event: TrainingEvent) -> None:
        pass


Callback = TrainingCallback


class EarlyStopping(TrainingCallback):
    """Track a monitored metric and optionally restore the best weights.

    The engine calls ``update`` once per epoch. The callback hook is also
    provided for standalone callback-list use; engine-managed instances are
    invoked only once to avoid double updates.
    """

    def __init__(
        self,
        config: EarlyStoppingConfig | None = None,
        **overrides: Any,
    ) -> None:
        values = config.model_dump() if config is not None else {}
        values.update(overrides)
        self.config = EarlyStoppingConfig.model_validate(values)
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.num_bad_epochs = 0
        self.should_stop = False
        self._best_state: dict[str, Any] | None = None

    @property
    def patience(self) -> int:
        return self.config.patience

    def state_dict(self) -> dict[str, Any]:
        """Include the best weights even when they came from an earlier run."""
        return {
            "config": self.config.model_dump(),
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "num_bad_epochs": self.num_bad_epochs,
            "should_stop": self.should_stop,
            "best_state_dict": self._best_state,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state["config"] != self.config.model_dump():
            raise ValueError("Early-stopping configuration differs from the checkpoint")
        self.best_score = state["best_score"]
        self.best_epoch = state["best_epoch"]
        self.num_bad_epochs = state["num_bad_epochs"]
        self.should_stop = self.stop_training = state["should_stop"]
        self._best_state = copy.deepcopy(state["best_state_dict"])

    def _score(self, metrics: dict[str, Any]) -> float:
        monitor = self.config.monitor
        if monitor not in metrics and monitor == "val_loss" and "loss" in metrics:
            monitor = "loss"
        if monitor not in metrics:
            raise ValueError(f"Early-stopping metric {self.config.monitor!r} is missing")
        return float(metrics[monitor])

    def update(
        self,
        metrics: dict[str, Any],
        epoch: int,
        model: Any = None,
    ) -> bool:
        score = self._score(metrics)
        if self.best_score is None:
            improved = True
        elif self.config.mode == "min":
            improved = score < self.best_score - self.config.min_delta
        else:
            improved = score > self.best_score + self.config.min_delta

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.num_bad_epochs = 0
            if model is not None and hasattr(model, "state_dict"):
                self._best_state = copy.deepcopy(model.state_dict())
        else:
            self.num_bad_epochs += 1

        if not improved and self.num_bad_epochs >= self.config.patience:
            self.should_stop = True
        return self.should_stop

    def restore_best_weights(self, model: Any) -> bool:
        if self._best_state is None or not hasattr(model, "load_state_dict"):
            return False
        model.load_state_dict(self._best_state)
        return True

    def on_epoch_end(self, event: TrainingEvent) -> None:
        model = event.details.get("model")
        self.update(event.metrics, event.epoch or 0, model=model)
        if self.should_stop:
            self.stop_training = True


EarlyStoppingCallback = EarlyStopping


__all__ = ["Callback", "EarlyStopping", "EarlyStoppingCallback", "TrainingCallback"]
