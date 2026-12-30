"""Shared event, callback, logging, and result runtime for trainers."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from ..core.interfaces import TrainingEvent, TrainingResult
from .callbacks import EarlyStopping, TrainingCallback
from .checkpoints import CheckpointManager, _json_safe
from .config import TrainingEngineConfig
from .errors import CheckpointError, TrainingError

EventListener = Callable[[TrainingEvent], None]


class TrainingLogger:
    """Append JSON-friendly training events to a local JSONL file."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None

    def write(self, record: Mapping[str, Any]) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(_json_safe(record), ensure_ascii=False) + "\n")
        except OSError as exc:
            raise TrainingError(
                f"Unable to write training log {self.path}: {exc}",
                code="log_error",
                stage="logging",
                details={"path": str(self.path)},
            ) from exc


class TrainingRun:
    """Mutable state for one synchronous training invocation."""

    def __init__(
        self,
        config: TrainingEngineConfig,
        *,
        callbacks: Iterable[TrainingCallback | Callable[[TrainingEvent], None]] | None = None,
        listeners: Iterable[EventListener] | None = None,
        checkpoint_dir: str | Path | None = None,
        log_file: str | Path | None = None,
    ) -> None:
        self.config = config
        supplied_callbacks = list(callbacks or [])
        self.early_stopping: EarlyStopping | None = None
        if config.early_stopping is not None:
            candidate = (
                config.early_stopping
                if isinstance(config.early_stopping, EarlyStopping)
                else EarlyStopping(config.early_stopping)
            )
            if candidate.config.enabled:
                self.early_stopping = candidate
        self.callbacks: list[TrainingCallback | Callable[[TrainingEvent], None]] = []
        for callback in supplied_callbacks:
            if isinstance(callback, EarlyStopping):
                if self.early_stopping is None and callback.config.enabled:
                    self.early_stopping = callback
                # Engine-managed early stopping is updated explicitly below.
                continue
            self.callbacks.append(callback)
        self.listeners = list(listeners or [])
        self.events: list[TrainingEvent] = []
        self.logs: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.checkpoints: list[str] = []
        self.stop_training = False

        directory = checkpoint_dir if checkpoint_dir is not None else config.checkpoint_dir
        self.checkpoint_manager = CheckpointManager(directory) if directory is not None else None
        log_path = log_file if log_file is not None else config.log_file
        if log_path is None and directory is not None:
            log_path = Path(directory) / "training_log.jsonl"
        self.logger = TrainingLogger(log_path)

    def restore_early_stopping(self, state: Mapping[str, Any] | None) -> None:
        if (state is None) != (self.early_stopping is None):
            raise CheckpointError("Early stopping must be configured as in the checkpoint")
        if state is not None and self.early_stopping is not None:
            if not isinstance(state, Mapping) or state.get("best_state_dict") is None:
                raise CheckpointError("Missing early-stopping best weights")
            try:
                self.early_stopping.load_state_dict(state)
            except (KeyError, ValueError, TypeError) as exc:
                raise CheckpointError(f"Invalid early-stopping state: {exc}") from exc
            self.stop_training = self.early_stopping.should_stop

    def emit(
        self,
        event_type: str,
        *,
        epoch: int | None = None,
        step: int | None = None,
        metrics: Mapping[str, Any] | None = None,
        details: Mapping[str, Any] | None = None,
        hook: str | None = None,
    ) -> TrainingEvent:
        event = TrainingEvent(
            event_type=event_type,
            epoch=epoch,
            step=step,
            metrics={key: float(value) for key, value in dict(metrics or {}).items()},
            details=_json_safe(dict(details or {})),
        )
        self.events.append(event)
        record = event.to_dict()
        self.logs.append(record)
        self.logger.write(record)
        for listener in tuple(self.listeners):
            try:
                listener(event)
            except Exception:
                # Progress observers must not change the training outcome.
                continue
        if hook is not None:
            self._notify(hook, event)
        return event

    def _notify(self, hook: str, event: TrainingEvent) -> None:
        for callback in tuple(self.callbacks):
            method = getattr(callback, hook, None)
            if callable(method):
                method(event)
            elif callable(callback):
                callback(event)
            if getattr(callback, "stop_training", False):
                self.stop_training = True

    def checkpoint(
        self,
        model: Any,
        *,
        framework: str,
        model_type: str,
        epoch: int,
        step: int,
        optimizer: Any = None,
        scheduler: Any = None,
        loader_generator: Any = None,
        metrics: Mapping[str, Any] | None = None,
        filename: str | None = None,
    ) -> Path | None:
        if self.checkpoint_manager is None:
            return None
        path = self.checkpoint_manager.save(
            model,
            framework=framework,
            model_type=model_type,
            config=self.config,
            epoch=epoch,
            step=step,
            optimizer=optimizer,
            scheduler=scheduler,
            loader_generator=loader_generator,
            early_stopping=self.early_stopping,
            metrics=metrics,
            filename=filename,
        )
        self.checkpoints.append(str(path))
        self.emit(
            "checkpoint_saved",
            epoch=epoch,
            step=step,
            metrics=metrics,
            details={"path": str(path), "filename": path.name},
            hook="on_checkpoint",
        )
        return path

    def result(
        self,
        model: Any,
        *,
        framework: str,
        model_type: str,
        epochs: int,
        steps: int,
        metadata: Mapping[str, Any] | None = None,
    ) -> TrainingResult:
        details = dict(metadata or {})
        details.update(
            {
                "framework": framework,
                "model_type": model_type,
                "config": self.config.model_dump(mode="json"),
                "early_stopped": bool(self.stop_training),
            }
        )
        return TrainingResult(
            model=model,
            metadata=details,
            history=list(self.history),
            events=list(self.events),
            checkpoints=list(self.checkpoints),
            logs=list(self.logs),
            epochs=epochs,
            steps=steps,
        )


__all__ = ["EventListener", "TrainingLogger", "TrainingRun"]
