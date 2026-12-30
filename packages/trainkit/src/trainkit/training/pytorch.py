"""CPU-friendly PyTorch training loops for MLP and CNN classifiers."""

from __future__ import annotations

import random
from collections.abc import Mapping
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
from ..models.common import unique_values
from ..models.pytorch import require_torch
from .checkpoints import restore_loader_state, restore_random_state, restore_torch_checkpoint
from .config import TrainingEngineConfig
from .errors import TrainingError
from .runtime import EventListener, TrainingRun

_REGRESSION_LOSSES = {"mse", "mean_squared_error", "mae", "l1"}


def _seed_everything(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch = require_torch()
    torch.manual_seed(seed)
    try:
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _resolve_device(requested: str) -> tuple[str, dict[str, Any]]:
    """Resolve through runtime checks, never assuming accelerator compatibility."""
    torch = require_torch()
    from ..hardware import HardwareDetector

    detector = HardwareDetector(torch_module=torch, system_probe=False)
    info = detector.select(requested or "auto")
    device = info.device
    # ROCm PyTorch exposes devices through the CUDA compatibility API.
    tensor_device = "cuda" if device == "rocm" else device
    return tensor_device, {
        "requested_device": requested or "auto",
        "resolved_device": device,
        "fallback_from": info.get("fallback_from"),
        "backend": info.backend,
    }


def _features_tensor(torch: Any, data: Any, model_type: str, device: str) -> Any:
    if torch.is_tensor(data):
        tensor = data.detach().to(dtype=torch.float32)
    else:
        tensor = torch.as_tensor(data, dtype=torch.float32)
    if model_type == "mlp":
        if tensor.ndim == 1:
            tensor = tensor.reshape(-1, 1)
        elif tensor.ndim > 2:
            tensor = tensor.reshape(tensor.shape[0], -1)
    else:
        if tensor.ndim == 2:
            side = int(tensor.shape[1] ** 0.5)
            if side * side != tensor.shape[1]:
                raise ValueError("CNN input must have shape (N, C, H, W) or (N, H, W)")
            tensor = tensor.reshape(tensor.shape[0], 1, side, side)
        elif tensor.ndim == 3:
            tensor = tensor.unsqueeze(1)
        if tensor.ndim != 4:
            raise ValueError("CNN input must have shape (N, C, H, W) or (N, H, W)")
    return tensor.to(device)


def _label_values(targets: Any) -> list[Any]:
    if hasattr(targets, "detach"):
        targets = targets.detach().cpu().tolist()
    elif hasattr(targets, "tolist"):
        targets = targets.tolist()
    return list(targets)


def _classification_labels(
    torch: Any,
    train_targets: Any,
    validation_targets: Any = None,
) -> tuple[Any, Any, list[Any]]:
    train_values = _label_values(train_targets)
    classes = sorted(
        unique_values(train_values), key=lambda value: (type(value).__name__, str(value))
    )
    if len(classes) < 2:
        raise ValueError("Classification training requires at least two classes")
    lookup = {value: index for index, value in enumerate(classes)}

    def encode(values: Any) -> Any:
        raw = _label_values(values)
        try:
            encoded = [lookup[value] for value in raw]
        except KeyError as exc:
            raise ValueError(f"Validation contains an unseen class: {exc.args[0]!r}") from exc
        return torch.tensor(encoded, dtype=torch.long)

    return (
        encode(train_targets),
        encode(validation_targets) if validation_targets is not None else None,
        classes,
    )


def _regression_labels(torch: Any, targets: Any) -> Any:
    if torch.is_tensor(targets):
        return targets.detach().to(dtype=torch.float32).reshape(-1)
    return torch.as_tensor(targets, dtype=torch.float32).reshape(-1)


def _make_loss(torch: Any, name: str, params: Mapping[str, Any]) -> tuple[Any, str]:
    normalized = str(name).strip().lower().replace("-", "_")
    values = dict(params)
    if normalized in {"cross_entropy", "crossentropy", "ce"}:
        return torch.nn.CrossEntropyLoss(**values), "cross_entropy"
    if normalized in {"mse", "mean_squared_error", "mean_squared_error_loss"}:
        return torch.nn.MSELoss(**values), "mse"
    if normalized in {"mae", "l1", "mean_absolute_error"}:
        return torch.nn.L1Loss(**values), "mae"
    if normalized in {"binary_cross_entropy", "bce", "bce_with_logits"}:
        return torch.nn.BCEWithLogitsLoss(**values), "binary_cross_entropy"
    raise ValueError(f"Unsupported loss function: {name!r}")


def _make_optimizer(torch: Any, config: TrainingEngineConfig, model: Any) -> Any:
    name = config.optimizer.strip().lower()
    params = dict(config.optimizer_params)
    params.pop("lr", None)
    params.setdefault("weight_decay", config.weight_decay)
    learning_rate = config.learning_rate
    factories = {
        "sgd": torch.optim.SGD,
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "rmsprop": torch.optim.RMSprop,
    }
    if name not in factories:
        raise ValueError(f"Unsupported optimizer: {config.optimizer!r}")
    return factories[name](model.parameters(), lr=learning_rate, **params)


def _make_scheduler(torch: Any, config: TrainingEngineConfig, optimizer: Any) -> Any:
    if config.scheduler is None or str(config.scheduler).lower() in {"none", "off"}:
        return None
    name = str(config.scheduler).strip().lower().replace("-", "_")
    params = dict(config.scheduler_params)
    if name in {"step", "step_lr"}:
        params.setdefault("step_size", 1)
        params.setdefault("gamma", 0.1)
        return torch.optim.lr_scheduler.StepLR(optimizer, **params)
    if name in {"exponential", "exponential_lr"}:
        params.setdefault("gamma", 0.95)
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, **params)
    if name in {"cosine", "cosine_annealing", "cosine_annealing_lr"}:
        params.setdefault("T_max", config.epochs)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **params)
    if name in {"plateau", "reduce_on_plateau", "reduce_lr_on_plateau"}:
        params.setdefault("mode", "min")
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **params)
    raise ValueError(f"Unsupported learning-rate scheduler: {config.scheduler!r}")


def _batch_loss(
    outputs: Any,
    targets: Any,
    criterion: Any,
    loss_name: str,
) -> Any:
    if loss_name == "binary_cross_entropy":
        if outputs.ndim > 1 and outputs.shape[-1] == 1:
            outputs = outputs.squeeze(-1)
        targets = targets.to(dtype=outputs.dtype).reshape(outputs.shape)
    elif loss_name in _REGRESSION_LOSSES:
        targets = targets.to(dtype=outputs.dtype)
        if targets.numel() == outputs.numel():
            targets = targets.reshape(outputs.shape)
    return criterion(outputs, targets)


def _accuracy(outputs: Any, targets: Any, loss_name: str) -> tuple[int, int]:
    if loss_name in _REGRESSION_LOSSES:
        return 0, 0
    if outputs.ndim > 1 and outputs.shape[-1] > 1:
        predictions = outputs.argmax(dim=-1)
    else:
        predictions = (outputs.reshape(-1) > 0).long()
    return int((predictions == targets.reshape(-1)).sum().item()), int(targets.numel())


class PyTorchTrainer:
    """Execute deterministic, synchronous PyTorch epoch/mini-batch loops."""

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

    def _validation_metrics(
        self,
        torch: Any,
        model: Any,
        loader: Any,
        criterion: Any,
        loss_name: str,
        device: str,
    ) -> dict[str, float]:
        model.eval()
        total_loss = 0.0
        total_examples = 0
        correct = 0
        with torch.no_grad():
            for features, targets in loader:
                features = features.to(device)
                targets = targets.to(device)
                outputs = model(features)
                loss = _batch_loss(outputs, targets, criterion, loss_name)
                batch_size = int(targets.shape[0])
                total_loss += float(loss.item()) * batch_size
                total_examples += batch_size
                batch_correct, _ = _accuracy(outputs, targets, loss_name)
                correct += batch_correct
        if total_examples == 0:
            return {}
        metrics = {"val_loss": total_loss / total_examples}
        if loss_name not in _REGRESSION_LOSSES:
            metrics["val_accuracy"] = correct / total_examples
        return metrics

    def train(
        self,
        model: Any,
        features: Any,
        targets: Any,
        *,
        validation_data: tuple[Any, Any] | None = None,
        model_type: str = "mlp",
        resume_payload: Mapping[str, Any] | None = None,
    ) -> TrainingResult:
        try:
            torch = require_torch()
            _seed_everything(self.config.random_state)
            device, hardware_details = _resolve_device(self.config.device)
            model = model.to(device)
            x_train = _features_tensor(torch, features, model_type, device)
            x_validation = y_validation = None
            validation_loader = None
            if validation_data is not None:
                x_validation, y_validation = validation_data

            loss_name = str(self.config.loss).strip().lower().replace("-", "_")
            is_regression = loss_name in _REGRESSION_LOSSES or loss_name in {
                "mean_squared_error",
                "mean_absolute_error",
            }
            if is_regression:
                y_train = _regression_labels(torch, targets)
                if y_validation is not None:
                    y_validation = _regression_labels(torch, y_validation)
                classes: list[Any] = []
            else:
                y_train, y_validation, classes = _classification_labels(
                    torch, targets, y_validation
                )
            if x_train.shape[0] == 0 or x_train.shape[0] != y_train.shape[0]:
                raise ValueError("Training features and targets must have the same non-zero length")
            if x_validation is not None and len(x_validation) != len(y_validation):
                raise ValueError("Validation features and targets must have the same length")

            x_validation_tensor = (
                _features_tensor(torch, x_validation, model_type, device)
                if x_validation is not None
                else None
            )
            dataset = torch.utils.data.TensorDataset(x_train, y_train)
            generator = torch.Generator()
            if self.config.random_state is None:
                generator.seed()
            else:
                generator.manual_seed(self.config.random_state)
            resume_mode = None
            if resume_payload is not None:
                state = restore_loader_state(resume_payload, generator, self.config)
                if state is not None:
                    self.run.restore_early_stopping(state["early_stopping"])
                    resume_mode = "epoch_boundary"
                else:
                    resume_mode = "legacy_approximate"
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=self.config.batch_size,
                shuffle=self.config.shuffle,
                num_workers=0,
                generator=generator,
            )
            if x_validation_tensor is not None:
                validation_dataset = torch.utils.data.TensorDataset(
                    x_validation_tensor, y_validation
                )
                validation_loader = torch.utils.data.DataLoader(
                    validation_dataset,
                    batch_size=self.config.batch_size,
                    shuffle=False,
                    num_workers=0,
                )

            criterion, loss_name = _make_loss(torch, self.config.loss, self.config.loss_params)
            optimizer = _make_optimizer(torch, self.config, model)
            scheduler = _make_scheduler(torch, self.config, optimizer)
            start_epoch = 0
            global_step = 0
            if resume_payload is not None:
                restore_torch_checkpoint(
                    resume_payload, model, optimizer=optimizer, scheduler=scheduler
                )
                restore_random_state(resume_payload.get("random_state", {}))
                start_epoch = int(resume_payload.get("epoch", 0))
                global_step = int(resume_payload.get("step", 0))
            self.run.emit(
                "train_started",
                details={
                    "framework": "pytorch",
                    "model_type": model_type,
                    "classes": classes,
                    "resume_mode": resume_mode,
                    **hardware_details,
                },
                hook="on_train_begin",
            )

            completed_epochs = start_epoch
            for epoch in range(start_epoch + 1, start_epoch + self.config.epochs + 1):
                if self.run.stop_training:
                    break
                self.run.emit("epoch_started", epoch=epoch, step=global_step, hook="on_epoch_begin")
                model.train()
                total_loss = 0.0
                total_examples = 0
                correct = 0
                batches = 0
                for batch_index, (batch_features, batch_targets) in enumerate(loader, start=1):
                    batch_features = batch_features.to(device)
                    batch_targets = batch_targets.to(device)
                    optimizer.zero_grad()
                    outputs = model(batch_features)
                    loss = _batch_loss(outputs, batch_targets, criterion, loss_name)
                    loss.backward()
                    optimizer.step()
                    global_step += 1
                    batches = batch_index
                    batch_size = int(batch_targets.shape[0])
                    total_loss += float(loss.item()) * batch_size
                    total_examples += batch_size
                    batch_correct, _ = _accuracy(outputs, batch_targets, loss_name)
                    correct += batch_correct
                    self.run.emit(
                        "batch_end",
                        epoch=epoch,
                        step=global_step,
                        metrics={"loss": float(loss.item())},
                        details={"batch": batch_index, "batches": len(loader)},
                        hook="on_batch_end",
                    )
                if total_examples == 0:
                    raise ValueError("Training loader produced no batches")
                metrics = {"loss": total_loss / total_examples}
                if loss_name not in _REGRESSION_LOSSES:
                    metrics["accuracy"] = correct / total_examples
                if validation_loader is not None:
                    metrics.update(
                        self._validation_metrics(
                            torch, model, validation_loader, criterion, loss_name, device
                        )
                    )
                if scheduler is not None:
                    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(metrics.get("val_loss", metrics["loss"]))
                    else:
                        scheduler.step()
                metrics["learning_rate"] = float(optimizer.param_groups[0]["lr"])
                completed_epochs = epoch
                record = {"epoch": epoch, "step": global_step, **metrics}
                self.run.history.append(record)
                self.run.emit(
                    "epoch_end",
                    epoch=epoch,
                    step=global_step,
                    metrics=metrics,
                    details={"batches": batches},
                    hook="on_epoch_end",
                )

                improved = False
                if self.run.early_stopping is not None:
                    previous_best = self.run.early_stopping.best_score
                    stopped = self.run.early_stopping.update(metrics, epoch, model=model)
                    improved = self.run.early_stopping.best_epoch == epoch and (
                        previous_best is None or self.run.early_stopping.best_score != previous_best
                    )
                    if improved:
                        self.run.checkpoint(
                            model,
                            framework="pytorch",
                            model_type=model_type,
                            epoch=epoch,
                            step=global_step,
                            metrics=metrics,
                            filename="best.pt",
                        )
                    if stopped:
                        self.run.stop_training = True
                        self.run.emit(
                            "early_stopping",
                            epoch=epoch,
                            step=global_step,
                            metrics=metrics,
                            details={"best_epoch": self.run.early_stopping.best_epoch},
                        )
                if epoch % self.config.checkpoint_every == 0:
                    self.run.checkpoint(
                        model,
                        framework="pytorch",
                        model_type=model_type,
                        epoch=epoch,
                        step=global_step,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        loader_generator=generator,
                        metrics=metrics,
                    )
                if self.run.stop_training:
                    break

            # Save the weights that match the optimizer before restoring inference weights.
            final_metrics = (
                self.run.history[-1]
                if self.run.history
                else (resume_payload or {}).get("metrics", {})
            )
            self.run.checkpoint(
                model,
                framework="pytorch",
                model_type=model_type,
                epoch=completed_epochs,
                step=global_step,
                optimizer=optimizer,
                scheduler=scheduler,
                loader_generator=generator,
                metrics=final_metrics,
                filename="final.pt",
            )
            if (
                self.run.early_stopping is not None
                and self.run.early_stopping.config.restore_best_weights
            ):
                self.run.early_stopping.restore_best_weights(model)
            self.run.emit(
                "train_completed",
                epoch=completed_epochs,
                step=global_step,
                metrics=final_metrics,
                details={
                    "best_epoch": self.run.early_stopping.best_epoch
                    if self.run.early_stopping is not None
                    else completed_epochs,
                    "early_stopped": self.run.stop_training,
                    "device": device,
                },
                hook="on_train_end",
            )
            return self.run.result(
                model,
                framework="pytorch",
                model_type=model_type,
                epochs=completed_epochs,
                steps=global_step,
                metadata={
                    **hardware_details,
                    "classes": classes,
                    "optimizer": self.config.optimizer,
                    "loss": loss_name,
                    "scheduler": self.config.scheduler,
                    "best_epoch": self.run.early_stopping.best_epoch
                    if self.run.early_stopping is not None
                    else completed_epochs,
                    "device": device,
                    "resumed": resume_payload is not None,
                    "resume_mode": resume_mode,
                    "resumed_from_epoch": start_epoch if resume_payload is not None else None,
                    "resumed_from_step": int(resume_payload.get("step", 0))
                    if resume_payload is not None
                    else None,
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


class PyTorchTrainingBackend(TrainingBackend):
    """Core ``TrainingBackend`` adapter backed by :class:`TrainingEngine`."""

    @property
    def name(self) -> str:
        return "pytorch"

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


TorchTrainer = PyTorchTrainer
PyTorchTrainerBackend = PyTorchTrainingBackend


__all__ = ["PyTorchTrainer", "PyTorchTrainerBackend", "PyTorchTrainingBackend", "TorchTrainer"]
