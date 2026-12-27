"""Atomic local checkpoints for scikit-learn and PyTorch training."""

from __future__ import annotations

import pickle
import random
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any

from .errors import CheckpointError


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def capture_random_state() -> dict[str, Any]:
    """Capture available Python, NumPy, and torch RNG states without imports."""
    state: dict[str, Any] = {"python": random.getstate()}
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        try:
            state["numpy"] = numpy.random.get_state()
        except Exception:
            pass
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            state["torch"] = torch.get_rng_state()
        except Exception:
            pass
        try:
            if torch.cuda.is_available():
                state["cuda"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return state


def _config_dict(config: Any) -> dict[str, Any]:
    if hasattr(config, "model_dump"):
        return _json_safe(config.model_dump(mode="json"))
    if isinstance(config, Mapping):
        return _json_safe(config)
    return {"value": str(config)}


def _torch_state(model: Any) -> dict[str, Any]:
    state = model.state_dict()
    return {
        key: value.detach().cpu() if hasattr(value, "detach") else value
        for key, value in state.items()
    }


class CheckpointManager:
    """Save complete training snapshots below a caller-selected directory."""

    def __init__(self, directory: str | Path, *, prefix: str = "checkpoint") -> None:
        self.directory = Path(directory)
        self.prefix = prefix

    def save(
        self,
        model: Any,
        *,
        framework: str,
        model_type: str,
        config: Any,
        epoch: int,
        step: int,
        optimizer: Any = None,
        scheduler: Any = None,
        metrics: Mapping[str, Any] | None = None,
        filename: str | None = None,
    ) -> Path:
        is_torch = framework == "pytorch"
        suffix = ".pt" if is_torch else ".pkl"
        path = self.directory / (filename or f"{self.prefix}_epoch_{epoch:04d}{suffix}")
        config_values = _config_dict(config)
        model_params = dict(config_values.get("model_params", {}))
        if is_torch:
            weights: Any = _torch_state(model)
            matrix_weights = [
                value for value in weights.values() if hasattr(value, "ndim") and value.ndim == 2
            ]
            if model_type == "mlp" and matrix_weights:
                model_params.setdefault("input_dim", int(matrix_weights[0].shape[1]))
                model_params.setdefault("num_classes", int(matrix_weights[-1].shape[0]))
            elif model_type == "cnn":
                convolutions = [
                    value
                    for value in weights.values()
                    if hasattr(value, "ndim") and value.ndim == 4
                ]
                if convolutions:
                    model_params.setdefault("in_channels", int(convolutions[0].shape[1]))
                if matrix_weights:
                    model_params.setdefault("num_classes", int(matrix_weights[-1].shape[0]))
        else:
            # scikit-learn estimators do not expose a state_dict. A pickle of
            # the fitted estimator is the portable snapshot for this backend.
            weights = pickle.dumps(model)
        payload = {
            "format_version": 1,
            "framework": framework,
            "model_type": model_type,
            "model_state_dict": weights,
            "model_weights": weights,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": int(epoch),
            "step": int(step),
            "random_state": capture_random_state(),
            "config": config_values,
            "model_params": model_params,
            "input_dim": model_params.get("input_dim"),
            "num_classes": model_params.get("num_classes"),
            "in_channels": model_params.get("in_channels"),
            "metrics": _json_safe(dict(metrics or {})),
        }
        if not is_torch:
            payload["model"] = model

        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            if is_torch:
                import torch

                torch.save(payload, temporary)
            else:
                with temporary.open("wb") as handle:
                    pickle.dump(payload, handle)
            temporary.replace(path)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            raise CheckpointError(
                f"Unable to save checkpoint {path}: {exc}", path=str(path)
            ) from exc
        return path


def restore_random_state(state: Mapping[str, Any]) -> None:
    """Restore Python, NumPy, and available torch RNG states from a checkpoint."""
    try:
        if state.get("python") is not None:

            def tuple_tree(value: Any) -> Any:
                if isinstance(value, (list, tuple)):
                    return tuple(tuple_tree(item) for item in value)
                return value

            random.setstate(tuple_tree(state["python"]))
        if state.get("numpy") is not None:
            try:
                import numpy as np
            except ImportError:
                pass
            else:
                np.random.set_state(state["numpy"])
        torch = sys.modules.get("torch")
        if torch is None and state.get("torch") is not None:
            try:
                import torch as torch_module
            except ImportError:
                torch_module = None
            torch = torch_module
        if torch is not None:
            if state.get("torch") is not None:
                torch.set_rng_state(state["torch"])
            if state.get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state["cuda"])
    except Exception as exc:
        raise CheckpointError(f"Unable to restore random state: {exc}") from exc


def trusted_local_path(path: str | Path, *, trusted: bool) -> Path:
    """Require explicit trust before accessing a model or checkpoint file."""
    if trusted is not True:
        raise CheckpointError("Checkpoint loading requires explicit trust (trusted=True)")
    checkpoint_path = Path(path)
    local = PureWindowsPath(path)
    if str(path).replace("\\", "/").startswith("//") or any(
        ":" in part for part in local.parts if part != local.anchor
    ):
        raise CheckpointError("Only trusted local checkpoint files are supported")
    if not checkpoint_path.is_file():
        raise CheckpointError("Expected a regular checkpoint file", path=str(path))
    return checkpoint_path


def load_checkpoint(path: str | Path, *, trusted: bool = False) -> dict[str, Any]:
    """Load a trusted local checkpoint.

    PyTorch checkpoints can contain RNG state and estimator metadata, so the
    full snapshots require unrestricted deserialization. Set ``trusted=True``
    only for files produced and kept in a trusted local workspace. Loading
    either format can execute arbitrary code.
    """
    checkpoint_path = trusted_local_path(path, trusted=trusted)
    if checkpoint_path.suffix.lower() not in {".pt", ".pth", ".pkl"}:
        raise CheckpointError("Unsupported checkpoint extension")
    try:
        if checkpoint_path.suffix.lower() in {".pt", ".pth"}:
            import torch

            return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        with checkpoint_path.open("rb") as handle:
            return pickle.load(handle)
    except Exception as exc:
        raise CheckpointError(
            f"Unable to load checkpoint {checkpoint_path}: {exc}", path=str(path)
        ) from exc


def restore_torch_checkpoint(
    payload: Mapping[str, Any],
    model: Any,
    *,
    optimizer: Any = None,
    scheduler: Any = None,
) -> dict[str, Any]:
    """Restore model and available optimizer/scheduler state into objects."""
    weights = payload.get("model_state_dict", payload.get("model_weights"))
    if weights is None:
        raise CheckpointError("Checkpoint does not contain model weights")
    model.load_state_dict(weights)
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return dict(payload)


def restore_sklearn_checkpoint(payload: Mapping[str, Any], *, trusted: bool = False) -> Any:
    """Restore a fitted scikit-learn estimator from its checkpoint payload."""
    if payload.get("model") is not None:
        return payload["model"]
    weights = payload.get("model_state_dict", payload.get("model_weights"))
    if isinstance(weights, bytes):
        if trusted is not True:
            raise CheckpointError(
                "Unpickling estimator bytes requires explicit trust (trusted=True)"
            )
        return pickle.loads(weights)
    raise CheckpointError("Checkpoint does not contain a scikit-learn estimator")


__all__ = [
    "CheckpointManager",
    "capture_random_state",
    "load_checkpoint",
    "restore_random_state",
    "restore_sklearn_checkpoint",
    "restore_torch_checkpoint",
]
