"""Lazy PyTorch model adapter and on-demand MLP/CNN exports."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from ..core.config import HardwareConfig, ModelConfig, TrainingConfig
from ..core.errors import AdapterError
from ..core.interfaces import ModelAdapter
from .common import unpack_features

_MODEL_ALIASES = {
    "mlp": "mlp",
    "neural_network": "mlp",
    "cnn": "cnn",
    "convolutional": "cnn",
    "convolutional_neural_network": "cnn",
}


def _dependency_error() -> AdapterError:
    return AdapterError(
        "PyTorch is required for this model; install TrainKit with '[dl]'",
        code="dependency_missing",
        stage="model_initialization",
        details={"package": "torch", "extra": "dl"},
    )


def require_torch() -> Any:
    """Import torch only when a PyTorch operation is actually requested."""
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise _dependency_error() from exc


def _implementation() -> Any:
    require_torch()
    return importlib.import_module(f"{__package__}._torch_impl")


def __getattr__(name: str) -> Any:
    """Load torch module classes only for explicit MLP/CNN imports."""
    if name in {"MLP", "CNN"}:
        value = getattr(_implementation(), name)
        globals()[name] = value
        return value
    if name in {"PyTorchMLP", "PyTorchCNN"}:
        value = __getattr__("MLP" if name == "PyTorchMLP" else "CNN")
        globals()[name] = value
        return value
    raise AttributeError(name)


def normalize_model_type(value: str) -> str:
    normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    for prefix in ("sklearn_", "pytorch_", "torch_"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    normalized = _MODEL_ALIASES.get(normalized, normalized)
    if normalized not in {"mlp", "cnn"}:
        raise ValueError(f"Unsupported PyTorch model type: {value!r}")
    return normalized


def create_torch_model(
    model_type: str,
    *,
    input_dim: int | None = None,
    num_classes: int = 2,
    in_channels: int = 1,
    **params: Any,
) -> Any:
    """Initialize an MLP or CNN using lazily imported PyTorch."""
    implementation = _implementation()
    normalized = normalize_model_type(model_type)
    if normalized == "mlp":
        if input_dim is None:
            raise ValueError("input_dim is required to initialize an MLP")
        return implementation.MLP(input_dim=input_dim, num_classes=num_classes, **params)
    return implementation.CNN(num_classes=num_classes, in_channels=in_channels, **params)


class PyTorchModelAdapter(ModelAdapter):
    """Adapter for the built-in PyTorch MLP and CNN classifiers."""

    framework = "pytorch"

    def __init__(self, model_type: str = "mlp", **hyperparameters: Any) -> None:
        self.model_type = normalize_model_type(model_type)
        self.hyperparameters = dict(hyperparameters)
        self._model: Any = None
        self._input_dim: int | None = None
        self._num_classes: int | None = None
        self._in_channels: int | None = None
        self._model_params: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return f"pytorch-{self.model_type}"

    def initialize(
        self,
        model_config: ModelConfig | None = None,
        training_config: TrainingConfig | None = None,
        *,
        input_dim: int | None = None,
        num_classes: int | None = None,
        in_channels: int | None = None,
        **overrides: Any,
    ) -> Any:
        params = dict(self.hyperparameters)
        if model_config is not None:
            params.update(model_config.hyperparameters)
        params.update(overrides)
        if training_config is not None and training_config.random_state is not None:
            require_torch().manual_seed(training_config.random_state)
        # Checkpoints may store dimensions both explicitly and in model_params.
        # Always consume them before forwarding the remaining hyperparameters.
        parameter_input_dim = params.pop("input_dim", None)
        parameter_channels = params.pop("in_channels", None)
        parameter_classes = params.pop("num_classes", 2)
        input_dim = input_dim if input_dim is not None else parameter_input_dim
        in_channels = in_channels if in_channels is not None else parameter_channels or 1
        classes = num_classes if num_classes is not None else int(parameter_classes)
        self._input_dim = input_dim
        self._num_classes = classes
        self._in_channels = in_channels
        self._model_params = dict(params)
        return create_torch_model(
            self.model_type,
            input_dim=input_dim,
            num_classes=classes,
            in_channels=in_channels,
            **params,
        )

    def fit(
        self,
        data: Any,
        *,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        hardware_config: HardwareConfig,
    ) -> Any:
        """Fit through the unified engine, retaining the original adapter API."""
        from ..training.engine import TrainingEngine

        engine = TrainingEngine(
            config=training_config,
            model=self,
            model_config=model_config,
            device=hardware_config.device,
        )
        result = engine.train(data)
        self._model = result.model
        return result.model

    def predict(self, model: Any, data: Any) -> Any:
        torch_module = require_torch()
        estimator = model if model is not None else self._model
        if estimator is None:
            raise ValueError("The PyTorch model has not been initialized")
        features = unpack_features(data)
        tensor = torch_module.as_tensor(features, dtype=torch_module.float32)
        if self.model_type == "mlp" and tensor.ndim == 1:
            if self._input_dim is not None and tensor.numel() == self._input_dim:
                tensor = tensor.reshape(1, -1)
            else:
                tensor = tensor.reshape(-1, 1)
        elif self.model_type == "mlp" and tensor.ndim > 2:
            tensor = tensor.reshape(tensor.shape[0], -1)
        if self.model_type == "cnn" and tensor.ndim == 3:
            tensor = tensor.unsqueeze(1)
        try:
            device = next(estimator.parameters()).device
            tensor = tensor.to(device)
        except (StopIteration, AttributeError):
            pass
        estimator.eval()
        with torch_module.no_grad():
            output = estimator(tensor)
        if output.ndim > 1 and output.shape[-1] > 1:
            output = output.argmax(dim=-1)
        else:
            output = output.reshape(-1)
        output = output.cpu()
        if not hasattr(output, "numpy"):
            return output.tolist()
        try:
            return output.numpy()
        except (ImportError, RuntimeError):
            return output.tolist()

    def save(self, path: Path, model: Any = None) -> None:
        torch_module = require_torch()
        estimator = model if model is not None else self._model
        if estimator is None:
            raise ValueError("The PyTorch model has not been initialized")
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch_module.save(
            {
                "model_state_dict": estimator.state_dict(),
                "model_type": self.model_type,
                "input_dim": self._input_dim,
                "num_classes": self._num_classes,
                "in_channels": self._in_channels,
                "model_params": self._model_params,
            },
            output,
        )

    def load(self, path: Path, *, trusted: bool = False) -> Any:
        """Restore a trusted local model. Full snapshots can execute code."""
        from ..training.checkpoints import trusted_local_path

        path = trusted_local_path(path, trusted=trusted)
        payload = require_torch().load(path, map_location="cpu", weights_only=False)
        if self._model is None:
            model_type = payload.get("model_type", self.model_type)
            params = dict(
                payload.get(
                    "model_params",
                    payload.get("config", {}).get("model_params", {}),
                )
            )
            state = payload["model_state_dict"]
            weights = [
                value for value in state.values() if hasattr(value, "ndim") and value.ndim == 2
            ]
            input_dim = payload.get("input_dim") or params.get("input_dim")
            num_classes = payload.get("num_classes") or params.get("num_classes")
            in_channels = payload.get("in_channels") or params.get("in_channels")
            for key in ("input_dim", "num_classes", "in_channels"):
                params.pop(key, None)
            if model_type == "mlp" and weights:
                input_dim = input_dim or int(weights[0].shape[1])
                num_classes = num_classes or int(weights[-1].shape[0])
            elif weights:
                convolutions = [
                    value for value in state.values() if hasattr(value, "ndim") and value.ndim == 4
                ]
                if convolutions:
                    in_channels = in_channels or int(convolutions[0].shape[1])
                num_classes = num_classes or int(weights[-1].shape[0])
            self._model = create_torch_model(
                model_type,
                input_dim=input_dim,
                num_classes=num_classes or 2,
                in_channels=in_channels or 1,
                **params,
            )
        self._model.load_state_dict(payload["model_state_dict"])
        return self._model


__all__ = [
    "CNN",  # noqa: F822 - loaded by __getattr__
    "MLP",  # noqa: F822 - loaded by __getattr__
    "PyTorchCNN",  # noqa: F822 - loaded by __getattr__
    "PyTorchMLP",  # noqa: F822 - loaded by __getattr__
    "PyTorchModelAdapter",
    "TorchModelAdapter",
    "create_torch_model",
    "normalize_model_type",
    "require_torch",
]

TorchModelAdapter = PyTorchModelAdapter
