"""Public facade for traditional and PyTorch training."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from ..core.config import CoreConfig, ModelConfig, TrainingConfig
from ..core.interfaces import DatasetSplit, HardwareContext, ModelAdapter, TrainingResult
from ..models.common import shape_of, unique_values, unpack_supervised
from ..models.pytorch import PyTorchModelAdapter, create_torch_model, require_torch
from ..models.sklearn import SklearnModelAdapter, create_sklearn_model
from .config import TrainingEngineConfig
from .pytorch import PyTorchTrainer
from .runtime import EventListener
from .traditional import SklearnTrainer

_CLASSICAL = {"logistic_regression", "random_forest"}
_DEEP = {"mlp", "cnn"}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _mapping_value(mapping: Mapping[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if name in mapping:
            return mapping[name]
    return None


def _is_split_pair(value: Any) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and all(isinstance(item, tuple) and len(item) == 2 for item in value)
    )


class TrainingEngine:
    """Train supported models locally without an external GPU or service.

    Parameters can be supplied through ``TrainingEngineConfig``, the existing
    core ``TrainingConfig``/``CoreConfig``, or keyword overrides. The usual
    entry point is ``train(X, y, validation_data=(X_val, y_val))``.
    """

    def __init__(
        self,
        config: TrainingEngineConfig
        | TrainingConfig
        | CoreConfig
        | Mapping[str, Any]
        | None = None,
        *,
        model: Any = None,
        model_config: ModelConfig | Mapping[str, Any] | str | None = None,
        model_type: str | None = None,
        framework: str | None = None,
        model_params: dict[str, Any] | None = None,
        callbacks: Iterable[Any] | Any | None = None,
        listeners: Iterable[EventListener] | EventListener | None = None,
        checkpoint_dir: str | Path | None = None,
        log_file: str | Path | None = None,
        device: str | None = None,
        **overrides: Any,
    ) -> None:
        if isinstance(config, CoreConfig) and model_config is None:
            model_config = config.model
        self.model = model
        self.model_config = model_config
        self.callbacks = _as_list(callbacks)
        self.listeners = _as_list(listeners)
        values = dict(overrides)
        if (
            model_type is None
            and model_config is not None
            and not isinstance(config, (CoreConfig, TrainingEngineConfig))
            and not (isinstance(config, Mapping) and ({"model_type", "model"} & set(config)))
            and not (isinstance(config, TrainingConfig) and "model_type" in config.hyperparameters)
        ):
            values["model_type"] = self._model_config(model_config).name
        if model_type is not None:
            values["model_type"] = model_type
        if framework is not None:
            values["framework"] = framework
        if model_params is not None:
            values["model_params"] = model_params
        if checkpoint_dir is not None:
            values["checkpoint_dir"] = checkpoint_dir
        if log_file is not None:
            values["log_file"] = log_file
        if device is not None:
            values["device"] = device
        self.config = TrainingEngineConfig.from_value(config, **values)

    def subscribe(self, listener: EventListener) -> Callable[[], None]:
        """Register a progress listener and return an unsubscribe function."""
        self.listeners.append(listener)

        def unsubscribe() -> None:
            try:
                self.listeners.remove(listener)
            except ValueError:
                pass

        return unsubscribe

    @staticmethod
    def _model_config(value: ModelConfig | Mapping[str, Any] | str | None) -> ModelConfig | None:
        if value is None or isinstance(value, ModelConfig):
            return value
        if isinstance(value, str):
            return ModelConfig(name=value)
        if isinstance(value, Mapping):
            values = dict(value)
            values.setdefault("name", values.get("model_type", "model"))
            return ModelConfig.model_validate(values)
        raise TypeError("model_config must be a ModelConfig, mapping, or model name")

    @staticmethod
    def _pair_data(data: Any) -> tuple[Any, Any]:
        return unpack_supervised(data)

    def _parse_data(
        self,
        data: Any,
        targets: Any,
        validation_data: Any,
        validation_targets: Any,
    ) -> tuple[Any, Any, tuple[Any, Any] | None]:
        if isinstance(data, DatasetSplit) or (
            hasattr(data, "train") and hasattr(data, "test") and not isinstance(data, Mapping)
        ):
            features, labels = self._pair_data(data.train)
            if validation_data is None and data.test is not None:
                validation_data = data.test
        elif isinstance(data, Mapping):
            if "train" in data:
                features, labels = self._pair_data(data["train"])
                if validation_data is None:
                    validation_data = _mapping_value(data, ("test", "validation", "val"))
            else:
                train_features = _mapping_value(
                    data, ("X_train", "x_train", "train_features", "train_X")
                )
                train_targets = _mapping_value(data, ("y_train", "train_targets", "train_y"))
                if train_features is not None and train_targets is not None:
                    features, labels = train_features, train_targets
                    if validation_data is None:
                        validation_features = _mapping_value(
                            data,
                            ("X_val", "x_val", "X_validation", "validation_features", "val_X"),
                        )
                        validation_labels = _mapping_value(
                            data, ("y_val", "val_targets", "y_validation", "val_y")
                        )
                        if validation_features is not None and validation_labels is not None:
                            validation_data = (validation_features, validation_labels)
                else:
                    features, labels = unpack_supervised(data)
        elif targets is None and _is_split_pair(data):
            # A pair of supervised pairs is a convenient train/test split.
            features, labels = self._pair_data(data[0])
            if validation_data is None:
                validation_data = data[1]
        else:
            features, labels = unpack_supervised(data, targets)

        if validation_data is None:
            validation_pair = None
        elif validation_targets is not None:
            validation_pair = (validation_data, validation_targets)
        else:
            validation_pair = self._pair_data(validation_data)
        if labels is None:
            raise ValueError("Training targets are required")
        return features, labels, validation_pair

    @staticmethod
    def _infer_raw_type(model: Any, default: str) -> tuple[str, str]:
        if hasattr(model, "state_dict") and hasattr(model, "parameters"):
            name = type(model).__name__.lower()
            return "pytorch", "cnn" if "cnn" in name or "convol" in name else "mlp"
        name = type(model).__name__.lower().replace("_", "")
        if "randomforest" in name:
            return "sklearn", "random_forest"
        if "logisticregression" in name:
            return "sklearn", "logistic_regression"
        return "sklearn", default

    def _prepare_model(
        self,
        model: Any,
        model_config: ModelConfig | None,
        features: Any,
        targets: Any,
    ) -> tuple[Any, str, str]:
        selected = model if model is not None else self.model
        selected_config = model_config if model_config is not None else self.model_config
        selected_name: str | None = None
        if isinstance(selected, str):
            selected_name = selected
            selected_config = ModelConfig(name=selected)
            selected = None
        elif isinstance(selected, Mapping):
            if selected_config is None:
                selected_config = self._model_config(selected)
            selected = None
        elif isinstance(selected, ModelConfig):
            if selected_config is None:
                selected_config = selected
            selected = None
        config_type = selected_name or self.config.model_type or "logistic_regression"
        if selected is not None and isinstance(selected, ModelAdapter):
            framework = getattr(selected, "framework", None)
            model_type = getattr(selected, "model_type", config_type)
            if framework is None:
                framework = "pytorch" if model_type in _DEEP else "sklearn"
        elif selected is not None:
            framework, inferred_type = self._infer_raw_type(selected, config_type)
            model_type = inferred_type
        else:
            model_type = config_type
            framework = self.config.framework or ("pytorch" if model_type in _DEEP else "sklearn")

        if framework == "pytorch" and model_type not in _DEEP:
            raise ValueError(f"{model_type} is not a PyTorch model type")
        if framework == "sklearn" and model_type not in _CLASSICAL:
            raise ValueError(f"{model_type} is not a scikit-learn model type")

        if (
            framework == "pytorch"
            and self.config.random_state is not None
            and (selected is None or isinstance(selected, ModelAdapter))
        ):
            require_torch().manual_seed(self.config.random_state)

        params = dict(self.config.model_params)
        if selected_config is not None:
            params.update(selected_config.hyperparameters)
        if selected is not None and not isinstance(selected, ModelAdapter):
            return selected, framework, model_type

        if framework == "sklearn":
            params.setdefault("random_state", self.config.random_state)
            if isinstance(selected, SklearnModelAdapter):
                initialized = selected.initialize(selected_config, **params)
            else:
                initialized = create_sklearn_model(model_type, **params)
            return initialized, framework, model_type

        regression = str(self.config.loss).strip().lower().replace("-", "_") in {
            "mse",
            "mean_squared_error",
            "mean_squared_error_loss",
            "mae",
            "l1",
            "mean_absolute_error",
        }
        shape = shape_of(features)
        if model_type == "mlp":
            input_dim = int(params.pop("input_dim", shape[1] if len(shape) > 1 else 1))
            if len(shape) > 2:
                input_dim = 1
                for dimension in shape[1:]:
                    input_dim *= dimension
            classes = 1 if regression else len(unique_values(targets))
            num_classes = int(params.pop("num_classes", classes or 2))
            if isinstance(selected, PyTorchModelAdapter):
                initialized = selected.initialize(
                    selected_config,
                    input_dim=input_dim,
                    num_classes=num_classes,
                    **params,
                )
            else:
                initialized = create_torch_model(
                    model_type,
                    input_dim=input_dim,
                    num_classes=num_classes,
                    **params,
                )
        else:
            in_channels = int(params.pop("in_channels", shape[1] if len(shape) == 4 else 1))
            classes = 1 if regression else len(unique_values(targets))
            num_classes = int(params.pop("num_classes", classes or 2))
            if isinstance(selected, PyTorchModelAdapter):
                initialized = selected.initialize(
                    selected_config,
                    num_classes=num_classes,
                    in_channels=in_channels,
                    **params,
                )
            else:
                initialized = create_torch_model(
                    model_type,
                    num_classes=num_classes,
                    in_channels=in_channels,
                    **params,
                )
        return initialized, framework, model_type

    def train(
        self,
        data: Any = None,
        targets: Any = None,
        *,
        validation_data: Any = None,
        validation_targets: Any = None,
        model: Any = None,
        model_config: ModelConfig | Mapping[str, Any] | str | None = None,
        callbacks: Iterable[Any] | Any | None = None,
        checkpoint_dir: str | Path | None = None,
        log_file: str | Path | None = None,
        hardware: HardwareContext | str | None = None,
        resume_payload: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> TrainingResult:
        """Train on features/targets and return a unified ``TrainingResult``.

        ``data`` may be ``(X, y)``, a mapping with ``X_train``/``y_train``,
        or a ``DatasetSplit``. Validation data may be a separate ``(X, y)``
        pair or the test portion of a ``DatasetSplit``.
        """
        if data is None:
            for key in ("X_train", "x_train", "X", "x"):
                if key in kwargs:
                    data = kwargs.pop(key)
                    break
        if targets is None:
            for key in ("y_train", "target", "y", "Y"):
                if key in kwargs:
                    targets = kwargs.pop(key)
                    break
        if validation_data is None:
            for key in ("val_data", "X_val", "x_val", "X_validation"):
                if key in kwargs:
                    validation_data = kwargs.pop(key)
                    break
        if validation_targets is None:
            for key in ("val_targets", "y_val", "Y_val"):
                if key in kwargs:
                    validation_targets = kwargs.pop(key)
                    break
        if kwargs:
            raise TypeError(f"Unexpected training arguments: {sorted(kwargs)}")
        features, labels, validation_pair = self._parse_data(
            data, targets, validation_data, validation_targets
        )
        selected_config = self._model_config(
            model_config if model_config is not None else self.model_config
        )
        selected_model = model if model is not None else self.model
        initialized, framework, model_type = self._prepare_model(
            selected_model, selected_config, features, labels
        )
        config = self.config
        if hardware is not None:
            device = hardware.device if isinstance(hardware, HardwareContext) else str(hardware)
            config = config.model_copy(update={"device": device})
        if checkpoint_dir is not None:
            config = config.model_copy(update={"checkpoint_dir": Path(checkpoint_dir)})
        if log_file is not None:
            config = config.model_copy(update={"log_file": Path(log_file)})
        run_callbacks = [*self.callbacks, *_as_list(callbacks)]
        if framework == "sklearn":
            trainer = SklearnTrainer(
                config,
                callbacks=run_callbacks,
                listeners=self.listeners,
            )
        else:
            trainer = PyTorchTrainer(
                config,
                callbacks=run_callbacks,
                listeners=self.listeners,
            )
        if framework == "sklearn":
            if resume_payload is not None:
                raise ValueError("Native scikit-learn estimators do not support incremental resume")
            return trainer.train(
                initialized,
                features,
                labels,
                validation_data=validation_pair,
                model_type=model_type,
            )
        return trainer.train(
            initialized,
            features,
            labels,
            validation_data=validation_pair,
            model_type=model_type,
            resume_payload=resume_payload,
        )

    fit = train

    def train_split(self, split: DatasetSplit, **kwargs: Any) -> TrainingResult:
        return self.train(split, **kwargs)


Engine = TrainingEngine


__all__ = ["Engine", "TrainingEngine"]
