"""Lazy scikit-learn model adapters for classical classification."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from ..core.config import HardwareConfig, ModelConfig, TrainingConfig
from ..core.errors import AdapterError
from ..core.interfaces import ModelAdapter
from .common import as_numpy, unpack_features, unpack_supervised

_MODEL_ALIASES = {
    "logistic": "logistic_regression",
    "logistic-regression": "logistic_regression",
    "logistic_regression": "logistic_regression",
    "random-forest": "random_forest",
    "random_forest": "random_forest",
    "randomforest": "random_forest",
    "rf": "random_forest",
}


def normalize_model_type(value: str) -> str:
    normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    for prefix in ("sklearn_", "pytorch_", "torch_"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    normalized = _MODEL_ALIASES.get(normalized, normalized)
    if normalized not in {"logistic_regression", "random_forest"}:
        raise ValueError(f"Unsupported scikit-learn model type: {value!r}")
    return normalized


def _dependency_error(extra: str = "classic") -> AdapterError:
    return AdapterError(
        "scikit-learn and NumPy are required for this model; install TrainKit with '[classic]'",
        code="dependency_missing",
        stage="model_initialization",
        details={"package": "scikit-learn", "extra": extra},
    )


def create_sklearn_model(model_type: str, *, random_state: int | None = None, **params: Any) -> Any:
    """Initialize a supported scikit-learn classifier without a global import."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:
        raise _dependency_error() from exc

    normalized = normalize_model_type(model_type)
    if random_state is not None:
        params.setdefault("random_state", random_state)
    if normalized == "logistic_regression":
        return LogisticRegression(**params)
    return RandomForestClassifier(**params)


class SklearnModelAdapter(ModelAdapter):
    """Adapter for logistic regression and random-forest classifiers."""

    framework = "sklearn"

    def __init__(self, model_type: str = "logistic_regression", **hyperparameters: Any) -> None:
        self.model_type = normalize_model_type(model_type)
        self.hyperparameters = dict(hyperparameters)
        self._model: Any = None

    @property
    def name(self) -> str:
        return f"sklearn-{self.model_type.replace('_', '-')}"

    def initialize(
        self,
        model_config: ModelConfig | None = None,
        training_config: TrainingConfig | None = None,
        **overrides: Any,
    ) -> Any:
        params = dict(self.hyperparameters)
        if model_config is not None:
            params.update(model_config.hyperparameters)
        params.update(overrides)
        random_state = params.pop("random_state", None)
        if random_state is None and training_config is not None:
            random_state = training_config.random_state
        return create_sklearn_model(self.model_type, random_state=random_state, **params)

    def fit(
        self,
        data: Any,
        *,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        hardware_config: HardwareConfig,
    ) -> Any:
        """Fit directly for callers using the original ``ModelAdapter`` contract."""
        features, targets = unpack_supervised(data)
        model = self.initialize(model_config, training_config)
        model.fit(as_numpy(features), as_numpy(targets))
        self._model = model
        return model

    def predict(self, model: Any, data: Any) -> Any:
        estimator = model if model is not None else self._model
        if estimator is None:
            raise ValueError("The scikit-learn model has not been initialized")
        return estimator.predict(as_numpy(unpack_features(data)))

    def save(self, path: Path, model: Any = None) -> None:
        estimator = model if model is not None else self._model
        if estimator is None:
            raise ValueError("The scikit-learn model has not been fitted")
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as handle:
            pickle.dump(estimator, handle)

    def load(self, path: Path, *, trusted: bool = False) -> Any:
        """Unpickle a trusted local estimator. Loading can execute code."""
        from ..training.checkpoints import trusted_local_path

        with trusted_local_path(path, trusted=trusted).open("rb") as handle:
            self._model = pickle.load(handle)
        return self._model


class LogisticRegressionAdapter(SklearnModelAdapter):
    def __init__(self, **hyperparameters: Any) -> None:
        super().__init__("logistic_regression", **hyperparameters)


class RandomForestAdapter(SklearnModelAdapter):
    def __init__(self, **hyperparameters: Any) -> None:
        super().__init__("random_forest", **hyperparameters)


# Descriptive aliases for callers that include "Model" in adapter names.
SklearnClassifierAdapter = SklearnModelAdapter
LogisticRegressionModelAdapter = LogisticRegressionAdapter
RandomForestModelAdapter = RandomForestAdapter


__all__ = [
    "LogisticRegressionAdapter",
    "LogisticRegressionModelAdapter",
    "RandomForestAdapter",
    "RandomForestModelAdapter",
    "SklearnClassifierAdapter",
    "SklearnModelAdapter",
    "create_sklearn_model",
    "normalize_model_type",
]
