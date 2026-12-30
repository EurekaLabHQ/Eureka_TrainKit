"""Validated configuration for the standalone training engine."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from ..core.config import CoreConfig, ModelConfig, TrainingConfig


class EarlyStoppingConfig(BaseModel):
    """Validation-based early-stopping policy."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    patience: int = Field(default=2, ge=0)
    monitor: str = "val_loss"
    mode: Literal["min", "max"] = "min"
    min_delta: float = 0.0
    restore_best_weights: bool = True


class TrainingEngineConfig(BaseModel):
    """Framework-independent settings shared by both training paths.

    The original ``TrainingConfig`` can be passed to ``TrainingEngine`` as
    well; its standard fields and recognized hyperparameters are converted to
    this model. Unknown training hyperparameters are retained as model params.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    model_type: str | None = None
    framework: Literal["sklearn", "pytorch"] | None = None
    epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=0.01, gt=0.0)
    optimizer: str = "adam"
    optimizer_params: dict[str, Any] = Field(default_factory=dict)
    weight_decay: float = Field(default=0.0, ge=0.0)
    loss: str = "cross_entropy"
    loss_params: dict[str, Any] = Field(default_factory=dict)
    scheduler: str | None = None
    scheduler_params: dict[str, Any] = Field(default_factory=dict)
    early_stopping: Any = None
    checkpoint_dir: Path | None = None
    checkpoint_every: int = Field(default=1, ge=1)
    log_file: Path | None = None
    random_state: int | None = 42
    shuffle: bool = True
    device: str = "cpu"
    model_params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("model_type", mode="before")
    @classmethod
    def normalize_model_type(cls, value: Any) -> Any:
        if value is None:
            return None
        normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        for prefix in ("sklearn_", "pytorch_", "torch_"):
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]
                break
        aliases = {
            "logistic": "logistic_regression",
            "randomforest": "random_forest",
            "rf": "random_forest",
            "neural_network": "mlp",
            "convolutional": "cnn",
        }
        return aliases.get(normalized, normalized)

    @field_validator("early_stopping", mode="before")
    @classmethod
    def parse_early_stopping(cls, value: Any) -> Any:
        if isinstance(value, bool):
            return EarlyStoppingConfig(enabled=value) if value else None
        if isinstance(value, Mapping):
            return EarlyStoppingConfig.model_validate(value)
        return value

    @field_validator("early_stopping")
    @classmethod
    def validate_early_stopping(cls, value: Any) -> Any:
        if value is None or isinstance(value, (bool, EarlyStoppingConfig)):
            return value
        if isinstance(getattr(value, "config", None), EarlyStoppingConfig) and callable(
            getattr(value, "update", None)
        ):
            return value
        raise ValueError("early_stopping must be a config, boolean, or EarlyStopping instance")

    @field_serializer("early_stopping")
    def serialize_early_stopping(self, value: Any) -> Any:
        config = getattr(value, "config", None)
        if isinstance(config, EarlyStoppingConfig):
            return config.model_dump(mode="json")
        return value

    @field_validator("device")
    @classmethod
    def normalize_device(cls, value: str) -> str:
        return str(value).strip().lower()

    @model_validator(mode="after")
    def validate_framework(self) -> TrainingEngineConfig:
        classical = {"logistic_regression", "random_forest"}
        deep = {"mlp", "cnn"}
        if self.framework is None:
            self.framework = "pytorch" if self.model_type in deep else "sklearn"
        if self.model_type is None:
            self.model_type = "mlp" if self.framework == "pytorch" else "logistic_regression"
        if self.framework == "sklearn" and self.model_type in deep:
            raise ValueError(f"{self.model_type} requires framework='pytorch'")
        if self.framework == "pytorch" and self.model_type in classical:
            raise ValueError(f"{self.model_type} requires framework='sklearn'")
        if self.model_type not in classical | deep:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        return self

    @classmethod
    def from_value(
        cls,
        value: TrainingEngineConfig | TrainingConfig | CoreConfig | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> TrainingEngineConfig:
        """Convert core or mapping configuration into engine configuration."""
        if isinstance(value, CoreConfig):
            data = cls._from_training_config(value.training)
            if value.model is not None:
                data.setdefault("model_type", value.model.name)
                model_params = dict(data.get("model_params", {}))
                model_params.update(value.model.hyperparameters)
                data["model_params"] = model_params
        elif isinstance(value, TrainingEngineConfig):
            data = value.model_dump()
        elif isinstance(value, TrainingConfig):
            data = cls._from_training_config(value)
        elif isinstance(value, Mapping):
            data = dict(value)
            if "training" in data:
                nested = data.pop("training")
                if isinstance(nested, TrainingConfig):
                    data = {**cls._from_training_config(nested), **data}
                elif isinstance(nested, Mapping):
                    data = {**dict(nested), **data}
            if "model" in data:
                model = data.pop("model")
                if isinstance(model, Mapping):
                    data.setdefault("model_type", model.get("name"))
                    data.setdefault("model_params", dict(model.get("hyperparameters", {})))
                elif isinstance(model, ModelConfig):
                    data.setdefault("model_type", model.name)
                    data.setdefault("model_params", dict(model.hyperparameters))
                elif isinstance(model, str):
                    data.setdefault("model_type", model)
        elif value is None:
            data = {}
        else:
            raise TypeError("Unsupported training configuration type")

        aliases = {
            "lr": "learning_rate",
            "seed": "random_state",
            "checkpoint_path": "checkpoint_dir",
            "model": "model_type",
        }
        for alias, canonical in aliases.items():
            if alias in overrides and canonical not in overrides:
                overrides[canonical] = overrides.pop(alias)
        data.update({key: item for key, item in overrides.items() if item is not None})
        return cls.model_validate(data)

    @staticmethod
    def _from_training_config(config: TrainingConfig) -> dict[str, Any]:
        known = set(TrainingEngineConfig.model_fields)
        data: dict[str, Any] = {
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "random_state": config.random_state,
            "shuffle": config.shuffle,
        }
        if config.learning_rate is not None:
            data["learning_rate"] = config.learning_rate
        model_params: dict[str, Any] = {}
        for key, item in config.hyperparameters.items():
            if key in known:
                data[key] = item
            else:
                model_params[key] = item
        if model_params:
            data["model_params"] = model_params
        return data


# A shorter name for users who prefer not to repeat "Engine".
EngineConfig = TrainingEngineConfig


__all__ = ["EarlyStoppingConfig", "EngineConfig", "TrainingEngineConfig"]
