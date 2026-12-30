"""Centralized Pydantic configuration and YAML loading.

``CoreConfig`` is the canonical six-section configuration used by the pipeline.
``ExperimentConfig`` retains the original experiment-registration API and can
also carry the new sections for backwards compatibility.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .errors import ConfigError, ErrorCode

Device = Literal["auto", "cpu", "cuda", "rocm", "xpu", "mps"]
SourceType = Literal["csv", "json", "hf", "memory"]


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ProjectConfig(_ConfigModel):
    """Project metadata and optional root for relative dataset paths."""

    name: str = Field(..., min_length=1, description="Project name")
    description: str = Field(default="", description="Human-readable description")
    root: Path | None = Field(
        default=None, description="Base directory for relative local data paths"
    )
    tags: list[str] = Field(default_factory=list, description="Free-form project tags")


class DatasetConfig(_ConfigModel):
    """Dataset source and adapter selection."""

    name: str = Field(..., min_length=1, description="Dataset identifier")
    source_type: SourceType = Field(..., description="Where the data comes from")
    source: str = Field(..., description="Path, HF repo ID, or inline reference")
    target_column: str | None = Field(
        default=None, description="Target column for supervised learning"
    )
    feature_columns: list[str] | None = Field(
        default=None, description="Explicit feature columns (None = all except target)"
    )
    adapter: str | None = Field(default=None, description="Optional dataset adapter name")
    options: dict[str, Any] = Field(default_factory=dict, description="Adapter-specific options")

    @field_validator("source")
    @classmethod
    def validate_source_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source must not be empty")
        return value

    @field_validator("feature_columns")
    @classmethod
    def validate_feature_columns(
        cls, value: list[str] | None, info: ValidationInfo
    ) -> list[str] | None:
        if value is None:
            return value
        if any(not column.strip() for column in value):
            raise ValueError("feature_columns must contain non-empty names")
        if len(set(value)) != len(value):
            raise ValueError("feature_columns must be unique")
        target_column = info.data.get("target_column")
        if target_column in value:
            raise ValueError(f"feature_columns must not include target_column {target_column!r}")
        return value


class ModelConfig(_ConfigModel):
    """Model adapter selection and model-specific hyperparameters."""

    name: str = Field(..., min_length=1, description="Model identifier")
    adapter: str | None = Field(default=None, description="Optional model adapter name")
    framework: str | None = Field(default=None, description="Optional framework name")
    hyperparameters: dict[str, Any] = Field(
        default_factory=dict, description="Model-specific hyperparameters"
    )

    @property
    def parameters(self) -> dict[str, Any]:
        """Alias for callers that use ``parameters`` terminology."""
        return self.hyperparameters


class TrainingConfig(_ConfigModel):
    """Training settings, including legacy trainer/evaluator references."""

    trainer: str | None = Field(
        default=None, min_length=1, description="Legacy training backend adapter name"
    )
    evaluator: str | None = Field(
        default=None, min_length=1, description="Legacy evaluation backend adapter name"
    )
    hyperparameters: dict[str, Any] = Field(
        default_factory=dict, description="Training-specific hyperparameters"
    )
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0, description="Fraction for test split")
    random_state: int | None = Field(default=42, description="Random seed for reproducibility")
    device: Device = Field(
        default="auto", description="Legacy device preference; hardware section is preferred"
    )
    epochs: int = Field(default=1, ge=1, description="Number of training epochs")
    batch_size: int = Field(default=32, ge=1, description="Training batch size")
    learning_rate: float | None = Field(default=None, gt=0.0, description="Learning rate")
    shuffle: bool = Field(default=True, description="Shuffle training data")


class HardwareConfig(_ConfigModel):
    """Hardware request and adapter selection."""

    device: Device = Field(default="auto", description="Requested device")
    required: bool = Field(
        default=False,
        description="Fail instead of falling back to CPU when the requested accelerator is unavailable",
    )
    adapter: str | None = Field(default=None, description="Optional hardware adapter name")
    num_workers: int = Field(default=0, ge=0, description="Local data/worker count")
    mixed_precision: bool = Field(default=False, description="Request mixed precision")
    options: dict[str, Any] = Field(
        default_factory=dict, description="Adapter-specific hardware options"
    )


class EvaluationConfig(_ConfigModel):
    """Evaluation backend and metric selection."""

    evaluator: str | None = Field(
        default=None, min_length=1, description="Optional evaluation adapter name"
    )
    metrics: list[str] = Field(
        default_factory=lambda: ["accuracy"],
        min_length=1,
        description="Metrics requested from the evaluation backend",
    )

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, value: list[str]) -> list[str]:
        if any(not metric.strip() for metric in value):
            raise ValueError("metrics must contain non-empty names")
        if len(set(value)) != len(value):
            raise ValueError("metrics must be unique")
        return value


class ExperimentConfig(_ConfigModel):
    """Backwards-compatible experiment configuration.

    The original ``name``/``dataset``/``training`` shape remains valid. New
    callers can provide ``project`` and ``model``; if ``name`` is omitted it is
    derived from ``project.name``.
    """

    name: str | None = Field(
        default=None,
        min_length=1,
        description="Experiment name (derived from project when omitted)",
    )
    description: str = Field(default="", description="Human-readable description")
    project: ProjectConfig | None = Field(default=None, description="Project metadata")
    dataset: DatasetConfig
    model: ModelConfig | None = Field(default=None, description="Model configuration")
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    tags: list[str] = Field(default_factory=list, description="Free-form tags")

    @model_validator(mode="before")
    @classmethod
    def derive_name_from_project(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            values = dict(data)
            if not values.get("name"):
                project = values.get("project")
                if isinstance(project, ProjectConfig):
                    values["name"] = project.name
                elif isinstance(project, Mapping) and project.get("name"):
                    values["name"] = project["name"]
            return values
        return data

    @model_validator(mode="after")
    def validate_dataset_path(self, info: ValidationInfo) -> "ExperimentConfig":
        """Ensure a validated name and existing local dataset sources."""
        if self.name is None:
            if self.project is not None:
                self.name = self.project.name
            else:
                raise ValueError("name or project.name is required")
        # Persisted runs resolve their inputs through the checkpoint's dataset binding.
        if info.context and info.context.get("restore_dataset_snapshot"):
            return self
        if self.dataset.source_type in ("csv", "json"):
            path = Path(self.dataset.source)
            if (
                not path.is_absolute()
                and self.project is not None
                and self.project.root is not None
            ):
                path = Path(self.project.root) / path
            if not path.exists():
                raise ValueError(
                    f"Dataset source file does not exist: {self.dataset.source} (resolved: {path})"
                )
        return self


class CoreConfig(ExperimentConfig):
    """Canonical pipeline configuration with all six required sections."""

    project: ProjectConfig
    model: ModelConfig


# Descriptive aliases for callers that prefer a different top-level name.
TrainKitConfig = CoreConfig
PipelineConfig = CoreConfig


def _validation_errors(error: ValidationError) -> list[dict[str, Any]]:
    return [
        {"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]}
        for item in error.errors()
    ]


class ConfigLoader:
    """Load, validate, and dump configurations from mappings or YAML files."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else None

    def load(self, source: str | Path | Mapping[str, Any] | CoreConfig) -> CoreConfig:
        """Load a configuration from a model, mapping, path, or YAML file."""
        if isinstance(source, CoreConfig):
            return source
        if isinstance(source, Mapping):
            return self._validate_mapping(source, self.base_dir, source="mapping")
        return self.load_yaml(source)

    def load_yaml(self, path: str | Path) -> CoreConfig:
        """Load and validate a YAML (or JSON) configuration file."""
        config_path = Path(path)
        if self.base_dir is not None and not config_path.is_absolute():
            config_path = self.base_dir / config_path
        try:
            with config_path.open("r", encoding="utf-8") as handle:
                raw = yaml.safe_load(handle)
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(
                f"Unable to load YAML configuration {config_path}: {exc}",
                code=ErrorCode.CONFIG_LOAD,
                source=str(config_path),
            ) from exc
        return self._validate_mapping(raw, config_path.parent, source=str(config_path))

    def dump_yaml(self, config: CoreConfig, path: str | Path) -> Path:
        """Serialize a configuration to YAML."""
        return dump_yaml_config(config, path)

    def _validate_mapping(
        self,
        raw: Any,
        base_dir: str | Path | None,
        *,
        source: str,
    ) -> CoreConfig:
        if not isinstance(raw, Mapping):
            raise ConfigError(
                "Configuration root must be a mapping",
                source=source,
            )
        values = dict(raw)
        project = values.get("project")
        if base_dir is not None:
            base = Path(base_dir).resolve()
            if isinstance(project, Mapping):
                project_values = dict(project)
                root_value = project_values.get("root")
                if root_value is None or root_value == "":
                    project_values["root"] = str(base)
                elif isinstance(root_value, (str, Path)):
                    root_path = Path(root_value)
                    project_values["root"] = str(
                        root_path if root_path.is_absolute() else (base / root_path).resolve()
                    )
                values["project"] = project_values
            elif isinstance(project, ProjectConfig):
                root_path = project.root or base
                if not root_path.is_absolute():
                    root_path = (base / root_path).resolve()
                values["project"] = project.model_copy(update={"root": root_path})
        try:
            return CoreConfig.model_validate(values)
        except ValidationError as exc:
            raise ConfigError(
                f"Invalid configuration in {source}",
                errors=_validation_errors(exc),
                source=source,
            ) from exc


def load_config(
    source: str | Path | Mapping[str, Any] | CoreConfig,
    *,
    base_dir: str | Path | None = None,
) -> CoreConfig:
    """Load a canonical configuration from any supported source."""
    return ConfigLoader(base_dir).load(source)


def load_yaml_config(path: str | Path) -> CoreConfig:
    """Load a canonical configuration from a YAML file."""
    return ConfigLoader().load_yaml(path)


def dump_yaml_config(config: CoreConfig, path: str | Path) -> Path:
    """Write a canonical configuration as YAML and return its path."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return output


# Short alias for callers who prefer ``load_yaml``.
load_yaml = load_yaml_config
