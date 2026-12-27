"""Validated transport models for dashboard requests."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from trainkit.cloud.models import CloudResourceConfig
from trainkit.core.config import EvaluationConfig, HardwareConfig, ModelConfig, TrainingConfig


class DatasetPathImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)
    name: str | None = None
    format: str | None = None


class DatasetBuildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str | None = None
    source: str | None = None
    config: dict[str, Any] | None = None
    ratios: dict[str, float] | None = None
    random_state: int | None = 42
    stratify_column: str | None = None
    group_column: str | None = None
    prevent_leakage: bool = False


class TrainingRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config: dict[str, Any] | None = None
    name: str | None = None
    dataset_id: str | None = None
    target_column: str | None = None
    feature_columns: list[str] | None = None
    model: ModelConfig | None = None
    training: TrainingConfig | None = None
    evaluation: EvaluationConfig | None = None
    hardware: HardwareConfig | None = None


class ExperimentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config: dict[str, Any]


class EvaluationRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    checkpoint: str | None = None
    metrics: list[str] | None = None


class EvaluationReportResponse(BaseModel):
    """Flat EvalLab report consumed by the evaluation dashboard."""

    model_config = ConfigDict(extra="allow")

    average: str | None = None
    labels: list[str | int | float | bool | None] = Field(default_factory=list)
    confusion_matrix: list[list[int]] | None = None
    per_class: dict[str, dict[str, float | int]] | None = None


class EvaluationTrainingResponse(BaseModel):
    """Training metadata returned alongside an on-demand evaluation."""

    history: list[dict[str, Any]]
    events: list[dict[str, Any]]
    checkpoints: list[str]
    epochs: int
    steps: int


class EvaluationRunResponse(BaseModel):
    """Dashboard response for ``POST /api/evaluation/runs``."""

    experiment_id: str
    run_id: str
    resumed_from: str | None
    metrics: dict[str, Any]
    evaluation: EvaluationReportResponse
    training: EvaluationTrainingResponse


class ModelExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    checkpoint: str | None = None
    output: str | None = None


class CloudJobRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="cloud-command", min_length=1)
    command: str = Field(min_length=1)
    resource: CloudResourceConfig | None = None
    # Alias used by the existing dashboard client.
    config: CloudResourceConfig | None = None
    allow_dependency_install: bool = False

    @model_validator(mode="after")
    def validate_resource_alias(self) -> CloudJobRunRequest:
        if self.resource is not None and self.config is not None:
            raise ValueError("Provide only one of resource or config")
        return self


class CloudTrainingRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config: dict[str, Any] | None = None
    config_path: str | None = None
    dataset: str | None = None
    resource: CloudResourceConfig | None = None
    allow_dependency_install: bool = False
    # Existing dashboard training payloads are accepted as a convenience.
    name: str | None = None
    dataset_id: str | None = None
    target_column: str | None = None
    feature_columns: list[str] | None = None
    model: ModelConfig | None = None
    training: TrainingConfig | None = None
    evaluation: EvaluationConfig | None = None
    hardware: HardwareConfig | None = None

    @model_validator(mode="after")
    def validate_config_source(self) -> CloudTrainingRunRequest:
        if self.config is not None and self.config_path is not None:
            raise ValueError("Provide only one of config or config_path")
        flat_fields = (
            self.name,
            self.dataset_id,
            self.target_column,
            self.feature_columns,
            self.model,
            self.training,
            self.evaluation,
            self.hardware,
        )
        if (
            self.config is None
            and self.config_path is None
            and not any(value is not None for value in flat_fields)
        ):
            raise ValueError("Provide config, config_path, or flat training fields")
        return self


class CloudResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint: str | None = None


__all__ = [
    "CloudJobRunRequest",
    "CloudResumeRequest",
    "CloudTrainingRunRequest",
    "DatasetBuildRequest",
    "DatasetPathImportRequest",
    "EvaluationReportResponse",
    "EvaluationRunResponse",
    "EvaluationTrainingResponse",
    "EvaluationRunRequest",
    "ExperimentCreateRequest",
    "ModelExportRequest",
    "TrainingRunRequest",
]
