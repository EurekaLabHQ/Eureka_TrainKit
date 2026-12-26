"""Validated transport models for dashboard requests."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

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


class ModelExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    checkpoint: str | None = None
    output: str | None = None


__all__ = [
    "DatasetBuildRequest",
    "DatasetPathImportRequest",
    "EvaluationRunRequest",
    "ExperimentCreateRequest",
    "ModelExportRequest",
    "TrainingRunRequest",
]
