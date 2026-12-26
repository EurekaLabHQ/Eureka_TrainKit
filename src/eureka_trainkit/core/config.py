"""Pydantic models for experiment configuration.

All configuration inputs are validated here. Invalid configs are rejected
at the boundary, never deep in the training pipeline.
"""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class DatasetConfig(BaseModel):
    """Configuration for a dataset source."""

    name: str = Field(..., min_length=1, description="Dataset identifier")
    source_type: Literal["csv", "json", "hf", "memory"] = Field(
        ..., description="Where the data comes from"
    )
    source: str = Field(..., description="Path, HF repo ID, or inline reference")
    target_column: str | None = Field(
        default=None, description="Target column for supervised learning"
    )
    feature_columns: list[str] | None = Field(
        default=None, description="Explicit feature columns (None = all except target)"
    )

    @field_validator("source")
    @classmethod
    def validate_source_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("source must not be empty")
        return v


class TrainingConfig(BaseModel):
    """Configuration for a training run."""

    trainer: str = Field(..., min_length=1, description="Trainer adapter name")
    evaluator: str = Field(..., min_length=1, description="Evaluator adapter name")
    hyperparameters: dict[str, Any] = Field(
        default_factory=dict, description="Model-specific hyperparameters"
    )
    test_size: float = Field(
        default=0.2, gt=0.0, lt=1.0, description="Fraction for test split"
    )
    random_state: int | None = Field(
        default=42, description="Random seed for reproducibility"
    )
    device: Literal["auto", "cpu", "cuda", "mps"] = Field(
        default="auto", description="Hardware device preference"
    )


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration.

    Validates the full experiment spec before any training begins.
    """

    name: str = Field(..., min_length=1, description="Experiment name")
    description: str = Field(default="", description="Human-readable description")
    dataset: DatasetConfig
    training: TrainingConfig
    tags: list[str] = Field(default_factory=list, description="Free-form tags")

    @model_validator(mode="after")
    def validate_paths(self) -> "ExperimentConfig":
        """Ensure CSV/JSON sources point to existing files."""
        if self.dataset.source_type in ("csv", "json"):
            p = Path(self.dataset.source)
            if not p.exists():
                raise ValueError(
                    f"Dataset source file does not exist: {self.dataset.source}"
                )
        return self

    model_config = {"extra": "forbid"}
