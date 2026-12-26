"""Shared adapter contracts for the core engine.

The original ``Dataset``, ``Trainer``, and ``Evaluator`` names are retained as
aliases for backwards compatibility. New pipeline code should use the explicit
``DatasetAdapter``, ``ModelAdapter``, ``TrainingBackend``, ``EvaluationBackend``,
and ``HardwareAdapter`` contracts below.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import (
    CoreConfig,
    DatasetConfig,
    EvaluationConfig,
    HardwareConfig,
    ModelConfig,
    TrainingConfig,
)


@dataclass(frozen=True)
class DatasetSplit:
    """Adapter-neutral train/test data container."""

    train: Any
    test: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingResult:
    """Result returned by a training backend."""

    model: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationResult:
    """Metrics and optional details returned by an evaluation backend."""

    metrics: dict[str, float]
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HardwareContext:
    """Resolved hardware context passed to training backends."""

    device: str
    backend: str
    details: dict[str, Any] = field(default_factory=dict)


class DatasetAdapter(ABC):
    """Load and split data without modifying the original source."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Dataset adapter identifier."""
        ...

    @abstractmethod
    def load(self, config: DatasetConfig) -> Any:
        """Load data described by ``config``."""
        ...

    @abstractmethod
    def split(
        self,
        data: Any,
        *,
        test_size: float = 0.2,
        random_state: int | None = None,
    ) -> DatasetSplit:
        """Return a reproducible train/test split."""
        ...

    def schema(self, data: Any = None) -> dict[str, str]:
        """Return an optional feature-to-dtype schema."""
        return {}

    def prepare(self, config: DatasetConfig, training: TrainingConfig) -> DatasetSplit:
        """Load and split using the training split settings."""
        data = self.load(config)
        return self.split(
            data,
            test_size=training.test_size,
            random_state=training.random_state,
        )


class ModelAdapter(ABC):
    """Fit and predict through a model-specific adapter."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Model adapter identifier."""
        ...

    @abstractmethod
    def fit(
        self,
        data: Any,
        *,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        hardware_config: HardwareConfig,
    ) -> Any:
        """Fit and return a trained model object."""
        ...

    @abstractmethod
    def predict(self, model: Any, data: Any) -> Any:
        """Generate predictions for ``data`` using a fitted model."""
        ...

    def save(self, path: Path) -> None:
        """Optionally persist a model; adapters may override this."""
        raise NotImplementedError(f"{self.name} does not support model persistence")

    def load(self, path: Path) -> None:
        """Optionally restore a model; adapters may override this."""
        raise NotImplementedError(f"{self.name} does not support model persistence")


class TrainingBackend(ABC):
    """Execute local training using a model adapter and data split."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Training backend identifier."""
        ...

    @abstractmethod
    def train(
        self,
        model: ModelAdapter,
        split: DatasetSplit,
        config: CoreConfig,
        hardware: HardwareContext,
    ) -> TrainingResult:
        """Run training and return a :class:`TrainingResult`."""
        ...


class EvaluationBackend(ABC):
    """Evaluate a fitted model against a held-out split."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Evaluation backend identifier."""
        ...

    @abstractmethod
    def evaluate(
        self,
        model: ModelAdapter,
        result: TrainingResult,
        split: DatasetSplit,
        config: EvaluationConfig,
    ) -> EvaluationResult:
        """Compute evaluation metrics."""
        ...

    def evaluate_all(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """Legacy convenience method; adapters may override it."""
        raise NotImplementedError


class HardwareAdapter(ABC):
    """Resolve a hardware request into a local execution context."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Hardware adapter identifier."""
        ...

    @abstractmethod
    def resolve(self, config: HardwareConfig) -> HardwareContext:
        """Resolve the requested device without claiming untested hardware."""
        ...


@dataclass(frozen=True)
class PipelineAdapters:
    """The five adapter contracts required by :class:`PipelineOrchestrator`."""

    dataset: DatasetAdapter
    model: ModelAdapter
    training: TrainingBackend
    evaluation: EvaluationBackend
    hardware: HardwareAdapter


# Backwards-compatible names for the original public interfaces.
Dataset = DatasetAdapter
Trainer = ModelAdapter
Evaluator = EvaluationBackend


class StorageBackend(ABC):
    """Abstract storage backend for experiment metadata."""

    @abstractmethod
    def connect(self) -> None:
        """Establish connection / prepare storage."""
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """Close connection / clean up."""
        ...

    @abstractmethod
    def health_check(self) -> bool:
        """Verify storage is accessible and writable."""
        ...


class ArtifactStore(ABC):
    """Abstract artifact storage interface."""

    @abstractmethod
    def save_artifact(self, experiment_id: str, name: str, data: bytes) -> Path:
        """Save binary artifact. Returns the stored path."""
        ...

    @abstractmethod
    def load_artifact(self, experiment_id: str, name: str) -> bytes:
        """Load binary artifact."""
        ...

    @abstractmethod
    def list_artifacts(self, experiment_id: str) -> list[str]:
        """List all artifact names for an experiment."""
        ...

    @abstractmethod
    def delete_artifact(self, experiment_id: str, name: str) -> None:
        """Remove an artifact."""
        ...
