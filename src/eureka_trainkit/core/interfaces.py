"""Abstract base classes defining the core contracts.

All adapters (models, datasets, evaluators, storage backends) must
implement these interfaces. Both CLI and web dashboard consume these
same interfaces.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterator


class Dataset(ABC):
    """Abstract dataset interface.

    Implementations wrap data sources (CSV, HF datasets, in-memory, etc).
    Original datasets are never modified — implementations must be read-only
    with respect to the source.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable dataset name."""
        ...

    @abstractmethod
    def load(self) -> Any:
        """Load the full dataset into memory. Returns a DataFrame, array, or dataset object."""
        ...

    @abstractmethod
    def split(
        self, test_size: float = 0.2, random_state: int | None = None
    ) -> tuple[Any, Any]:
        """Split into (train, test). Must be reproducible given random_state."""
        ...

    @abstractmethod
    def schema(self) -> dict[str, str]:
        """Return column/feature name to dtype mapping."""
        ...


class Trainer(ABC):
    """Abstract trainer interface.

    Implementations wrap training logic (sklearn, PyTorch, HF Transformers).
    Hardware independence is achieved via adapters — the trainer does not
    assume a specific device.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Trainer identifier (e.g., 'sklearn-rf', 'torch-cnn')."""
        ...

    @abstractmethod
    def fit(self, X_train: Any, y_train: Any, **kwargs: Any) -> Any:
        """Train the model. Returns the trained model object."""
        ...

    @abstractmethod
    def predict(self, X: Any) -> Any:
        """Generate predictions. Must be called after fit()."""
        ...

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the trained model to disk."""
        ...

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load a trained model from disk."""
        ...


class Evaluator(ABC):
    """Abstract evaluator interface.

    Computes metrics from predictions and ground truth.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Evaluator identifier (e.g., 'accuracy', 'f1', 'rouge')."""
        ...

    @abstractmethod
    def evaluate(self, y_true: Any, y_pred: Any) -> float:
        """Compute a single metric score."""
        ...

    @abstractmethod
    def evaluate_all(self, y_true: Any, y_pred: Any) -> dict[str, float]:
        """Compute all metrics this evaluator supports."""
        ...


class StorageBackend(ABC):
    """Abstract storage backend interface.

    Implementations handle experiment metadata (SQLite) and artifacts
    (filesystem). Separate concerns: metadata vs binary artifacts.
    """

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
    """Abstract artifact storage interface.

    Handles model checkpoints, logs, plots, and output files.
    """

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
