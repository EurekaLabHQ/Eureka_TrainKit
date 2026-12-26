"""Local traditional and PyTorch training engine.

The package imports without optional ML dependencies. Scikit-learn and torch
are loaded only when their corresponding training path is initialized.
"""

from ..core.interfaces import TrainingEvent, TrainingResult
from .callbacks import Callback, EarlyStopping, EarlyStoppingCallback, TrainingCallback
from .config import EarlyStoppingConfig, EngineConfig, TrainingEngineConfig
from .engine import Engine, TrainingEngine
from .errors import CheckpointError, TrainingDependencyError, TrainingError
from .pytorch import PyTorchTrainer, PyTorchTrainingBackend, TorchTrainer
from .traditional import SklearnTrainer, SklearnTrainingBackend, TraditionalTrainer

__all__ = [
    "Callback",
    "CheckpointError",
    "EarlyStopping",
    "EarlyStoppingCallback",
    "EarlyStoppingConfig",
    "Engine",
    "EngineConfig",
    "PyTorchTrainer",
    "PyTorchTrainingBackend",
    "SklearnTrainer",
    "SklearnTrainingBackend",
    "TorchTrainer",
    "TrainingCallback",
    "TrainingDependencyError",
    "TrainingEngine",
    "TrainingEngineConfig",
    "TrainingError",
    "TrainingEvent",
    "TrainingResult",
    "TraditionalTrainer",
]
