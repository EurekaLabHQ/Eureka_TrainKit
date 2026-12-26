"""Model factories and adapters for classical ML and PyTorch.

Heavy dependencies are imported lazily. Importing this package does not require
NumPy, scikit-learn, or PyTorch until a corresponding adapter is used.
"""

from .pytorch import PyTorchModelAdapter, TorchModelAdapter, create_torch_model
from .sklearn import (
    LogisticRegressionAdapter,
    LogisticRegressionModelAdapter,
    RandomForestAdapter,
    RandomForestModelAdapter,
    SklearnClassifierAdapter,
    SklearnModelAdapter,
    create_sklearn_model,
)

_LAZY_TORCH_EXPORTS = {"MLP", "CNN", "PyTorchMLP", "PyTorchCNN"}


def __getattr__(name: str):
    if name in _LAZY_TORCH_EXPORTS:
        from . import pytorch as pytorch_module

        value = getattr(pytorch_module, name)
        globals()[name] = value
        return value
    raise AttributeError(name)


__all__ = [
    "CNN",
    "MLP",
    "LogisticRegressionAdapter",
    "LogisticRegressionModelAdapter",
    "PyTorchCNN",
    "PyTorchMLP",
    "PyTorchModelAdapter",
    "RandomForestAdapter",
    "RandomForestModelAdapter",
    "SklearnClassifierAdapter",
    "SklearnModelAdapter",
    "TorchModelAdapter",
    "create_sklearn_model",
    "create_torch_model",
]
