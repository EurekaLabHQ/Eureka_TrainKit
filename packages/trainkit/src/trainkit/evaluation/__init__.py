"""EvalLab classification metrics and pipeline integration."""

from .backend import EvalLabBackend
from .metrics import (
    ClassificationMetrics,
    EvalLab,
    EvalLabEvaluator,
    EvalLabResult,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

__all__ = [
    "ClassificationMetrics",
    "EvalLab",
    "EvalLabBackend",
    "EvalLabEvaluator",
    "EvalLabResult",
    "accuracy_score",
    "confusion_matrix",
    "f1_score",
    "precision_score",
    "recall_score",
]
