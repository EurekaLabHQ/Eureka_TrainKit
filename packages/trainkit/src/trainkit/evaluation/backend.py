"""Pipeline adapter for the dependency-light EvalLab metrics engine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..core.config import EvaluationConfig
from ..core.interfaces import (
    DatasetSplit,
    EvaluationBackend,
    EvaluationResult,
    ModelAdapter,
    TrainingResult,
)
from .metrics import EvalLab

_TARGET_KEYS = ("target", "label", "labels", "y")
_FEATURE_KEYS = ("features", "X", "x")


def _mapping_xy(data: Mapping[str, Any]) -> tuple[Any, Any]:
    feature_key = next((key for key in _FEATURE_KEYS if key in data), None)
    target_key = next((key for key in _TARGET_KEYS if key in data), None)
    if feature_key is not None and target_key is not None:
        return data[feature_key], data[target_key]
    if target_key is None:
        raise ValueError("Evaluation data must contain a target, label, or y field")
    target = data[target_key]
    features = {key: value for key, value in data.items() if key != target_key}
    return features, target


def _row_xy(row: Mapping[str, Any]) -> tuple[dict[str, Any], Any]:
    target_key = next((key for key in _TARGET_KEYS if key in row), None)
    if target_key is None:
        raise ValueError("Evaluation rows must contain a target, label, or y field")
    return {key: value for key, value in row.items() if key != target_key}, row[target_key]


def _unpack_test(data: Any) -> tuple[Any, Any]:
    if isinstance(data, Mapping):
        return _mapping_xy(data)
    if isinstance(data, tuple) and len(data) == 2:
        return data[0], data[1]
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        rows = list(data)
        if rows and all(isinstance(row, Mapping) for row in rows):
            targets = []
            features = []
            for row in rows:
                feature, target = _row_xy(row)
                features.append(feature)
                if isinstance(target, (list, tuple)):
                    targets.extend(target)
                else:
                    targets.append(target)
            return features, targets
        # A two-item list/tuple of feature and target collections is a common
        # in-memory representation. Require both items to be non-scalar.
        if len(rows) == 2 and all(
            isinstance(item, Sequence) and not isinstance(item, (str, bytes))
            for item in rows
        ):
            return rows[0], rows[1]
    raise ValueError(
        "Evaluation split must be a (features, targets) pair or a sequence of mappings"
    )


class EvalLabBackend(EvaluationBackend):
    """Adapt :class:`EvalLab` to the core evaluation backend interface."""

    def __init__(self, *, average: str | None = None, pos_label: Any = 1) -> None:
        self.evaluator = EvalLab(average=average, pos_label=pos_label)

    @property
    def name(self) -> str:
        return "eval_lab"

    def evaluate(
        self,
        model: ModelAdapter,
        result: TrainingResult,
        split: DatasetSplit,
        config: EvaluationConfig,
    ) -> EvaluationResult:
        features, targets = _unpack_test(split.test)
        predictions = model.predict(result.model, features)
        return self.evaluator.evaluate(
            targets,
            predictions,
            metric_names=config.metrics,
        )

    def evaluate_all(self, y_true: Any, y_pred: Any) -> dict[str, Any]:
        """Legacy convenience API using all classification metrics."""
        return self.evaluator.evaluate(y_true, y_pred).metrics


__all__ = ["EvalLabBackend"]
