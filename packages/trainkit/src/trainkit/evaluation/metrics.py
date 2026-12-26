"""Dependency-light classification metrics and the EvalLab public API."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..core.interfaces import EvaluationResult


@dataclass(frozen=True)
class EvalLabResult(EvaluationResult):
    """Evaluation result with convenient confusion-matrix access."""

    @property
    def confusion_matrix(self) -> list[list[int]]:
        return self.details["confusion_matrix"]

    @property
    def labels(self) -> list[Any]:
        return self.details["labels"]

    @property
    def per_class(self) -> dict[Any, dict[str, float | int]]:
        return self.details["per_class"]

    def to_dict(self) -> dict[str, Any]:
        """Return a flat report; mapping access also supports nested keys."""
        return {**self.metrics, **self.details}


def _to_list(values: Any) -> list[Any]:
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError("Labels and predictions must be one-dimensional iterables")
    return list(values)


def _validate_pairs(y_true: Any, y_pred: Any) -> tuple[list[Any], list[Any]]:
    true = _to_list(y_true)
    predicted = _to_list(y_pred)
    if len(true) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length")
    if not true:
        raise ValueError("Cannot evaluate an empty label collection")
    try:
        for value in [*true, *predicted]:
            hash(value)
    except TypeError as exc:
        raise ValueError("Class labels must be scalar hashable values") from exc
    return true, predicted


def _label_order(values: Iterable[Any]) -> list[Any]:
    unique = list(dict.fromkeys(values))
    try:
        return sorted(unique)
    except TypeError:
        return sorted(unique, key=lambda value: (type(value).__name__, str(value)))


def _normalize_average(value: str) -> str:
    normalized = str(value).strip().lower().replace("-", "_")
    aliases = {"avg": "macro", "macro_avg": "macro", "weighted_avg": "weighted"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"binary", "macro", "micro", "weighted", "none"}:
        raise ValueError(f"Unsupported averaging strategy: {value!r}")
    return normalized


class EvalLab:
    """Compute classification metrics without requiring a ML dependency.

    ``average=None`` chooses binary averaging for a two-class problem when
    ``pos_label`` is present, and macro averaging otherwise. Explicit
    ``binary``, ``macro``, ``micro``, ``weighted``, and ``none`` strategies are
    available for every metric.
    """

    def __init__(self, average: str | None = None, *, pos_label: Any = 1) -> None:
        self.average = average
        self.pos_label = pos_label

    @staticmethod
    def accuracy(y_true: Any, y_pred: Any) -> float:
        true, predicted = _validate_pairs(y_true, y_pred)
        return sum(left == right for left, right in zip(true, predicted, strict=True)) / len(true)

    @staticmethod
    def _labels(
        true: Sequence[Any], predicted: Sequence[Any], labels: Sequence[Any] | None
    ) -> list[Any]:
        if labels is not None:
            return list(labels)
        return _label_order([*true, *predicted])

    @staticmethod
    def _per_class(
        true: Sequence[Any], predicted: Sequence[Any], labels: Sequence[Any]
    ) -> dict[Any, dict[str, float | int]]:
        true_counts = Counter(true)
        predicted_counts = Counter(predicted)
        result: dict[Any, dict[str, float | int]] = {}
        for label in labels:
            tp = sum(
                actual == label and guess == label
                for actual, guess in zip(true, predicted, strict=True)
            )
            fp = predicted_counts[label] - tp
            fn = true_counts[label] - tp
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            result[label] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": true_counts[label],
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        return result

    @staticmethod
    def _confusion_matrix(
        true: Sequence[Any], predicted: Sequence[Any], labels: Sequence[Any]
    ) -> list[list[int]]:
        indices = {label: index for index, label in enumerate(labels)}
        matrix = [[0 for _ in labels] for _ in labels]
        for actual, guess in zip(true, predicted, strict=True):
            if actual in indices and guess in indices:
                matrix[indices[actual]][indices[guess]] += 1
        return matrix

    def _resolve_average(
        self,
        labels: Sequence[Any],
        average: str | None,
        pos_label: Any,
    ) -> str:
        selected = average if average is not None else self.average
        positive = self.pos_label if pos_label is None else pos_label
        if selected is None:
            if len(labels) == 2 and (positive is None or positive in labels):
                return "binary"
            return "macro"
        return _normalize_average(selected)

    @staticmethod
    def _positive_label(labels: Sequence[Any], pos_label: Any) -> Any:
        if pos_label is not None:
            if pos_label not in labels:
                raise ValueError(f"pos_label {pos_label!r} is not present in labels")
            return pos_label
        if len(labels) == 2:
            return labels[-1]
        raise ValueError("Binary averaging requires exactly two labels or an explicit pos_label")

    @staticmethod
    def _average_metric(
        per_class: Mapping[Any, Mapping[str, float | int]],
        metric: str,
        average: str,
        *,
        pos_label: Any,
    ) -> Any:
        if average == "none":
            return {label: values[metric] for label, values in per_class.items()}
        if average == "binary":
            label = EvalLab._positive_label(list(per_class), pos_label)
            return float(per_class[label][metric])
        if average == "micro":
            tp = sum(int(values["tp"]) for values in per_class.values())
            fp = sum(int(values["fp"]) for values in per_class.values())
            fn = sum(int(values["fn"]) for values in per_class.values())
            if metric == "precision":
                return tp / (tp + fp) if tp + fp else 0.0
            if metric == "recall":
                return tp / (tp + fn) if tp + fn else 0.0
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        labels = list(per_class)
        if average == "weighted":
            total_support = sum(int(per_class[label]["support"]) for label in labels)
            if total_support == 0:
                return 0.0
            return (
                sum(
                    float(per_class[label][metric]) * int(per_class[label]["support"])
                    for label in labels
                )
                / total_support
            )
        return (
            sum(float(per_class[label][metric]) for label in labels) / len(labels)
            if labels
            else 0.0
        )

    def _score(
        self,
        y_true: Any,
        y_pred: Any,
        metric: str,
        *,
        average: str | None,
        labels: Sequence[Any] | None,
        pos_label: Any,
    ) -> Any:
        true, predicted = _validate_pairs(y_true, y_pred)
        label_values = self._labels(true, predicted, labels)
        selected = self._resolve_average(label_values, average, pos_label)
        positive = self.pos_label if pos_label is None else pos_label
        per_class = self._per_class(true, predicted, label_values)
        return self._average_metric(
            per_class,
            metric,
            selected,
            pos_label=positive,
        )

    def precision(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        average: str | None = None,
        labels: Sequence[Any] | None = None,
        pos_label: Any = None,
    ) -> Any:
        return self._score(
            y_true, y_pred, "precision", average=average, labels=labels, pos_label=pos_label
        )

    def recall(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        average: str | None = None,
        labels: Sequence[Any] | None = None,
        pos_label: Any = None,
    ) -> Any:
        return self._score(
            y_true, y_pred, "recall", average=average, labels=labels, pos_label=pos_label
        )

    def f1(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        average: str | None = None,
        labels: Sequence[Any] | None = None,
        pos_label: Any = None,
    ) -> Any:
        return self._score(
            y_true, y_pred, "f1", average=average, labels=labels, pos_label=pos_label
        )

    f1_score = f1

    def confusion_matrix(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        labels: Sequence[Any] | None = None,
    ) -> list[list[int]]:
        true, predicted = _validate_pairs(y_true, y_pred)
        label_values = self._labels(true, predicted, labels)
        return self._confusion_matrix(true, predicted, label_values)

    def confusion_matrix_details(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        labels: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        true, predicted = _validate_pairs(y_true, y_pred)
        label_values = self._labels(true, predicted, labels)
        return {
            "labels": label_values,
            "matrix": self._confusion_matrix(true, predicted, label_values),
        }

    def precision_recall_fscore_support(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        average: str | None = None,
        labels: Sequence[Any] | None = None,
        pos_label: Any = None,
    ) -> dict[str, Any]:
        true, predicted = _validate_pairs(y_true, y_pred)
        label_values = self._labels(true, predicted, labels)
        selected = self._resolve_average(label_values, average, pos_label)
        positive = self.pos_label if pos_label is None else pos_label
        per_class = self._per_class(true, predicted, label_values)
        return {
            metric: self._average_metric(per_class, metric, selected, pos_label=positive)
            for metric in ("precision", "recall", "f1")
        } | {"support": {label: values["support"] for label, values in per_class.items()}}

    def evaluate(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        average: str | None = None,
        labels: Sequence[Any] | None = None,
        pos_label: Any = None,
        metric_names: Iterable[str] | str | None = None,
    ) -> EvalLabResult:
        """Return accuracy, precision, recall, F1, and confusion details."""
        true, predicted = _validate_pairs(y_true, y_pred)
        label_values = self._labels(true, predicted, labels)
        selected = self._resolve_average(label_values, average, pos_label)
        positive = self.pos_label if pos_label is None else pos_label
        per_class = self._per_class(true, predicted, label_values)
        if metric_names is None:
            requested = ["accuracy", "precision", "recall", "f1"]
        elif isinstance(metric_names, str):
            requested = [metric_names]
        else:
            requested = list(metric_names)
        aliases = {"f1_score": "f1", "f1-score": "f1"}
        requested = [aliases.get(name, name) for name in requested]
        unknown = set(requested) - {"accuracy", "precision", "recall", "f1"}
        if unknown:
            raise ValueError(f"Unsupported evaluation metrics: {sorted(unknown)}")

        metrics: dict[str, Any] = {}
        for name in requested:
            if name == "accuracy":
                metrics[name] = self.accuracy(true, predicted)
            else:
                metrics[name] = self._average_metric(per_class, name, selected, pos_label=positive)
        return EvalLabResult(
            metrics=metrics,
            details={
                "average": selected,
                "labels": label_values,
                "confusion_matrix": self._confusion_matrix(true, predicted, label_values),
                "per_class": per_class,
                "support": {label: values["support"] for label, values in per_class.items()},
            },
        )

    def classification_report(self, y_true: Any, y_pred: Any, **kwargs: Any) -> dict[str, Any]:
        return self.evaluate(y_true, y_pred, **kwargs).to_dict()

    def compute_metrics(self, y_true: Any, y_pred: Any, **kwargs: Any) -> dict[str, Any]:
        return self.evaluate(y_true, y_pred, **kwargs).to_dict()

    evaluate_metrics = compute_metrics


# Functional helpers are convenient for small scripts and tests.
def accuracy_score(y_true: Any, y_pred: Any) -> float:
    return EvalLab.accuracy(y_true, y_pred)


def precision_score(y_true: Any, y_pred: Any, **kwargs: Any) -> Any:
    return EvalLab().precision(y_true, y_pred, **kwargs)


def recall_score(y_true: Any, y_pred: Any, **kwargs: Any) -> Any:
    return EvalLab().recall(y_true, y_pred, **kwargs)


def f1_score(y_true: Any, y_pred: Any, **kwargs: Any) -> Any:
    return EvalLab().f1(y_true, y_pred, **kwargs)


def confusion_matrix(y_true: Any, y_pred: Any, **kwargs: Any) -> list[list[int]]:
    return EvalLab().confusion_matrix(y_true, y_pred, **kwargs)


EvalLabEvaluator = EvalLab
ClassificationMetrics = EvalLab


__all__ = [
    "EvalLab",
    "EvalLabEvaluator",
    "EvalLabResult",
    "ClassificationMetrics",
    "accuracy_score",
    "confusion_matrix",
    "f1_score",
    "precision_score",
    "recall_score",
]
