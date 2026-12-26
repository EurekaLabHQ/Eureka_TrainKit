"""Tests for EvalLab metrics and its core pipeline adapter."""

from typing import Any

import pytest

from trainkit.core.config import EvaluationConfig
from trainkit.core.interfaces import DatasetSplit, TrainingResult
from trainkit.evaluation import EvalLab, EvalLabBackend


def test_binary_metrics_and_confusion_matrix() -> None:
    evaluator = EvalLab()
    result = evaluator.evaluate([0, 0, 1, 1], [0, 1, 1, 1])

    assert result.metrics["accuracy"] == pytest.approx(0.75)
    assert result.metrics["precision"] == pytest.approx(2 / 3)
    assert result.metrics["recall"] == pytest.approx(1.0)
    assert result.metrics["f1"] == pytest.approx(0.8)
    assert result.confusion_matrix == [[1, 1], [0, 2]]
    assert result.labels == [0, 1]
    assert result["accuracy"] == pytest.approx(0.75)


def test_macro_weighted_micro_and_per_class_averaging() -> None:
    true = [0, 0, 1, 1]
    predicted = [0, 1, 1, 1]
    evaluator = EvalLab()

    assert evaluator.precision(true, predicted, average="macro") == pytest.approx(5 / 6)
    assert evaluator.recall(true, predicted, average="macro") == pytest.approx(0.75)
    assert evaluator.f1(true, predicted, average="weighted") == pytest.approx(11 / 15)
    assert evaluator.precision(true, predicted, average="micro") == pytest.approx(0.75)
    per_class = evaluator.recall(true, predicted, average="none")
    assert per_class == {0: 0.5, 1: 1.0}


def test_multiclass_metrics_have_stable_labels() -> None:
    result = EvalLab().evaluate([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0])

    assert result.labels == [0, 1, 2]
    assert result.confusion_matrix == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert result.metrics["accuracy"] == pytest.approx(2 / 3)
    assert result.per_class[1]["recall"] == pytest.approx(1.0)
    assert result.per_class[2]["precision"] == pytest.approx(1.0)


def test_metric_selection_and_validation() -> None:
    result = EvalLab().evaluate([0, 1], [0, 1], metric_names=["accuracy", "f1_score"])
    assert set(result.metrics) == {"accuracy", "f1"}

    with pytest.raises(ValueError, match="same length"):
        EvalLab().evaluate([0, 1], [0])
    with pytest.raises(ValueError, match="empty"):
        EvalLab().evaluate([], [])
    with pytest.raises(ValueError, match="Unsupported averaging"):
        EvalLab().precision([0, 1], [0, 1], average="bad")


class _Model:
    def predict(self, model: Any, data: Any) -> list[int]:
        return [int(row["x"] >= 0.5) for row in data]


def test_eval_lab_backend_uses_pipeline_contract() -> None:
    backend = EvalLabBackend()
    split = DatasetSplit(
        train=[],
        test=[{"x": 0.1, "target": 0}, {"x": 0.9, "target": 1}],
    )
    result = backend.evaluate(
        _Model(),
        TrainingResult(model={"threshold": 0.5}),
        split,
        EvaluationConfig(metrics=["accuracy", "precision", "recall", "f1"]),
    )

    assert result.metrics == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert backend.evaluate_all([0, 1], [0, 1])["accuracy"] == 1.0
