"""Service-level configuration and encoding regressions for target leakage."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from trainkit.core.errors import ConfigError, ErrorCode
from trainkit.experiments.service import TrainKitService


def _write_config(
    path: Path, labels: tuple[Any, Any], *, explicit_target: bool, include_target: bool
) -> Path:
    records = [{"feature": index - 20, "target": labels[index >= 20]} for index in range(40)]
    dataset = {
        "name": "target-feature-test",
        "source_type": "memory",
        "source": "inline",
        "options": {"records": records},
        "feature_columns": ["feature", "target"] if include_target else ["feature"],
    }
    if explicit_target:
        dataset["target_column"] = "target"
    config = {
        "project": {"name": "target-feature-test"},
        "dataset": dataset,
        "model": {"name": "logistic_regression", "framework": "sklearn"},
        "training": {"random_state": 42, "test_size": 0.25},
        "hardware": {"device": "cpu"},
    }
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.mark.parametrize("labels", [(0, 1), ("low", "high")], ids=["numeric", "categorical"])
@pytest.mark.parametrize("explicit_target", [True, False], ids=["explicit", "inferred"])
def test_service_rejects_target_in_explicit_feature_columns(
    tmp_path: Path, labels: tuple[Any, Any], explicit_target: bool
) -> None:
    config = _write_config(
        tmp_path / "experiment.yaml", labels, explicit_target=explicit_target, include_target=True
    )
    service = TrainKitService(tmp_path / "workspace")

    with pytest.raises(ConfigError) as caught:
        service.start(config)

    assert caught.value.code == ErrorCode.CONFIG_VALIDATION.value
    assert any(
        list(error["loc"]) == ["dataset", "feature_columns"]
        and "target_column 'target'" in error["msg"]
        for error in caught.value.errors
    )


@pytest.mark.parametrize("labels", [(0, 1), ("low", "high")], ids=["numeric", "categorical"])
@pytest.mark.parametrize("explicit_target", [True, False], ids=["explicit", "inferred"])
def test_service_trains_with_non_target_explicit_features(
    tmp_path: Path, labels: tuple[Any, Any], explicit_target: bool
) -> None:
    pytest.importorskip("sklearn")
    config = _write_config(
        tmp_path / "experiment.yaml", labels, explicit_target=explicit_target, include_target=False
    )
    service = TrainKitService(tmp_path / "workspace")

    outcome = service.start(config)

    assert service.manager.get(outcome.experiment_id)["status"] == "completed"
    encoder = service.manager.get_datasets(outcome.experiment_id)[-1]["metadata"]["encoder"]
    assert encoder["target_column"] == "target"
    assert encoder["feature_columns"] == ["feature"]
    assert set(encoder["classes"]) == set(labels)
