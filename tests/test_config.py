"""Tests for Pydantic configuration models."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from eureka_trainkit.core.config import (
    DatasetConfig,
    ExperimentConfig,
    TrainingConfig,
)


class TestDatasetConfig:
    def test_valid_csv_config(self, tmp_path: Path) -> None:
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("a,b,target\n1,2,0\n3,4,1\n")
        config = DatasetConfig(
            name="my-data",
            source_type="csv",
            source=str(csv_file),
            target_column="target",
        )
        assert config.name == "my-data"
        assert config.target_column == "target"

    def test_empty_source_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DatasetConfig(name="x", source_type="csv", source="")

    def test_invalid_source_type_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DatasetConfig(name="x", source_type="database", source="localhost")


class TestTrainingConfig:
    def test_valid_config(self) -> None:
        config = TrainingConfig(
            trainer="sklearn-rf",
            evaluator="accuracy",
            hyperparameters={"n_estimators": 100},
        )
        assert config.trainer == "sklearn-rf"
        assert config.hyperparameters["n_estimators"] == 100

    def test_test_size_bounds(self) -> None:
        with pytest.raises(ValidationError):
            TrainingConfig(trainer="x", evaluator="y", test_size=0.0)
        with pytest.raises(ValidationError):
            TrainingConfig(trainer="x", evaluator="y", test_size=1.0)

    def test_invalid_device_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TrainingConfig(trainer="x", evaluator="y", device="tpu")


class TestExperimentConfig:
    def test_valid_experiment(self, tmp_path: Path) -> None:
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("a,b,target\n1,2,0\n")
        config = ExperimentConfig(
            name="my-experiment",
            dataset=DatasetConfig(
                name="data", source_type="csv", source=str(csv_file)
            ),
            training=TrainingConfig(trainer="rf", evaluator="accuracy"),
        )
        assert config.name == "my-experiment"

    def test_missing_csv_file_rejected(self) -> None:
        with pytest.raises(ValidationError, match="does not exist"):
            ExperimentConfig(
                name="bad",
                dataset=DatasetConfig(
                    name="data",
                    source_type="csv",
                    source="/nonexistent/file.csv",
                ),
                training=TrainingConfig(trainer="rf", evaluator="accuracy"),
            )

    def test_extra_fields_forbidden(self, tmp_path: Path) -> None:
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("a,b\n1,2\n")
        with pytest.raises(ValidationError):
            ExperimentConfig(
                name="x",
                dataset=DatasetConfig(
                    name="d", source_type="csv", source=str(csv_file)
                ),
                training=TrainingConfig(trainer="t", evaluator="e"),
                unexpected_field="nope",  # type: ignore
            )

    def test_hf_source_skips_file_check(self) -> None:
        """HF datasets are repo IDs, not local files — no existence check."""
        config = ExperimentConfig(
            name="hf-exp",
            dataset=DatasetConfig(
                name="glue", source_type="hf", source="nyu-mll/glue"
            ),
            training=TrainingConfig(trainer="bert", evaluator="accuracy"),
        )
        assert config.dataset.source == "nyu-mll/glue"
