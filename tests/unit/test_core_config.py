"""Unit tests for the centralized configuration and identifier APIs."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from trainkit.core.config import (
    CoreConfig,
    DatasetConfig,
    EvaluationConfig,
    HardwareConfig,
    ModelConfig,
    ProjectConfig,
    TrainingConfig,
    dump_yaml_config,
    load_yaml_config,
)
from trainkit.core.errors import ConfigError, ErrorCode
from trainkit.core.identifiers import ExperimentId


def core_mapping() -> dict[str, Any]:
    return {
        "project": {"name": "demo-project", "description": "Demo"},
        "dataset": {
            "name": "demo-data",
            "source_type": "memory",
            "source": "inline-demo",
            "target_column": "target",
            "adapter": "memory",
        },
        "model": {
            "name": "demo-model",
            "adapter": "demo",
            "framework": "python",
            "hyperparameters": {"threshold": 0.5},
        },
        "training": {
            "trainer": "demo-backend",
            "test_size": 0.25,
            "random_state": 42,
            "epochs": 2,
            "batch_size": 2,
        },
        "hardware": {"device": "cpu", "adapter": "local"},
        "evaluation": {"evaluator": "demo-evaluator", "metrics": ["accuracy"]},
    }


class TestCoreConfig:
    def test_six_sections_and_derived_name(self) -> None:
        config = CoreConfig.model_validate(core_mapping())
        assert config.name == "demo-project"
        assert isinstance(config.project, ProjectConfig)
        assert isinstance(config.dataset, DatasetConfig)
        assert isinstance(config.model, ModelConfig)
        assert isinstance(config.training, TrainingConfig)
        assert isinstance(config.hardware, HardwareConfig)
        assert isinstance(config.evaluation, EvaluationConfig)
        assert config.training.epochs == 2

    def test_direct_construction_and_schema_allow_derived_name(self) -> None:
        config = CoreConfig(
            project=ProjectConfig(name="direct-project"),
            dataset=DatasetConfig(name="data", source_type="memory", source="inline"),
            model=ModelConfig(name="model"),
        )
        assert config.name == "direct-project"
        assert "name" not in CoreConfig.model_json_schema().get("required", [])

    def test_yaml_load_and_round_trip(self, tmp_path: Path) -> None:
        source = tmp_path / "pipeline.yaml"
        source.write_text(yaml.safe_dump(core_mapping()), encoding="utf-8")
        config = load_yaml_config(source)
        assert config.project.name == "demo-project"
        assert config.model.adapter == "demo"

        output = dump_yaml_config(config, tmp_path / "roundtrip.yaml")
        assert load_yaml_config(output).model_dump() == config.model_dump()

    def test_relative_csv_path_uses_yaml_directory(self, tmp_path: Path) -> None:
        (tmp_path / "data.csv").write_text("x,target\n1,0\n", encoding="utf-8")
        values = core_mapping()
        values["project"] = {"name": "demo-project"}
        values["dataset"] = {
            "name": "csv-data",
            "source_type": "csv",
            "source": "data.csv",
        }
        source = tmp_path / "csv.yaml"
        source.write_text(yaml.safe_dump(values), encoding="utf-8")

        config = load_yaml_config(source)
        assert config.project.root == tmp_path.resolve()
        assert config.dataset.source == "data.csv"

    def test_missing_local_file_has_structured_error(self, tmp_path: Path) -> None:
        values = core_mapping()
        values["dataset"] = {
            "name": "csv-data",
            "source_type": "csv",
            "source": "missing.csv",
        }
        source = tmp_path / "missing.yaml"
        source.write_text(yaml.safe_dump(values), encoding="utf-8")

        with pytest.raises(ConfigError) as caught:
            load_yaml_config(source)
        assert caught.value.code == ErrorCode.CONFIG_VALIDATION.value
        assert caught.value.errors
        assert caught.value.to_dict()["details"]["source"] == str(source)

    def test_invalid_values_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TrainingConfig(test_size=1.0)
        with pytest.raises(ValidationError):
            TrainingConfig(epochs=0)
        with pytest.raises(ValidationError):
            HardwareConfig(device="tpu")
        with pytest.raises(ValidationError):
            EvaluationConfig(metrics=["accuracy", "accuracy"])
        with pytest.raises(ValidationError):
            CoreConfig.model_validate({**core_mapping(), "unknown": True})

    def test_yaml_parse_error_is_structured(self, tmp_path: Path) -> None:
        source = tmp_path / "broken.yaml"
        source.write_text("project: [unterminated", encoding="utf-8")
        with pytest.raises(ConfigError) as caught:
            load_yaml_config(source)
        assert caught.value.code == ErrorCode.CONFIG_LOAD.value


class TestExperimentId:
    def test_generate_and_normalize(self) -> None:
        first = ExperimentId.generate()
        second = ExperimentId.new()
        assert isinstance(first, str)
        assert first != second
        assert ExperimentId(first.upper()) == first
        assert first.uuid.version == 4

    def test_invalid_identifier_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="Invalid experiment UUID"):
            ExperimentId("not-a-uuid")
