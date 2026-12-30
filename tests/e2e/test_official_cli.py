"""End-to-end tests for the official ``trainkit`` Typer application."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from trainkit.experiments import ExperimentManager
from trainkit_cli.app import app

runner = CliRunner()


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "my-project"
    monkeypatch.setenv("TRAINKIT_WORKSPACE", str(path))
    monkeypatch.delenv("ETK_WORKSPACE", raising=False)
    return path


def _write_csv(path: Path, rows: int = 40) -> Path:
    lines = ["x,target"]
    for index in range(rows):
        value = index - rows // 2
        lines.append(f"{value},{int(value >= 0)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_config(path: Path, data: Path, model: str = "logistic_regression") -> Path:
    framework = "pytorch" if model in {"mlp", "cnn"} else "sklearn"
    hyperparameters = "{hidden_dims: [4]}" if model == "mlp" else "{}"
    path.write_text(
        f"""project:
  name: cli-test
dataset:
  name: cli-data
  source_type: csv
  source: {data}
  target_column: target
model:
  name: {model}
  framework: {framework}
  hyperparameters: {hyperparameters}
training:
  epochs: 1
  batch_size: 4
  test_size: 0.25
  random_state: 42
  device: cpu
evaluation:
  metrics: [accuracy, precision, recall, f1]
""",
        encoding="utf-8",
    )
    return path


def test_help_exposes_all_official_groups() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for group in (
        "data",
        "dataset",
        "model",
        "hardware",
        "train",
        "experiment",
        "evaluate",
    ):
        assert group in result.stdout
        subgroup = runner.invoke(app, [group, "--help"])
        assert subgroup.exit_code == 0


def test_data_dataset_hardware_and_model_commands(workspace: Path, tmp_path: Path) -> None:
    data = _write_csv(tmp_path / "dataset.csv", rows=12)
    assert runner.invoke(app, ["init", str(workspace)]).exit_code == 0

    imported = runner.invoke(app, ["data", "import", str(data)])
    assert imported.exit_code == 0
    assert "Imported dataset" in imported.stdout

    validated = runner.invoke(app, ["data", "validate"])
    assert validated.exit_code == 0
    assert "valid" in validated.stdout

    built = runner.invoke(app, ["dataset", "build"])
    assert built.exit_code == 0
    assert "Dataset version:" in built.stdout
    assert "Train:" in built.stdout

    hardware = runner.invoke(app, ["hardware", "detect"])
    assert hardware.exit_code == 0
    assert "Selected:" in hardware.stdout

    models = runner.invoke(app, ["model", "list"])
    assert models.exit_code == 0
    assert "logistic_regression" in models.stdout
    assert "random_forest" in models.stdout


def test_json_output_is_machine_readable(workspace: Path) -> None:
    assert runner.invoke(app, ["init", str(workspace)]).exit_code == 0
    models = runner.invoke(app, ["model", "list", "--json"])
    assert models.exit_code == 0
    assert isinstance(json.loads(models.stdout), list)
    hardware = runner.invoke(app, ["hardware", "detect", "--json"])
    assert hardware.exit_code == 0
    assert "devices" in json.loads(hardware.stdout)


def test_training_json_output_is_machine_readable(workspace: Path, tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    data = _write_csv(tmp_path / "json.csv")
    config = _write_config(tmp_path / "json.yaml", data)
    assert runner.invoke(app, ["init", str(workspace)]).exit_code == 0
    result = runner.invoke(app, ["train", "start", "--config", str(config), "--json"])
    assert result.exit_code == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["experiment_id"]
    assert payload["metrics"]


def test_empty_validation_and_unknown_experiment_are_structured(
    workspace: Path,
) -> None:
    assert runner.invoke(app, ["init", str(workspace)]).exit_code == 0
    invalid = runner.invoke(app, ["data", "validate"])
    assert invalid.exit_code == 1
    assert "Error: [validation_error]" in invalid.stderr
    assert "No datasets found" in invalid.stderr

    missing = runner.invoke(app, ["experiment", "show", "does-not-exist"])
    assert missing.exit_code == 1
    assert "Error: [not_found]" in missing.stderr


def test_invalid_configuration_has_structured_error(workspace: Path, tmp_path: Path) -> None:
    config = tmp_path / "invalid.yaml"
    config.write_text("project: {name: invalid}\n", encoding="utf-8")
    result = runner.invoke(app, ["train", "start", "--config", str(config)])
    assert result.exit_code == 1
    assert "Error: [config_validation]" in result.stderr
    assert "dataset" in result.stderr


def test_legacy_null_model_config_is_supported(workspace: Path, tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    data = _write_csv(tmp_path / "legacy.csv")
    config = tmp_path / "legacy.yaml"
    config.write_text(
        f"""name: legacy-null-model
model: null
dataset:
  name: legacy-data
  source_type: csv
  source: {data}
  target_column: target
training:
  trainer: logistic_regression
  epochs: 1
  test_size: 0.25
evaluation:
  metrics: [accuracy]
""",
        encoding="utf-8",
    )
    assert runner.invoke(app, ["init", str(workspace)]).exit_code == 0
    result = runner.invoke(app, ["train", "start", "--config", str(config)])
    assert result.exit_code == 0, result.stderr
    assert "Experiment:" in result.stdout


def test_sklearn_train_evaluate_export_and_resume(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    data = _write_csv(tmp_path / "train.csv")
    config = _write_config(tmp_path / "config.yaml", data)
    monkeypatch.chdir(workspace.parent)
    monkeypatch.setenv("TRAINKIT_WORKSPACE", workspace.name)
    assert runner.invoke(app, ["init", str(workspace)]).exit_code == 0

    started = runner.invoke(app, ["train", "start", "--config", str(config)])
    assert started.exit_code == 0, started.stderr
    assert "epoch 1" in started.stdout
    assert "Experiment:" in started.stdout

    experiment_id = ExperimentManager(workspace).list()[0]["id"]
    assert runner.invoke(app, ["experiment", "list"]).exit_code == 0
    shown = runner.invoke(app, ["experiment", "show", experiment_id])
    assert shown.exit_code == 0
    assert experiment_id in shown.stdout

    evaluated = runner.invoke(app, ["evaluate", experiment_id])
    assert evaluated.exit_code == 0, evaluated.stderr
    assert "accuracy:" in evaluated.stdout

    exported = tmp_path / "exported.pkl"
    export_result = runner.invoke(
        app, ["model", "export", experiment_id, "--output", str(exported)]
    )
    assert export_result.exit_code == 0, export_result.stderr
    assert exported.is_file()
    assert exported.stat().st_size > 0

    resumed = runner.invoke(app, ["train", "resume", experiment_id])
    assert resumed.exit_code == 0, resumed.stderr
    assert "restored_native_estimator_evaluation_only" in resumed.stdout
    checkpoints = ExperimentManager(workspace).get_checkpoints(experiment_id)
    assert checkpoints[0]["epoch"] == 1
    assert checkpoints[0]["step"] == 1


def test_pytorch_resume_continues_from_checkpoint(workspace: Path, tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    data = _write_csv(tmp_path / "torch.csv")
    config = _write_config(tmp_path / "torch.yaml", data, model="mlp")
    assert runner.invoke(app, ["init", str(workspace)]).exit_code == 0

    started = runner.invoke(app, ["train", "start", "--config", str(config)])
    assert started.exit_code == 0, started.stderr
    experiment_id = ExperimentManager(workspace).list()[0]["id"]
    resumed = runner.invoke(app, ["train", "resume", experiment_id])
    assert resumed.exit_code == 0, resumed.stderr
    assert "epoch 2" in resumed.stdout
    assert "Resume mode: epoch_boundary" in resumed.stdout
    details = ExperimentManager(workspace).get_details(experiment_id)
    assert details["status"] == "completed"
    assert len(details["runs"]) == 2
    continued = runner.invoke(app, ["train", "resume", experiment_id, "--json"])
    assert continued.exit_code == 0, continued.stderr
    assert json.loads(continued.stdout)["resume_mode"] == "epoch_boundary"


def test_pytorch_evaluate_from_checkpoint(workspace: Path, tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    data = _write_csv(tmp_path / "torch.csv")
    config = _write_config(tmp_path / "torch.yaml", data, model="mlp")
    assert runner.invoke(app, ["init", str(workspace)]).exit_code == 0

    started = runner.invoke(app, ["train", "start", "--config", str(config)])
    assert started.exit_code == 0, started.stderr
    experiment_id = ExperimentManager(workspace).list()[0]["id"]

    evaluated = runner.invoke(app, ["evaluate", experiment_id])
    assert evaluated.exit_code == 0, evaluated.stderr
    assert "accuracy:" in evaluated.stdout
    assert ExperimentManager(workspace).get_details(experiment_id)["status"] == "completed"
