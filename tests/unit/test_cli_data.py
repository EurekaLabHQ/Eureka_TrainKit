"""CLI tests for the ``etk data`` command group."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from trainkit_cli.app import app

runner = CliRunner()


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_data_import_and_list(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    src = _write(tmp_path / "people.csv", "name,age\nAlice,30\nBob,25\n")

    result = runner.invoke(app, ["data", "import", str(src), "--hub", str(hub)])
    assert result.exit_code == 0, result.output
    assert "Imported dataset" in result.output
    assert "Records:  2" in result.output

    result = runner.invoke(app, ["data", "list", "--hub", str(hub)])
    assert result.exit_code == 0
    assert "people" in result.output
    assert "2 records" in result.output


def test_data_import_with_name_and_format(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    src = _write(tmp_path / "data.dat", "a,b\n1,2\n")
    result = runner.invoke(
        app,
        ["data", "import", str(src), "--hub", str(hub), "--name", "Custom", "--format", "csv"],
    )
    assert result.exit_code == 0, result.output
    assert "Custom" in result.output


def test_data_import_rejects_bad_source(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    src = _write(tmp_path / "bad.json", "{not json")
    result = runner.invoke(app, ["data", "import", str(src), "--hub", str(hub)])
    assert result.exit_code == 1
    assert "Error:" in result.output


def test_data_show(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    src = _write(tmp_path / "people.csv", "name,age\nAlice,30\n")
    runner.invoke(app, ["data", "import", str(src), "--hub", str(hub)])
    dataset_id = json.loads((next(hub.iterdir()) / "metadata.json").read_text())["dataset_id"]

    result = runner.invoke(app, ["data", "show", dataset_id, "--hub", str(hub)])
    assert result.exit_code == 0
    assert dataset_id in result.output
    assert "name (str)" not in result.output  # show prints plain field names
    assert "name, age" in result.output


def test_data_show_unknown_id(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    result = runner.invoke(app, ["data", "show", "nope", "--hub", str(hub)])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_data_validate_valid_source(tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "a,b\n1,2\n")
    result = runner.invoke(app, ["data", "validate", str(src)])
    assert result.exit_code == 0
    assert "valid: 1 records" in result.output


def test_data_validate_invalid_source(tmp_path: Path) -> None:
    src = _write(tmp_path / "bad.json", "{not json")
    result = runner.invoke(app, ["data", "validate", str(src)])
    assert result.exit_code == 1
    assert "INVALID" in result.output
    assert "error [data_validation]" in result.output


def test_data_inspect(tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "name,age\nAlice,30\nBob,25\n")
    result = runner.invoke(app, ["data", "inspect", str(src)])
    assert result.exit_code == 0
    assert "Records:  2" in result.output
    assert "name (str), age (str)" in result.output
    assert "Alice" in result.output


def test_data_inspect_bad_source(tmp_path: Path) -> None:
    src = _write(tmp_path / "bad.json", "{not json")
    result = runner.invoke(app, ["data", "inspect", str(src)])
    assert result.exit_code == 1


def test_data_clean_writes_version(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    src = _write(tmp_path / "people.csv", "name,age\nAlice,30\nBob,\nAlice,30\n")
    runner.invoke(app, ["data", "import", str(src), "--hub", str(hub)])
    dataset_id = json.loads((next(hub.iterdir()) / "metadata.json").read_text())["dataset_id"]

    result = runner.invoke(
        app,
        [
            "data",
            "clean",
            dataset_id,
            "--hub",
            str(hub),
            "--config",
            str(
                _write(
                    tmp_path / "clean.yaml",
                    yaml.safe_dump({"operations": ["drop_missing", "drop_duplicates"]}),
                )
            ),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Records:  3 -> 1" in result.output
    assert "Version:" in result.output

    # Original dataset still has all three records
    shown = runner.invoke(app, ["data", "show", dataset_id, "--hub", str(hub)])
    assert "Records:   3" in shown.output
    assert "Version:" in shown.output


def test_data_clean_validate_only(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    src = _write(tmp_path / "people.csv", "name,age\nAlice,30\nBob,\n")
    runner.invoke(app, ["data", "import", str(src), "--hub", str(hub)])
    dataset_id = json.loads((next(hub.iterdir()) / "metadata.json").read_text())["dataset_id"]

    config = _write(tmp_path / "clean.yaml", yaml.safe_dump({"operations": ["drop_missing"]}))
    result = runner.invoke(
        app,
        [
            "data",
            "clean",
            dataset_id,
            "--hub",
            str(hub),
            "--validate-only",
            "--config",
            str(config),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Records:  2 -> 1" in result.output
    assert "Validation only" in result.output
    shown = runner.invoke(app, ["data", "show", dataset_id, "--hub", str(hub)])
    assert "Version:" not in shown.output


def test_data_clean_unknown_id(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    result = runner.invoke(app, ["data", "clean", "nope", "--hub", str(hub)])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_data_hub_env_var(tmp_path: Path, monkeypatch) -> None:
    hub = tmp_path / "env_hub"
    monkeypatch.setenv("ETK_DATA_HUB", str(hub))
    src = _write(tmp_path / "data.csv", "a\n1\n")
    result = runner.invoke(app, ["data", "import", str(src)])
    assert result.exit_code == 0, result.output
    assert hub.exists()
