"""End-to-end tests for the `etk` CLI, driven through Typer's CliRunner.

Covers workspace initialization, health checks, and experiment listing
against a temporary ETK_WORKSPACE. No training adapters are involved.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from trainkit_cli.app import app

runner = CliRunner()


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    ws = tmp_path / "workspace"
    monkeypatch.setenv("ETK_WORKSPACE", str(ws))
    return ws


def test_init_creates_workspace(workspace: Path) -> None:
    result = runner.invoke(app, ["init", str(workspace)])
    assert result.exit_code == 0
    assert (workspace / "trainkit.db").exists()
    assert (workspace / "artifacts").is_dir()


def test_health_reports_ok(workspace: Path) -> None:
    runner.invoke(app, ["init", str(workspace)])
    result = runner.invoke(app, ["health"])
    assert result.exit_code == 0
    assert "metadata" in result.stdout
    assert "artifacts" in result.stdout


def test_experiments_list_empty(workspace: Path) -> None:
    runner.invoke(app, ["init", str(workspace)])
    result = runner.invoke(app, ["experiments", "list"])
    assert result.exit_code == 0
    assert "No experiments found" in result.stdout


def test_show_unknown_experiment_fails(workspace: Path) -> None:
    runner.invoke(app, ["init", str(workspace)])
    result = runner.invoke(app, ["experiments", "show", "does-not-exist"])
    assert result.exit_code == 1


def test_delete_unknown_experiment_fails(workspace: Path) -> None:
    runner.invoke(app, ["init", str(workspace)])
    result = runner.invoke(app, ["experiments", "delete", "does-not-exist", "--yes"])
    assert result.exit_code == 1
