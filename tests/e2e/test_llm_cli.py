"""CLI coverage for the optional LLM configuration workflow."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from trainkit_cli.app import app

runner = CliRunner()


def test_llm_validate_models_and_structured_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TRAINKIT_WORKSPACE", str(tmp_path / "workspace"))
    config = tmp_path / "sft.yaml"
    config.write_text(
        """experiment_name: cli-sft
model:
  source: mock-model
dataset:
  records:
    - {prompt: '1', completion: '2'}
hardware:
  device: cpu
  estimated_training_memory_bytes: 1024
output_dir: ./output
""",
        encoding="utf-8",
    )

    validated = runner.invoke(app, ["llm", "validate", "--config", str(config), "--json"])
    assert validated.exit_code == 0, validated.stderr
    assert json.loads(validated.stdout)["valid"] is True

    models = runner.invoke(app, ["llm", "models", "--json"])
    assert models.exit_code == 0
    assert json.loads(models.stdout)[0]["name"] == "lora"

    config.write_text(
        """model: {source: org/model, local_files_only: false}
dataset: {records: [{prompt: '1', completion: '2'}]}
""",
        encoding="utf-8",
    )
    invalid = runner.invoke(app, ["llm", "validate", "--config", str(config)])
    assert invalid.exit_code == 1
    assert "llm_config_validation" in invalid.stderr
