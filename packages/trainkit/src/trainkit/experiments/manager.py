"""Experiment lifecycle management.

Orchestrates experiment creation, run tracking, and completion.
Ties together config validation, metadata storage, and artifact storage.
"""

import uuid
from pathlib import Path
from typing import Any

from ..core.config import ExperimentConfig
from ..core.identifiers import ExperimentId
from ..storage.filesystem import FilesystemArtifactStore
from ..storage.sqlite import SQLiteStorage


class ExperimentManager:
    """High-level experiment lifecycle manager.

    Used by both CLI and (later) web dashboard. Shares the same core
    interfaces — no frontend-specific logic here.
    """

    def __init__(self, workspace: Path | str) -> None:
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.metadata = SQLiteStorage(self.workspace / "trainkit.db")
        self.artifacts = FilesystemArtifactStore(self.workspace / "artifacts")

    # -- experiment lifecycle -----------------------------------------

    def create(self, config: ExperimentConfig) -> ExperimentId:
        """Register a new experiment. Returns a unified experiment ID."""
        if config.name is None:
            raise ValueError("Experiment name is required")
        experiment_id = ExperimentId.generate()
        self.metadata.create_experiment(
            experiment_id=experiment_id,
            name=config.name,
            description=config.description,
            config=config.model_dump(mode="json"),
        )
        return experiment_id

    def get(self, experiment_id: ExperimentId | str) -> dict[str, Any] | None:
        return self.metadata.get_experiment(experiment_id)

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        return self.metadata.list_experiments(status=status)

    def delete(self, experiment_id: ExperimentId | str) -> bool:
        return self.metadata.delete_experiment(experiment_id)

    # -- run lifecycle ------------------------------------------------

    def start_run(self, experiment_id: ExperimentId | str) -> str:
        """Begin a new run for an experiment. Returns run ID."""
        if self.metadata.get_experiment(experiment_id) is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        run_id = str(uuid.uuid4())
        self.metadata.create_run(run_id, experiment_id)
        self.metadata.update_experiment_status(experiment_id, "running")
        return run_id

    def finish_run(
        self,
        run_id: str,
        experiment_id: ExperimentId | str,
        status: str,
        metrics: dict[str, float] | None = None,
        error: str | None = None,
    ) -> None:
        """Mark a run as finished with optional metrics."""
        self.metadata.finish_run(run_id, status, metrics=metrics, error=error)
        final_status = "completed" if status == "completed" else "failed"
        self.metadata.update_experiment_status(experiment_id, final_status)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self.metadata.get_run(run_id)

    def list_runs(self, experiment_id: ExperimentId | str) -> list[dict[str, Any]]:
        return self.metadata.list_runs(experiment_id)

    # -- health -------------------------------------------------------

    def health_check(self) -> dict[str, bool]:
        return {
            "metadata": self.metadata.health_check(),
            "artifacts": self.artifacts.health_check(),
        }
