"""Shared CLI presentation and dependency-resolution helpers."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import typer

from trainkit.cloud.errors import CloudError
from trainkit.cloud.security import environment_secrets, redact_mapping, redact_text
from trainkit.core.errors import TrainKitError
from trainkit.core.interfaces import TrainingEvent
from trainkit.data import DataHub
from trainkit.experiments.manager import ExperimentManager
from trainkit.experiments.service import RunOutcome, TrainKitService

_WORKSPACE: Path | None = None


def set_workspace(value: Path | None) -> None:
    """Store the callback's workspace for the duration of this CLI process."""
    global _WORKSPACE
    _WORKSPACE = Path(value) if value is not None else None


def get_workspace() -> Path:
    """Resolve --workspace, TRAINKIT_WORKSPACE, ETK_WORKSPACE, then cwd."""
    configured = (
        _WORKSPACE or os.environ.get("TRAINKIT_WORKSPACE") or os.environ.get("ETK_WORKSPACE")
    )
    return Path(configured or ".")


def get_manager() -> ExperimentManager:
    return ExperimentManager(get_workspace())


def get_hub(hub: Path | None = None) -> DataHub:
    if hub is not None:
        return DataHub(hub)
    configured = os.environ.get("TRAINKIT_DATA_HUB") or os.environ.get("ETK_DATA_HUB")
    return DataHub(Path(configured) if configured else get_workspace() / "data_hub")


def get_service(hub: Path | None = None) -> TrainKitService:
    return TrainKitService(get_workspace(), hub=get_hub(hub))


def print_json(payload: Any) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


@contextmanager
def command_errors() -> Iterator[None]:
    """Convert core and local failures into concise structured CLI errors."""
    try:
        yield
    except (typer.Exit, typer.Abort):
        raise
    except Exception as exc:
        secrets = environment_secrets()
        if isinstance(exc, TrainKitError):
            code = exc.code
            message = exc.message
            stage = exc.stage
            details = exc.details
        elif isinstance(exc, CloudError):
            code = exc.code
            message = redact_text(exc.message, secrets)
            stage = None
            details = redact_mapping(exc.details, secrets)
        elif isinstance(exc, KeyError):
            code = "not_found"
            message = str(exc.args[0]) if exc.args else str(exc)
            stage = None
            details = {}
        elif isinstance(exc, ImportError):
            code = "dependency_missing"
            message = str(exc)
            stage = None
            details = {}
        elif isinstance(exc, (OSError, ValueError, TypeError)):
            code = "validation_error"
            message = str(exc)
            stage = None
            details = {}
        else:
            code = "internal_error"
            message = str(exc) or type(exc).__name__
            stage = None
            details = {"exception_type": type(exc).__name__}
        typer.echo(f"Error: [{code}] {redact_text(message, secrets)}", err=True)
        if stage:
            typer.echo(f"  Stage: {stage}", err=True)
        if details:
            safe_details = redact_mapping(details, secrets)
            typer.echo(f"  Details: {json.dumps(safe_details, default=str)}", err=True)
        raise typer.Exit(code=1) from exc


def print_training_event(event: TrainingEvent) -> None:
    """Render concise progress without putting training decisions in the CLI."""
    if event.event_type == "batch_end":
        return
    if event.event_type in {"epoch_started", "epoch_end"}:
        metrics = ""
        if event.metrics:
            metrics = " " + " ".join(f"{key}={value:.4g}" for key, value in event.metrics.items())
        typer.echo(f"  epoch {event.epoch} step {event.step}{metrics}")
        return
    if event.event_type == "checkpoint_saved":
        path = event.details.get("path", "checkpoint")
        typer.echo(f"  checkpoint: {path}")
        return
    if event.event_type in {"train_started", "train_completed", "train_failed", "early_stopping"}:
        typer.echo(f"  {event.event_type.replace('_', ' ')}")


def print_run_outcome(outcome: RunOutcome) -> None:
    typer.echo(f"Experiment: {outcome.experiment_id}")
    typer.echo(f"Run:        {outcome.run_id}")
    if outcome.resumed_from:
        typer.echo(f"Checkpoint: {outcome.resumed_from}")
    if outcome.training.metadata.get("resume_mode"):
        typer.echo(f"Resume mode: {outcome.training.metadata['resume_mode']}")
    typer.echo("Metrics:")
    if not outcome.metrics:
        typer.echo("  (none)")
    for name, value in sorted(outcome.metrics.items()):
        if isinstance(value, (dict, list)):
            value = json.dumps(value, default=str)
        typer.echo(f"  {name}: {value}")


__all__ = [
    "command_errors",
    "get_hub",
    "get_manager",
    "get_service",
    "get_workspace",
    "print_json",
    "print_run_outcome",
    "print_training_event",
    "set_workspace",
]
