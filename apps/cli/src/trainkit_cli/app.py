"""Typer CLI application.

Provides project initialization and experiment management commands.
All commands delegate to the core ExperimentManager — no business logic
lives in the CLI layer.
"""

from pathlib import Path

import typer

from trainkit.experiments.manager import ExperimentManager

app = typer.Typer(
    name="etk",
    help="Eureka TrainKit — Build. Train. Evaluate. Improve.",
    no_args_is_help=True,
)

experiments_app = typer.Typer(help="Manage experiments")
app.add_typer(experiments_app, name="experiments")


def _get_manager() -> ExperimentManager:
    """Resolve workspace from ETK_WORKSPACE env var or cwd."""
    import os

    workspace = os.environ.get("ETK_WORKSPACE", ".")
    return ExperimentManager(Path(workspace))


@app.command()
def init(
    path: Path = typer.Argument(..., help="Directory to initialize"),
) -> None:
    """Initialize a new TrainKit workspace in the given directory."""
    path.mkdir(parents=True, exist_ok=True)
    manager = ExperimentManager(path)
    health = manager.health_check()
    if all(health.values()):
        typer.echo(f"Initialized TrainKit workspace at {path}")
        typer.echo(f"  Metadata:  {path / 'trainkit.db'}")
        typer.echo(f"  Artifacts: {path / 'artifacts'}")
    else:
        typer.echo(f"Warning: workspace created but health check failed: {health}", err=True)
        raise typer.Exit(code=1)


@experiments_app.command("list")
def list_experiments(
    status: str | None = typer.Option(None, help="Filter by status"),
) -> None:
    """List experiments in the current workspace."""
    manager = _get_manager()
    exps = manager.list(status=status)
    if not exps:
        typer.echo("No experiments found.")
        return
    for exp in exps:
        typer.echo(f"  [{exp['status']:10}] {exp['name']}  ({exp['id'][:8]})")


@experiments_app.command("show")
def show_experiment(
    experiment_id: str = typer.Argument(..., help="Experiment ID"),
) -> None:
    """Show details of a single experiment."""
    manager = _get_manager()
    exp = manager.get(experiment_id)
    if exp is None:
        typer.echo(f"Experiment not found: {experiment_id}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"  ID:          {exp['id']}")
    typer.echo(f"  Name:        {exp['name']}")
    typer.echo(f"  Description: {exp['description']}")
    typer.echo(f"  Status:      {exp['status']}")
    typer.echo(f"  Created:     {exp['created_at']}")
    runs = manager.list_runs(experiment_id)
    typer.echo(f"  Runs:        {len(runs)}")


@experiments_app.command("delete")
def delete_experiment(
    experiment_id: str = typer.Argument(..., help="Experiment ID"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
) -> None:
    """Delete an experiment and its metadata."""
    if not yes:
        confirm = typer.confirm(f"Delete experiment {experiment_id}?")
        if not confirm:
            raise typer.Abort()
    manager = _get_manager()
    if manager.delete(experiment_id):
        typer.echo(f"Deleted experiment {experiment_id}")
    else:
        typer.echo(f"Experiment not found: {experiment_id}", err=True)
        raise typer.Exit(code=1)


@app.command()
def health() -> None:
    """Check storage health."""
    manager = _get_manager()
    health = manager.health_check()
    for component, ok in health.items():
        status = "ok" if ok else "FAILED"
        typer.echo(f"  {component:12} {status}")
    if not all(health.values()):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
