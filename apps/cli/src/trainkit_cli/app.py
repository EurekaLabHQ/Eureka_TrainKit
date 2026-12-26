"""Typer CLI application.

Provides project initialization, experiment management, and local dataset
commands. All commands delegate to core interfaces — no business logic
lives in the CLI layer.
"""

import os
from pathlib import Path

import typer

from trainkit.data import DataCleaner, DataError, DataHub
from trainkit.experiments.manager import ExperimentManager

app = typer.Typer(
    name="etk",
    help="Eureka TrainKit — Build. Train. Evaluate. Improve.",
    no_args_is_help=True,
)

experiments_app = typer.Typer(help="Manage experiments")
app.add_typer(experiments_app, name="experiments")

data_app = typer.Typer(help="Import, inspect, and clean local datasets")
app.add_typer(data_app, name="data")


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


def _get_hub(hub: Path | None) -> DataHub:
    """Resolve the dataset hub from --hub, ETK_DATA_HUB, or ./data_hub."""
    root = hub or Path(os.environ.get("ETK_DATA_HUB", "data_hub"))
    return DataHub(root)


def _fail(message: str) -> None:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)


@data_app.command("import")
def import_data(
    source: Path = typer.Argument(..., help="File, directory, or ZIP/tar archive"),
    name: str | None = typer.Option(None, help="Dataset display name"),
    format: str | None = typer.Option(
        None, help="Explicit format: csv, json, jsonl, txt, imagefolder"
    ),
    hub: Path | None = typer.Option(None, "--hub", help="Dataset hub directory"),
) -> None:
    """Import a dataset into the hub as a new immutable dataset."""
    try:
        metadata = _get_hub(hub).import_dataset(source, name=name, format=format)
    except (DataError, OSError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(f"Imported dataset {metadata.dataset_id}")
    typer.echo(f"  Name:     {metadata.name}")
    typer.echo(f"  Format:   {metadata.format.value}")
    typer.echo(f"  Records:  {metadata.record_count}")
    typer.echo(f"  Root:     {metadata.root}")


@data_app.command("list")
def list_data(hub: Path | None = typer.Option(None, "--hub", help="Dataset hub directory")) -> None:
    """List datasets in the hub."""
    datasets = _get_hub(hub).list_datasets()
    if not datasets:
        typer.echo("No datasets found.")
        return
    for metadata in datasets:
        versions = f", {len(metadata.versions)} version(s)" if metadata.versions else ""
        typer.echo(
            f"  {metadata.dataset_id}  {metadata.name}  "
            f"[{metadata.format.value}, {metadata.record_count} records{versions}]"
        )


@data_app.command("show")
def show_data(
    dataset_id: str = typer.Argument(..., help="Dataset ID"),
    hub: Path | None = typer.Option(None, "--hub", help="Dataset hub directory"),
) -> None:
    """Show dataset metadata and processed versions."""
    try:
        metadata = _get_hub(hub).get_dataset(dataset_id)
    except KeyError:
        _fail(f"Dataset not found: {dataset_id}")
    typer.echo(f"  ID:        {metadata.dataset_id}")
    typer.echo(f"  Name:      {metadata.name}")
    typer.echo(f"  Format:    {metadata.format.value}")
    typer.echo(f"  Records:   {metadata.record_count}")
    typer.echo(f"  Fields:    {', '.join(metadata.fields) or '(none)'}")
    typer.echo(f"  Checksum:  {metadata.checksum}")
    typer.echo(f"  Root:      {metadata.root}")
    for version_id in metadata.versions:
        typer.echo(f"  Version:   {version_id}")


@data_app.command("validate")
def validate_data(
    source: Path = typer.Argument(..., help="File, directory, or archive to validate"),
    format: str | None = typer.Option(None, help="Explicit format override"),
    hub: Path | None = typer.Option(None, "--hub", help="Dataset hub directory (limits only)"),
) -> None:
    """Validate a data source without importing or modifying it."""
    report = _get_hub(hub).validate_source(source, format=format)
    status = "valid" if report.valid else "INVALID"
    typer.echo(f"{status}: {report.record_count} records, {report.file_count} file(s)")
    for issue in report.errors:
        typer.echo(f"  error [{issue.code}]: {issue.message}", err=True)
    for issue in report.warnings:
        typer.echo(f"  warning [{issue.code}]: {issue.message}")
    if not report.valid:
        raise typer.Exit(code=1)


@data_app.command("inspect")
def inspect_data(
    source: Path = typer.Argument(..., help="File, directory, or archive to inspect"),
    format: str | None = typer.Option(None, help="Explicit format override"),
    hub: Path | None = typer.Option(None, "--hub", help="Dataset hub directory (limits only)"),
) -> None:
    """Inspect dataset structure without importing it."""
    try:
        info = _get_hub(hub).inspect_source(source, format=format)
    except (DataError, OSError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(f"  Format:   {info.format.value if info.format else 'unknown'}")
    typer.echo(f"  Records:  {info.record_count}")
    fields = ", ".join(f"{name} ({info.field_types.get(name, '?')})" for name in info.fields)
    typer.echo(f"  Fields:   {fields}")
    if info.labels:
        typer.echo(f"  Labels:   {info.labels}")
    typer.echo("  Preview:")
    for record in info.preview:
        typer.echo(f"    {record}")


@data_app.command("clean")
def clean_data(
    dataset_id: str = typer.Argument(..., help="Dataset ID"),
    config: Path | None = typer.Option(None, "--config", "-c", help="Cleaning config (YAML/JSON)"),
    validate_only: bool = typer.Option(
        False, "--validate-only", help="Report projected changes without writing a version"
    ),
    hub: Path | None = typer.Option(None, "--hub", help="Dataset hub directory"),
) -> None:
    """Clean a dataset into a new processed version, preserving the original."""
    cleaner = DataCleaner(_get_hub(hub))
    try:
        result = cleaner.clean_dataset(
            dataset_id, config if config is not None else None, validate_only=validate_only
        )
    except KeyError:
        _fail(f"Dataset not found: {dataset_id}")
    except (DataError, OSError, ValueError) as exc:
        _fail(str(exc))
    report = result.quality_report
    typer.echo(
        f"  Records:  {report.before.records} -> {report.after.records}"
        f"  (missing: {report.before.missing_values} -> {report.after.missing_values},"
        f"  duplicates: {report.before.duplicate_records} -> {report.after.duplicate_records})"
    )
    if result.version is not None:
        typer.echo(f"  Version:  {result.version.version_id}")
        typer.echo(f"  Root:     {result.version.root}")
    else:
        typer.echo("  Validation only - no version written.")


if __name__ == "__main__":
    app()
