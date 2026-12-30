"""Official Eureka TrainKit Typer command-line interface.

Commands are thin adapters over the shared core services. The legacy ``etk``
entry point and ``experiments`` group remain available for compatibility.
"""

from __future__ import annotations

from pathlib import Path

import typer

from trainkit.data import DataCleaner
from trainkit.experiments.manager import ExperimentManager
from trainkit.hardware import HardwareDetector

from .cloud import cloud_app
from .common import (
    command_errors,
    get_hub,
    get_manager,
    get_service,
    print_json,
    print_run_outcome,
    print_training_event,
    set_workspace,
)

app = typer.Typer(
    name="trainkit",
    help="Eureka TrainKit — Build. Train. Evaluate. Improve.",
    no_args_is_help=True,
)

data_app = typer.Typer(help="Import, validate, inspect, and clean datasets")
dataset_app = typer.Typer(help="Build reproducible dataset splits")
model_app = typer.Typer(help="List and export models")
hardware_app = typer.Typer(help="Inspect runtime hardware capabilities")
train_app = typer.Typer(help="Start, resume, and track training runs")
experiment_app = typer.Typer(help="Query and manage experiments")
llm_app = typer.Typer(help="Optional Hugging Face LoRA supervised fine-tuning")

app.add_typer(data_app, name="data")
app.add_typer(dataset_app, name="dataset")
app.add_typer(model_app, name="model")
app.add_typer(hardware_app, name="hardware")
app.add_typer(train_app, name="train")
app.add_typer(experiment_app, name="experiment")
app.add_typer(llm_app, name="llm")
app.add_typer(cloud_app, name="cloud")
# Backwards-compatible plural spelling used by the original CLI.
app.add_typer(experiment_app, name="experiments")


@app.callback()
def main(
    workspace: Path | None = typer.Option(
        None,
        "--workspace",
        "-w",
        envvar="TRAINKIT_WORKSPACE",
        help="Workspace directory (also reads ETK_WORKSPACE).",
    ),
) -> None:
    set_workspace(workspace)


@app.command()
def init(
    path: Path = typer.Argument(..., help="Directory to initialize as a workspace"),
) -> None:
    """Initialize a local TrainKit workspace."""
    with command_errors():
        path.mkdir(parents=True, exist_ok=True)
        manager = ExperimentManager(path)
        health = manager.health_check()
        if not all(health.values()):
            raise RuntimeError(f"Workspace health check failed: {health}")
        typer.echo(f"Initialized TrainKit workspace at {path}")
        typer.echo(f"  Metadata:  {path / 'trainkit.db'}")
        typer.echo(f"  Artifacts: {path / 'artifacts'}")


@app.command()
def health() -> None:
    """Check metadata and artifact storage health."""
    with command_errors():
        status = get_manager().health_check()
        for component, ok in status.items():
            typer.echo(f"  {component:12} {'ok' if ok else 'FAILED'}")
        if not all(status.values()):
            raise RuntimeError("One or more storage health checks failed")


# -- data -----------------------------------------------------------------


@data_app.command("import")
def import_data(
    source: Path = typer.Argument(..., help="File, directory, or ZIP/tar archive"),
    name: str | None = typer.Option(None, help="Dataset display name"),
    format: str | None = typer.Option(None, help="csv, json, jsonl, txt, or imagefolder"),
    hub: Path | None = typer.Option(None, "--hub", help="Dataset hub directory"),
) -> None:
    """Import a dataset without modifying the original source."""
    with command_errors():
        metadata = get_hub(hub).import_dataset(source, name=name, format=format)
        typer.echo(f"Imported dataset {metadata.dataset_id}")
        typer.echo(f"  Name:     {metadata.name}")
        typer.echo(f"  Format:   {metadata.format.value}")
        typer.echo(f"  Records:  {metadata.record_count}")
        typer.echo(f"  Root:     {metadata.root}")


@data_app.command("list")
def list_data(hub: Path | None = typer.Option(None, "--hub")) -> None:
    """List datasets in the local hub."""
    with command_errors():
        datasets = get_hub(hub).list_datasets()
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
    dataset_id: str = typer.Argument(...),
    hub: Path | None = typer.Option(None, "--hub"),
) -> None:
    """Show dataset metadata and processed versions."""
    with command_errors():
        metadata = get_hub(hub).get_dataset(dataset_id)
        typer.echo(f"  ID:        {metadata.dataset_id}")
        typer.echo(f"  Name:      {metadata.name}")
        typer.echo(f"  Format:    {metadata.format.value}")
        typer.echo(f"  Records:   {metadata.record_count}")
        typer.echo(f"  Fields:    {', '.join(metadata.fields) or '(none)'}")
        typer.echo(f"  Checksum:  {metadata.checksum}")
        typer.echo(f"  Root:      {metadata.root}")
        for version_id in metadata.versions:
            typer.echo(f"  Version:   {version_id}")


def _print_validation(label: str, report: object) -> bool:
    status = "valid" if report.valid else "INVALID"
    if label == "source":
        typer.echo(f"{status}: {report.record_count} records, {report.file_count} file(s)")
    else:
        typer.echo(
            f"{label}: {status} ({report.record_count} records, {report.file_count} file(s))"
        )
    for issue in report.errors:
        typer.echo(f"  error [{issue.code}]: {issue.message}", err=True)
    for issue in report.warnings:
        typer.echo(f"  warning [{issue.code}]: {issue.message}")
    return bool(report.valid)


@data_app.command("validate")
def validate_data(
    source: Path | None = typer.Argument(
        None, help="Optional source; defaults to all hub datasets"
    ),
    dataset_id: str | None = typer.Option(None, "--dataset", help="Validate one imported dataset"),
    format: str | None = typer.Option(None, "--format", help="Explicit format override"),
    hub: Path | None = typer.Option(None, "--hub"),
) -> None:
    """Validate a source or all imported datasets without modifying data."""
    with command_errors():
        hub_service = get_hub(hub)
        if source is not None:
            reports = [("source", hub_service.validate_source(source, format=format))]
        elif dataset_id is not None:
            metadata = hub_service.get_dataset(dataset_id)
            reports = [
                (
                    dataset_id,
                    hub_service.validate_source(metadata.raw_path, format=metadata.format),
                )
            ]
        else:
            datasets = hub_service.list_datasets()
            if not datasets:
                raise ValueError("No datasets found; provide SOURCE or import a dataset first")
            reports = [
                (
                    item.dataset_id,
                    hub_service.validate_source(item.raw_path, format=item.format),
                )
                for item in datasets
            ]
        valid = all(_print_validation(label, report) for label, report in reports)
        if not valid:
            raise typer.Exit(code=1)


@data_app.command("inspect")
def inspect_data(
    source: Path = typer.Argument(...),
    format: str | None = typer.Option(None, "--format"),
    hub: Path | None = typer.Option(None, "--hub"),
) -> None:
    """Inspect fields, types, labels, and a preview read-only."""
    with command_errors():
        info = get_hub(hub).inspect_source(source, format=format)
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
    dataset_id: str = typer.Argument(...),
    config: Path | None = typer.Option(None, "--config", "-c"),
    validate_only: bool = typer.Option(False, "--validate-only"),
    hub: Path | None = typer.Option(None, "--hub"),
) -> None:
    """Clean into a new processed version, preserving the original."""
    with command_errors():
        result = DataCleaner(get_hub(hub)).clean_dataset(
            dataset_id, config, validate_only=validate_only
        )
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


# -- dataset builder ------------------------------------------------------


@dataset_app.command("build")
def build_dataset(
    dataset_id: str | None = typer.Argument(None, help="Imported dataset ID"),
    source: Path | None = typer.Option(
        None, "--source", "-s", help="Local CSV/JSON/JSONL/TXT source"
    ),
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Experiment YAML configuration"
    ),
    format: str | None = typer.Option(None, "--format"),
    train_ratio: float | None = typer.Option(None, min=0.0, max=1.0),
    validation_ratio: float | None = typer.Option(None, min=0.0, max=1.0),
    test_ratio: float | None = typer.Option(None, min=0.0, max=1.0),
    random_state: int = typer.Option(42, help="Random seed"),
    stratify_column: str | None = typer.Option(None),
    group_column: str | None = typer.Option(None),
    prevent_leakage: bool = typer.Option(False),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Build train/validation/test splits through DatasetBuilder."""
    with command_errors():
        ratios = None
        if any(value is not None for value in (train_ratio, validation_ratio, test_ratio)):
            ratios = {
                "train": train_ratio if train_ratio is not None else 0.7,
                "validation": validation_ratio if validation_ratio is not None else 0.15,
                "test": test_ratio if test_ratio is not None else 0.15,
            }
        result = get_service().build_dataset(
            dataset_id=dataset_id,
            source=source,
            config=config,
            format=format,
            ratios=ratios,
            random_state=random_state,
            stratify_column=stratify_column,
            group_column=group_column,
            prevent_leakage=prevent_leakage,
        )
        if json_output:
            print_json(result.to_dict())
            return
        typer.echo(f"Dataset version: {result.version_id}")
        typer.echo(f"  Train:      {len(result.train)}")
        typer.echo(f"  Validation: {len(result.validation)}")
        typer.echo(f"  Test:       {len(result.test)}")
        typer.echo(f"  Integrity:  {'valid' if result.integrity.valid else 'invalid'}")
        typer.echo(f"  Leakage:    {'clear' if result.leakage.valid else 'issues found'}")
        if result.version.root:
            typer.echo(f"  Root:       {result.version.root}")


# -- hardware -------------------------------------------------------------


@hardware_app.command("detect")
def detect_hardware(
    device: str = typer.Option("auto", "--device", "-d", help="auto, cpu, cuda, rocm, xpu, or mps"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Detect actual runtime capabilities; never assume accelerator compatibility."""
    with command_errors():
        report = HardwareDetector().detect(device)
        if json_output:
            print_json(report.to_dict())
            return
        if hasattr(report, "devices"):
            selected = report.selected
            typer.echo(
                f"Selected: {selected.device} ({selected.backend})"
                f"{' — ' + selected.get('error') if selected.get('error') else ''}"
            )
            for name, info in report.devices.items():
                state = "available" if info.available else "unavailable"
                typer.echo(f"  {name:6} {state:11} backend={info.backend}")
                if info.get("error"):
                    typer.echo(f"           {info.get('error')}")
            typer.echo(f"  PyTorch: {'available' if report.pytorch_available else 'unavailable'}")
        else:
            state = "available" if report.available else "unavailable"
            typer.echo(f"{report.device}: {state} (backend={report.backend})")
            if report.get("error"):
                typer.echo(f"  {report.get('error')}")


# -- models ---------------------------------------------------------------


@model_app.command("list")
def list_models(json_output: bool = typer.Option(False, "--json")) -> None:
    """List models supported by the shared local training engine."""
    with command_errors():
        models = get_service().list_models()
        if json_output:
            print_json(models)
            return
        typer.echo(f"{'MODEL':24} {'FRAMEWORK':12} {'EXTRA':8} TASK")
        for model in models:
            typer.echo(
                f"{model['name']:24} {model['framework']:12} {model['extra']:8} {model['task']}"
            )


@model_app.command("export")
def export_model(
    experiment_id: str = typer.Argument(...),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Destination file or directory"
    ),
    checkpoint: str | None = typer.Option(None, "--checkpoint", help="Checkpoint name or path"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Export a persisted experiment checkpoint to a local file."""
    with command_errors():
        result = get_service().export_model(experiment_id, output, checkpoint_name=checkpoint)
        if json_output:
            print_json(result)
            return
        typer.echo(f"Exported checkpoint {result['checkpoint']}")
        typer.echo(f"  Output: {result['output']}")


# -- training -------------------------------------------------------------


@train_app.command("start")
def start_training(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False, readable=True),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Validate CONFIG, train locally, evaluate, and persist the experiment."""
    with command_errors():
        outcome = get_service().start(
            config, event_listener=None if json_output else print_training_event
        )
        if json_output:
            print_json(
                {
                    "experiment_id": outcome.experiment_id,
                    "run_id": outcome.run_id,
                    "metrics": outcome.metrics,
                    "checkpoints": outcome.training.checkpoints,
                }
            )
        else:
            print_run_outcome(outcome)


@train_app.command("resume")
def resume_training(
    experiment_id: str = typer.Argument(...),
    checkpoint: str | None = typer.Option(None, "--checkpoint"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Resume from an experiment checkpoint using the shared training engine."""
    with command_errors():
        outcome = get_service().resume(
            experiment_id,
            checkpoint_name=checkpoint,
            event_listener=None if json_output else print_training_event,
        )
        if json_output:
            print_json(
                {
                    "experiment_id": outcome.experiment_id,
                    "run_id": outcome.run_id,
                    "resumed_from": outcome.resumed_from,
                    "resume_mode": outcome.training.metadata.get("resume_mode"),
                    "metrics": outcome.metrics,
                }
            )
        else:
            print_run_outcome(outcome)


# -- optional LLM fine-tuning ---------------------------------------------


@llm_app.command("models")
def list_llm_models(json_output: bool = typer.Option(False, "--json")) -> None:
    """List optional LLM backends; these are not classification models."""
    with command_errors():
        models = get_service().list_llm_models()
        if json_output:
            print_json(models)
            return
        for model in models:
            typer.echo(
                f"  {model['name']}  [{model['framework']}, extra={model['extra']}]  {model['task']}"
            )


@llm_app.command("validate")
def validate_llm_config(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False, readable=True),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Validate an SFT YAML config without loading weights or downloading data."""
    with command_errors():
        result = get_service().validate_llm_config(config)
        if json_output:
            print_json(result)
        else:
            typer.echo("Valid LLM fine-tuning configuration")
            for key, value in result.items():
                if key != "valid":
                    typer.echo(f"  {key}: {value}")


@llm_app.command("finetune")
def finetune_llm(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False, readable=True),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Run local LoRA SFT using an explicitly validated YAML configuration."""
    with command_errors():
        outcome = get_service().start_llm(
            config, event_listener=None if json_output else print_training_event
        )
        if json_output:
            print_json(
                {
                    "experiment_id": outcome.experiment_id,
                    "run_id": outcome.run_id,
                    "metrics": outcome.metrics,
                    "checkpoints": outcome.training.checkpoints,
                    "adapter_dir": outcome.training.metadata.get("adapter_dir"),
                }
            )
        else:
            print_run_outcome(outcome)
            typer.echo(f"  Adapter: {outcome.training.metadata.get('adapter_dir')}")


@llm_app.command("export")
def export_llm_adapter(
    experiment_id: str = typer.Argument(...),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Destination adapter directory"
    ),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Export a persisted PEFT adapter and tokenizer without merging base weights."""
    with command_errors():
        result = get_service().export_llm_adapter(experiment_id, output)
        if json_output:
            print_json(result)
        else:
            typer.echo(f"Exported LLM adapter {result['checkpoint']}")
            typer.echo(f"  Output: {result['output']}")


# -- experiments ----------------------------------------------------------


@experiment_app.command("list")
def list_experiments(
    status: str | None = typer.Option(None, help="Filter by status"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """List historical experiments, newest first."""
    with command_errors():
        experiments = get_manager().list(status=status)
        if json_output:
            print_json(experiments)
            return
        if not experiments:
            typer.echo("No experiments found.")
            return
        for experiment in experiments:
            typer.echo(f"  [{experiment['status']:10}] {experiment['name']}  ({experiment['id']})")


@experiment_app.command("show")
def show_experiment(
    experiment_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Show configuration, metrics, runs, logs, and associations."""
    with command_errors():
        experiment = get_manager().get_details(experiment_id)
        if experiment is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        if json_output:
            print_json(experiment)
            return
        typer.echo(f"  ID:          {experiment['id']}")
        typer.echo(f"  Name:        {experiment['name']}")
        typer.echo(f"  Description: {experiment['description']}")
        typer.echo(f"  Status:      {experiment['status']}")
        typer.echo(f"  Created:     {experiment['created_at']}")
        typer.echo("  Metrics:")
        for name, value in sorted(experiment.get("metrics", {}).items()):
            typer.echo(f"    {name}: {value}")
        typer.echo(f"  Runs:        {len(experiment.get('runs', []))}")
        typer.echo(f"  Datasets:    {len(experiment.get('datasets', []))}")
        typer.echo(f"  Checkpoints: {len(experiment.get('checkpoints', []))}")
        for entry in experiment.get("logs", [])[-5:]:
            typer.echo(f"  Log [{entry['level']}]: {entry['message']}")


@experiment_app.command("delete")
def delete_experiment(
    experiment_id: str = typer.Argument(...),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
) -> None:
    """Delete experiment metadata; artifact cleanup remains separate."""
    with command_errors():
        if not yes and not typer.confirm(f"Delete experiment {experiment_id}?"):
            raise typer.Abort()
        if not get_manager().delete(experiment_id):
            raise KeyError(f"Experiment not found: {experiment_id}")
        typer.echo(f"Deleted experiment {experiment_id}")


@app.command()
def evaluate(
    experiment_id: str = typer.Argument(...),
    checkpoint: str | None = typer.Option(None, "--checkpoint"),
    metrics: str | None = typer.Option(None, "--metrics", help="Comma-separated metric names"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Evaluate the latest or selected checkpoint for an experiment."""
    with command_errors():
        selected_metrics = (
            [item.strip() for item in metrics.split(",") if item.strip()] if metrics else None
        )
        outcome = get_service().evaluate(
            experiment_id, checkpoint_name=checkpoint, metrics=selected_metrics
        )
        if json_output:
            print_json(
                {
                    "experiment_id": outcome.experiment_id,
                    "run_id": outcome.run_id,
                    "metrics": outcome.evaluation.metrics,
                    "details": outcome.evaluation.details,
                }
            )
        else:
            print_run_outcome(outcome)
            if outcome.evaluation.details.get("confusion_matrix") is not None:
                typer.echo(f"  Confusion matrix: {outcome.evaluation.details['confusion_matrix']}")


if __name__ == "__main__":
    app()
