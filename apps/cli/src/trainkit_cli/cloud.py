"""Typer adapters for optional cloud execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from trainkit.cloud import (
    CloudJob,
    CloudJobService,
    CloudJobStatus,
    CloudResourceConfig,
    CloudTrainingService,
)

from .common import command_errors, get_workspace, print_json

cloud_app = typer.Typer(help="Optional Sandcovery cloud execution and cloud training")


def _service() -> CloudJobService:
    return CloudJobService(get_workspace())


def _resource_config(
    *,
    sandbox_size: str,
    image: str,
    ttl_seconds: int,
    timeout_seconds: int,
    egress: str,
    egress_destinations: list[str] | None,
    setup_commands: list[str] | None,
    allow_paid: bool,
    cost_confirm: bool,
    budget_usd: float | None,
    budget_vcpu_hours: float,
) -> CloudResourceConfig:
    return CloudResourceConfig(
        sandbox_size=sandbox_size,
        image=image,
        ttl_seconds=ttl_seconds,
        execution_timeout_seconds=timeout_seconds,
        egress_mode=egress,  # type: ignore[arg-type]
        egress_destinations=egress_destinations or [],
        setup_commands=setup_commands or [],
        free_hours_only=not allow_paid,
        allow_paid=allow_paid,
        cost_confirmed=cost_confirm,
        budget_usd=budget_usd if budget_usd is not None else (1.0 if allow_paid else 0.0),
        budget_vcpu_hours=budget_vcpu_hours,
    )


def _print_status(status: CloudJobStatus, *, json_output: bool = False) -> None:
    if json_output:
        print_json(status.to_dict())
        return
    typer.echo(f"Job:       {status.job_id}")
    typer.echo(f"Status:    {status.status}")
    if status.provider:
        typer.echo(f"Provider:  {status.provider}")
    if status.payer:
        typer.echo(f"Payer:     {status.payer}")
    if status.estimated_cost_usd is not None:
        typer.echo(f"Est. cost: ${status.estimated_cost_usd:.6f}")
    typer.echo(f"vCPU-hours reserved: {status.estimated_vcpu_hours:.3f}")
    if status.exit_code is not None:
        typer.echo(f"Exit code: {status.exit_code}")
    if status.error:
        typer.echo(
            f"Error: [{status.error.get('code', 'cloud_error')}] {status.error.get('message', '')}"
        )
    if status.metrics:
        typer.echo("Metrics:")
        for name, value in sorted(status.metrics.items()):
            typer.echo(f"  {name}: {value}")
    if status.artifacts:
        typer.echo(f"Artifacts: {len(status.artifacts)} persisted file(s)")


def _resource_options(
    sandbox_size: str,
    image: str,
    ttl_seconds: int,
    timeout_seconds: int,
    egress: str,
    egress_destinations: list[str] | None,
    setup_commands: list[str] | None,
    allow_paid: bool,
    cost_confirm: bool,
    budget_usd: float | None,
    budget_vcpu_hours: float,
) -> CloudResourceConfig:
    return _resource_config(
        sandbox_size=sandbox_size,
        image=image,
        ttl_seconds=ttl_seconds,
        timeout_seconds=timeout_seconds,
        egress=egress,
        egress_destinations=egress_destinations,
        setup_commands=setup_commands,
        allow_paid=allow_paid,
        cost_confirm=cost_confirm,
        budget_usd=budget_usd,
        budget_vcpu_hours=budget_vcpu_hours,
    )


@cloud_app.command("run")
def run_cloud(
    command: str = typer.Argument(..., help="Command to execute inside the sandbox"),
    name: str = typer.Option("cloud-command", "--name"),
    sandbox_size: str = typer.Option("2x4", "--sandbox-size"),
    image: str = typer.Option("python:3.12", "--image"),
    ttl_seconds: int = typer.Option(600, min=60, max=86400),
    timeout_seconds: int = typer.Option(300, min=1, max=86400),
    egress: str = typer.Option("deny_all", "--egress", help="deny_all, allow_all, or allowlist"),
    egress_destinations: list[str] | None = typer.Option(None, "--egress-destination"),
    setup_commands: list[str] | None = typer.Option(None, "--setup-command"),
    allow_dependency_install: bool = typer.Option(False, "--allow-dependency-install"),
    allow_paid: bool = typer.Option(False, "--allow-paid"),
    cost_confirm: bool = typer.Option(False, "--cost-confirm"),
    budget_usd: float | None = typer.Option(None, min=0.0),
    budget_vcpu_hours: float = typer.Option(1.0, min=0.000001),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Submit an arbitrary provider-neutral command with bounded resources."""

    with command_errors():
        if setup_commands and not allow_dependency_install:
            raise ValueError("Setup commands require --allow-dependency-install")
        resource = _resource_options(
            sandbox_size,
            image,
            ttl_seconds,
            timeout_seconds,
            egress,
            egress_destinations,
            setup_commands,
            allow_paid,
            cost_confirm,
            budget_usd,
            budget_vcpu_hours,
        )
        if resource.setup_commands and (
            resource.egress_mode == "deny_all" or not resource.cost_confirmed
        ):
            raise ValueError("Setup commands require explicit egress and --cost-confirm")
        status = _service().submit_job(CloudJob(name=name, command=command, config=resource))
        _print_status(status, json_output=json_output)


@cloud_app.command("train")
def train_cloud(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False, readable=True),
    dataset: Path | None = typer.Option(
        None, "--dataset", exists=True, dir_okay=False, readable=True
    ),
    sandbox_size: str = typer.Option("2x4", "--sandbox-size"),
    image: str = typer.Option("python:3.12", "--image"),
    ttl_seconds: int = typer.Option(600, min=60, max=86400),
    timeout_seconds: int = typer.Option(300, min=1, max=86400),
    egress: str = typer.Option("deny_all", "--egress"),
    egress_destinations: list[str] | None = typer.Option(None, "--egress-destination"),
    setup_commands: list[str] | None = typer.Option(None, "--setup-command"),
    allow_dependency_install: bool = typer.Option(False, "--allow-dependency-install"),
    allow_paid: bool = typer.Option(False, "--allow-paid"),
    cost_confirm: bool = typer.Option(False, "--cost-confirm"),
    budget_usd: float | None = typer.Option(None, min=0.0),
    budget_vcpu_hours: float = typer.Option(1.0, min=0.000001),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Train a supported CPU model through the shared remote worker."""

    with command_errors():
        service = _service()
        resource = _resource_options(
            sandbox_size,
            image,
            ttl_seconds,
            timeout_seconds,
            egress,
            egress_destinations,
            setup_commands,
            allow_paid,
            cost_confirm,
            budget_usd,
            budget_vcpu_hours,
        )
        training = CloudTrainingService(service)
        status = training.start(
            config,
            dataset=dataset,
            resource_config=resource,
            allow_dependency_install=allow_dependency_install,
        )
        _print_status(status, json_output=json_output)


@cloud_app.command("jobs")
def list_cloud_jobs(
    status: str | None = typer.Option(None, help="Filter by job status"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """List persisted cloud jobs, newest first."""

    with command_errors():
        jobs = _service().list_jobs()
        if status:
            jobs = [job for job in jobs if job.status == status]
        if json_output:
            print_json([job.to_dict() for job in jobs])
            return
        if not jobs:
            typer.echo("No cloud jobs found.")
            return
        for job in jobs:
            typer.echo(f"  [{job.status:10}] {job.job_id}  payer={job.payer or 'unknown'}")


@cloud_app.command("status")
def cloud_status(
    job_id: str = typer.Argument(...), json_output: bool = typer.Option(False, "--json")
) -> None:
    """Show the latest known status for a cloud job."""

    with command_errors():
        _print_status(_service().get_job_status(job_id), json_output=json_output)


@cloud_app.command("logs")
def cloud_logs(
    job_id: str = typer.Argument(...), json_output: bool = typer.Option(False, "--json")
) -> None:
    """Stream redacted cloud logs until the job reaches a terminal state."""

    with command_errors():
        service = _service()
        if json_output:
            for event in service.stream_logs(job_id):
                print_json(event.to_dict())
            return
        for event in service.stream_logs(job_id):
            typer.echo(f"[{event.stream}] {event.data}")


@cloud_app.command("cancel")
def cancel_cloud(
    job_id: str = typer.Argument(...), json_output: bool = typer.Option(False, "--json")
) -> None:
    """Cancel a cloud job and destroy its ephemeral sandbox."""

    with command_errors():
        _print_status(_service().cancel_job(job_id), json_output=json_output)


@cloud_app.command("artifacts")
def cloud_artifacts(
    job_id: str = typer.Argument(...),
    output: Path | None = typer.Option(None, "--output", "-o"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Copy persisted cloud artifacts to local storage."""

    with command_errors():
        files = _service().download_artifacts(job_id, output)
        if json_output:
            print_json([str(path) for path in files])
            return
        for path in files:
            typer.echo(path)


@cloud_app.command("cleanup")
def cleanup_cloud(job_id: str = typer.Argument(...)) -> None:
    """Destroy a cloud sandbox without deleting persistent metadata."""

    with command_errors():
        _service().cleanup_sandbox(job_id)
        typer.echo(f"Cleanup requested for {job_id}")


@cloud_app.command("quota")
def cloud_quota(json_output: bool = typer.Option(False, "--json")) -> None:
    """Show local concurrency and vCPU-hour reservations."""

    with command_errors():
        quota: dict[str, Any] = _service().quota()
        if json_output:
            print_json(quota)
            return
        typer.echo(f"Active jobs: {quota['active_jobs']} / {quota['max_concurrent_jobs']}")
        typer.echo(f"Reserved vCPU-hours: {quota['reserved_vcpu_hours']:.3f}")
        limits = quota["limits"]
        if isinstance(limits, dict):
            typer.echo(f"Maximum TTL: {limits.get('max_ttl_seconds')}s")
            typer.echo(f"Maximum job budget: {limits.get('max_budget_vcpu_hours')} vCPU-hours")


@cloud_app.command("resume")
def resume_cloud(
    job_id: str = typer.Argument(...),
    checkpoint: Path | None = typer.Option(
        None, "--checkpoint", exists=True, dir_okay=False, readable=True
    ),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Create a new cloud job from persisted checkpoint and experiment state."""

    with command_errors():
        _print_status(_service().resume_job(job_id, checkpoint), json_output=json_output)


__all__ = ["cloud_app"]
