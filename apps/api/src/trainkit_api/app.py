"""FastAPI application for the Eureka TrainKit web dashboard."""

from __future__ import annotations

import asyncio
import os
import shutil
import uuid
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from trainkit.core.config import CoreConfig
from trainkit.core.errors import TrainKitError
from trainkit.data.hub import DataHub
from trainkit.data.models import DataFormat
from trainkit.experiments.manager import ExperimentManager
from trainkit.experiments.service import RunOutcome, TrainKitService
from trainkit.hardware import HardwareDetector

from .cloud import register_cloud_routes
from .jobs import EventBroker, TrainingJobManager
from .schemas import (
    DatasetBuildRequest,
    DatasetPathImportRequest,
    EvaluationRunRequest,
    EvaluationRunResponse,
    ExperimentCreateRequest,
    ModelExportRequest,
    TrainingRunRequest,
)
from .utils import error_payload, json_safe


class SafeJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return super().render(json_safe(content))


@dataclass
class Services:
    workspace: Path
    service: TrainKitService
    manager: ExperimentManager
    hub: DataHub
    broker: EventBroker
    jobs: TrainingJobManager


def _default_workspace() -> Path:
    configured = os.environ.get("TRAINKIT_WORKSPACE") or os.environ.get("ETK_WORKSPACE")
    return (
        Path(configured).expanduser().resolve()
        if configured
        else (Path.cwd() / "workspace").resolve()
    )


def _project_payload(services: Services) -> dict[str, Any]:
    experiments = services.manager.list()
    datasets = services.hub.list_datasets()
    recent = [
        {key: value for key, value in item.items() if key != "config"} for item in experiments[:5]
    ]
    return {
        "name": services.workspace.name or "TrainKit",
        "workspace": str(services.workspace),
        "health": services.manager.health_check(),
        "counts": {
            "experiments": len(experiments),
            "datasets": len(datasets),
            "runs": sum(len(services.manager.list_runs(item["id"])) for item in experiments),
        },
        "recent_experiments": recent,
    }


def _local_path(services: Services, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (services.workspace / path).resolve()


def _dataset_payload(metadata: Any) -> dict[str, Any]:
    return json_safe(metadata.model_dump(mode="json"))


def _outcome_payload(outcome: RunOutcome) -> dict[str, Any]:
    return {
        "experiment_id": outcome.experiment_id,
        "run_id": outcome.run_id,
        "resumed_from": outcome.resumed_from,
        "metrics": json_safe(outcome.metrics),
        # EvalLabResult exposes its report as a flat mapping. Preserve that
        # public HTTP contract rather than duplicating matrix-sized details.
        "evaluation": json_safe(outcome.evaluation.to_dict()),
        "training": {
            "history": json_safe(outcome.training.history),
            "events": [event.to_dict() for event in outcome.training.events],
            "checkpoints": outcome.training.checkpoints,
            "epochs": outcome.training.epochs,
            "steps": outcome.training.steps,
        },
    }


def _with_workspace(services: Services, values: dict[str, Any]) -> dict[str, Any]:
    values = deepcopy(values)
    project = deepcopy(values.get("project") or {})
    if not isinstance(project, dict):
        raise ValueError("project must be a mapping")
    project.setdefault("name", values.get("name") or "trainkit-web")
    project.setdefault("root", str(services.workspace))
    values["project"] = project
    return values


def _training_config(services: Services, request: TrainingRunRequest) -> CoreConfig:
    values = deepcopy(request.config) if request.config is not None else {}
    for section in ("model", "training", "evaluation", "hardware"):
        value = getattr(request, section)
        if value is not None:
            values[section] = value.model_dump(mode="json")
    if request.name is not None:
        values["name"] = request.name
    dataset = deepcopy(values.get("dataset") or {})
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be a mapping")
    if request.dataset_id is not None:
        metadata = services.hub.get_dataset(request.dataset_id)
        dataset.update(
            {
                "name": metadata.name,
                "source_type": "csv" if metadata.format == DataFormat.CSV else "json",
                "source": metadata.raw_path,
            }
        )
    if request.target_column is not None:
        dataset["target_column"] = request.target_column
    if request.feature_columns is not None:
        dataset["feature_columns"] = request.feature_columns
    if dataset:
        values["dataset"] = dataset
    values = _with_workspace(services, values)
    if request.name is not None:
        values["project"]["name"] = request.name
    return services.service.load_config(values)


def _registry_entries(services: Services) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for experiment in services.manager.list():
        config = experiment.get("config", {})
        model = config.get("model", {}) if isinstance(config, dict) else {}
        training = config.get("training", {}) if isinstance(config, dict) else {}
        for checkpoint in services.manager.get_checkpoints(experiment["id"]):
            entries.append(
                {
                    "experiment_id": experiment["id"],
                    "experiment_name": experiment["name"],
                    "experiment_status": experiment["status"],
                    "model": model.get("name") or training.get("trainer"),
                    "framework": model.get("framework"),
                    "checkpoint": checkpoint["name"],
                    "path": checkpoint["path"],
                    "epoch": checkpoint.get("epoch"),
                    "step": checkpoint.get("step"),
                    "created_at": checkpoint.get("created_at"),
                }
            )
    return entries


_DISCONNECT = object()
_NO_EVENT = object()


async def _next_event(websocket: WebSocket, queue: asyncio.Queue[dict[str, Any]]) -> Any:
    receive_task = asyncio.create_task(websocket.receive())
    event_task = asyncio.create_task(queue.get())
    done, pending = await asyncio.wait(
        {receive_task, event_task}, return_when=asyncio.FIRST_COMPLETED
    )
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    if receive_task in done:
        message = receive_task.result()
        if message.get("type") == "websocket.disconnect":
            return _DISCONNECT
    if event_task in done:
        return event_task.result()
    return _NO_EVENT


def create_app(
    workspace: str | Path | None = None, *, service: TrainKitService | None = None
) -> FastAPI:
    resolved = (
        Path(workspace).expanduser().resolve() if workspace is not None else _default_workspace()
    )
    trainkit_service = service or TrainKitService(resolved)
    resolved = trainkit_service.workspace
    broker = EventBroker()
    services = Services(
        workspace=resolved,
        service=trainkit_service,
        manager=trainkit_service.manager,
        hub=trainkit_service.hub,
        broker=broker,
        jobs=TrainingJobManager(trainkit_service, broker),
    )
    app = FastAPI(
        title="Eureka TrainKit API",
        version="0.1.0",
        description="Local HTTP and WebSocket interface over the TrainKit core engine.",
        default_response_class=SafeJSONResponse,
    )
    app.state.services = services
    origins = [
        item.strip()
        for item in os.environ.get(
            "TRAINKIT_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if item.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(TrainKitError)
    async def handle_trainkit_error(_request: Request, exc: TrainKitError) -> SafeJSONResponse:
        status = 503 if exc.code == "dependency_missing" else 400
        return SafeJSONResponse({"error": error_payload(exc)}, status_code=status)

    @app.exception_handler(KeyError)
    async def handle_key_error(_request: Request, exc: KeyError) -> SafeJSONResponse:
        return SafeJSONResponse({"error": error_payload(exc)}, status_code=404)

    @app.exception_handler(FileNotFoundError)
    async def handle_file_not_found(_request: Request, exc: FileNotFoundError) -> SafeJSONResponse:
        error = error_payload(exc)
        error["code"] = "not_found"
        return SafeJSONResponse({"error": error}, status_code=404)

    @app.exception_handler(ImportError)
    async def handle_import_error(_request: Request, exc: ImportError) -> SafeJSONResponse:
        return SafeJSONResponse({"error": error_payload(exc)}, status_code=503)

    @app.exception_handler(ValueError)
    async def handle_value_error(_request: Request, exc: ValueError) -> SafeJSONResponse:
        return SafeJSONResponse({"error": error_payload(exc)}, status_code=400)

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(
        _request: Request, exc: RequestValidationError
    ) -> SafeJSONResponse:
        error = {
            "code": "validation_error",
            "message": "Request validation failed",
            "stage": None,
            "details": {"errors": json_safe(exc.errors())},
        }
        return SafeJSONResponse({"error": error}, status_code=422)

    @app.exception_handler(Exception)
    async def handle_internal_error(_request: Request, exc: Exception) -> SafeJSONResponse:
        return SafeJSONResponse({"error": error_payload(exc)}, status_code=500)

    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        status = services.manager.health_check()
        return {
            "status": "ok" if all(status.values()) else "degraded",
            "workspace": str(services.workspace),
            "storage": status,
        }

    @app.get("/api/project")
    def project(request: Request) -> dict[str, Any]:
        return _project_payload(request.app.state.services)

    @app.post("/api/project/init")
    def initialize_project(request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        services.hub.root.mkdir(parents=True, exist_ok=True)
        (services.workspace / "dataset_versions").mkdir(parents=True, exist_ok=True)
        (services.workspace / "exports").mkdir(parents=True, exist_ok=True)
        return _project_payload(services)

    @app.get("/api/hardware")
    def hardware() -> dict[str, Any]:
        return HardwareDetector().detect("auto").to_dict()

    @app.get("/api/datasets")
    def list_datasets(request: Request) -> list[dict[str, Any]]:
        services: Services = request.app.state.services
        return [_dataset_payload(item) for item in services.hub.list_datasets()]

    @app.post("/api/datasets/import/path")
    def import_dataset_path(payload: DatasetPathImportRequest, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        metadata = services.hub.import_dataset(
            _local_path(services, payload.source), name=payload.name, format=payload.format
        )
        return {"dataset": _dataset_payload(metadata)}

    @app.post("/api/datasets/import")
    def import_dataset_upload(
        request: Request,
        file: UploadFile = File(...),
        name: str | None = Form(None),
        format: str | None = Form(None),
    ) -> dict[str, Any]:
        services: Services = request.app.state.services
        suffix = Path(file.filename or "dataset").suffix
        upload_dir = services.workspace / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / f"{uuid.uuid4()}{suffix}"
        with target.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
        metadata = services.hub.import_dataset(target, name=name, format=format)
        return {"dataset": _dataset_payload(metadata)}

    @app.post("/api/datasets/build")
    def build_dataset(payload: DatasetBuildRequest, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        config = None
        if payload.config is not None and payload.dataset_id is None:
            config = services.service.load_config(_with_workspace(services, payload.config))
        source = _local_path(services, payload.source) if payload.source else None
        result = services.service.build_dataset(
            dataset_id=payload.dataset_id,
            source=source,
            config=config,
            ratios=payload.ratios,
            random_state=payload.random_state,
            stratify_column=payload.stratify_column,
            group_column=payload.group_column,
            prevent_leakage=payload.prevent_leakage,
        )
        return result.to_dict()

    @app.get("/api/datasets/{dataset_id}")
    def dataset_details(dataset_id: str, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        metadata = services.hub.get_dataset(dataset_id)
        inspection = services.hub.inspect_source(metadata.raw_path, format=metadata.format)
        return {
            "dataset": _dataset_payload(metadata),
            "inspection": inspection.model_dump(mode="json"),
        }

    @app.get("/api/datasets/{dataset_id}/validate")
    def validate_dataset(dataset_id: str, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        metadata = services.hub.get_dataset(dataset_id)
        report = services.hub.validate_source(metadata.raw_path, format=metadata.format)
        return report.model_dump(mode="json")

    @app.get("/api/models")
    def list_models(request: Request) -> list[dict[str, str]]:
        services: Services = request.app.state.services
        return services.service.list_models()

    @app.get("/api/models/registry")
    def model_registry(request: Request) -> list[dict[str, Any]]:
        return _registry_entries(request.app.state.services)

    @app.post("/api/models/export")
    def export_model(payload: ModelExportRequest, request: Request) -> dict[str, str]:
        services: Services = request.app.state.services
        output = payload.output
        if output:
            export_root = (services.workspace / "exports").resolve()
            destination = Path(output).expanduser()
            if destination.is_absolute():
                destination = destination.resolve()
            else:
                destination = (export_root / destination).resolve()
            try:
                destination.relative_to(export_root)
            except ValueError as exc:
                raise ValueError(
                    "Export output must stay inside the workspace exports directory"
                ) from exc
            output = str(destination)
        return services.service.export_model(
            payload.experiment_id, output, checkpoint_name=payload.checkpoint
        )

    @app.post("/api/training/runs", status_code=202)
    def start_training(payload: TrainingRunRequest, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        config = _training_config(services, payload)
        return services.jobs.start(config)

    @app.get("/api/training/runs")
    def list_training_runs(request: Request) -> list[dict[str, Any]]:
        services: Services = request.app.state.services
        return services.jobs.list()

    @app.get("/api/training/runs/{job_id}")
    def training_run(job_id: str, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        return services.jobs.get(job_id)

    @app.get("/api/experiments")
    def list_experiments(request: Request, status: str | None = None) -> list[dict[str, Any]]:
        services: Services = request.app.state.services
        return services.manager.list(status=status)

    @app.post("/api/experiments", status_code=201)
    def create_experiment(payload: ExperimentCreateRequest, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        config = services.service.load_config(_with_workspace(services, payload.config))
        experiment_id = services.manager.create(config)
        return services.manager.history(str(experiment_id))

    @app.get("/api/experiments/{experiment_id}")
    def experiment_details(experiment_id: str, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        details = services.manager.get_details(experiment_id)
        if details is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        return details

    @app.delete("/api/experiments/{experiment_id}")
    def delete_experiment(experiment_id: str, request: Request) -> dict[str, bool]:
        services: Services = request.app.state.services
        if not services.manager.delete(experiment_id):
            raise KeyError(f"Experiment not found: {experiment_id}")
        return {"deleted": True}

    @app.get("/api/experiments/{experiment_id}/runs")
    def experiment_runs(experiment_id: str, request: Request) -> list[dict[str, Any]]:
        services: Services = request.app.state.services
        services.manager.history(experiment_id)
        return services.manager.list_runs(experiment_id)

    @app.get("/api/experiments/{experiment_id}/artifacts")
    def experiment_artifacts(experiment_id: str, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        details = services.manager.history(experiment_id)
        return {
            "experiment_id": experiment_id,
            "files": services.manager.artifacts.list_artifacts(experiment_id),
            "checkpoints": details.get("checkpoints", []),
            "datasets": details.get("datasets", []),
        }

    @app.post("/api/experiments/{experiment_id}/reports")
    def experiment_report(experiment_id: str, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        return services.manager.generate_report(experiment_id)

    @app.post("/api/evaluation/runs", response_model=EvaluationRunResponse)
    def evaluate_experiment(payload: EvaluationRunRequest, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        outcome = services.service.evaluate(
            payload.experiment_id, checkpoint_name=payload.checkpoint, metrics=payload.metrics
        )
        return _outcome_payload(outcome)

    @app.get("/api/evaluation/{experiment_id}")
    def evaluation_history(experiment_id: str, request: Request) -> dict[str, Any]:
        services: Services = request.app.state.services
        details = services.manager.history(experiment_id)
        return {
            "experiment_id": experiment_id,
            "metrics": details.get("metrics", {}),
            "metric_history": details.get("metric_history", []),
            "runs": details.get("runs", []),
        }

    @app.websocket("/ws/events")
    async def training_events(websocket: WebSocket, job_id: str = Query(...)) -> None:
        await websocket.accept()
        services: Services = websocket.app.state.services
        if not services.jobs.contains(job_id):
            error = error_payload(KeyError(f"Training job not found: {job_id}"))
            await websocket.send_json({"type": "error", "job_id": job_id, "error": error})
            await websocket.close(code=1008)
            return
        try:
            await websocket.send_json(
                {"type": "job_snapshot", "job_id": job_id, "job": services.jobs.get(job_id)}
            )
            history, queue = services.broker.subscribe(job_id)
            try:
                replay = iter(history)
                while True:
                    event = next(replay, None)
                    if event is None:
                        event = await _next_event(websocket, queue)
                    if event is _DISCONNECT:
                        break
                    if event is _NO_EVENT:
                        continue
                    await websocket.send_json(
                        {"type": "job_event", "job_id": job_id, "event": event}
                    )
                    if event.get("event_type") in {"job_completed", "job_failed"}:
                        await websocket.close(code=1000)
                        return
            finally:
                services.broker.unsubscribe(job_id, queue)
        except (WebSocketDisconnect, RuntimeError):
            return

    register_cloud_routes(app)
    return app


def main() -> None:
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("TRAINKIT_API_HOST", "127.0.0.1"),
        port=int(os.environ.get("TRAINKIT_API_PORT", "8000")),
    )


app = create_app()


if __name__ == "__main__":
    main()


__all__ = ["app", "create_app", "main"]
