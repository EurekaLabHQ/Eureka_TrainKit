"""Optional HTTP and WebSocket adapters for cloud execution."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from trainkit.cloud import (
    CloudError,
    CloudJob,
    CloudJobService,
    CloudResourceConfig,
    CloudTrainingService,
)
from trainkit.cloud.training import validate_dependency_setup
from trainkit.data.models import DataFormat

from .schemas import CloudJobRunRequest, CloudResumeRequest, CloudTrainingRunRequest
from .utils import error_payload

_TERMINAL = {"completed", "failed", "cancelled"}


def _service(request: Request | WebSocket) -> CloudJobService:
    service = getattr(request.app.state, "cloud_service", None)
    if service is None:
        service = CloudJobService(request.app.state.services.workspace)
        request.app.state.cloud_service = service
    return service


def _workspace_path(services: Any, value: str | Path) -> Path:
    root = Path(services.workspace).resolve()
    path = Path(value).expanduser()
    path = path.resolve() if path.is_absolute() else (root / path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("Cloud input paths must stay inside the workspace") from exc
    return path


def _status(status: Any) -> dict[str, Any]:
    return status.to_dict()


def _flat_training_config(services: Any, payload: CloudTrainingRunRequest) -> dict[str, Any]:
    """Translate the dashboard's existing flat training request to CoreConfig."""

    values: dict[str, Any] = {
        "project": {
            "name": payload.name or "trainkit-cloud",
            "root": str(services.workspace),
        }
    }
    dataset: dict[str, Any] = {}
    if payload.dataset_id is not None:
        metadata = services.hub.get_dataset(payload.dataset_id)
        dataset.update(
            {
                "name": metadata.name,
                "source_type": "csv" if metadata.format == DataFormat.CSV else "json",
                "source": str(metadata.raw_path),
            }
        )
    elif payload.dataset is not None:
        dataset.update(
            {
                "name": "cloud-dataset",
                "source_type": "csv" if Path(payload.dataset).suffix.lower() == ".csv" else "json",
                "source": str(payload.dataset),
            }
        )
    else:
        raise ValueError("Flat cloud training requests require dataset_id or dataset")
    if payload.target_column is not None:
        dataset["target_column"] = payload.target_column
    if payload.feature_columns is not None:
        dataset["feature_columns"] = payload.feature_columns
    values["dataset"] = dataset
    for section in ("model", "training", "evaluation", "hardware"):
        value = getattr(payload, section)
        if value is not None:
            values[section] = value.model_dump(mode="json")
    return values


def register_cloud_routes(app: FastAPI) -> None:
    @app.exception_handler(CloudError)
    async def handle_cloud_error(_request: Request, exc: CloudError) -> JSONResponse:
        status_code = {
            "cloud_authentication": 401,
            "cloud_dependency_missing": 503,
            "cloud_confirmation_required": 403,
            "cloud_paid_fallback_blocked": 403,
            "cloud_quota_exceeded": 409,
        }.get(exc.code, 400)
        return JSONResponse({"error": error_payload(exc)}, status_code=status_code)

    @app.get("/api/cloud/jobs")
    def list_cloud_jobs(request: Request) -> list[dict[str, Any]]:
        return [_status(job) for job in _service(request).list_jobs()]

    @app.post("/api/cloud/jobs", status_code=202)
    def run_cloud_job(payload: CloudJobRunRequest, request: Request) -> dict[str, Any]:
        resource = payload.resource or payload.config or CloudResourceConfig()
        validate_dependency_setup(resource, payload.allow_dependency_install)
        job = CloudJob(name=payload.name, command=payload.command, config=resource)
        return _status(_service(request).submit_job(job))

    @app.post("/api/cloud/training", status_code=202)
    def train_cloud(payload: CloudTrainingRunRequest, request: Request) -> dict[str, Any]:
        services = request.app.state.services
        cloud = _service(request)
        if payload.config_path is not None:
            config_source: Any = _workspace_path(services, payload.config_path)
        elif payload.config is not None:
            config_source = payload.config
        else:
            config_source = _flat_training_config(services, payload)
        dataset = _workspace_path(services, payload.dataset) if payload.dataset else None
        training = CloudTrainingService(cloud, workspace=services.workspace)
        job = training.build_job(
            config_source,
            dataset=dataset,
            resource_config=payload.resource,
            allow_dependency_install=payload.allow_dependency_install,
            allowed_input_root=services.workspace,
        )
        return _status(cloud.submit_job(job))

    @app.get("/api/cloud/jobs/{job_id}")
    def cloud_job_status(job_id: str, request: Request) -> dict[str, Any]:
        return _status(_service(request).get_job_status(job_id))

    @app.post("/api/cloud/jobs/{job_id}/cancel")
    def cancel_cloud_job(job_id: str, request: Request) -> dict[str, Any]:
        return _status(_service(request).cancel_job(job_id))

    @app.post("/api/cloud/jobs/{job_id}/resume")
    def resume_cloud_job(
        job_id: str, payload: CloudResumeRequest, request: Request
    ) -> dict[str, Any]:
        checkpoint = (
            _workspace_path(request.app.state.services, payload.checkpoint)
            if payload.checkpoint
            else None
        )
        return _status(_service(request).resume_job(job_id, checkpoint))

    @app.get("/api/cloud/jobs/{job_id}/logs")
    def cloud_logs(job_id: str, request: Request) -> dict[str, Any]:
        service = _service(request)
        status = service.get_job_status(job_id)
        events = service.log_snapshot(job_id)
        return {
            "job_id": job_id,
            "status": status.status,
            "events": [event.to_dict() for event in events],
        }

    @app.get("/api/cloud/jobs/{job_id}/artifacts")
    def cloud_artifact_manifest(job_id: str, request: Request) -> dict[str, Any]:
        status = _service(request).get_job_status(job_id)
        return {"job_id": job_id, "artifacts": status.artifacts}

    @app.post("/api/cloud/jobs/{job_id}/artifacts")
    def download_cloud_artifacts(job_id: str, request: Request) -> dict[str, Any]:
        files = _service(request).download_artifacts(job_id)
        return {"job_id": job_id, "files": [str(path) for path in files]}

    @app.post("/api/cloud/jobs/{job_id}/cleanup")
    def cleanup_cloud_job(job_id: str, request: Request) -> dict[str, bool]:
        _service(request).cleanup_sandbox(job_id)
        return {"cleaned": True}

    @app.get("/api/cloud/quota")
    def cloud_quota(request: Request) -> dict[str, Any]:
        return _service(request).quota()

    @app.websocket("/ws/cloud/events")
    async def cloud_events(websocket: WebSocket, job_id: str = Query(...)) -> None:
        await websocket.accept()
        service = _service(websocket)
        try:
            status = await asyncio.to_thread(service.get_job_status, job_id)
            await websocket.send_json({"type": "job_snapshot", "job": _status(status)})
            sent = 0
            while True:
                events = await asyncio.to_thread(service.log_snapshot, job_id)
                for event in events[sent:]:
                    await websocket.send_json(
                        {"type": "log_event", "job_id": job_id, "event": event.to_dict()}
                    )
                sent = len(events)
                if status.status in _TERMINAL:
                    await websocket.send_json(
                        {"type": "job_status", "job_id": job_id, "job": _status(status)}
                    )
                    break
                await asyncio.sleep(0.5)
                status = await asyncio.to_thread(service.get_job_status, job_id)
                await websocket.send_json(
                    {"type": "job_status", "job_id": job_id, "job": _status(status)}
                )
        except CloudError as exc:
            try:
                await websocket.send_json({"type": "error", "error": error_payload(exc)})
            except (WebSocketDisconnect, RuntimeError):
                pass
        except (KeyError, WebSocketDisconnect, RuntimeError):
            return
        finally:
            try:
                await websocket.close()
            except (WebSocketDisconnect, RuntimeError):
                pass


__all__ = ["register_cloud_routes"]
