"""Local background training jobs and thread-safe WebSocket event distribution."""

from __future__ import annotations

import asyncio
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from trainkit.core.config import CoreConfig
from trainkit.core.interfaces import TrainingEvent
from trainkit.experiments.service import TrainKitService

from .utils import error_payload, json_safe, utc_now


class EventBroker:
    """Keep bounded event history and fan events out to asyncio subscribers."""

    def __init__(self, *, history_limit: int = 2_000) -> None:
        self.history_limit = history_limit
        self._lock = threading.Lock()
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._subscribers: dict[
            str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]
        ] = {}

    def publish(self, job_id: str, event: dict[str, Any]) -> None:
        payload = json_safe(event)
        with self._lock:
            history = self._history.setdefault(job_id, [])
            history.append(payload)
            if len(history) > self.history_limit:
                del history[: len(history) - self.history_limit]
            subscribers = list(self._subscribers.get(job_id, []))
        for loop, queue in subscribers:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, payload)
            except RuntimeError:
                # The subscriber's event loop has already closed.
                pass

    def subscribe(self, job_id: str) -> tuple[list[dict[str, Any]], asyncio.Queue[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        with self._lock:
            history = list(self._history.get(job_id, []))
            self._subscribers.setdefault(job_id, []).append((loop, queue))
        return history, queue

    def unsubscribe(self, job_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            subscribers = self._subscribers.get(job_id, [])
            self._subscribers[job_id] = [
                (loop, subscriber) for loop, subscriber in subscribers if subscriber is not queue
            ]
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)


@dataclass
class TrainingJob:
    job_id: str
    name: str
    model: str
    dataset: str
    status: str = "queued"
    created_at: str = field(default_factory=utc_now)
    started_at: str | None = None
    finished_at: str | None = None
    experiment_id: str | None = None
    run_id: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return json_safe(
            {
                "job_id": self.job_id,
                "name": self.name,
                "model": self.model,
                "dataset": self.dataset,
                "status": self.status,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "experiment_id": self.experiment_id,
                "run_id": self.run_id,
                "metrics": self.metrics,
                "error": self.error,
            }
        )


class TrainingJobManager:
    """Run service workflows on local daemon threads; no external queue is used."""

    def __init__(self, service: TrainKitService, broker: EventBroker) -> None:
        self.service = service
        self.broker = broker
        self._jobs: dict[str, TrainingJob] = {}
        self._lock = threading.Lock()

    def start(self, config: CoreConfig) -> dict[str, Any]:
        job = TrainingJob(
            job_id=str(uuid.uuid4()),
            name=config.name or config.project.name,
            model=config.model.name,
            dataset=config.dataset.name,
        )
        with self._lock:
            self._jobs[job.job_id] = job
        thread = threading.Thread(
            target=self._run,
            args=(job.job_id, config),
            name=f"trainkit-job-{job.job_id[:8]}",
            daemon=True,
        )
        thread.start()
        return self.get(job.job_id)

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Training job not found: {job_id}")
            return job.to_dict()

    def contains(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)
            return [job.to_dict() for job in jobs]

    def _run(self, job_id: str, config: CoreConfig) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "running"
            job.started_at = utc_now()
        self.broker.publish(
            job_id,
            {
                "event_type": "job_started",
                "details": {"name": job.name, "model": job.model, "dataset": job.dataset},
            },
        )

        def on_event(event: TrainingEvent) -> None:
            self.broker.publish(job_id, event.to_dict())

        def on_run(experiment_id: str, run_id: str) -> None:
            with self._lock:
                job = self._jobs[job_id]
                job.experiment_id = experiment_id
                job.run_id = run_id
            self.broker.publish(
                job_id,
                {
                    "event_type": "run_started",
                    "experiment_id": experiment_id,
                    "run_id": run_id,
                },
            )

        try:
            outcome = self.service.start(config, event_listener=on_event, run_listener=on_run)
        except Exception as exc:
            error = error_payload(exc)
            with self._lock:
                job = self._jobs[job_id]
                job.status = "failed"
                job.finished_at = utc_now()
                job.error = error
            self.broker.publish(job_id, {"event_type": "job_failed", "error": error})
        else:
            with self._lock:
                job = self._jobs[job_id]
                job.status = "completed"
                job.finished_at = utc_now()
                job.metrics = json_safe(outcome.metrics)
            self.broker.publish(
                job_id,
                {
                    "event_type": "job_completed",
                    "experiment_id": outcome.experiment_id,
                    "run_id": outcome.run_id,
                    "metrics": json_safe(outcome.metrics),
                },
            )


__all__ = ["EventBroker", "TrainingJob", "TrainingJobManager"]
