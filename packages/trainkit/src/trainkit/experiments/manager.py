"""Experiment lifecycle, evaluation history, and reproducibility reports.

The manager is the shared core API used by the CLI and web applications. It
combines SQLite metadata with local filesystem artifacts and never writes to
source datasets or external checkpoint files.
"""

from __future__ import annotations

import json
import platform
import shutil
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from ..core.config import ExperimentConfig
from ..core.identifiers import ExperimentId
from ..core.interfaces import EvaluationResult, TrainingResult
from ..storage.filesystem import FilesystemArtifactStore
from ..storage.sqlite import SQLiteStorage


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _trainkit_version() -> str:
    try:
        return version("trainkit")
    except PackageNotFoundError:
        return "unknown"


class ExperimentManager:
    """High-level experiment lifecycle and history manager.

    All methods are synchronous and local. A new manager instance over the same
    workspace reads the same SQLite records and artifact files, which makes
    experiment history survive application restarts.
    """

    def __init__(self, workspace: Path | str) -> None:
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.metadata = SQLiteStorage(self.workspace / "trainkit.db")
        self.artifacts = FilesystemArtifactStore(self.workspace / "artifacts")

    # -- validation and artifact helpers ------------------------------

    def _require_experiment(self, experiment_id: ExperimentId | str) -> dict[str, Any]:
        experiment = self.metadata.get_experiment(experiment_id)
        if experiment is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        return experiment

    def _require_run(self, experiment_id: ExperimentId | str, run_id: str | None) -> None:
        if run_id is None:
            return
        run = self.metadata.get_run(run_id)
        if run is None or run["experiment_id"] != str(experiment_id):
            raise KeyError(f"Run not found for experiment {experiment_id}: {run_id}")

    @staticmethod
    def _safe_name(name: str | Path) -> str:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Unsafe artifact name: {name!s}")
        return str(path).replace("\\", "/")

    def _copy_artifact(
        self,
        experiment_id: ExperimentId | str,
        source: str | Path,
        destination_name: str,
    ) -> str:
        """Copy a source file/directory into the experiment artifact root."""
        source_path = Path(source)
        if not source_path.exists():
            raise FileNotFoundError(f"Artifact source does not exist: {source_path}")
        destination_name = self._safe_name(destination_name)
        destination = self.artifacts.artifact_path(str(experiment_id), destination_name)
        if source_path.is_dir():
            try:
                destination.resolve().relative_to(source_path.resolve())
            except ValueError:
                pass
            else:
                raise ValueError("Artifact destination cannot be inside the source directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source_path.is_dir():
            shutil.copytree(source_path, destination, dirs_exist_ok=True)
        elif source_path.resolve() != destination.resolve():
            shutil.copy2(source_path, destination)
        return destination_name

    def _stored_artifact_path(
        self, experiment_id: ExperimentId | str, path: str | Path
    ) -> str | None:
        """Return a relative path when *path* is already in artifact storage."""
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.artifacts.root / str(experiment_id) / candidate
        experiment_root = (self.artifacts.root / str(experiment_id)).resolve()
        try:
            relative = candidate.resolve().relative_to(experiment_root)
        except ValueError:
            return None
        if not candidate.exists():
            return None
        return str(relative).replace("\\", "/")

    # -- experiment lifecycle -----------------------------------------

    def create(self, config: ExperimentConfig) -> ExperimentId:
        """Register a new experiment and return its unified identifier."""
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

    def get_details(self, experiment_id: ExperimentId | str) -> dict[str, Any] | None:
        """Return an experiment with metrics, logs, runs, and associations."""
        return self.metadata.get_experiment_details(experiment_id)

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        return self.metadata.list_experiments(status=status)

    def query(
        self,
        *,
        status: str | None = None,
        name: str | None = None,
        dataset_version: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query historical experiments, optionally by dataset version."""
        experiments = self.metadata.query_experiments(status=status, name=name)
        if dataset_version is None:
            return experiments
        return [
            experiment
            for experiment in experiments
            if any(
                dataset["version"] == dataset_version
                for dataset in self.metadata.list_datasets(experiment["id"])
            )
        ]

    def history(self, experiment_id: ExperimentId | str) -> dict[str, Any]:
        details = self.get_details(experiment_id)
        if details is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        return details

    def delete(self, experiment_id: ExperimentId | str) -> bool:
        return self.metadata.delete_experiment(experiment_id)

    # -- run lifecycle ------------------------------------------------

    def start_run(self, experiment_id: ExperimentId | str) -> str:
        """Begin a new run for an experiment and return its run ID."""
        self._require_experiment(experiment_id)
        run_id = str(uuid.uuid4())
        self.metadata.create_run(run_id, experiment_id)
        self.metadata.update_experiment_status(experiment_id, "running")
        return run_id

    def finish_run(
        self,
        run_id: str,
        experiment_id: ExperimentId | str,
        status: str,
        metrics: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """Mark a run finished and synchronize the experiment status."""
        self._require_run(experiment_id, run_id)
        self.metadata.finish_run(run_id, status, metrics=metrics, error=error)
        final_status = status if status in {"completed", "failed", "cancelled"} else "failed"
        self.metadata.update_experiment_status(experiment_id, final_status)
        if metrics:
            self.record_metrics(experiment_id, metrics, run_id=run_id)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self.metadata.get_run(run_id)

    def list_runs(self, experiment_id: ExperimentId | str) -> list[dict[str, Any]]:
        return self.metadata.list_runs(experiment_id)

    # -- metrics and logs ---------------------------------------------

    def record_metric(
        self,
        experiment_id: ExperimentId | str,
        name: str,
        value: Any,
        *,
        run_id: str | None = None,
    ) -> int:
        self._require_experiment(experiment_id)
        self._require_run(experiment_id, run_id)
        return self.metadata.record_metric(experiment_id, name, value, run_id=run_id)

    def record_metrics(
        self,
        experiment_id: ExperimentId | str,
        metrics: Mapping[str, Any],
        *,
        run_id: str | None = None,
    ) -> list[int]:
        self._require_experiment(experiment_id)
        self._require_run(experiment_id, run_id)
        ids = self.metadata.record_metrics(experiment_id, dict(metrics), run_id=run_id)
        if run_id is not None and metrics:
            self.metadata.update_run_metrics(run_id, dict(metrics))
        return ids

    def get_metrics(
        self, experiment_id: ExperimentId | str, *, run_id: str | None = None
    ) -> dict[str, Any]:
        self._require_experiment(experiment_id)
        return self.metadata.get_metrics(experiment_id, run_id=run_id)

    def metric_history(
        self, experiment_id: ExperimentId | str, *, run_id: str | None = None
    ) -> list[dict[str, Any]]:
        self._require_experiment(experiment_id)
        return self.metadata.list_metrics(experiment_id, run_id=run_id)

    def record_log(
        self,
        experiment_id: ExperimentId | str,
        message: str,
        *,
        level: str = "info",
        run_id: str | None = None,
        data: Mapping[str, Any] | None = None,
    ) -> int:
        self._require_experiment(experiment_id)
        self._require_run(experiment_id, run_id)
        return self.metadata.record_log(
            experiment_id,
            message,
            level=level,
            run_id=run_id,
            data=dict(data or {}),
        )

    add_log = record_log

    def get_logs(
        self, experiment_id: ExperimentId | str, *, run_id: str | None = None
    ) -> list[dict[str, Any]]:
        self._require_experiment(experiment_id)
        return self.metadata.list_logs(experiment_id, run_id=run_id)

    # -- evaluation and training ingestion ----------------------------

    def record_evaluation(
        self,
        experiment_id: ExperimentId | str,
        evaluation: EvaluationResult | Mapping[str, Any],
        *,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist an evaluation result and its optional structured details."""
        self._require_experiment(experiment_id)
        self._require_run(experiment_id, run_id)
        if isinstance(evaluation, EvaluationResult):
            metrics = dict(evaluation.metrics)
            details = dict(evaluation.details)
        elif isinstance(evaluation, Mapping) and "metrics" in evaluation:
            metrics = dict(evaluation["metrics"])
            details = dict(evaluation.get("details", {}))
        elif isinstance(evaluation, Mapping):
            metrics = dict(evaluation)
            details = {}
        else:
            raise TypeError("evaluation must be an EvaluationResult or mapping")
        self.record_metrics(experiment_id, metrics, run_id=run_id)
        if details:
            self.record_log(
                experiment_id,
                "evaluation details",
                run_id=run_id,
                data={"details": details},
            )
        return self.metadata.get_metrics(experiment_id, run_id=run_id)

    def record_training_result(
        self,
        experiment_id: ExperimentId | str,
        result: TrainingResult,
        *,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Ingest metrics, logs/events, and checkpoints from a training result."""
        if not isinstance(result, TrainingResult):
            raise TypeError("result must be a TrainingResult")
        self._require_experiment(experiment_id)
        self._require_run(experiment_id, run_id)
        metrics = result.final_metrics or dict(result.metadata.get("metrics", {}))
        if metrics:
            self.record_metrics(experiment_id, metrics, run_id=run_id)
        for entry in result.logs:
            if isinstance(entry, Mapping):
                message = str(entry.get("message", entry.get("event", "training log")))
                level = str(entry.get("level", "info"))
                data = {
                    key: value for key, value in entry.items() if key not in {"message", "level"}
                }
            else:
                message, level, data = str(entry), "info", {}
            self.record_log(experiment_id, message, level=level, run_id=run_id, data=data)
        for event in result.events:
            self.record_log(
                experiment_id,
                event.event_type,
                level="info",
                run_id=run_id,
                data=event.to_dict(),
            )
        checkpoint_events = {
            str(event.details.get("path")): event
            for event in result.events
            if event.event_type == "checkpoint_saved" and event.details.get("path")
        }
        for checkpoint in result.checkpoints:
            checkpoint_path = Path(checkpoint)
            event = checkpoint_events.get(str(checkpoint)) or checkpoint_events.get(
                str(checkpoint_path)
            )
            final_record = result.history[-1] if result.history else {}
            self.associate_checkpoint(
                experiment_id,
                checkpoint_path.name,
                checkpoint_path,
                run_id=run_id,
                epoch=event.epoch if event is not None else final_record.get("epoch"),
                step=event.step if event is not None else final_record.get("step"),
                metadata=result.metadata,
            )
        return self.get_details(experiment_id) or {}

    # -- dataset versions and checkpoints -----------------------------

    def associate_dataset(
        self,
        experiment_id: ExperimentId | str,
        name: str,
        version: str,
        *,
        source_path: str | Path | None = None,
        artifact_path: str | Path | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Associate a dataset version, copying source data into artifacts."""
        self._require_experiment(experiment_id)
        if not name or not version:
            raise ValueError("Dataset name and version are required")
        stored_path = self._safe_name(artifact_path) if artifact_path is not None else None
        source_string = str(source_path) if source_path is not None else None
        if source_path is not None:
            if any(
                d["name"] == name and d["version"] == version
                for d in self.get_datasets(experiment_id)
            ):
                raise ValueError("Cannot replace an existing dataset version")
            if stored_path is None:
                stored_path = f"datasets/{self._safe_name(name)}/{self._safe_name(version)}/{Path(source_path).name}"
            if self.artifacts.artifact_path(str(experiment_id), stored_path).exists():
                raise ValueError("Cannot replace an existing dataset artifact")
            stored_path = self._copy_artifact(experiment_id, source_path, stored_path)
        elif stored_path is not None:
            # Validate an already-stored artifact without modifying it.
            candidate = self.artifacts.artifact_path(str(experiment_id), stored_path)
            if not candidate.exists():
                raise FileNotFoundError(f"Dataset artifact does not exist: {candidate}")
        return self.metadata.associate_dataset(
            experiment_id,
            name,
            version,
            source_path=source_string,
            artifact_path=stored_path,
            metadata=dict(metadata or {}),
        )

    register_dataset = associate_dataset

    def associate_checkpoint(
        self,
        experiment_id: ExperimentId | str,
        name: str,
        path: str | Path,
        *,
        run_id: str | None = None,
        epoch: int | None = None,
        step: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        copy: bool = True,
    ) -> dict[str, Any]:
        """Associate a checkpoint and optionally copy it into local artifacts."""
        self._require_experiment(experiment_id)
        self._require_run(experiment_id, run_id)
        if not name:
            raise ValueError("Checkpoint name is required")
        source = Path(path)
        stored_path = self._stored_artifact_path(experiment_id, source) if copy else None
        directory = f"checkpoints/run-{run_id}" if run_id is not None else "checkpoints/unassigned"
        if copy and (stored_path is None or not stored_path.startswith(f"{directory}/")):
            if stored_path is not None:
                source = self.artifacts.artifact_path(str(experiment_id), stored_path)
            stored_path = self._copy_artifact(
                experiment_id, source, f"{directory}/{self._safe_name(name)}"
            )
        elif not copy:
            stored_path = str(path)
        if stored_path is None:
            raise FileNotFoundError(f"Checkpoint does not exist: {source}")
        return self.metadata.associate_checkpoint(
            experiment_id,
            name,
            stored_path,
            run_id=run_id,
            epoch=epoch,
            step=step,
            metadata=dict(metadata or {}),
        )

    register_checkpoint = associate_checkpoint

    def get_datasets(self, experiment_id: ExperimentId | str) -> list[dict[str, Any]]:
        self._require_experiment(experiment_id)
        return self.metadata.list_datasets(experiment_id)

    def get_checkpoints(self, experiment_id: ExperimentId | str) -> list[dict[str, Any]]:
        self._require_experiment(experiment_id)
        return self.metadata.list_checkpoints(experiment_id)

    # -- comparison and reports ---------------------------------------

    def compare(
        self, experiment_ids: list[ExperimentId | str] | tuple[ExperimentId | str, ...]
    ) -> dict[str, Any]:
        """Compare metrics and configurations for a set of experiments."""
        if len(experiment_ids) < 2:
            raise ValueError("At least two experiments are required for comparison")
        details = [self.history(experiment_id) for experiment_id in experiment_ids]
        ids = [str(item["id"]) for item in details]
        metric_names = sorted({name for item in details for name in item.get("metrics", {})})
        metric_values = {
            name: {item["id"]: item.get("metrics", {}).get(name) for item in details}
            for name in metric_names
        }
        best: dict[str, dict[str, Any]] = {}
        differences: dict[str, float] = {}
        for name, values in metric_values.items():
            numeric = {
                experiment_id: value
                for experiment_id, value in values.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            if numeric:
                lower_is_better = any(
                    token in name.lower() for token in ("loss", "error", "perplexity")
                )
                best_id = (
                    min(numeric, key=numeric.get)
                    if lower_is_better
                    else max(numeric, key=numeric.get)
                )
                best[name] = {
                    "experiment_id": best_id,
                    "value": numeric[best_id],
                    "direction": "min" if lower_is_better else "max",
                }
                differences[name] = max(numeric.values()) - min(numeric.values())
        return {
            "experiment_ids": ids,
            "experiments": details,
            "metrics": metric_values,
            "best": best,
            "differences": differences,
        }

    compare_experiments = compare

    def generate_report(self, experiment_id: ExperimentId | str) -> dict[str, Any]:
        """Create and persist a JSON reproducibility report."""
        details = self.history(experiment_id)
        config = details.get("config", {})
        training = config.get("training", {}) if isinstance(config, Mapping) else {}
        report = {
            "generated_at": _now(),
            "experiment": {
                key: details[key]
                for key in ("id", "name", "description", "status", "created_at", "updated_at")
            },
            "configuration": config,
            "metrics": details.get("metrics", {}),
            "metric_history": details.get("metric_history", []),
            "logs": details.get("logs", []),
            "runs": details.get("runs", []),
            "datasets": details.get("datasets", []),
            "checkpoints": details.get("checkpoints", []),
            "reproducibility": {
                "random_state": training.get("random_state")
                if isinstance(training, Mapping)
                else None,
                "dataset_versions": [
                    {"name": item["name"], "version": item["version"]}
                    for item in details.get("datasets", [])
                ],
                "checkpoint_count": len(details.get("checkpoints", [])),
                "python_version": platform.python_version(),
                "trainkit_version": _trainkit_version(),
            },
        }
        artifact_name = "reports/reproducibility.json"
        self.artifacts.save_text(
            str(experiment_id), artifact_name, json.dumps(report, indent=2, default=str)
        )
        report["report_artifact"] = artifact_name
        return report

    create_report = generate_report

    def generate_markdown_report(self, experiment_id: ExperimentId | str) -> str:
        """Render a small human-readable report from persisted details."""
        details = self.history(experiment_id)
        lines = [
            f"# Experiment {details['name']}",
            "",
            f"- ID: `{details['id']}`",
            f"- Status: {details['status']}",
            f"- Created: {details['created_at']}",
            "",
            "## Metrics",
            "",
        ]
        metrics = details.get("metrics", {})
        lines.extend(
            [f"- {name}: `{value}`" for name, value in sorted(metrics.items())]
            or ["- No metrics recorded"]
        )
        lines.extend(["", "## Dataset versions", ""])
        lines.extend(
            [f"- {item['name']} `{item['version']}`" for item in details.get("datasets", [])]
            or ["- No dataset versions recorded"]
        )
        lines.extend(["", "## Checkpoints", ""])
        lines.extend(
            [f"- {item['name']} (`{item['path']}`)" for item in details.get("checkpoints", [])]
            or ["- No checkpoints recorded"]
        )
        text = "\n".join(lines) + "\n"
        self.artifacts.save_text(str(experiment_id), "reports/reproducibility.md", text)
        return text

    # -- health -------------------------------------------------------

    def health_check(self) -> dict[str, bool]:
        return {
            "metadata": self.metadata.health_check(),
            "artifacts": self.artifacts.health_check(),
        }


__all__ = ["ExperimentManager"]
