"""Optional cloud adapter for small, local-data TrainKit training jobs.

The adapter only translates a validated local configuration into a provider-
neutral CloudJob. Actual optimization remains in TrainKitService on the remote
worker; no model or hardware capability is inferred from the cloud provider.
"""

from __future__ import annotations

import json
import shlex
import uuid
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from ..core.config import CoreConfig, ExperimentConfig
from ..experiments.service import TrainKitService
from .errors import CloudConfigurationError
from .models import CloudArtifact, CloudFile, CloudJob, CloudJobStatus, CloudResourceConfig
from .service import CloudJobService

_REMOTE_ROOT = PurePosixPath("/workspace")
_REMOTE_WORKER = _REMOTE_ROOT / "trainkit_cloud_worker.py"
_REMOTE_CONFIG = _REMOTE_ROOT / "training_config.json"
_REMOTE_DATASET = _REMOTE_ROOT / "data" / "dataset"
_SUPPORTED_MODELS = {"logistic_regression", "random_forest", "mlp"}
_SUPPORTED_SUFFIXES = {".csv", ".json", ".jsonl", ".ndjson", ".txt", ".text"}


def _normalise_model(value: object) -> str:
    normalized = str(value or "").strip().lower().replace("-", "_")
    for prefix in ("sklearn_", "pytorch_", "torch_"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    return {
        "logistic": "logistic_regression",
        "randomforest": "random_forest",
        "rf": "random_forest",
        "neural_network": "mlp",
        "convolutional": "cnn",
    }.get(normalized, normalized)


def _remote(value: PurePosixPath) -> str:
    return value.as_posix()


def validate_dependency_setup(
    resource: CloudResourceConfig, allow_dependency_install: bool
) -> None:
    """Apply the same setup/network/cost policy to every cloud transport."""

    if resource.setup_commands and not allow_dependency_install:
        raise CloudConfigurationError(
            "Dependency/setup commands require allow_dependency_install=True"
        )
    if resource.setup_commands:
        if resource.egress_mode == "deny_all":
            raise CloudConfigurationError(
                "Dependency/setup commands require explicit egress_mode='allowlist' or 'allow_all'"
            )
        if not resource.cost_confirmed:
            raise CloudConfigurationError(
                "Dependency/setup commands require explicit cost_confirmed=True"
            )


class CloudTrainingService:
    """Build and submit constrained cloud training jobs through CloudJobService."""

    def __init__(self, jobs: CloudJobService, *, workspace: str | Path | None = None) -> None:
        self.jobs = jobs
        self.workspace = Path(workspace) if workspace is not None else jobs.workspace
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.local_service = TrainKitService(self.workspace)

    def _load_config(
        self,
        source: str | Path | Mapping[str, Any] | CoreConfig | ExperimentConfig,
        dataset: str | Path | None,
    ) -> CoreConfig:
        if dataset is None:
            return self.local_service.load_config(source)
        if isinstance(source, (CoreConfig, ExperimentConfig)):
            values = source.model_dump(mode="json")
        elif isinstance(source, Mapping):
            values = deepcopy(dict(source))
        elif isinstance(source, (str, Path)):
            path = Path(source)
            try:
                values = yaml.safe_load(path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError) as exc:
                raise CloudConfigurationError(f"Unable to read training config: {path}") from exc
        else:
            raise CloudConfigurationError("Unsupported training configuration source")
        if not isinstance(values, dict):
            raise CloudConfigurationError("Training configuration root must be a mapping")
        dataset_values = values.get("dataset")
        if not isinstance(dataset_values, dict):
            raise CloudConfigurationError("Training configuration requires a dataset section")
        dataset_values = deepcopy(dataset_values)
        dataset_values["source"] = str(dataset)
        dataset_values["source_type"] = "csv" if Path(dataset).suffix.lower() == ".csv" else "json"
        values["dataset"] = dataset_values
        return self.local_service.load_config(values)

    @staticmethod
    def _validate_config(config: CoreConfig) -> None:
        model_name = _normalise_model(config.model.name)
        trainer_name = _normalise_model(config.training.trainer)
        hyper_model = _normalise_model(config.model.hyperparameters.get("model_type"))
        requested = {model_name, trainer_name, hyper_model} - {""}
        if requested & {"cnn", "lora", "llm", "transformers"}:
            raise CloudConfigurationError(
                "Cloud training currently supports logistic regression, random forest, and PyTorch MLP only"
            )
        framework = str(config.model.framework or "").lower()
        if not framework:
            framework = "pytorch" if model_name == "mlp" else "sklearn"
        if model_name not in _SUPPORTED_MODELS:
            raise CloudConfigurationError(
                f"Unsupported cloud model {config.model.name!r}; use logistic_regression, random_forest, or mlp"
            )
        if framework == "sklearn" and model_name not in {"logistic_regression", "random_forest"}:
            raise CloudConfigurationError("The selected model requires the PyTorch framework")
        if framework == "pytorch" and model_name != "mlp":
            raise CloudConfigurationError("The selected model requires the scikit-learn framework")
        if framework not in {"sklearn", "pytorch"}:
            raise CloudConfigurationError(f"Unsupported cloud framework: {framework!r}")
        if any(
            device not in {"auto", "cpu"}
            for device in (config.hardware.device, config.training.device)
        ):
            raise CloudConfigurationError("Cloud training currently supports CPU devices only")
        if config.hardware.mixed_precision:
            raise CloudConfigurationError("Mixed-precision cloud training is not supported yet")
        if config.dataset.source_type == "hf":
            raise CloudConfigurationError(
                "Hugging Face downloads are not allowed in cloud training jobs"
            )

    def _input_directory(self) -> Path:
        directory = self.workspace / "cloud_inputs" / uuid.uuid4().hex
        directory.mkdir(parents=True, exist_ok=False)
        return directory

    def _resolve_dataset(
        self,
        config: CoreConfig,
        source: str | Path | Mapping[str, Any] | CoreConfig | ExperimentConfig,
        input_dir: Path,
        allowed_input_root: str | Path | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        values = config.model_dump(mode="json")
        dataset_values = values["dataset"]
        if config.dataset.source_type == "memory":
            options = config.dataset.options
            records = options.get("records", options.get("data"))
            if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
                raise CloudConfigurationError("Memory datasets require dataset.options.records")
            data_path = input_dir / "dataset.json"
            data_path.write_text(json.dumps(list(records), indent=2, default=str), encoding="utf-8")
            dataset_values["source_type"] = "json"
            dataset_values["options"] = {
                key: value
                for key, value in dataset_values.get("options", {}).items()
                if key not in {"records", "data", "records_artifact"}
            }
        else:
            if config.dataset.source_type not in {"csv", "json"}:
                raise CloudConfigurationError("Cloud training requires a local tabular dataset")
            source_path = Path(config.dataset.source).expanduser()
            if not source_path.is_absolute():
                if isinstance(source, (str, Path)):
                    base = Path(source).resolve().parent
                else:
                    base = self.workspace
                root = Path(config.project.root) if config.project.root else base
                if not root.is_absolute():
                    root = base / root
                source_path = root / source_path
            source_path = source_path.resolve()
            if allowed_input_root is not None:
                try:
                    source_path.relative_to(Path(allowed_input_root).resolve())
                except ValueError as exc:
                    raise CloudConfigurationError(
                        "Cloud dataset must stay inside the API workspace"
                    ) from exc
            if not source_path.is_file():
                raise CloudConfigurationError(
                    f"Cloud dataset must be one existing local file: {source_path}"
                )
            if source_path.suffix.lower() not in _SUPPORTED_SUFFIXES:
                raise CloudConfigurationError(
                    "Cloud training supports CSV, JSON, JSONL, and TXT files; ImageFolder is not supported"
                )
            data_path = input_dir / f"dataset{source_path.suffix.lower()}"
            data_path.write_bytes(source_path.read_bytes())
            dataset_values["source_type"] = (
                "csv" if source_path.suffix.lower() == ".csv" else "json"
            )
            dataset_values["options"] = {
                key: value
                for key, value in dataset_values.get("options", {}).items()
                if key not in {"records", "data", "records_artifact"}
            }
        remote_dataset = _REMOTE_DATASET.with_suffix(data_path.suffix)
        dataset_values["source"] = _remote(remote_dataset)
        values["project"]["root"] = _remote(_REMOTE_ROOT)
        values["hardware"]["device"] = "cpu"
        values["hardware"]["required"] = False
        values["hardware"]["mixed_precision"] = False
        values["training"]["device"] = "cpu"
        return data_path, values

    def build_job(
        self,
        config_source: str | Path | Mapping[str, Any] | CoreConfig | ExperimentConfig,
        *,
        dataset: str | Path | None = None,
        resource_config: CloudResourceConfig | None = None,
        setup_commands: Sequence[str] | None = None,
        allow_dependency_install: bool = False,
        allowed_input_root: str | Path | None = None,
    ) -> CloudJob:
        """Validate and package a job without contacting the cloud provider."""

        if resource_config is not None and setup_commands is not None:
            raise CloudConfigurationError(
                "Provide setup commands either in resource_config or as an argument"
            )
        resource = resource_config or CloudResourceConfig(setup_commands=list(setup_commands or []))
        validate_dependency_setup(resource, allow_dependency_install)
        config = self._load_config(config_source, dataset)
        self._validate_config(config)
        input_dir = self._input_directory()
        data_path, values = self._resolve_dataset(
            config, config_source, input_dir, allowed_input_root
        )
        config_path = input_dir / "training_config.json"
        config_path.write_text(json.dumps(values, indent=2, default=str), encoding="utf-8")
        worker_path = Path(__file__).with_name("worker.py")
        command = shlex.join(["python3", _remote(_REMOTE_WORKER), _remote(_REMOTE_CONFIG)])
        return CloudJob(
            name=f"cloud-{config.name}",
            command=command,
            config=resource,
            files=(
                CloudFile(worker_path, _remote(_REMOTE_WORKER)),
                CloudFile(config_path, _remote(_REMOTE_CONFIG)),
                CloudFile(data_path, _remote(_REMOTE_DATASET.with_suffix(data_path.suffix))),
            ),
            artifacts=(CloudArtifact(_remote(_REMOTE_ROOT / "artifacts"), is_directory=True),),
        )

    def start(self, config_source: Any, **kwargs: Any) -> CloudJobStatus:
        """Build and submit a cloud job; local execution is never replaced implicitly."""

        return self.jobs.submit_job(self.build_job(config_source, **kwargs))


__all__ = ["CloudTrainingService"]
