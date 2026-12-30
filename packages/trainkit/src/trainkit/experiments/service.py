"""Shared application service for local CLI and API workflows.

The service owns configuration normalization, local record preparation,
training/evaluation orchestration, checkpoint restoration, and model export.
Typer commands should call this service rather than implementing ML workflows.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml
from pydantic import ValidationError

from ..core.config import (
    ConfigLoader,
    CoreConfig,
    ExperimentConfig,
    ModelConfig,
    ProjectConfig,
)
from ..core.errors import AdapterError, ConfigError
from ..core.interfaces import (
    DatasetSplit,
    EvaluationResult,
    TrainingEvent,
    TrainingResult,
)
from ..data.builder import DatasetBuilder, DatasetBuildResult, SplitRatios
from ..data.errors import DataSafetyError, DataValidationError
from ..data.formats import format_from_extension, read_dataset, sha256_file
from ..data.hub import DataHub
from ..data.models import DataFormat, DataLimits, DatasetData
from ..evaluation import EvalLabBackend
from ..hardware import RuntimeHardwareAdapter
from ..models.pytorch import PyTorchModelAdapter
from ..models.sklearn import SklearnModelAdapter
from ..training import TrainingEngine
from ..training.checkpoints import (
    load_checkpoint,
    restore_sklearn_checkpoint,
    restore_torch_checkpoint,
)
from .manager import ExperimentManager
from .snapshots import load_snapshot, save_snapshot

EventListener = Callable[[TrainingEvent], None]
RunListener = Callable[[str, str], None]

_CLASSICAL = {"logistic_regression", "random_forest"}
_DEEP = {"mlp", "cnn"}
_REGRESSION_LOSSES = {"mse", "mae", "mean_squared_error", "mean_absolute_error", "l1"}


@dataclass(frozen=True)
class RunOutcome:
    """Result of a persisted training, resume, or evaluation run."""

    experiment_id: str
    run_id: str
    training: TrainingResult
    evaluation: EvaluationResult
    resumed_from: str | None = None

    @property
    def metrics(self) -> dict[str, Any]:
        return {**self.training.final_metrics, **self.evaluation.metrics}


@dataclass(frozen=True)
class _PreparedData:
    train_split: DatasetSplit
    evaluation_split: DatasetSplit
    encoder: _RecordEncoder
    dataset_id: int


def _label_key(value: Any) -> tuple[str, str]:
    return type(value).__name__, str(value)


def _unique_labels(values: Sequence[Any]) -> list[Any]:
    unique = list(dict.fromkeys(values))
    try:
        return sorted(unique)
    except TypeError:
        return sorted(unique, key=_label_key)


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


class _RecordEncoder:
    """Fit feature/label encoding on training records and reuse it later."""

    def __init__(
        self,
        *,
        target_column: str,
        feature_columns: Sequence[str],
        numeric_columns: Sequence[str],
        categorical_columns: Mapping[str, Sequence[Any]],
        classes: Sequence[Any],
    ) -> None:
        self.target_column = target_column
        self.feature_columns = list(feature_columns)
        self.numeric_columns = list(numeric_columns)
        self.categorical_columns = {key: list(value) for key, value in categorical_columns.items()}
        self.classes = list(classes)

    @classmethod
    def fit(
        cls,
        records: Sequence[Mapping[str, Any]],
        *,
        target_column: str,
        feature_columns: Sequence[str] | None,
    ) -> _RecordEncoder:
        if not records:
            raise DataValidationError("Cannot prepare an empty dataset")
        if target_column not in records[0]:
            raise DataValidationError(f"Target column not found: {target_column}")
        if feature_columns is None:
            feature_columns = [
                key for key in records[0] if key != target_column and not str(key).startswith("_")
            ]
        features = list(feature_columns)
        if not features:
            raise DataValidationError("No feature columns are available")
        numeric: list[str] = []
        categorical: dict[str, list[Any]] = {}
        for column in features:
            values = [record.get(column) for record in records]
            if any(_is_missing(value) for value in values):
                raise DataValidationError(f"Missing values are not supported in feature {column!r}")
            try:
                for value in values:
                    float(value)
            except (TypeError, ValueError):
                categorical[column] = _unique_labels(values)
            else:
                numeric.append(column)
        classes = _unique_labels([record[target_column] for record in records])
        if len(classes) < 2:
            raise DataValidationError("Classification training requires at least two classes")
        return cls(
            target_column=target_column,
            feature_columns=features,
            numeric_columns=numeric,
            categorical_columns=categorical,
            classes=classes,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> _RecordEncoder:
        return cls(
            target_column=str(payload["target_column"]),
            feature_columns=payload["feature_columns"],
            numeric_columns=payload.get("numeric_columns", []),
            categorical_columns=payload.get("categorical_columns", {}),
            classes=payload["classes"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_column": self.target_column,
            "feature_columns": self.feature_columns,
            "numeric_columns": self.numeric_columns,
            "categorical_columns": self.categorical_columns,
            "classes": self.classes,
        }

    def transform(
        self, records: Sequence[Mapping[str, Any]], *, encode_labels: bool
    ) -> tuple[list[list[float]], list[Any]]:
        features: list[list[float]] = []
        labels: list[Any] = []
        lookup = {value: index for index, value in enumerate(self.classes)}
        for record in records:
            if self.target_column not in record:
                raise DataValidationError(f"Target column not found: {self.target_column}")
            row: list[float] = []
            for column in self.feature_columns:
                value = record.get(column)
                if _is_missing(value):
                    raise DataValidationError(
                        f"Missing values are not supported in feature {column!r}"
                    )
                if column in self.numeric_columns:
                    try:
                        row.append(float(value))
                    except (TypeError, ValueError) as exc:
                        raise DataValidationError(f"Feature {column!r} must be numeric") from exc
                else:
                    categories = self.categorical_columns[column]
                    row.extend(float(value == category) for category in categories)
            features.append(row)
            label = record[self.target_column]
            if encode_labels:
                try:
                    labels.append(lookup[label])
                except (KeyError, TypeError) as exc:
                    raise DataValidationError(f"Unseen class in dataset: {label!r}") from exc
            else:
                labels.append(label)
        return features, labels

    def decode(self, predictions: Any) -> list[Any]:
        if hasattr(predictions, "detach"):
            predictions = predictions.detach().cpu().tolist()
        elif hasattr(predictions, "tolist"):
            predictions = predictions.tolist()
        decoded: list[Any] = []
        for prediction in predictions:
            if hasattr(prediction, "item"):
                prediction = prediction.item()
            try:
                decoded.append(self.classes[int(prediction)])
            except (ValueError, TypeError, IndexError) as exc:
                raise DataValidationError(
                    f"Model predicted an unknown encoded class: {prediction!r}"
                ) from exc
        return decoded


class _DecodingAdapter:
    """Present model predictions in the original label space to EvalLab."""

    def __init__(self, adapter: Any, encoder: _RecordEncoder) -> None:
        self.adapter = adapter
        self.encoder = encoder

    @property
    def name(self) -> str:
        return getattr(self.adapter, "name", "decoding-adapter")

    def predict(self, model: Any, data: Any) -> list[Any]:
        return self.encoder.decode(self.adapter.predict(model, data))


def _model_from_training(training: Any) -> ModelConfig:
    trainer = str(getattr(training, "trainer", "") or "").lower().replace("-", "_")
    hyperparameters = dict(getattr(training, "hyperparameters", {}) or {})
    requested = str(hyperparameters.get("model_type", "")).lower().replace("-", "_")
    value = requested or trainer
    if "random_forest" in value or value in {"rf", "randomforest"}:
        return ModelConfig(name="random_forest", framework="sklearn")
    if "logistic" in value:
        return ModelConfig(name="logistic_regression", framework="sklearn")
    if "cnn" in value or "convolutional" in value:
        return ModelConfig(name="cnn", framework="pytorch")
    if "mlp" in value or "neural_network" in value:
        return ModelConfig(name="mlp", framework="pytorch")
    return ModelConfig(name="logistic_regression", framework="sklearn")


def _core_from_experiment(experiment: ExperimentConfig) -> CoreConfig:
    project = experiment.project or ProjectConfig(
        name=experiment.name or "trainkit", root=Path.cwd()
    )
    model = experiment.model or _model_from_training(experiment.training)
    evaluation = experiment.evaluation
    legacy_evaluator = experiment.training.evaluator
    if legacy_evaluator and evaluation.evaluator is None and evaluation.metrics == ["accuracy"]:
        metrics = [item.strip() for item in legacy_evaluator.split(",") if item.strip()]
        evaluation = evaluation.model_copy(update={"metrics": metrics or ["accuracy"]})
    return CoreConfig(
        name=experiment.name,
        description=experiment.description,
        project=project,
        dataset=experiment.dataset,
        model=model,
        training=experiment.training,
        hardware=experiment.hardware,
        evaluation=evaluation,
        tags=experiment.tags,
    )


def _model_spec(config: CoreConfig) -> tuple[str, str]:
    value = str(config.model.name).strip().lower().replace("-", "_")
    for prefix in ("sklearn_", "pytorch_", "torch_"):
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    aliases = {
        "logistic": "logistic_regression",
        "randomforest": "random_forest",
        "rf": "random_forest",
        "neural_network": "mlp",
        "convolutional": "cnn",
    }
    model_type = aliases.get(value, value)
    framework = config.model.framework
    if framework is None:
        framework = "pytorch" if model_type in _DEEP else "sklearn"
    framework = str(framework).lower()
    if model_type not in _CLASSICAL | _DEEP:
        raise AdapterError(
            f"Unsupported model for the local CLI service: {config.model.name!r}",
            code="unsupported_model",
            stage="model_initialization",
        )
    if framework == "sklearn" and model_type not in _CLASSICAL:
        raise AdapterError(
            f"{model_type} requires the PyTorch framework",
            code="framework_mismatch",
            stage="model_initialization",
        )
    if framework == "pytorch" and model_type not in _DEEP:
        raise AdapterError(
            f"{model_type} requires the scikit-learn framework",
            code="framework_mismatch",
            stage="model_initialization",
        )
    if framework not in {"sklearn", "pytorch"}:
        raise AdapterError(
            f"Unsupported framework: {framework!r}",
            code="unsupported_framework",
            stage="model_initialization",
        )
    return model_type, framework


def _ensure_classification(config: CoreConfig) -> None:
    loss = str(config.training.hyperparameters.get("loss", "cross_entropy"))
    normalized = loss.strip().lower().replace("-", "_")
    if normalized in _REGRESSION_LOSSES:
        raise AdapterError(
            "The CLI evaluation service currently supports classification only; "
            "use the Python TrainingEngine API for regression",
            code="unsupported_task",
            stage="configuration",
        )


class TrainKitService:
    """Local application workflows shared by the official CLI and future APIs."""

    def __init__(self, workspace: str | Path, *, hub: DataHub | None = None) -> None:
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.manager = ExperimentManager(self.workspace)
        self.hub = hub or DataHub(self.workspace / "data_hub")

    @staticmethod
    def load_config(
        source: str | Path | Mapping[str, Any] | CoreConfig | ExperimentConfig,
    ) -> CoreConfig:
        if isinstance(source, CoreConfig):
            return source
        if isinstance(source, ExperimentConfig):
            return _core_from_experiment(source)
        if isinstance(source, Mapping):
            values = dict(source)
            project = dict(values.get("project") or {})
            project.setdefault("name", values.get("name") or "trainkit")
            values["project"] = project
            try:
                if values.get("model") is not None:
                    return CoreConfig.model_validate(values)
                experiment = ExperimentConfig.model_validate(values)
            except ValidationError as exc:
                raise ConfigError(
                    "Invalid experiment configuration mapping", errors=exc.errors()
                ) from exc
            return _core_from_experiment(experiment)
        path = Path(source)
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(
                f"Unable to load configuration {path}: {exc}", source=str(path)
            ) from exc
        if not isinstance(raw, Mapping):
            raise ConfigError("Configuration root must be a mapping", source=str(path))
        if raw.get("project") is not None and raw.get("model") is not None:
            return ConfigLoader().load_yaml(path)
        values = dict(raw)
        project = dict(values.get("project") or {})
        project.setdefault("name", values.get("name") or "trainkit")
        project.setdefault("root", str(path.parent.resolve()))
        values["project"] = project
        try:
            experiment = ExperimentConfig.model_validate(values)
        except ValidationError as exc:
            raise ConfigError(
                f"Invalid configuration in {path}",
                errors=exc.errors(),
                source=str(path),
            ) from exc
        return _core_from_experiment(experiment)

    @staticmethod
    def list_models() -> list[dict[str, str]]:
        return [
            {
                "name": "logistic_regression",
                "framework": "sklearn",
                "extra": "classic",
                "task": "classification",
            },
            {
                "name": "random_forest",
                "framework": "sklearn",
                "extra": "classic",
                "task": "classification",
            },
            {
                "name": "mlp",
                "framework": "pytorch",
                "extra": "dl",
                "task": "classification/regression",
            },
            {
                "name": "cnn",
                "framework": "pytorch",
                "extra": "dl",
                "task": "classification/regression",
            },
        ]

    def _resolve_source(self, config: CoreConfig) -> Path:
        source = Path(config.dataset.source)
        if source.is_absolute():
            return source
        root = config.project.root or Path.cwd()
        return Path(root) / source

    def _read_source(
        self, source: str | Path, format: str | None = None
    ) -> tuple[DatasetData, Path]:
        path = Path(source)
        selected = format or (
            format_from_extension(path).value if format_from_extension(path) else None
        )
        if selected is None:
            selected = DataFormat.parse(path.suffix.lstrip(".")).value
        data_format = DataFormat.parse(selected)
        data = read_dataset(path, data_format, DataLimits())
        malformed = [record for record in data.records if record.get("_malformed")]
        if malformed or data.errors:
            raise DataValidationError(
                "Dataset contains malformed records; clean or correct the source first",
                details={"malformed_records": len(malformed)},
            )
        return data, path

    def _config_records(
        self, config: CoreConfig
    ) -> tuple[list[Mapping[str, Any]], Path | None, str | None]:
        if config.dataset.source_type == "hf":
            raise AdapterError(
                "Hugging Face sources are not supported by the local CLI runner; "
                "import or provide a CSV/JSON dataset instead",
                code="unsupported_dataset_source",
                stage="data_preparation",
            )
        if config.dataset.source_type == "memory":
            options = config.dataset.options
            records = options.get("records", options.get("data"))
            if records is not None:
                if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
                    raise DataValidationError("dataset.options.records must be a sequence")
                return list(records), None, None
        path = self._resolve_source(config)
        if not path.is_file():
            raise DataValidationError(f"Data file does not exist: {path}")
        # Parse and hash the same bytes even if the source changes during import.
        with TemporaryDirectory(dir=self.workspace) as directory:
            staged = Path(directory) / path.name
            limit = DataLimits().max_file_size_bytes
            with path.open("rb") as stream, staged.open("xb") as output:
                while chunk := stream.read(1024 * 1024):
                    if output.tell() + len(chunk) > limit:
                        raise DataSafetyError(f"File exceeds the size limit: {path}")
                    output.write(chunk)
            data, _ = self._read_source(staged)
            return list(data.records), path, sha256_file(staged)

    @staticmethod
    def _target_column(config: CoreConfig, records: Sequence[Mapping[str, Any]]) -> str:
        target = config.dataset.target_column
        if not target:
            for candidate in ("target", "label", "y", "class"):
                if records and candidate in records[0]:
                    target = candidate
                    break
            else:
                raise DataValidationError(
                    "A target_column is required (or use a target/label/y/class column)"
                )
        # Inferred targets are only known once the records have been loaded.
        if target in (config.dataset.feature_columns or []):
            message = f"feature_columns must not include target_column {target!r}"
            raise ConfigError(
                message,
                errors=[
                    {"loc": ["dataset", "feature_columns"], "msg": message, "type": "value_error"}
                ],
            )
        return target

    def _split_records(
        self, config: CoreConfig, records: Sequence[Mapping[str, Any]]
    ) -> DatasetBuildResult:
        test_size = config.training.test_size
        ratios = {"train": 1.0 - test_size, "validation": 0.0, "test": test_size}
        builder = DatasetBuilder(
            ratios=ratios,
            random_state=config.training.random_state,
            persist_versions=False,
        )
        target = self._target_column(config, records)
        return builder.split(
            records,
            target_column=target,
            stratify=False,
            persist=False,
        )

    def _prepare_data(self, experiment_id: str, config: CoreConfig) -> _PreparedData:
        records, source_path, checksum = self._config_records(config)
        build = self._split_records(config, records)
        encoder = _RecordEncoder.fit(
            build.train,
            target_column=self._target_column(config, records),
            feature_columns=config.dataset.feature_columns,
        )
        dataset_id = save_snapshot(
            self.manager,
            experiment_id,
            config.dataset.name,
            build,
            encoder.to_dict(),
            source_path,
            checksum,
        )
        return self._encode(dataset_id, encoder, build.train, build.test, build.metadata)

    @staticmethod
    def _encode(
        dataset_id: int,
        encoder: _RecordEncoder,
        train: list[Any],
        test: list[Any],
        split: dict[str, Any],
    ) -> _PreparedData:
        train_x, train_y = encoder.transform(train, encode_labels=True)
        test_x, test_y = encoder.transform(test, encode_labels=True)
        eval_x, eval_y = encoder.transform(test, encode_labels=False)
        metadata = {"encoder": encoder.to_dict(), "split": split}
        train_split = DatasetSplit(
            train=(train_x, train_y), test=(test_x, test_y), metadata=metadata
        )
        evaluation_split = DatasetSplit(
            train=(train_x, train_y), test=(eval_x, eval_y), metadata=metadata
        )
        return _PreparedData(train_split, evaluation_split, encoder, dataset_id)

    @staticmethod
    def _saved_config(details: dict[str, Any]) -> CoreConfig:
        try:
            return CoreConfig.model_validate(
                details["config"], context={"restore_dataset_snapshot": True}
            )
        except ValidationError as exc:
            raise ConfigError(
                "Invalid saved experiment configuration", errors=exc.errors()
            ) from exc

    def _checkpoint_data(
        self, details: dict[str, Any], config: CoreConfig, checkpoint: dict[str, Any]
    ) -> _PreparedData:
        owner = next((r for r in details["runs"] if r["id"] == checkpoint["run_id"]), None)
        dataset = next(
            (d for d in details["datasets"] if owner and d["id"] == owner["dataset_id"]), None
        )
        if dataset is None:
            raise DataValidationError("Checkpoint has no unambiguous dataset version")
        metadata = dataset["metadata"]
        if "manifest_sha256" in metadata:
            manifest, splits = load_snapshot(self.manager, dataset)
            return self._encode(
                dataset["id"],
                _RecordEncoder.from_dict(manifest["encoder"]),
                splits["train"],
                splits["test"],
                manifest["split"],
            )

        # Legacy experiments saved a raw copy or inline records, the fitted
        # encoder and an ordered split checksum. Never reopen the source path.
        expected = metadata.get("split", {}).get("split_checksum")
        if not expected or not metadata.get("encoder"):
            raise DataValidationError("Missing legacy dataset checksum or encoder")
        artifact = dataset["artifact_path"]
        if artifact:
            path = self.manager.artifacts.artifact_path(details["id"], artifact)
            records = self._read_source(path)[0].records
        elif config.dataset.source_type == "memory":
            options = config.dataset.options
            records = options.get("records", options.get("data"))
        else:
            records = None
        if not records:
            raise DataValidationError("Missing legacy dataset copy or inline records")
        build = self._split_records(config, records)
        if build.version.split_checksum != expected:
            raise DataValidationError("Legacy dataset split checksum mismatch")
        return self._encode(
            dataset["id"],
            _RecordEncoder.from_dict(metadata["encoder"]),
            build.train,
            build.test,
            metadata["split"],
        )

    def _hardware(self, config: CoreConfig) -> Any:
        return RuntimeHardwareAdapter().resolve(config.hardware)

    def _adapter(self, config: CoreConfig) -> Any:
        model_type, framework = _model_spec(config)
        if framework == "sklearn":
            return SklearnModelAdapter(model_type)
        return PyTorchModelAdapter(model_type)

    def _evaluate(
        self,
        config: CoreConfig,
        adapter: Any,
        result: TrainingResult,
        prepared: _PreparedData,
        *,
        metrics: Sequence[str] | None = None,
    ) -> EvaluationResult:
        evaluation_config = config.evaluation
        if metrics is not None:
            evaluation_config = evaluation_config.model_copy(update={"metrics": list(metrics)})
        decoding_adapter = _DecodingAdapter(adapter, prepared.encoder)
        return EvalLabBackend().evaluate(
            decoding_adapter, result, prepared.evaluation_split, evaluation_config
        )

    def _checkpoint_path(
        self, experiment_id: str, name: str | None = None, *, run_id: str | None = None
    ) -> tuple[dict[str, Any], Path]:
        checkpoints = self.manager.get_checkpoints(experiment_id)
        if run_id is not None:
            checkpoints = [item for item in checkpoints if item["run_id"] == run_id]
        if name is not None:
            checkpoints = [
                item for item in checkpoints if item["name"] == name or item["path"] == name
            ]
        if not checkpoints:
            suffix = f" named {name!r}" if name else ""
            raise KeyError(f"No checkpoint found for experiment {experiment_id}{suffix}")
        selected = max(checkpoints, key=lambda item: (item["created_at"], item.get("id", 0)))
        # Only the local workspace owner is trusted to write these artifacts.
        root = self.manager.artifacts.root.resolve() / experiment_id / "checkpoints"
        relative = Path(selected["path"])
        if relative.anchor or ".." in relative.parts or ":" in str(relative):
            raise ValueError("Expected a relative local checkpoint path")
        path = self.manager.artifacts.artifact_path(experiment_id, str(relative)).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Checkpoint must be inside the experiment's checkpoints directory")
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint artifact does not exist: {path}")
        return selected, path

    def start(
        self,
        config_source: str | Path | CoreConfig | ExperimentConfig,
        *,
        event_listener: EventListener | None = None,
        run_listener: RunListener | None = None,
    ) -> RunOutcome:
        config = self.load_config(config_source)
        _model_spec(config)
        _ensure_classification(config)
        experiment_id = str(self.manager.create(config))
        run_id = self.manager.start_run(experiment_id)
        if run_listener is not None:
            run_listener(experiment_id, run_id)
        try:
            prepared = self._prepare_data(experiment_id, config)
            self.manager.metadata.bind_run_inputs(run_id, prepared.dataset_id)
            hardware = self._hardware(config)
            adapter = self._adapter(config)
            checkpoint_dir = self.manager.artifacts.artifact_path(
                experiment_id, f"checkpoints/run-{run_id}"
            )
            engine = TrainingEngine(
                config=config,
                model=adapter,
                device=hardware.device,
                checkpoint_dir=checkpoint_dir,
                log_file=checkpoint_dir / "training_log.jsonl",
                listeners=[event_listener] if event_listener is not None else [],
            )
            training = engine.train(prepared.train_split)
            self.manager.record_training_result(experiment_id, training, run_id=run_id)
            evaluation = self._evaluate(config, adapter, training, prepared)
            self.manager.record_evaluation(experiment_id, evaluation, run_id=run_id)
            self.manager.finish_run(run_id, experiment_id, "completed")
            return RunOutcome(experiment_id, run_id, training, evaluation)
        except Exception as exc:
            self.manager.finish_run(run_id, experiment_id, "failed", error=str(exc))
            raise

    def _restore_for_evaluation(
        self, config: CoreConfig, payload: dict[str, Any]
    ) -> tuple[Any, Any, dict[str, Any]]:
        model_type, framework = _model_spec(config)
        if framework == "sklearn":
            adapter = SklearnModelAdapter(model_type)
            return adapter, restore_sklearn_checkpoint(payload, trusted=True), payload
        adapter = PyTorchModelAdapter(model_type)
        params = dict(
            payload.get("model_params") or payload.get("config", {}).get("model_params", {})
        )
        model_config = ModelConfig(name=model_type, framework="pytorch", hyperparameters=params)
        model = adapter.initialize(
            model_config,
            input_dim=payload.get("input_dim"),
            num_classes=payload.get("num_classes"),
            in_channels=payload.get("in_channels"),
        )
        restore_torch_checkpoint(payload, model)
        return adapter, model, payload

    def resume(
        self,
        experiment_id: str,
        *,
        checkpoint_name: str | None = None,
        checkpoint_run_id: str | None = None,
        event_listener: EventListener | None = None,
    ) -> RunOutcome:
        details = self.manager.history(experiment_id)
        config = self._saved_config(details)
        selected, checkpoint = self._checkpoint_path(
            experiment_id, checkpoint_name, run_id=checkpoint_run_id
        )
        prepared = self._checkpoint_data(details, config, selected)
        payload = load_checkpoint(checkpoint, trusted=True)
        _model_spec(config)
        _ensure_classification(config)
        framework = payload.get("framework") or _model_spec(config)[1]
        run_id = self.manager.start_run(experiment_id)
        try:
            self.manager.metadata.bind_run_inputs(run_id, prepared.dataset_id, selected["id"])
            hardware = self._hardware(config)
            if framework == "sklearn":
                adapter, model, _ = self._restore_for_evaluation(config, payload)
                training = TrainingResult(
                    model=model,
                    metadata={
                        "resumed_from": str(checkpoint),
                        "resume_mode": "restored_native_estimator_evaluation_only",
                    },
                    checkpoints=[str(checkpoint)],
                )
            else:
                adapter = self._adapter(config)
                checkpoint_dir = self.manager.artifacts.artifact_path(
                    experiment_id, f"checkpoints/run-{run_id}"
                )
                engine = TrainingEngine(
                    config=config,
                    model=adapter,
                    device=hardware.device,
                    checkpoint_dir=checkpoint_dir,
                    log_file=checkpoint_dir / "training_log.jsonl",
                    listeners=[event_listener] if event_listener is not None else [],
                )
                training = engine.train(prepared.train_split, resume_payload=payload)
                self.manager.record_training_result(experiment_id, training, run_id=run_id)
            evaluation = self._evaluate(config, adapter, training, prepared)
            self.manager.record_evaluation(experiment_id, evaluation, run_id=run_id)
            self.manager.finish_run(run_id, experiment_id, "completed")
            return RunOutcome(
                experiment_id, run_id, training, evaluation, resumed_from=str(checkpoint)
            )
        except Exception as exc:
            self.manager.finish_run(run_id, experiment_id, "failed", error=str(exc))
            raise

    def evaluate(
        self,
        experiment_id: str,
        *,
        checkpoint_name: str | None = None,
        checkpoint_run_id: str | None = None,
        metrics: Sequence[str] | None = None,
    ) -> RunOutcome:
        details = self.manager.history(experiment_id)
        config = self._saved_config(details)
        _ensure_classification(config)
        selected, checkpoint = self._checkpoint_path(
            experiment_id, checkpoint_name, run_id=checkpoint_run_id
        )
        prepared = self._checkpoint_data(details, config, selected)
        run_id = self.manager.start_run(experiment_id)
        try:
            self.manager.metadata.bind_run_inputs(run_id, prepared.dataset_id, selected["id"])
            payload = load_checkpoint(checkpoint, trusted=True)
            adapter, model, _ = self._restore_for_evaluation(config, payload)
            training = TrainingResult(
                model=model,
                metadata={"evaluation_only": True, "checkpoint": str(checkpoint)},
                checkpoints=[str(checkpoint)],
            )
            evaluation = self._evaluate(config, adapter, training, prepared, metrics=metrics)
            self.manager.record_evaluation(experiment_id, evaluation, run_id=run_id)
            self.manager.finish_run(run_id, experiment_id, "completed")
            return RunOutcome(
                experiment_id, run_id, training, evaluation, resumed_from=str(checkpoint)
            )
        except Exception as exc:
            self.manager.finish_run(run_id, experiment_id, "failed", error=str(exc))
            raise

    def export_model(
        self,
        experiment_id: str,
        output: str | Path | None = None,
        *,
        checkpoint_name: str | None = None,
    ) -> dict[str, str]:
        self.manager.history(experiment_id)
        selected, source = self._checkpoint_path(experiment_id, checkpoint_name)
        if output is None:
            destination = self.workspace / "exports" / experiment_id / source.name
        else:
            destination = Path(output)
            if destination.exists() and destination.is_dir():
                destination = destination / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        return {
            "experiment_id": experiment_id,
            "checkpoint": selected["name"],
            "source": str(source),
            "output": str(destination),
        }

    @staticmethod
    def list_llm_models() -> list[dict[str, str]]:
        """List optional LLM backends without exposing them to classification runners."""
        return [
            {
                "name": "lora",
                "framework": "transformers",
                "extra": "llm",
                "task": "supervised_fine_tuning",
            }
        ]

    def validate_llm_config(self, config_source: Any) -> dict[str, Any]:
        """Validate an SFT config without loading a model or accessing the Hub."""
        config, _ = self._load_llm_config(config_source)
        return {
            "valid": True,
            "experiment_name": config.experiment_name,
            "model": config.model.source,
            "dataset_source_type": config.dataset.source_type,
            "device": config.hardware.device,
            "output_dir": str(config.output_dir),
            "allow_download": config.allow_download,
        }

    @staticmethod
    def _resolve_llm_paths(config: Any, base_dir: Path) -> Any:
        """Resolve local SFT paths relative to the configuration file."""
        from pathlib import Path as _Path

        def resolve(value: str | _Path | None) -> str | None:
            if value is None:
                return None
            path = _Path(value)
            return str(path if path.is_absolute() else base_dir / path)

        def resolve_model_source(value: str) -> str:
            path = _Path(value)
            if path.is_absolute():
                return str(path)
            candidate = base_dir / path
            if candidate.exists() or value.startswith((".", "~")):
                return str(candidate)
            return value

        dataset_source = config.dataset.source
        if dataset_source is not None and config.dataset.source_type != "hf":
            dataset_source = resolve(dataset_source)
        tokenizer_path = config.tokenizer.name_or_path
        if tokenizer_path is not None:
            tokenizer_path = resolve_model_source(tokenizer_path)
        checkpoint_directory = config.checkpoint.directory
        if checkpoint_directory is not None:
            checkpoint_directory = resolve(checkpoint_directory)
        updated = config.model_copy(
            update={
                "model": config.model.model_copy(
                    update={"source": resolve_model_source(config.model.source)}
                ),
                "dataset": config.dataset.model_copy(update={"source": dataset_source}),
                "tokenizer": config.tokenizer.model_copy(update={"name_or_path": tokenizer_path}),
                "checkpoint": config.checkpoint.model_copy(
                    update={"directory": checkpoint_directory}
                ),
                "output_dir": resolve(config.output_dir),
            }
        )
        # model_copy does not run validators; rebuild so Path fields remain typed.
        return type(config).model_validate(updated.model_dump())

    def _load_llm_config(self, source: Any) -> tuple[Any, Path]:
        from ..llm.config import load_llm_config

        if isinstance(source, Mapping) and not isinstance(source, dict):
            source = dict(source)
        config = load_llm_config(source)
        base_dir = (
            Path(source).parent.resolve() if isinstance(source, (str, Path)) else self.workspace
        )
        return self._resolve_llm_paths(config, base_dir), base_dir

    @staticmethod
    def _llm_experiment_config(config: Any, base_dir: Path) -> ExperimentConfig:
        """Create a persisted core-config view without weakening classification validation."""
        from ..core.config import (
            DatasetConfig,
            EvaluationConfig,
        )
        from ..core.config import (
            HardwareConfig as CoreHardwareConfig,
        )
        from ..core.config import (
            TrainingConfig as CoreTrainingConfig,
        )
        from ..llm.config import config_for_storage

        dataset = config.dataset
        if dataset.records is not None:
            dataset_config = DatasetConfig(
                name="llm-dataset",
                source_type="memory",
                source="memory",
                options={
                    "record_count": len(dataset.records),
                    "records_artifact": "datasets/llm-dataset",
                },
            )
        elif dataset.source_type == "hf":
            dataset_config = DatasetConfig(
                name="llm-dataset",
                source_type="hf",
                source=dataset.source or "",
                options={
                    "split": dataset.split,
                    "name": dataset.name,
                    "revision": dataset.revision,
                },
            )
        else:
            suffix = Path(dataset.source or "").suffix.lower()
            dataset_config = DatasetConfig(
                name="llm-dataset",
                source_type="csv" if suffix == ".csv" else "json",
                source=dataset.source or "",
                options={"formatting": config.formatting.model_dump(mode="json")},
            )
        return ExperimentConfig(
            name=config.experiment_name,
            description="Hugging Face LoRA supervised fine-tuning",
            project=ProjectConfig(name=config.experiment_name, root=base_dir),
            dataset=dataset_config,
            model=ModelConfig(
                name="lora",
                framework="transformers",
                hyperparameters={"llm": config_for_storage(config)},
            ),
            training=CoreTrainingConfig(
                trainer="huggingface_lora_sft",
                epochs=max(1, math.ceil(config.training.epochs)),
                batch_size=config.training.batch_size,
                learning_rate=config.training.learning_rate,
                test_size=config.training.validation_size or 0.2,
                random_state=config.training.seed,
                device=config.hardware.device,
                hyperparameters={"backend": "huggingface_lora_sft"},
            ),
            hardware=CoreHardwareConfig(
                device=config.hardware.device,
                required=config.hardware.required,
                mixed_precision=config.training.fp16 or config.training.bf16,
                options={
                    "estimated_training_memory_bytes": config.hardware.estimated_training_memory_bytes,
                    "allow_unverified_memory": config.hardware.allow_unverified_memory,
                },
            ),
            evaluation=EvaluationConfig(metrics=["loss"]),
            tags=["llm", "lora", "sft"],
        )

    def _associate_llm_dataset(self, experiment_id: str, config: Any) -> None:
        """Record read-only dataset provenance and a reproducible version identifier."""
        import hashlib
        import json

        dataset = config.dataset
        if dataset.records is not None:
            payload = json.dumps(dataset.records, ensure_ascii=False, default=str, sort_keys=True)
            version = "llm-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
            relative = Path("datasets/llm-dataset") / f"{version}.json"
            destination = self.manager.artifacts.artifact_path(experiment_id, relative.as_posix())
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(payload, encoding="utf-8")
            self.manager.associate_dataset(
                experiment_id,
                "llm-dataset",
                version,
                artifact_path=relative.as_posix(),
                metadata={"records": len(dataset.records), "source_type": "memory"},
            )
            return
        if dataset.source_type == "hf":
            identity = f"{dataset.source}:{dataset.name}:{dataset.split}:{dataset.revision}"
            version = "hf-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
            self.manager.associate_dataset(
                experiment_id,
                "llm-dataset",
                version,
                metadata={"source_type": "hf", "source": dataset.source, "split": dataset.split},
            )
            return
        source = Path(dataset.source or "")
        digest = hashlib.sha256()
        if source.is_file():
            with source.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        version = "local-" + (digest.hexdigest()[:12] or "unknown")
        self.manager.associate_dataset(
            experiment_id,
            "llm-dataset",
            version,
            source_path=source if source.is_file() else None,
            metadata={"source_type": "local", "source": str(source)},
        )

    def start_llm(
        self,
        config_source: Any,
        *,
        event_listener: EventListener | None = None,
        run_listener: RunListener | None = None,
        runtime: Any | None = None,
        hardware_checker: Any | None = None,
    ) -> RunOutcome:
        """Train and persist an optional Hugging Face LoRA SFT experiment."""
        from ..llm.trainer import LLMFineTuningEngine

        config, base_dir = self._load_llm_config(config_source)
        experiment_config = self._llm_experiment_config(config, base_dir)
        experiment_id = str(self.manager.create(experiment_config))
        run_id = self.manager.start_run(experiment_id)
        if run_listener is not None:
            run_listener(experiment_id, run_id)
        try:
            self._associate_llm_dataset(experiment_id, config)
            log_dir = self.manager.artifacts.artifact_path(experiment_id, f"llm/run-{run_id}")
            engine = LLMFineTuningEngine(
                config,
                runtime=runtime,
                hardware_checker=hardware_checker,
                listeners=[event_listener] if event_listener is not None else [],
                log_file=log_dir / "training_log.jsonl",
            )
            training = engine.train()
            evaluation = EvaluationResult(
                metrics={},
                details={
                    "task": "supervised_fine_tuning",
                    "adapter_dir": training.metadata.get("adapter_dir"),
                    "note": "SFT uses training loss; classification metrics are not applicable.",
                },
            )
            self.manager.record_training_result(experiment_id, training, run_id=run_id)
            self.manager.record_evaluation(experiment_id, evaluation, run_id=run_id)
            self.manager.finish_run(run_id, experiment_id, "completed")
            return RunOutcome(experiment_id, run_id, training, evaluation)
        except Exception as exc:
            self.manager.finish_run(run_id, experiment_id, "failed", error=str(exc))
            raise

    def export_llm_adapter(
        self,
        experiment_id: str,
        output: str | Path | None = None,
    ) -> dict[str, str]:
        """Export a persisted PEFT adapter directory without merging base weights."""
        from ..llm.trainer import export_adapter_directory

        details = self.manager.history(experiment_id)
        payload = details.get("config", {}).get("model", {}).get("hyperparameters", {}).get("llm")
        if not isinstance(payload, dict):
            raise KeyError(f"Experiment is not an LLM fine-tuning experiment: {experiment_id}")
        base_model = str(payload.get("model", {}).get("source", ""))
        candidates = [
            item
            for item in self.manager.get_checkpoints(experiment_id)
            if item.get("metadata", {}).get("export_format") == "peft_lora_adapter"
        ]
        if not candidates:
            raise KeyError(f"No LLM adapter checkpoint found for experiment {experiment_id}")
        selected = candidates[-1]
        source = Path(selected["path"])
        if not source.is_absolute():
            source = self.manager.artifacts.artifact_path(experiment_id, source)
        if not source.is_dir():
            raise FileNotFoundError(f"LLM adapter artifact does not exist: {source}")
        destination = (
            Path(output)
            if output is not None
            else self.workspace / "exports" / experiment_id / "adapter"
        )
        export_adapter_directory(
            source,
            destination,
            metadata={"experiment_id": experiment_id, "base_model": base_model},
        )
        return {
            "experiment_id": experiment_id,
            "checkpoint": selected["name"],
            "source": str(source),
            "output": str(destination),
        }

    def build_dataset(
        self,
        *,
        dataset_id: str | None = None,
        source: str | Path | None = None,
        config: str | Path | CoreConfig | ExperimentConfig | None = None,
        format: str | None = None,
        ratios: SplitRatios | Mapping[str, float] | Sequence[float] | None = None,
        random_state: int | None = 42,
        stratify_column: str | None = None,
        group_column: str | None = None,
        prevent_leakage: bool = False,
    ) -> DatasetBuildResult:
        loaded = self.load_config(config) if config is not None else None
        if loaded is not None:
            if source is None and loaded.dataset.source_type not in {"memory", "hf"}:
                source = self._resolve_source(loaded)
            ratios = ratios or {
                "train": 1.0 - loaded.training.test_size,
                "validation": 0.0,
                "test": loaded.training.test_size,
            }
            stratify_column = stratify_column or loaded.dataset.target_column
        if dataset_id is None and source is None and loaded is None:
            datasets = self.hub.list_datasets()
            if not datasets:
                raise DataValidationError(
                    "No dataset selected; provide DATASET_ID, --source, or import a dataset first"
                )
            dataset_id = datasets[-1].dataset_id
        selected_ratios = ratios or SplitRatios()
        builder = DatasetBuilder(
            hub=self.hub,
            version_root=self.workspace / "dataset_versions",
            ratios=selected_ratios,
            random_state=random_state,
            stratify_column=stratify_column,
            group_column=group_column,
        )
        if dataset_id is not None and source is None and loaded is None:
            return builder.build_from_hub(
                dataset_id,
                stratify=bool(stratify_column),
                group_column=group_column,
                prevent_leakage=prevent_leakage,
            )
        if source is None:
            if loaded is None:
                raise DataValidationError("A dataset ID or source is required")
            records, _, _ = self._config_records(loaded)
            data = DatasetData(format=DataFormat.JSON, records=list(records))
        else:
            data, _ = self._read_source(source, format)
        return builder.split(
            data,
            dataset_id=dataset_id,
            target_column=stratify_column,
            stratify=bool(stratify_column),
            group_column=group_column,
            prevent_leakage=prevent_leakage,
        )


__all__ = ["RunOutcome", "TrainKitService"]
