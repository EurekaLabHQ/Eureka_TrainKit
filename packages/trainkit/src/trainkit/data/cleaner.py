"""DataCleaner: validation, configurable cleaning, and processed versions."""

import copy
import json
import shutil
import uuid
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from .errors import DataValidationError
from .formats import read_dataset as read_dataset_file
from .formats import write_dataset
from .hub import DataHub
from .models import (
    CleanedData,
    CleaningConfig,
    CleaningOperation,
    CleaningResult,
    DataFormat,
    DatasetData,
    DatasetMetadata,
    DatasetStats,
    NormalizeConfig,
    ProcessedDatasetMetadata,
    QualityIssue,
    QualityReport,
)


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")


def load_cleaning_config(path: str | Path) -> CleaningConfig:
    """Load and validate a cleaning configuration from YAML or JSON."""
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return CleaningConfig.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError, ValueError) as exc:
        raise DataValidationError(f"Invalid cleaning configuration {config_path}: {exc}") from exc


def _freeze(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _public(record: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if not key.startswith("_")}


def _is_missing(value: Any, tokens: set[str]) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().casefold() in tokens
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def _tokens(values: Iterable[str]) -> set[str]:
    return {value.strip().casefold() for value in values}


def _missing_issues(
    records: list[dict[str, Any]], columns: list[str] | None, tokens: set[str]
) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    for index, record in enumerate(records):
        fields = columns if columns is not None else list(_public(record))
        for field in fields:
            if _is_missing(record.get(field), tokens):
                issues.append(
                    QualityIssue(
                        code="missing_value",
                        message=f"Missing value in field {field!r}",
                        record_index=index,
                        field=field,
                    )
                )
    return issues


def _duplicate_keys(
    records: list[dict[str, Any]], columns: list[str] | None, format: DataFormat
) -> list[str]:
    keys: list[str] = []
    for record in records:
        if columns is not None:
            value: Any = [record.get(column) for column in columns]
        elif format == DataFormat.IMAGE_FOLDER:
            value = record.get("sha256") or record.get("path")
        else:
            value = _public(record)
        keys.append(_freeze(value))
    return keys


def _duplicate_issues(
    records: list[dict[str, Any]], columns: list[str] | None, format: DataFormat
) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    seen: dict[str, int] = {}
    for index, key in enumerate(_duplicate_keys(records, columns, format)):
        if key in seen:
            issues.append(
                QualityIssue(
                    code="duplicate_record",
                    message="Duplicate record; first occurrence retained",
                    record_index=index,
                    details={"first_index": seen[key]},
                )
            )
        else:
            seen[key] = index
    return issues


def _malformed_issues(records: list[dict[str, Any]]) -> list[QualityIssue]:
    return [
        QualityIssue(
            code="malformed_record",
            message=str(record.get("_error", "Malformed record")),
            record_index=index,
        )
        for index, record in enumerate(records)
        if record.get("_malformed")
    ]


def _stats(
    records: list[dict[str, Any]],
    files: Mapping[str, Path],
    format: DataFormat,
    *,
    size_bytes: int,
    file_count: int | None = None,
    tokens: set[str],
) -> DatasetStats:
    missing = _missing_issues(records, None, tokens)
    missing_by_field: dict[str, int] = {}
    for issue in missing:
        if issue.field is not None:
            missing_by_field[issue.field] = missing_by_field.get(issue.field, 0) + 1
    return DatasetStats(
        records=len(records),
        files=len(files) if file_count is None else file_count,
        size_bytes=size_bytes,
        missing_values=len(missing),
        missing_records=len({issue.record_index for issue in missing}),
        duplicate_records=len(_duplicate_issues(records, None, format)),
        malformed_records=sum(bool(record.get("_malformed")) for record in records),
        missing_by_field=missing_by_field,
    )


def _normalize_value(value: Any, config: CleaningConfig, field: str, tokens: set[str]) -> Any:
    if isinstance(value, dict):
        return {key: _normalize_value(item, config, field, tokens) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_value(item, config, field, tokens) for item in value]
    if not isinstance(value, str):
        return value
    normalized = value.strip() if config.normalize.strip_strings else value
    if config.normalize.collapse_whitespace:
        normalized = " ".join(normalized.split())
    if normalized.casefold() in tokens:
        return None
    if field in config.normalize.lowercase_columns:
        normalized = normalized.lower()
    return normalized


def _normalize_records(
    records: list[dict[str, Any]], config: CleaningConfig, format: DataFormat, tokens: set[str]
) -> list[dict[str, Any]]:
    normalized_records: list[dict[str, Any]] = []
    for record in records:
        normalized: dict[str, Any] = {}
        for key, value in record.items():
            if key.startswith("_") or (
                format == DataFormat.IMAGE_FOLDER and key in {"path", "sha256"}
            ):
                normalized[key] = value
            else:
                normalized[key] = _normalize_value(value, config, key, tokens)
        normalized_records.append(normalized)
    return normalized_records


class DataCleaner:
    """Validate and clean DataHub datasets without modifying raw inputs."""

    def __init__(self, hub: DataHub, *, null_tokens: Iterable[str] | None = None) -> None:
        self.hub = hub
        self._default_null_tokens = tuple(null_tokens) if null_tokens is not None else None

    def _config(
        self, config: CleaningConfig | Mapping[str, Any] | str | Path | None
    ) -> CleaningConfig:
        if config is None:
            return CleaningConfig()
        if isinstance(config, CleaningConfig):
            return config
        if isinstance(config, (str, Path)):
            return load_cleaning_config(config)
        if isinstance(config, Mapping):
            try:
                return CleaningConfig.model_validate(config)
            except ValidationError as exc:
                raise DataValidationError(f"Invalid cleaning configuration: {exc}") from exc
        raise TypeError("config must be CleaningConfig, a mapping, or a YAML/JSON path")

    def _tokens(self, config: CleaningConfig) -> set[str]:
        values = self._default_null_tokens or config.normalize.null_tokens
        return _tokens(values)

    def detect_missing(
        self,
        records: list[dict[str, Any]],
        *,
        columns: list[str] | None = None,
        null_tokens: Iterable[str] | None = None,
    ) -> list[QualityIssue]:
        tokens = _tokens(null_tokens or self._default_null_tokens or NormalizeConfig().null_tokens)
        return _missing_issues(records, columns, tokens)

    def detect_duplicates(
        self,
        records: list[dict[str, Any]],
        *,
        columns: list[str] | None = None,
        format: DataFormat | str = DataFormat.CSV,
    ) -> list[QualityIssue]:
        return _duplicate_issues(records, columns, DataFormat.parse(format))

    def detect_malformed(self, records: list[dict[str, Any]]) -> list[QualityIssue]:
        return _malformed_issues(records)

    def normalize_records(
        self,
        records: list[dict[str, Any]],
        config: CleaningConfig | Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        cleaned_config = self._config(config)
        return _normalize_records(
            copy.deepcopy(records), cleaned_config, DataFormat.CSV, self._tokens(cleaned_config)
        )

    def _clean_data(self, data: DatasetData, config: CleaningConfig) -> CleanedData:
        tokens = self._tokens(config)
        records = copy.deepcopy(data.records)
        files = dict(data.files)
        before = _stats(
            records,
            files,
            data.format,
            size_bytes=data.size_bytes,
            file_count=len(files)
            if data.format == DataFormat.IMAGE_FOLDER
            else (1 if data.size_bytes else 0),
            tokens=tokens,
        )
        issues = list(data.issues)
        issues.extend(_missing_issues(records, None, tokens))
        issues.extend(_duplicate_issues(records, None, data.format))
        if not any(issue.code == "malformed_record" for issue in issues):
            issues.extend(_malformed_issues(records))

        for operation in config.operations:
            if operation == CleaningOperation.NORMALIZE:
                records = _normalize_records(records, config, data.format, tokens)
            elif operation == CleaningOperation.DROP_MISSING:
                kept: list[dict[str, Any]] = []
                for index, record in enumerate(records):
                    fields = config.columns if config.columns is not None else list(_public(record))
                    if any(_is_missing(record.get(field), tokens) for field in fields):
                        issues.append(
                            QualityIssue(
                                code="dropped_missing",
                                message="Record dropped because a configured field is missing",
                                record_index=index,
                            )
                        )
                        if data.format == DataFormat.IMAGE_FOLDER:
                            files.pop(str(record.get("path")), None)
                    else:
                        kept.append(record)
                records = kept
            elif operation == CleaningOperation.DROP_DUPLICATES:
                keys = _duplicate_keys(records, config.duplicate_columns, data.format)
                seen: set[str] = set()
                kept = []
                for index, (record, key) in enumerate(zip(records, keys, strict=True)):
                    if key in seen:
                        issues.append(
                            QualityIssue(
                                code="dropped_duplicate",
                                message="Duplicate record dropped",
                                record_index=index,
                            )
                        )
                        if data.format == DataFormat.IMAGE_FOLDER:
                            files.pop(str(record.get("path")), None)
                    else:
                        seen.add(key)
                        kept.append(record)
                records = kept
            elif operation == CleaningOperation.DROP_MALFORMED:
                kept = []
                for index, record in enumerate(records):
                    if record.get("_malformed"):
                        issues.append(
                            QualityIssue(
                                code="dropped_malformed",
                                message=str(record.get("_error", "Malformed record dropped")),
                                record_index=index,
                            )
                        )
                        if data.format == DataFormat.IMAGE_FOLDER:
                            files.pop(str(record.get("path")), None)
                    else:
                        kept.append(record)
                records = kept
            elif operation == CleaningOperation.FILL_MISSING:
                for index, record in enumerate(records):
                    for field, value in config.fill_missing.items():
                        if _is_missing(record.get(field), tokens):
                            record[field] = copy.deepcopy(value)
                            issues.append(
                                QualityIssue(
                                    code="filled_missing",
                                    message=f"Missing value filled in field {field!r}",
                                    record_index=index,
                                    field=field,
                                )
                            )

        after = _stats(
            records,
            files,
            data.format,
            size_bytes=data.size_bytes,
            file_count=len(files)
            if data.format == DataFormat.IMAGE_FOLDER
            else (1 if data.size_bytes else 0),
            tokens=tokens,
        )
        return CleanedData(
            format=data.format,
            records=records,
            files=files,
            before=before,
            after=after,
            issues=issues,
            config=config,
        )

    def clean_records(
        self,
        records: list[dict[str, Any]],
        config: CleaningConfig | Mapping[str, Any] | None = None,
        *,
        format: DataFormat | str = DataFormat.CSV,
        files: Mapping[str, Path] | None = None,
        size_bytes: int = 0,
    ) -> CleanedData:
        """Clean records in memory without performing file I/O."""
        cleaned_config = self._config(config)
        data = DatasetData(
            format=DataFormat.parse(format),
            records=records,
            files=dict(files or {}),
            size_bytes=size_bytes,
        )
        return self._clean_data(data, cleaned_config)

    def validate_records(
        self,
        records: list[dict[str, Any]],
        config: CleaningConfig | Mapping[str, Any] | None = None,
        *,
        format: DataFormat | str = DataFormat.CSV,
    ) -> QualityReport:
        """Return projected before/after statistics without writing anything."""
        cleaned = self.clean_records(records, config, format=format)
        cleaned_config = cleaned.config
        return QualityReport(
            before=cleaned.before,
            after=cleaned.after,
            issues=cleaned.issues,
            operations=cleaned_config.operations,
            validation_only=True,
        )

    def clean_dataset(
        self,
        dataset: DatasetMetadata | str,
        config: CleaningConfig | Mapping[str, Any] | str | Path | None = None,
        *,
        validate_only: bool = False,
    ) -> CleaningResult:
        """Clean a DataHub dataset and optionally write a processed version."""
        metadata = self.hub.get_dataset(dataset) if isinstance(dataset, str) else dataset
        if not isinstance(metadata, DatasetMetadata):
            raise TypeError("dataset must be a DatasetMetadata instance or dataset ID")
        cleaned_config = self._config(config)
        data = self.hub.read_dataset(metadata)
        cleaned = self._clean_data(data, cleaned_config)
        report = QualityReport(
            before=cleaned.before,
            after=cleaned.after,
            issues=cleaned.issues,
            operations=cleaned_config.operations,
            validation_only=validate_only,
        )
        if validate_only:
            return CleaningResult(
                config=cleaned_config,
                quality_report=report,
                validation_only=True,
            )

        version_id = str(uuid.uuid4())
        version_root = Path(metadata.root) / "versions" / version_id
        version_root.mkdir(parents=True, exist_ok=False)
        try:
            processed_input = DatasetData(
                format=cleaned.format,
                records=cleaned.records,
                files=cleaned.files,
                metadata=data.metadata,
            )
            written = write_dataset(processed_input, version_root / "data")
            if cleaned.format == DataFormat.IMAGE_FOLDER and not cleaned.records:
                after = DatasetStats(
                    records=0,
                    files=0,
                    size_bytes=written.size_bytes,
                    missing_by_field={},
                )
            else:
                actual_path = (
                    written.directory
                    if cleaned.format == DataFormat.IMAGE_FOLDER
                    else written.directory / f"data.{cleaned.format.value}"
                )
                actual = read_dataset_file(actual_path, cleaned.format, self.hub.limits)
                after = _stats(
                    actual.records,
                    actual.files,
                    actual.format,
                    size_bytes=written.size_bytes,
                    file_count=written.file_count,
                    tokens=self._tokens(cleaned_config),
                )
            report.after = after
            processed = ProcessedDatasetMetadata(
                version_id=version_id,
                dataset_id=metadata.dataset_id,
                format=cleaned.format,
                root=str(version_root),
                created_at=datetime.now(timezone.utc),
                size_bytes=written.size_bytes,
                file_count=written.file_count,
                record_count=after.records,
                checksum=written.checksum,
                cleaning_config=cleaned_config,
                quality_report=report,
            )
            _write_json_exclusive(
                version_root / "cleaning_config.json", cleaned_config.model_dump(mode="json")
            )
            _write_json_exclusive(
                version_root / "quality_report.json", report.model_dump(mode="json")
            )
            _write_json_exclusive(version_root / "metadata.json", processed.model_dump(mode="json"))
        except Exception:
            shutil.rmtree(version_root, ignore_errors=True)
            raise
        return CleaningResult(
            config=cleaned_config,
            quality_report=report,
            version=processed,
            validation_only=False,
        )

    def validate_dataset(
        self,
        dataset: DatasetMetadata | str,
        config: CleaningConfig | Mapping[str, Any] | str | Path | None = None,
    ) -> QualityReport:
        """Validate a dataset and projected cleaning result without writes."""
        return self.clean_dataset(dataset, config, validate_only=True).quality_report

    # Concise aliases for CLI and API consumers.
    clean = clean_dataset
    quality_report = validate_dataset
