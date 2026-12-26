"""DataHub: immutable local dataset import, validation, inspection, and metadata."""

import json
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .archive import is_archive, safe_extract_archive
from .errors import DataSafetyError, DataValidationError
from .formats import (
    detect_format,
    infer_schema,
    label_counts,
    resolve_data_path,
    sha256_tree,
)
from .formats import read_dataset as read_dataset_file
from .models import (
    DataFormat,
    DataLimits,
    DatasetInspection,
    DatasetMetadata,
    ProcessedDatasetMetadata,
    QualityIssue,
    ValidationReport,
)


@dataclass(frozen=True)
class _ResolvedSource:
    path: Path
    format: DataFormat


@dataclass(frozen=True)
class _CopiedSource:
    original_path: Path
    raw_path: Path
    format: DataFormat


def _directory_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise DataSafetyError(f"Symbolic links are not supported: {path}")
        if path.is_file():
            files.append(path)
    return sorted(files, key=lambda item: item.as_posix())


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")


def _copy_file_exclusive(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_file, target.open("xb") as output_file:
        shutil.copyfileobj(input_file, output_file)


class DataHub:
    """Local dataset registry with immutable raw copies and resource limits."""

    def __init__(
        self,
        root: str | Path,
        *,
        limits: DataLimits | None = None,
        max_file_size_bytes: int | None = None,
        max_archive_size_bytes: int | None = None,
        max_extracted_bytes: int | None = None,
        max_files: int | None = None,
        max_records: int | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        values = limits.model_dump() if limits is not None else {}
        overrides = {
            "max_file_size_bytes": max_file_size_bytes,
            "max_archive_size_bytes": max_archive_size_bytes,
            "max_extracted_bytes": max_extracted_bytes,
            "max_files": max_files,
            "max_records": max_records,
        }
        values.update({key: value for key, value in overrides.items() if value is not None})
        self.limits = DataLimits.model_validate(values)

    def _source_path(self, source: str | Path) -> Path:
        path = Path(source).expanduser().resolve()
        if not path.exists():
            raise DataValidationError(f"Data source does not exist: {path}")
        if path.is_dir() and self.root.is_relative_to(path):
            raise DataSafetyError("The DataHub root cannot be inside the source directory")
        return path

    def _check_directory_limits(self, root: Path) -> None:
        files = _directory_files(root)
        if len(files) > self.limits.max_files:
            raise DataSafetyError(
                f"Directory exceeds the file-count limit: {self.limits.max_files}"
            )
        total = 0
        for file in files:
            size = file.stat().st_size
            if size > self.limits.max_file_size_bytes:
                raise DataSafetyError(
                    f"File exceeds the size limit: {file} ({size} bytes)",
                    details={"path": str(file), "limit_bytes": self.limits.max_file_size_bytes},
                )
            total += size
        if total > self.limits.max_extracted_bytes:
            raise DataSafetyError(
                f"Directory exceeds the extracted-size limit: {self.limits.max_extracted_bytes}"
            )

    def _resolve(
        self, source: Path, explicit_format: str | DataFormat | None, work: Path
    ) -> _ResolvedSource:
        if is_archive(source):
            if not source.is_file():
                raise DataValidationError(f"Archive is not a file: {source}")
            extracted = work / "extracted"
            safe_extract_archive(source, extracted, self.limits)
            format = detect_format(extracted, explicit_format)
            return _ResolvedSource(resolve_data_path(extracted, format), format)
        if source.is_dir():
            self._check_directory_limits(source)
            format = detect_format(source, explicit_format)
            return _ResolvedSource(resolve_data_path(source, format), format)
        if source.is_file():
            format = detect_format(source, explicit_format)
            data_path = resolve_data_path(source, format)
            if data_path.stat().st_size > self.limits.max_file_size_bytes:
                raise DataSafetyError(
                    f"File exceeds the size limit: {data_path}",
                    details={
                        "path": str(data_path),
                        "limit_bytes": self.limits.max_file_size_bytes,
                    },
                )
            return _ResolvedSource(data_path, format)
        raise DataValidationError(f"Unsupported data source: {source}")

    @staticmethod
    def _report(data: Any) -> ValidationReport:
        return ValidationReport(
            format=data.format,
            valid=not data.errors,
            errors=data.errors,
            warnings=data.issues,
            file_count=len(data.files) if data.format == DataFormat.IMAGE_FOLDER else 1,
            record_count=len(data.records),
            size_bytes=data.size_bytes,
        )

    @staticmethod
    def _inspection(data: Any) -> DatasetInspection:
        fields, field_types = infer_schema(data.records, data.metadata.get("fields"))
        report = DataHub._report(data)
        return DatasetInspection(
            **report.model_dump(),
            fields=fields,
            field_types=field_types,
            labels=label_counts(data.records) if data.format == DataFormat.IMAGE_FOLDER else {},
            preview=[
                {key: value for key, value in record.items() if not key.startswith("_")}
                for record in data.records[:5]
            ],
        )

    def validate_source(
        self, source: str | Path, *, format: str | DataFormat | None = None
    ) -> ValidationReport:
        """Validate without creating a dataset or modifying the source."""
        try:
            source_path = self._source_path(source)
            with tempfile.TemporaryDirectory(prefix="trainkit-validate-") as temp:
                resolved = self._resolve(source_path, format, Path(temp))
                data = read_dataset_file(resolved.path, resolved.format, self.limits)
            return self._report(data)
        except (DataValidationError, DataSafetyError, OSError, ValueError) as exc:
            code = getattr(exc, "code", "data_validation")
            return ValidationReport(
                valid=False,
                errors=[QualityIssue(code=code, message=str(exc))],
            )

    def inspect_source(
        self, source: str | Path, *, format: str | DataFormat | None = None
    ) -> DatasetInspection:
        """Inspect structure without creating a dataset or modifying the source."""
        source_path = self._source_path(source)
        with tempfile.TemporaryDirectory(prefix="trainkit-inspect-") as temp:
            resolved = self._resolve(source_path, format, Path(temp))
            data = read_dataset_file(resolved.path, resolved.format, self.limits)
        return self._inspection(data)

    def _copy_directory_contents(self, source: Path, target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)
        files = _directory_files(source)
        if len(files) > self.limits.max_files:
            raise DataSafetyError("Source directory exceeds the file-count limit")
        total = 0
        for file in files:
            size = file.stat().st_size
            if size > self.limits.max_file_size_bytes:
                raise DataSafetyError(f"File exceeds the size limit: {file}")
            total += size
            if total > self.limits.max_extracted_bytes:
                raise DataSafetyError("Source directory exceeds the extracted-size limit")
            relative = file.relative_to(source)
            _copy_file_exclusive(file, target / relative)

    def _copy_source(
        self, source: Path, dataset_root: Path, format: str | DataFormat | None
    ) -> _CopiedSource:
        original = dataset_root / "original"
        original.mkdir(exist_ok=False)
        if is_archive(source):
            archive_copy = original / source.name
            _copy_file_exclusive(source, archive_copy)
            extracted = original / "extracted"
            safe_extract_archive(source, extracted, self.limits)
            copied_format = detect_format(extracted, format)
            return _CopiedSource(
                original_path=archive_copy,
                raw_path=resolve_data_path(extracted, copied_format),
                format=copied_format,
            )
        if source.is_file():
            copied = original / source.name
            _copy_file_exclusive(source, copied)
            copied_format = detect_format(copied, format)
            return _CopiedSource(copied, resolve_data_path(copied, copied_format), copied_format)
        if source.is_dir():
            self._copy_directory_contents(source, original)
            copied_format = detect_format(original, format)
            return _CopiedSource(
                original_path=original,
                raw_path=resolve_data_path(original, copied_format),
                format=copied_format,
            )
        raise DataValidationError(f"Unsupported data source: {source}")

    def import_dataset(
        self,
        source: str | Path,
        *,
        name: str | None = None,
        format: str | DataFormat | None = None,
    ) -> DatasetMetadata:
        """Validate and import a dataset into a new immutable dataset directory."""
        source_path = self._source_path(source)
        with tempfile.TemporaryDirectory(prefix="trainkit-import-") as temp:
            resolved = self._resolve(source_path, format, Path(temp))
            initial_data = read_dataset_file(resolved.path, resolved.format, self.limits)
            initial_report = self._report(initial_data)
            if not initial_report.valid:
                raise DataValidationError(
                    "Dataset validation failed",
                    details={"errors": [issue.model_dump() for issue in initial_report.errors]},
                )

        self.root.mkdir(parents=True, exist_ok=True)
        dataset_id = str(uuid.uuid4())
        dataset_root = self.root / dataset_id
        dataset_root.mkdir(exist_ok=False)
        try:
            copied = self._copy_source(source_path, dataset_root, format)
            final_data = read_dataset_file(copied.raw_path, copied.format, self.limits)
            report = self._report(final_data)
            if not report.valid:
                raise DataValidationError("Copied dataset failed validation")
            fields, field_types = infer_schema(
                final_data.records, final_data.metadata.get("fields")
            )
            metadata = DatasetMetadata(
                dataset_id=dataset_id,
                name=name or source_path.stem or dataset_id,
                format=copied.format,
                source_path=str(source_path),
                root=str(dataset_root),
                original_path=str(copied.original_path),
                raw_path=str(copied.raw_path),
                created_at=datetime.now(timezone.utc),
                size_bytes=final_data.size_bytes,
                file_count=report.file_count,
                record_count=len(final_data.records),
                checksum=sha256_tree(copied.raw_path),
                fields=fields,
                field_types=field_types,
                labels=label_counts(final_data.records)
                if copied.format == DataFormat.IMAGE_FOLDER
                else {},
                validation=report,
            )
            _write_json_exclusive(dataset_root / "metadata.json", metadata.model_dump(mode="json"))
        except Exception:
            shutil.rmtree(dataset_root, ignore_errors=True)
            raise
        return self.get_dataset(dataset_id)

    def get_dataset(self, dataset_id: str) -> DatasetMetadata:
        root = self.root / str(dataset_id)
        metadata_path = root / "metadata.json"
        if not metadata_path.is_file():
            raise KeyError(f"Dataset not found: {dataset_id}")
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata = DatasetMetadata.model_validate(payload)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise DataValidationError(f"Invalid dataset metadata: {metadata_path}") from exc
        versions_root = root / "versions"
        if versions_root.is_dir():
            metadata.versions = sorted(
                path.name
                for path in versions_root.iterdir()
                if path.is_dir() and (path / "metadata.json").is_file()
            )
        return metadata

    def get_processed_version(self, dataset_id: str, version_id: str) -> ProcessedDatasetMetadata:
        path = self.root / str(dataset_id) / "versions" / str(version_id) / "metadata.json"
        if not path.is_file():
            raise KeyError(f"Processed version not found: {dataset_id}/{version_id}")
        try:
            return ProcessedDatasetMetadata.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DataValidationError(f"Invalid processed version metadata: {path}") from exc

    def list_datasets(self) -> list[DatasetMetadata]:
        if not self.root.is_dir():
            return []
        datasets = [
            self.get_dataset(path.name)
            for path in self.root.iterdir()
            if path.is_dir() and (path / "metadata.json").is_file()
        ]
        return sorted(datasets, key=lambda item: item.created_at)

    def read_dataset(self, dataset: DatasetMetadata | str) -> Any:
        metadata = self.get_dataset(dataset) if isinstance(dataset, str) else dataset
        return read_dataset_file(Path(metadata.raw_path), metadata.format, self.limits)

    # CLI-friendly aliases.
    validate = validate_source
    inspect = inspect_source
    import_data = import_dataset
    get_metadata = get_dataset
