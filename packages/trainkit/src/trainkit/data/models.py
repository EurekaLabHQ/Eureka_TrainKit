"""Serializable models and internal containers for local data operations."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DataFormat(str, Enum):
    CSV = "csv"
    JSON = "json"
    JSONL = "jsonl"
    TXT = "txt"
    IMAGE_FOLDER = "imagefolder"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def parse(cls, value: "DataFormat | str") -> "DataFormat":
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower().replace("-", "_")
        aliases = {
            "image_folder": "imagefolder",
            "folder": "imagefolder",
            "ndjson": "jsonl",
            "text": "txt",
        }
        normalized = aliases.get(normalized, normalized)
        for member in cls:
            if member.value == normalized:
                return member
        raise ValueError(f"Unsupported data format: {value!r}")


class _DataModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataLimits(_DataModel):
    """Resource limits applied before reading or extracting data."""

    max_file_size_bytes: int = Field(default=100 * 1024 * 1024, gt=0)
    max_archive_size_bytes: int = Field(default=200 * 1024 * 1024, gt=0)
    max_extracted_bytes: int = Field(default=500 * 1024 * 1024, gt=0)
    max_files: int = Field(default=10_000, gt=0)
    max_records: int = Field(default=1_000_000, gt=0)


class NormalizeConfig(_DataModel):
    strip_strings: bool = True
    collapse_whitespace: bool = True
    null_tokens: list[str] = Field(default_factory=lambda: ["", "null", "none", "na", "n/a"])
    lowercase_columns: list[str] = Field(default_factory=list)


class CleaningOperation(str, Enum):
    NORMALIZE = "normalize"
    DROP_MISSING = "drop_missing"
    DROP_DUPLICATES = "drop_duplicates"
    DROP_MALFORMED = "drop_malformed"
    FILL_MISSING = "fill_missing"

    def __str__(self) -> str:
        return self.value


class CleaningConfig(_DataModel):
    """Ordered, configurable cleaning operations.

    ``columns`` limits missing-value operations. ``duplicate_columns`` limits
    duplicate detection; image folders use content hashes when it is omitted.
    ``fill_missing`` maps column names to replacement values.
    """

    operations: list[CleaningOperation] = Field(default_factory=list)
    columns: list[str] | None = None
    duplicate_columns: list[str] | None = None
    fill_missing: dict[str, Any] = Field(default_factory=dict)
    normalize: NormalizeConfig = Field(default_factory=NormalizeConfig)

    @field_validator("operations")
    @classmethod
    def validate_operations(cls, value: list[CleaningOperation]) -> list[CleaningOperation]:
        if len(set(value)) != len(value):
            raise ValueError("operations must not contain duplicates")
        return value

    @field_validator("columns", "duplicate_columns")
    @classmethod
    def validate_columns(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        if not value or any(not column.strip() for column in value):
            raise ValueError("column lists must be non-empty and contain names")
        if len(set(value)) != len(value):
            raise ValueError("column lists must be unique")
        return value

    @model_validator(mode="after")
    def validate_fill_configuration(self) -> "CleaningConfig":
        if CleaningOperation.FILL_MISSING in self.operations and not self.fill_missing:
            raise ValueError("fill_missing requires a non-empty column/value mapping")
        return self


class QualityIssue(_DataModel):
    code: str
    message: str
    record_index: int | None = None
    field: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class DatasetStats(_DataModel):
    records: int = 0
    files: int = 0
    size_bytes: int = 0
    missing_values: int = 0
    missing_records: int = 0
    duplicate_records: int = 0
    malformed_records: int = 0
    missing_by_field: dict[str, int] = Field(default_factory=dict)

    @property
    def valid_records(self) -> int:
        return max(0, self.records - self.malformed_records)


class ValidationReport(_DataModel):
    format: DataFormat | None = None
    valid: bool = True
    errors: list[QualityIssue] = Field(default_factory=list)
    warnings: list[QualityIssue] = Field(default_factory=list)
    file_count: int = 0
    record_count: int = 0
    size_bytes: int = 0


class DatasetInspection(ValidationReport):
    fields: list[str] = Field(default_factory=list)
    field_types: dict[str, str] = Field(default_factory=dict)
    labels: dict[str, int] = Field(default_factory=dict)
    preview: list[dict[str, Any]] = Field(default_factory=list)


class DatasetMetadata(_DataModel):
    dataset_id: str
    name: str
    format: DataFormat
    source_path: str
    root: str
    original_path: str
    raw_path: str
    created_at: datetime
    size_bytes: int
    file_count: int
    record_count: int
    checksum: str
    fields: list[str] = Field(default_factory=list)
    field_types: dict[str, str] = Field(default_factory=dict)
    labels: dict[str, int] = Field(default_factory=dict)
    validation: ValidationReport
    versions: list[str] = Field(default_factory=list)


class QualityReport(_DataModel):
    before: DatasetStats
    after: DatasetStats
    issues: list[QualityIssue] = Field(default_factory=list)
    operations: list[CleaningOperation] = Field(default_factory=list)
    validation_only: bool = False


class ProcessedDatasetMetadata(_DataModel):
    version_id: str
    dataset_id: str
    format: DataFormat
    root: str
    created_at: datetime
    size_bytes: int
    file_count: int
    record_count: int
    checksum: str
    cleaning_config: CleaningConfig
    quality_report: QualityReport


class CleaningResult(_DataModel):
    config: CleaningConfig
    quality_report: QualityReport
    version: ProcessedDatasetMetadata | None = None
    validation_only: bool = False


@dataclass
class DatasetData:
    """Internal adapter-neutral dataset representation."""

    format: DataFormat
    records: list[dict[str, Any]] = field(default_factory=list)
    files: dict[str, Path] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    issues: list[QualityIssue] = field(default_factory=list)
    errors: list[QualityIssue] = field(default_factory=list)
    size_bytes: int = 0


@dataclass
class CleanedData:
    format: DataFormat
    records: list[dict[str, Any]]
    files: dict[str, Path]
    before: DatasetStats
    after: DatasetStats
    issues: list[QualityIssue]
    config: CleaningConfig


@dataclass
class WrittenDataset:
    directory: Path
    data: DatasetData
    size_bytes: int
    file_count: int
    checksum: str
