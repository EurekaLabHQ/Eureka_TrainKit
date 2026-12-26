"""Reproducible train/validation/test dataset building.

The builder operates on the same record representation as DataHub. It does not
require NumPy, pandas, or scikit-learn and never modifies the input records.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import shutil
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError, model_validator

from .errors import DataValidationError
from .formats import read_dataset as read_dataset_file
from .hub import DataHub
from .models import DataLimits, DatasetData, DatasetMetadata, QualityIssue


class SplitRatios(BaseModel):
    """Fractions assigned to train, validation, and test partitions."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    train: float = Field(
        default=0.7, ge=0.0, le=1.0, validation_alias=AliasChoices("train", "train_ratio")
    )
    validation: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("validation", "val", "valid", "validation_ratio"),
    )
    test: float = Field(
        default=0.15, ge=0.0, le=1.0, validation_alias=AliasChoices("test", "test_ratio")
    )

    @model_validator(mode="after")
    def validate_sum(self) -> SplitRatios:
        if self.train <= 0:
            raise ValueError("train ratio must be greater than zero")
        if not math.isclose(
            self.train + self.validation + self.test, 1.0, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError("train, validation, and test ratios must sum to 1")
        return self

    @property
    def val(self) -> float:
        """Short alias for the validation ratio."""
        return self.validation

    @classmethod
    def parse(
        cls, value: SplitRatios | Mapping[str, float] | Sequence[float] | None
    ) -> SplitRatios:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            values = dict(value)
            aliases = {
                "train_ratio": "train",
                "validation_ratio": "validation",
                "val": "validation",
                "valid": "validation",
                "test_ratio": "test",
            }
            for alias, canonical in aliases.items():
                if alias not in values:
                    continue
                alias_value = values.pop(alias)
                if canonical in values and values[canonical] != alias_value:
                    raise ValueError(f"Conflicting values for {canonical} and {alias}")
                values[canonical] = alias_value
            return cls.model_validate(values)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if len(value) != 3:
                raise ValueError("split ratios must contain train, validation, and test values")
            return cls(train=value[0], validation=value[1], test=value[2])
        raise TypeError("ratios must be SplitRatios, a mapping, or a three-item sequence")

    def as_dict(self) -> dict[str, float]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


class DatasetVersion(BaseModel):
    """Metadata for one reproducible dataset build."""

    model_config = ConfigDict(extra="forbid")

    version_id: str
    dataset_id: str
    version: int = Field(ge=1)
    source_checksum: str
    content_checksum: str
    split_checksum: str
    created_at: datetime
    ratios: SplitRatios
    random_state: int | None = None
    stratify_column: str | None = None
    group_column: str | None = None
    counts: dict[str, int] = Field(default_factory=dict)
    root: str | None = None
    split_files: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetIntegrityReport(BaseModel):
    """Non-destructive integrity checks for a record collection."""

    model_config = ConfigDict(extra="forbid")

    valid: bool = True
    checksum: str = ""
    record_count: int = 0
    errors: list[QualityIssue] = Field(default_factory=list)
    warnings: list[QualityIssue] = Field(default_factory=list)
    duplicate_records: int = 0
    missing_values: int = 0
    malformed_records: int = 0

    @property
    def issues(self) -> list[QualityIssue]:
        return [*self.errors, *self.warnings]


class LeakageReport(BaseModel):
    """Cross-partition leakage findings."""

    model_config = ConfigDict(extra="forbid")

    valid: bool = True
    issues: list[QualityIssue] = Field(default_factory=list)
    overlap_records: int = 0
    overlap_groups: int = 0
    columns: list[str] = Field(default_factory=list)

    @property
    def errors(self) -> list[QualityIssue]:
        return self.issues


# Short aliases are useful to API consumers.
IntegrityReport = DatasetIntegrityReport
LeakagePreventionReport = LeakageReport


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def _checksum(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _public_record(record: Any) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        return {}
    return {key: value for key, value in record.items() if not str(key).startswith("_")}


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _default_identifier_columns() -> set[str]:
    return {"id", "index", "row_id", "uuid"}


def _feature_fingerprint(
    record: Mapping[str, Any],
    *,
    target_column: str | None = None,
    group_column: str | None = None,
    feature_columns: Sequence[str] | None = None,
) -> str | None:
    if feature_columns is not None:
        keys = list(feature_columns)
    else:
        excluded = _default_identifier_columns() | {target_column, group_column}
        keys = [key for key in _public_record(record) if key not in excluded]
        if not keys:
            keys = [key for key in _public_record(record) if key != target_column]
    if not keys:
        return None
    return _checksum({key: record.get(key) for key in keys})


def _allocate_counts(total: int, ratios: SplitRatios) -> dict[str, int]:
    """Allocate an exact total using largest remainders, avoiding empty splits when possible."""
    if total <= 0:
        return {"train": 0, "validation": 0, "test": 0}
    values = ratios.as_dict()
    raw = {name: total * fraction for name, fraction in values.items()}
    counts = {name: int(math.floor(value)) for name, value in raw.items()}
    remaining = total - sum(counts.values())
    split_order = {"train": 0, "validation": 1, "test": 2}
    order = sorted(values, key=lambda name: (-(raw[name] - counts[name]), split_order[name]))
    for index in range(remaining):
        counts[order[index % len(order)]] += 1

    # A positive ratio should not produce an empty partition when there are
    # enough records for every positive partition.
    positive = [name for name, fraction in values.items() if fraction > 0]
    if total >= len(positive):
        for name in positive:
            if counts[name] == 0:
                donors = [candidate for candidate in values if counts[candidate] > 1]
                if not donors:
                    continue
                donor = max(donors, key=lambda candidate: (counts[candidate], candidate == "train"))
                counts[donor] -= 1
                counts[name] = 1
    return counts


def _split_checksum(train: list[Any], validation: list[Any], test: list[Any]) -> str:
    return _checksum({"train": train, "validation": validation, "test": test})


@dataclass(frozen=True)
class DatasetBuildResult:
    """Splits plus integrity, leakage, and version metadata.

    Iteration yields ``train, validation, test`` for convenient unpacking.
    String keys (``result["train"]``, ``result["val"]``, etc.) are also
    supported for dictionary-style consumers.
    """

    train: list[Any]
    validation: list[Any]
    test: list[Any]
    version: DatasetVersion
    integrity: DatasetIntegrityReport
    leakage: LeakageReport
    metadata: dict[str, Any]

    @property
    def val(self) -> list[Any]:
        return self.validation

    @property
    def valid(self) -> list[Any]:
        return self.validation

    @property
    def version_id(self) -> str:
        return self.version.version_id

    @property
    def version_number(self) -> int:
        return self.version.version

    def __iter__(self) -> Iterator[Any]:
        yield self.train
        yield self.validation
        yield self.test

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return (self.train, self.validation, self.test)[key]
        aliases = {"val": "validation", "valid": "validation"}
        key = aliases.get(key, key)
        if key in {"train", "validation", "test"}:
            return getattr(self, key)
        if key in {"version", "integrity", "leakage", "metadata"}:
            return getattr(self, key)
        if key == "version_id":
            return self.version_id
        raise KeyError(key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
            "version": self.version.model_dump(mode="json"),
            "integrity": self.integrity.model_dump(mode="json"),
            "leakage": self.leakage.model_dump(mode="json"),
            "metadata": self.metadata,
        }


DatasetSplitResult = DatasetBuildResult
BuildResult = DatasetBuildResult


class DatasetBuilder:
    """Build reproducible, optionally stratified dataset partitions.

    ``ratios`` may be a :class:`SplitRatios`, a mapping, or ``(train, val,
    test)``. ``random_state``/``seed``/``random_seed`` are accepted as seed
    aliases. If a DataHub or ``version_root`` is supplied, each build writes a
    new version below ``builder_versions/``; otherwise versions are tracked in
    memory only.
    """

    def __init__(
        self,
        ratios: SplitRatios | Mapping[str, float] | Sequence[float] | DataHub | None = None,
        *,
        hub: DataHub | None = None,
        version_root: str | Path | None = None,
        train_ratio: float | None = None,
        validation_ratio: float | None = None,
        val_ratio: float | None = None,
        test_ratio: float | None = None,
        random_state: int | None = 42,
        seed: int | None = None,
        random_seed: int | None = None,
        stratify_column: str | None = None,
        target_column: str | None = None,
        group_column: str | None = None,
        persist_versions: bool = True,
    ) -> None:
        if isinstance(ratios, DataHub):
            if hub is not None:
                raise ValueError("DataHub supplied twice")
            hub = ratios
            ratios = None
        self.hub = hub
        self.version_root = Path(version_root) if version_root is not None else None
        self.persist_versions = persist_versions
        self.ratios = self._make_ratios(
            ratios,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )
        seeds = [value for value in (seed, random_seed) if value is not None]
        if len(set(seeds)) > 1:
            raise ValueError("seed and random_seed must match when both are supplied")
        self.random_state = seeds[0] if seeds else random_state
        self.stratify_column = stratify_column or target_column
        self.target_column = target_column or stratify_column
        self.group_column = group_column
        self._versions: dict[str, list[DatasetVersion]] = {}
        self._load_persisted_versions()

    @staticmethod
    def _make_ratios(
        base: SplitRatios | Mapping[str, float] | Sequence[float] | None,
        *,
        train_ratio: float | None = None,
        validation_ratio: float | None = None,
        val_ratio: float | None = None,
        test_ratio: float | None = None,
        test_size: float | None = None,
        validation_size: float | None = None,
        val_size: float | None = None,
    ) -> SplitRatios:
        try:
            values = SplitRatios.parse(base).as_dict()
            if test_size is not None or validation_size is not None or val_size is not None:
                test = test_size if test_size is not None else values["test"]
                validation = (
                    validation_size
                    if validation_size is not None
                    else val_size
                    if val_size is not None
                    else values["validation"]
                )
                if validation_ratio is not None or val_ratio is not None:
                    raise ValueError(
                        "use validation_size/val_size or validation_ratio/val_ratio, not both"
                    )
                values = {
                    "train": 1.0 - float(test) - float(validation),
                    "validation": float(validation),
                    "test": float(test),
                }
            else:
                if validation_ratio is not None and val_ratio is not None:
                    if validation_ratio != val_ratio:
                        raise ValueError("validation_ratio and val_ratio must match")
                values["train"] = train_ratio if train_ratio is not None else values["train"]
                values["validation"] = (
                    validation_ratio
                    if validation_ratio is not None
                    else val_ratio
                    if val_ratio is not None
                    else values["validation"]
                )
                values["test"] = test_ratio if test_ratio is not None else values["test"]
            return SplitRatios.model_validate(values)
        except (ValidationError, TypeError, ValueError) as exc:
            raise DataValidationError(f"Invalid split ratios: {exc}") from exc

    def _resolve_seed(
        self,
        random_state: int | None,
        seed: int | None,
        random_seed: int | None,
    ) -> int | None:
        aliases = [value for value in (seed, random_seed) if value is not None]
        if len(set(aliases)) > 1:
            raise ValueError("seed and random_seed must match when both are supplied")
        if aliases:
            return aliases[0]
        return self.random_state if random_state is None else random_state

    def _coerce_records(
        self, data: Any
    ) -> tuple[list[Any], dict[str, Any], DatasetMetadata | None]:
        metadata: DatasetMetadata | None = None
        if isinstance(data, DatasetMetadata):
            metadata = data
            if self.hub is not None:
                loaded = self.hub.read_dataset(data)
            else:
                loaded = read_dataset_file(Path(data.raw_path), data.format, DataLimits())
            return list(loaded.records), dict(loaded.metadata), metadata
        if isinstance(data, DatasetData):
            return list(data.records), dict(data.metadata), metadata
        if isinstance(data, Mapping) and "records" in data:
            records = data["records"]
            if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
                raise DataValidationError("records must be a sequence")
            return list(records), dict(data.get("metadata", {})), metadata
        if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            return list(data), {}, metadata
        raise DataValidationError("DatasetBuilder expects records, DatasetData, or DatasetMetadata")

    def validate_integrity(
        self,
        data: Any,
        *,
        expected_checksum: str | None = None,
        target_column: str | None = None,
    ) -> DatasetIntegrityReport:
        """Return integrity findings without changing the source data."""
        records, _, _ = self._coerce_records(data)
        errors: list[QualityIssue] = []
        warnings: list[QualityIssue] = []
        checksum = _checksum(records)
        if not records:
            errors.append(QualityIssue(code="empty_dataset", message="Dataset contains no records"))
        if expected_checksum is not None and expected_checksum != checksum:
            errors.append(
                QualityIssue(
                    code="checksum_mismatch",
                    message="Dataset content checksum does not match the expected checksum",
                    details={"expected": expected_checksum, "actual": checksum},
                )
            )

        seen: dict[str, int] = {}
        duplicate_count = 0
        missing_count = 0
        malformed_count = 0
        fields: set[str] = set()
        for record_index, record in enumerate(records):
            if not isinstance(record, Mapping):
                malformed_count += 1
                errors.append(
                    QualityIssue(code="malformed_record", message="Record is not a mapping")
                )
                continue
            public = _public_record(record)
            fields.update(public)
            if record.get("_malformed"):
                malformed_count += 1
                errors.append(
                    QualityIssue(
                        code="malformed_record",
                        message=str(record.get("_error", "Malformed record")),
                    )
                )
            frozen = _checksum(public)
            if frozen in seen:
                duplicate_count += 1
                warnings.append(
                    QualityIssue(
                        code="duplicate_record",
                        message="Duplicate record detected",
                        details={"first_index": seen[frozen]},
                    )
                )
            else:
                seen[frozen] = record_index
            for key, value in public.items():
                if _is_missing(value):
                    missing_count += 1
                    warnings.append(
                        QualityIssue(
                            code="missing_value",
                            message=f"Missing value in field {key!r}",
                            field=key,
                        )
                    )
            if target_column is not None and (
                target_column not in public or _is_missing(public.get(target_column))
            ):
                errors.append(
                    QualityIssue(
                        code="missing_target",
                        message=f"Missing target column {target_column!r}",
                        field=target_column,
                    )
                )

        for record in records:
            if not isinstance(record, Mapping):
                continue
            public = _public_record(record)
            for field in sorted(fields - set(public)):
                warnings.append(
                    QualityIssue(
                        code="inconsistent_schema",
                        message=f"Record is missing field {field!r}",
                        field=field,
                    )
                )
        return DatasetIntegrityReport(
            valid=not errors,
            checksum=checksum,
            record_count=len(records),
            errors=errors,
            warnings=warnings,
            duplicate_records=duplicate_count,
            missing_values=missing_count,
            malformed_records=malformed_count,
        )

    # Alias for callers that use dataset-oriented naming.
    validate_dataset = validate_integrity

    def _resolve_stratify_column(
        self,
        records: list[Any],
        stratify: bool | str,
        stratify_column: str | None,
        target_column: str | None,
    ) -> str | None:
        if not stratify and stratify_column is None:
            return None
        if isinstance(stratify, str):
            column = stratify
        else:
            column = stratify_column or target_column or self.stratify_column or self.target_column
            if column is None:
                for record in records:
                    if isinstance(record, Mapping):
                        for candidate in ("label", "target", "class", "y"):
                            if candidate in record:
                                column = candidate
                                break
                    if column is not None:
                        break
        if column is None:
            raise DataValidationError(
                "Stratified splitting requires a target column or a label/target/class/y field"
            )
        if any(not isinstance(record, Mapping) or column not in record for record in records):
            raise DataValidationError(f"Stratification column {column!r} is missing from a record")
        return column

    @staticmethod
    def _groups_for_records(
        records: list[Any],
        *,
        group_column: str | None,
        prevent_leakage: bool,
        target_column: str | None,
        feature_columns: Sequence[str] | None,
    ) -> list[list[int]]:
        # Union records that share either a group or a feature fingerprint.
        # Connected components are necessary when both constraints are active:
        # grouping by only one key can still leak the other constraint.
        parent = list(range(len(records)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        if group_column is not None:
            group_indices: dict[str, int] = {}
            for index, record in enumerate(records):
                key = (
                    _checksum(("group", group_column, record.get(group_column)))
                    if isinstance(record, Mapping)
                    else _checksum(("index", index))
                )
                if key in group_indices:
                    union(group_indices[key], index)
                else:
                    group_indices[key] = index

        if prevent_leakage:
            feature_indices: dict[str, int] = {}
            for index, record in enumerate(records):
                if not isinstance(record, Mapping):
                    continue
                fingerprint = _feature_fingerprint(
                    record,
                    target_column=target_column,
                    group_column=group_column,
                    feature_columns=feature_columns,
                )
                if fingerprint is None:
                    # With no feature columns, exact duplicate records are the
                    # only duplicate signal available for prevention.
                    fingerprint = _checksum(_public_record(record))
                    key = _checksum(("record", fingerprint))
                else:
                    key = _checksum(("features", fingerprint))
                if key in feature_indices:
                    union(feature_indices[key], index)
                else:
                    feature_indices[key] = index

        components: dict[int, list[int]] = {}
        for index in range(len(records)):
            components.setdefault(find(index), []).append(index)
        return list(components.values())

    @staticmethod
    def _assign_groups(
        groups: list[list[int]],
        ratios: SplitRatios,
        *,
        total: int,
        rng: random.Random,
        shuffle: bool,
    ) -> dict[str, list[int]]:
        if shuffle:
            rng.shuffle(groups)
        fractions = ratios.as_dict()
        positive = [name for name, fraction in fractions.items() if fraction > 0]
        if not positive:
            raise DataValidationError("At least one split ratio must be positive")
        targets = {name: total * fraction for name, fraction in fractions.items()}
        assigned: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
        counts = {"train": 0, "validation": 0, "test": 0}

        # Seed distinct positive partitions before filling by remaining
        # capacity. Without this, a few large groups can all land in train.
        initial_count = min(len(groups), len(positive))
        for index in range(initial_count):
            name = positive[index]
            group = groups[index]
            assigned[name].extend(group)
            counts[name] += len(group)
        for group in groups[initial_count:]:
            # Largest remaining capacity keeps whole groups together while
            # approximating the requested record ratios.
            name = max(positive, key=lambda item: (targets[item] - counts[item], item == "train"))
            assigned[name].extend(group)
            counts[name] += len(group)
        if shuffle:
            for values in assigned.values():
                rng.shuffle(values)
        return assigned

    def _split_ungrouped_stratified(
        self,
        records: list[Any],
        ratios: SplitRatios,
        stratify_column: str,
        *,
        rng: random.Random,
        shuffle: bool,
    ) -> dict[str, list[int]]:
        """Stratify records while matching the global partition sizes exactly."""
        by_label: dict[str, list[int]] = {}
        for index, record in enumerate(records):
            if not isinstance(record, Mapping) or stratify_column not in record:
                raise DataValidationError(
                    f"Stratification column {stratify_column!r} is missing from a record"
                )
            by_label.setdefault(_canonical(record[stratify_column]), []).append(index)

        split_order = {"train": 0, "validation": 1, "test": 2}
        fractions = ratios.as_dict()
        labels = sorted(by_label)
        label_order = {label: index for index, label in enumerate(labels)}
        ideals = {
            label: {name: len(by_label[label]) * fraction for name, fraction in fractions.items()}
            for label in labels
        }
        allocated = {label: {name: 0 for name in fractions} for label in labels}
        row_remaining = {label: len(by_label[label]) for label in labels}
        column_remaining = _allocate_counts(len(records), ratios)
        while any(row_remaining.values()):
            candidates = [
                (label, name)
                for label in labels
                for name in fractions
                if row_remaining[label] > 0 and column_remaining[name] > 0 and fractions[name] > 0
            ]
            if not candidates:
                raise DataValidationError("Unable to allocate stratified partitions")
            label, name = max(
                candidates,
                key=lambda item: (
                    ideals[item[0]][item[1]] - allocated[item[0]][item[1]],
                    -label_order[item[0]],
                    -split_order[item[1]],
                ),
            )
            allocated[label][name] += 1
            row_remaining[label] -= 1
            column_remaining[name] -= 1

        result: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
        for label in labels:
            indices = list(by_label[label])
            if shuffle:
                rng.shuffle(indices)
            offset = 0
            for name in ("train", "validation", "test"):
                count = allocated[label][name]
                result[name].extend(indices[offset : offset + count])
                offset += count
        if shuffle:
            for values in result.values():
                rng.shuffle(values)
        return result

    def _split_indices(
        self,
        records: list[Any],
        ratios: SplitRatios,
        *,
        seed: int | None,
        shuffle: bool,
        stratify_column: str | None,
        group_column: str | None,
        prevent_leakage: bool,
        feature_columns: Sequence[str] | None,
    ) -> dict[str, list[int]]:
        rng = random.Random(seed)
        groups = self._groups_for_records(
            records,
            group_column=group_column,
            prevent_leakage=prevent_leakage,
            target_column=stratify_column,
            feature_columns=feature_columns,
        )
        grouped = group_column is not None or prevent_leakage
        if not grouped:
            if stratify_column is not None:
                return self._split_ungrouped_stratified(
                    records, ratios, stratify_column, rng=rng, shuffle=shuffle
                )
            if shuffle:
                rng.shuffle(groups)
            counts = _allocate_counts(len(records), ratios)
            result: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
            offset = 0
            for name in ("train", "validation", "test"):
                result[name] = [group[0] for group in groups[offset : offset + counts[name]]]
                offset += counts[name]
            if shuffle:
                for values in result.values():
                    rng.shuffle(values)
            return result

        if stratify_column is not None:
            # If every leakage group has one label, stratify groups within
            # each class. Mixed-label groups use the group-safe fallback.
            homogeneous = True
            by_label: dict[str, list[list[int]]] = {}
            for group in groups:
                labels = {
                    _canonical(records[index].get(stratify_column))
                    for index in group
                    if isinstance(records[index], Mapping)
                }
                if len(labels) != 1:
                    homogeneous = False
                    break
                label = next(iter(labels))
                by_label.setdefault(label, []).append(group)
            if homogeneous:
                assigned: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
                for label in sorted(by_label):
                    part = self._assign_groups(
                        list(by_label[label]),
                        ratios,
                        total=sum(len(group) for group in by_label[label]),
                        rng=rng,
                        shuffle=shuffle,
                    )
                    for name in assigned:
                        assigned[name].extend(part[name])
                if shuffle:
                    for values in assigned.values():
                        rng.shuffle(values)
                return assigned
        return self._assign_groups(groups, ratios, total=len(records), rng=rng, shuffle=shuffle)

    def check_leakage(
        self,
        train: Any,
        validation: Any = None,
        test: Any = None,
        *,
        target_column: str | None = None,
        group_column: str | None = None,
        feature_columns: Sequence[str] | None = None,
    ) -> LeakageReport:
        """Check for duplicate features, records, groups, or target leakage.

        The first argument may be a :class:`DatasetBuildResult`, in which case
        the other two positional arguments must be omitted.
        """
        if isinstance(train, DatasetBuildResult):
            if validation is not None or test is not None:
                raise ValueError("Do not supply validation/test with a DatasetBuildResult")
            train, validation, test = train.train, train.validation, train.test
        if validation is None or test is None:
            raise ValueError("train, validation, and test records are required")
        train_records, _, _ = self._coerce_records(train)
        validation_records, _, _ = self._coerce_records(validation)
        test_records, _, _ = self._coerce_records(test)
        target_column = target_column or self.target_column
        group_column = group_column or self.group_column
        if feature_columns is not None and target_column in feature_columns:
            return LeakageReport(
                valid=False,
                issues=[
                    QualityIssue(
                        code="target_leakage",
                        message="Target column is included in feature columns",
                        field=target_column,
                    )
                ],
                columns=list(feature_columns),
            )

        # Locations retain every partition and index so each overlapping key
        # produces one finding, without hiding distinct leakage problems.
        feature_locations: dict[str, dict[str, list[int]]] = {}
        record_locations: dict[str, dict[str, list[int]]] = {}
        group_locations: dict[str, dict[str, list[int]]] = {}
        columns: set[str] = set(feature_columns or [])

        def add_location(
            locations: dict[str, dict[str, list[int]]], key: str, split: str, index: int
        ) -> None:
            locations.setdefault(key, {}).setdefault(split, []).append(index)

        for split_name, records in (
            ("train", train_records),
            ("validation", validation_records),
            ("test", test_records),
        ):
            for index, record in enumerate(records):
                if not isinstance(record, Mapping):
                    continue
                public = _public_record(record)
                columns.update(public)
                feature = _feature_fingerprint(
                    record,
                    target_column=target_column,
                    group_column=group_column,
                    feature_columns=feature_columns,
                )
                if feature is not None:
                    add_location(feature_locations, feature, split_name, index)
                add_location(record_locations, _checksum(public), split_name, index)
                if group_column is not None:
                    group = _checksum((group_column, record.get(group_column)))
                    add_location(group_locations, group, split_name, index)

        issues: list[QualityIssue] = []
        overlap_records = 0
        for locations, code, message in (
            (
                feature_locations,
                "feature_leakage",
                "Feature row appears in more than one partition",
            ),
            (
                record_locations,
                "duplicate_across_splits",
                "Duplicate record appears in more than one partition",
            ),
        ):
            for splits in locations.values():
                if len(splits) < 2:
                    continue
                overlap_records += sum(len(indices) for indices in splits.values()) - 1
                issues.append(
                    QualityIssue(
                        code=code,
                        message=message,
                        details={
                            "splits": sorted(splits),
                            "indices": {name: indices for name, indices in sorted(splits.items())},
                        },
                    )
                )

        overlap_groups = 0
        for splits in group_locations.values():
            if len(splits) < 2:
                continue
            overlap_groups += 1
            issues.append(
                QualityIssue(
                    code="group_leakage",
                    message="Group appears in more than one partition",
                    field=group_column,
                    details={
                        "splits": sorted(splits),
                        "indices": {name: indices for name, indices in sorted(splits.items())},
                    },
                )
            )
        return LeakageReport(
            valid=not issues,
            issues=issues,
            overlap_records=overlap_records,
            overlap_groups=overlap_groups,
            columns=sorted(columns),
        )

    detect_leakage = check_leakage

    def assert_no_leakage(self, report: LeakageReport) -> None:
        if not report.valid:
            raise DataValidationError(
                "Dataset leakage checks failed",
                details={"issues": [issue.model_dump(mode="json") for issue in report.issues]},
            )

    def _version_directory(self, dataset_id: str, version_id: str, persist: bool) -> Path | None:
        if not persist:
            return None
        if self.version_root is not None:
            return self.version_root / dataset_id / version_id
        if self.hub is not None:
            dataset_root = self.hub.root / dataset_id
            return dataset_root / "builder_versions" / version_id
        return None

    def _persist_version(
        self,
        version: DatasetVersion,
        train: list[Any],
        validation: list[Any],
        test: list[Any],
    ) -> DatasetVersion:
        if version.root is None:
            return version
        root = Path(version.root)
        try:
            root.mkdir(parents=True, exist_ok=False)
            split_files: dict[str, str] = {}
            for name, records in (("train", train), ("validation", validation), ("test", test)):
                filename = f"{name}.json"
                with (root / filename).open("x", encoding="utf-8") as handle:
                    json.dump(records, handle, ensure_ascii=False, indent=2, default=str)
                    handle.write("\n")
                split_files[name] = filename
            version = version.model_copy(update={"split_files": split_files})
            with (root / "metadata.json").open("x", encoding="utf-8") as handle:
                json.dump(
                    version.model_dump(mode="json"),
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
                handle.write("\n")
            return version
        except Exception:
            shutil.rmtree(root, ignore_errors=True)
            raise

    def _load_persisted_versions(self) -> None:
        roots: list[Path] = []
        if self.version_root is not None:
            roots.append(self.version_root)
        if self.hub is not None and self.hub.root.is_dir():
            roots.extend(path for path in self.hub.root.glob("*/builder_versions") if path.is_dir())
        for root in roots:
            candidates = list(root.glob("*/*/metadata.json")) + list(root.glob("*/metadata.json"))
            for path in candidates:
                try:
                    version = DatasetVersion.model_validate_json(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                versions = self._versions.setdefault(version.dataset_id, [])
                if all(item.version_id != version.version_id for item in versions):
                    versions.append(version)

    def list_versions(self, dataset_id: str | None = None) -> list[DatasetVersion]:
        """List known versions, including versions persisted by other builders."""
        self._load_persisted_versions()
        if dataset_id is not None:
            values = self._versions.get(dataset_id, [])
        else:
            values = [version for items in self._versions.values() for version in items]
        return sorted(values, key=lambda item: (item.dataset_id, item.version, item.version_id))

    def get_version(self, version_id: str, dataset_id: str | None = None) -> DatasetVersion:
        self._load_persisted_versions()
        for version in self.list_versions(dataset_id):
            if version.version_id == version_id:
                return version
        raise KeyError(f"Dataset version not found: {version_id}")

    @property
    def versions(self) -> list[DatasetVersion]:
        return self.list_versions()

    def split(
        self,
        data: Any,
        *,
        ratios: SplitRatios | Mapping[str, float] | Sequence[float] | None = None,
        train_ratio: float | None = None,
        validation_ratio: float | None = None,
        val_ratio: float | None = None,
        test_ratio: float | None = None,
        test_size: float | None = None,
        validation_size: float | None = None,
        val_size: float | None = None,
        random_state: int | None = None,
        seed: int | None = None,
        random_seed: int | None = None,
        stratify: bool | str | None = None,
        stratify_column: str | None = None,
        target_column: str | None = None,
        group_column: str | None = None,
        feature_columns: Sequence[str] | None = None,
        prevent_leakage: bool = False,
        shuffle: bool = True,
        validate: bool = True,
        expected_checksum: str | None = None,
        dataset_id: str | None = None,
        persist: bool | None = None,
        raise_on_leakage: bool = False,
    ) -> DatasetBuildResult:
        """Validate and split records into train/validation/test partitions."""
        records, source_metadata, source = self._coerce_records(data)
        # Deep-copy JSON-like records so callers cannot mutate the source via a
        # returned partition. Fall back to a shallow list for exotic objects.
        try:
            records = copy.deepcopy(records)
        except Exception:
            records = list(records)
        selected_ratios = self.ratios if ratios is None else SplitRatios.parse(ratios)
        selected_ratios = self._make_ratios(
            selected_ratios,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            test_size=test_size,
            validation_size=validation_size,
            val_size=val_size,
        )
        selected_seed = self._resolve_seed(random_state, seed, random_seed)
        if stratify is None:
            stratify = bool(stratify_column or self.stratify_column)
        selected_target = target_column or self.target_column
        selected_stratify = self._resolve_stratify_column(
            records, stratify, stratify_column, selected_target
        )
        selected_group = group_column or self.group_column
        integrity = self.validate_integrity(
            records,
            expected_checksum=expected_checksum,
            target_column=selected_stratify,
        )
        if validate and not integrity.valid:
            raise DataValidationError(
                "Dataset integrity validation failed",
                details={"errors": [issue.model_dump(mode="json") for issue in integrity.errors]},
            )

        indices = self._split_indices(
            records,
            selected_ratios,
            seed=selected_seed,
            shuffle=shuffle,
            stratify_column=selected_stratify,
            group_column=selected_group,
            prevent_leakage=prevent_leakage,
            feature_columns=feature_columns,
        )
        train = [records[index] for index in indices["train"]]
        validation = [records[index] for index in indices["validation"]]
        test = [records[index] for index in indices["test"]]
        leakage = self.check_leakage(
            train,
            validation,
            test,
            target_column=selected_stratify or selected_target,
            group_column=selected_group if selected_group is not None else None,
            feature_columns=feature_columns,
        )
        if raise_on_leakage:
            self.assert_no_leakage(leakage)

        dataset_id = dataset_id or (source.dataset_id if source is not None else None)
        if dataset_id is None:
            dataset_id = f"dataset-{integrity.checksum[:12]}"
        source_checksum = source.checksum if source is not None else integrity.checksum
        self._load_persisted_versions()
        version_number = len(self._versions.get(dataset_id, [])) + 1
        version_id = str(uuid.uuid4())
        should_persist = self.persist_versions if persist is None else persist
        root = self._version_directory(dataset_id, version_id, should_persist)
        version = DatasetVersion(
            version_id=version_id,
            dataset_id=dataset_id,
            version=version_number,
            source_checksum=source_checksum,
            content_checksum=integrity.checksum,
            split_checksum=_split_checksum(train, validation, test),
            created_at=datetime.now(timezone.utc),
            ratios=selected_ratios,
            random_state=selected_seed,
            stratify_column=selected_stratify,
            group_column=selected_group,
            counts={"train": len(train), "validation": len(validation), "test": len(test)},
            root=str(root) if root is not None else None,
            metadata={"source": source_metadata},
        )
        if root is not None:
            version = self._persist_version(version, train, validation, test)
        self._versions.setdefault(dataset_id, []).append(version)
        result_metadata = {
            "dataset_id": dataset_id,
            "ratios": selected_ratios.as_dict(),
            "random_state": selected_seed,
            "stratify_column": selected_stratify,
            "group_column": selected_group,
            "prevent_leakage": prevent_leakage,
            "counts": version.counts,
            "split_checksum": version.split_checksum,
        }
        return DatasetBuildResult(
            train=train,
            validation=validation,
            test=test,
            version=version,
            integrity=integrity,
            leakage=leakage,
            metadata=result_metadata,
        )

    # Common builder spellings.
    build = split
    build_dataset = split
    create_splits = split

    def build_from_hub(self, dataset_id: str, **kwargs: Any) -> DatasetBuildResult:
        if self.hub is None:
            raise DataValidationError("build_from_hub requires a DataHub instance")
        metadata = self.hub.get_dataset(dataset_id)
        kwargs.setdefault("dataset_id", dataset_id)
        return self.split(metadata, **kwargs)

    def stratified_split(
        self,
        data: Any,
        *,
        target_column: str | None = None,
        stratify_column: str | None = None,
        **kwargs: Any,
    ) -> DatasetBuildResult:
        column = stratify_column or target_column
        kwargs["stratify"] = column or True
        if column is not None:
            kwargs["stratify_column"] = column
        return self.split(data, **kwargs)

    def create_version(self, data: Any, **kwargs: Any) -> DatasetVersion:
        return self.split(data, **kwargs).version


__all__ = [
    "BuildResult",
    "DatasetBuildResult",
    "DatasetBuilder",
    "DatasetIntegrityReport",
    "DatasetSplitResult",
    "DatasetVersion",
    "IntegrityReport",
    "LeakagePreventionReport",
    "LeakageReport",
    "SplitRatios",
]
