"""Readers and exclusive writers for the supported local data formats."""

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from .errors import DataSafetyError, DataValidationError, UnsupportedFormatError
from .images import inspect_image, is_image_file
from .models import DataFormat, DataLimits, DatasetData, QualityIssue, WrittenDataset

_FORMAT_EXTENSIONS = {
    ".csv": DataFormat.CSV,
    ".json": DataFormat.JSON,
    ".jsonl": DataFormat.JSONL,
    ".ndjson": DataFormat.JSONL,
    ".txt": DataFormat.TXT,
    ".text": DataFormat.TXT,
}


def format_from_extension(path: Path) -> DataFormat | None:
    return _FORMAT_EXTENSIONS.get(path.suffix.lower())


def _files_under(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise DataValidationError(f"Symbolic links are not supported: {path}")
        if path.is_file():
            files.append(path)
    return sorted(files, key=lambda item: item.as_posix())


def detect_format(path: Path, explicit: str | DataFormat | None = None) -> DataFormat:
    """Detect a format from an explicit value, file extension, or directory."""
    path = Path(path)
    if explicit is not None:
        try:
            return DataFormat.parse(explicit)
        except ValueError as exc:
            raise UnsupportedFormatError(str(exc)) from exc
    if path.is_dir():
        files = _files_under(path)
        if any(is_image_file(file) for file in files):
            return DataFormat.IMAGE_FOLDER
        candidates = [file for file in files if format_from_extension(file) is not None]
        if len(candidates) == 1:
            detected = format_from_extension(candidates[0])
            if detected is not None:
                return detected
        raise UnsupportedFormatError(f"Directory does not identify one supported dataset: {path}")
    if not path.is_file():
        raise DataValidationError(f"Data source does not exist: {path}")
    detected = format_from_extension(path)
    if detected is None:
        raise UnsupportedFormatError(f"Unsupported file extension: {path.suffix}")
    return detected


def resolve_data_path(path: Path, format: DataFormat) -> Path:
    """Resolve a file or a directory containing one supported data file."""
    path = Path(path)
    if format == DataFormat.IMAGE_FOLDER:
        if not path.is_dir():
            raise DataValidationError(f"ImageFolder requires a directory: {path}")
        return path
    if path.is_file():
        detected = format_from_extension(path)
        if detected is not None and detected != format:
            raise DataValidationError(f"File extension does not match {format.value}: {path}")
        return path
    if path.is_dir():
        candidates = [file for file in _files_under(path) if format_from_extension(file) == format]
        if len(candidates) == 1:
            return candidates[0]
        raise DataValidationError(
            f"Directory must contain exactly one {format.value} data file: {path}"
        )
    raise DataValidationError(f"Data source does not exist: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(path: Path) -> str:
    path = Path(path)
    if path.is_file():
        return sha256_file(path)
    digest = hashlib.sha256()
    for file in _files_under(path):
        digest.update(file.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\x00")
        digest.update(bytes.fromhex(sha256_file(file)))
    return digest.hexdigest()


def _check_file_size(path: Path, limits: DataLimits) -> None:
    size = path.stat().st_size
    if size > limits.max_file_size_bytes:
        raise DataSafetyError(
            f"File exceeds the size limit: {path} ({size} bytes)",
            details={
                "path": str(path),
                "size_bytes": size,
                "limit_bytes": limits.max_file_size_bytes,
            },
        )


def _check_records(records: list[dict[str, Any]], limits: DataLimits) -> None:
    if len(records) > limits.max_records:
        raise DataSafetyError(
            f"Dataset exceeds the record limit: {limits.max_records}",
            details={"max_records": limits.max_records},
        )


def _issue(
    code: str,
    message: str,
    index: int | None = None,
    field: str | None = None,
    **details: Any,
) -> QualityIssue:
    return QualityIssue(
        code=code,
        message=message,
        record_index=index,
        field=field,
        details=details,
    )


def _read_csv(path: Path, limits: DataLimits) -> DatasetData:
    records: list[dict[str, Any]] = []
    issues: list[QualityIssue] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise DataValidationError(f"CSV file has no header: {path}")
            fields = [field.strip() for field in reader.fieldnames]
            if any(not field for field in fields) or len(set(fields)) != len(fields):
                raise DataValidationError(f"CSV header contains empty or duplicate fields: {path}")
            reader.fieldnames = fields
            for index, row in enumerate(reader):
                malformed = False
                message = ""
                if None in row:
                    malformed = True
                    message = "Row has more values than the header"
                    row.pop(None)
                record: dict[str, Any] = {}
                for field in fields:
                    value = row.get(field)
                    if value is None:
                        malformed = True
                        message = message or "Row has fewer values than the header"
                    record[field] = value
                if malformed:
                    record["_malformed"] = True
                    record["_error"] = message
                    issues.append(_issue("malformed_record", message, index))
                records.append(record)
                _check_records(records, limits)
    except csv.Error as exc:
        raise DataValidationError(f"Unable to parse CSV {path}: {exc}") from exc
    except UnicodeError as exc:
        raise DataValidationError(f"CSV is not valid UTF-8: {path}") from exc
    return DatasetData(
        format=DataFormat.CSV,
        records=records,
        metadata={"fields": fields},
        issues=issues,
        size_bytes=path.stat().st_size,
    )


def _json_items(payload: Any) -> tuple[list[Any], str | None]:
    if isinstance(payload, list):
        return payload, None
    if isinstance(payload, dict):
        for key in ("records", "data"):
            if key in payload and isinstance(payload[key], list):
                return payload[key], key
        if payload and all(isinstance(value, list) for value in payload.values()):
            lengths = {len(value) for value in payload.values()}
            if len(lengths) == 1:
                length = lengths.pop()
                return [
                    {key: value[index] for key, value in payload.items()} for index in range(length)
                ], "columns"
        return [payload], None
    return [payload], None


def _read_json(path: Path, limits: DataLimits) -> DatasetData:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DataValidationError(f"Unable to parse JSON {path}: {exc}") from exc
    items, wrapper = _json_items(payload)
    records: list[dict[str, Any]] = []
    for item in items:
        records.append(dict(item) if isinstance(item, dict) else {"value": item})
        _check_records(records, limits)
    return DatasetData(
        format=DataFormat.JSON,
        records=records,
        metadata={"json_wrapper": wrapper},
        size_bytes=path.stat().st_size,
    )


def _read_jsonl(path: Path, limits: DataLimits) -> DatasetData:
    records: list[dict[str, Any]] = []
    issues: list[QualityIssue] = []
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    record = {
                        "value": line.rstrip("\r\n"),
                        "_malformed": True,
                        "_error": f"Invalid JSON on line {line_number}: {exc.msg}",
                    }
                    issues.append(
                        _issue(
                            "malformed_record", record["_error"], line_number - 1, line=line_number
                        )
                    )
                    records.append(record)
                else:
                    records.append(dict(item) if isinstance(item, dict) else {"value": item})
                _check_records(records, limits)
    except (OSError, UnicodeError) as exc:
        raise DataValidationError(f"Unable to read JSONL {path}: {exc}") from exc
    return DatasetData(
        format=DataFormat.JSONL,
        records=records,
        issues=issues,
        size_bytes=path.stat().st_size,
    )


def _read_txt(path: Path, limits: DataLimits) -> DatasetData:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise DataValidationError(f"Unable to read TXT {path}: {exc}") from exc
    records = [{"text": line} for line in text.splitlines()]
    _check_records(records, limits)
    return DatasetData(
        format=DataFormat.TXT,
        records=records,
        metadata={"line_ending": "CRLF" if "\r\n" in text else "LF"},
        size_bytes=path.stat().st_size,
    )


def _read_image_folder(path: Path, limits: DataLimits) -> DatasetData:
    files = _files_under(path)
    image_files = [file for file in files if is_image_file(file)]
    if not image_files:
        raise UnsupportedFormatError(f"No supported images found in: {path}")
    if len(image_files) > limits.max_files:
        raise DataSafetyError(f"ImageFolder exceeds the file-count limit: {limits.max_files}")
    total_size = 0
    records: list[dict[str, Any]] = []
    issues: list[QualityIssue] = []
    file_map: dict[str, Path] = {}
    for image in image_files:
        _check_file_size(image, limits)
        total_size += image.stat().st_size
        if total_size > limits.max_extracted_bytes:
            raise DataSafetyError(
                f"ImageFolder exceeds the extracted-size limit: {limits.max_extracted_bytes}"
            )
        relative = image.relative_to(path).as_posix()
        label_path = Path(relative).parent.as_posix()
        label = "" if label_path == "." else label_path
        record: dict[str, Any] = {
            "path": relative,
            "label": label,
            "format": image.suffix.lstrip(".").upper(),
            "width": None,
            "height": None,
            "mode": None,
            "size_bytes": image.stat().st_size,
            "sha256": sha256_file(image),
        }
        try:
            record.update(inspect_image(image))
        except (OSError, ValueError) as exc:
            record["_malformed"] = True
            record["_error"] = str(exc)
            issues.append(_issue("malformed_record", str(exc), len(records), field="path"))
        records.append(record)
        file_map[relative] = image
        _check_records(records, limits)
    return DatasetData(
        format=DataFormat.IMAGE_FOLDER,
        records=records,
        files=file_map,
        metadata={"root": str(path)},
        issues=issues,
        size_bytes=total_size,
    )


def read_dataset(path: Path, format: DataFormat, limits: DataLimits) -> DatasetData:
    """Read a supported dataset without modifying it."""
    path = Path(path)
    format = DataFormat.parse(format)
    if format == DataFormat.IMAGE_FOLDER:
        return _read_image_folder(path, limits)
    if not path.is_file():
        raise DataValidationError(f"Data file does not exist: {path}")
    _check_file_size(path, limits)
    readers = {
        DataFormat.CSV: _read_csv,
        DataFormat.JSON: _read_json,
        DataFormat.JSONL: _read_jsonl,
        DataFormat.TXT: _read_txt,
    }
    return readers[format](path, limits)


def _infer_type(values: list[Any]) -> str:
    present = [value for value in values if value is not None and value != ""]
    if not present:
        return "null"
    if all(isinstance(value, bool) for value in present):
        return "bool"
    if all(isinstance(value, int) and not isinstance(value, bool) for value in present):
        return "int"
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in present):
        return "float"
    if all(isinstance(value, str) for value in present):
        return "str"
    if all(isinstance(value, list) for value in present):
        return "list"
    if all(isinstance(value, dict) for value in present):
        return "dict"
    return "mixed"


def infer_schema(
    records: list[dict[str, Any]], fields: list[str] | None = None
) -> tuple[list[str], dict[str, str]]:
    ordered = list(fields or [])
    for record in records:
        for key in record:
            if not key.startswith("_") and key not in ordered:
                ordered.append(key)
    types = {field: _infer_type([record.get(field) for record in records]) for field in ordered}
    return ordered, types


def label_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        label = str(record.get("label", ""))
        counts[label] = counts.get(label, 0) + 1
    return counts


def _public_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if not key.startswith("_")}


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _write_exclusive_text(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _write_tabular(data: DatasetData, directory: Path) -> Path:
    extension = {
        DataFormat.CSV: "csv",
        DataFormat.JSON: "json",
        DataFormat.JSONL: "jsonl",
        DataFormat.TXT: "txt",
    }[data.format]
    output = directory / f"data.{extension}"
    records = [_public_record(record) for record in data.records]
    if data.format == DataFormat.CSV:
        fields, _ = infer_schema(records, data.metadata.get("fields"))
        with output.open("x", encoding="utf-8", newline="") as handle:
            if fields:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for record in records:
                    writer.writerow({field: _csv_value(record.get(field)) for field in fields})
    elif data.format == DataFormat.JSON:
        _write_exclusive_text(
            output, json.dumps(records, ensure_ascii=False, indent=2, default=str)
        )
    elif data.format == DataFormat.JSONL:
        _write_exclusive_text(
            output,
            "".join(
                json.dumps(record, ensure_ascii=False, default=str) + "\n" for record in records
            ),
        )
    else:
        _write_exclusive_text(
            output,
            "".join(f"{_csv_value(record.get('text'))}\n" for record in records),
        )
    return output


def _safe_output_path(value: Any) -> Path:
    if not isinstance(value, str) or not value:
        raise DataValidationError("ImageFolder records require a non-empty path")
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
        raise DataValidationError(f"Unsafe image output path: {value!r}")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise DataValidationError(f"Unsafe image output path: {value!r}")
    return Path(*parts)


def _copy_exclusive(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_file, target.open("xb") as output_file:
        shutil.copyfileobj(input_file, output_file)


def _write_image_folder(data: DatasetData, directory: Path) -> dict[str, Path]:
    file_map: dict[str, Path] = {}
    for record in data.records:
        relative = _safe_output_path(record.get("path"))
        key = relative.as_posix()
        source = data.files.get(key)
        if source is None or not source.is_file():
            raise DataValidationError(f"Missing source image for record: {key}")
        target = directory / relative
        _copy_exclusive(source, target)
        file_map[key] = target
    return file_map


def _tree_stats(directory: Path) -> tuple[int, int, str]:
    files = _files_under(directory)
    size = sum(file.stat().st_size for file in files)
    return size, len(files), sha256_tree(directory)


def write_dataset(data: DatasetData, directory: Path) -> WrittenDataset:
    """Write a new processed dataset without overwriting existing files."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        if data.format == DataFormat.IMAGE_FOLDER:
            file_map = _write_image_folder(data, directory)
        else:
            _write_tabular(data, directory)
            file_map = {}
        output_data = DatasetData(
            format=data.format,
            records=[_public_record(record) for record in data.records],
            files=file_map,
            metadata=dict(data.metadata),
        )
        size, file_count, checksum = _tree_stats(directory)
        return WrittenDataset(
            directory=directory,
            data=output_data,
            size_bytes=size,
            file_count=file_count,
            checksum=checksum,
        )
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
