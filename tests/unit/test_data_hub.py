"""Unit tests for DataHub: import, validation, inspection, metadata, safety."""

from __future__ import annotations

import io
import json
import struct
import sys
import tarfile
import zipfile
import zlib
from pathlib import Path

import pytest

from trainkit.data import (
    DataFormat,
    DataHub,
    DataLimits,
    DataSafetyError,
    DataValidationError,
    UnsupportedFormatError,
    images,
)


def _png_chunk(kind: bytes, payload: bytes, *, corrupt_checksum: bool = False) -> bytes:
    checksum = zlib.crc32(kind + payload) & 0xFFFFFFFF
    if corrupt_checksum:
        checksum ^= 1
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)


def _png_bytes(*, corrupt_idat_checksum: bool = False) -> bytes:
    """Return a deterministic, valid 1x1 RGBA PNG without a binary fixture."""
    header = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    pixels = zlib.compress(b"\x00\x00\x00\x00\xff")
    return b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            _png_chunk(b"IHDR", header),
            _png_chunk(b"IDAT", pixels, corrupt_checksum=corrupt_idat_checksum),
            _png_chunk(b"IEND", b""),
        )
    )


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _write_image(path: Path, content: bytes | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes() if content is None else content)
    return path


@pytest.fixture
def hub(tmp_path: Path) -> DataHub:
    return DataHub(tmp_path / "hub")


# ---------------------------------------------------------------------------
# Import: all supported formats
# ---------------------------------------------------------------------------


def test_import_csv(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "people.csv", "name,age,city\nAlice,30,Paris\nBob,25,Lyon\n")
    metadata = hub.import_dataset(src)
    assert metadata.format == DataFormat.CSV
    assert metadata.record_count == 2
    assert metadata.fields == ["name", "age", "city"]
    assert metadata.size_bytes == src.stat().st_size
    assert metadata.file_count == 1
    assert metadata.validation.valid is True
    assert Path(metadata.raw_path).read_text(encoding="utf-8") == src.read_text(encoding="utf-8")
    # metadata.json persisted at the dataset root
    on_disk = json.loads((Path(metadata.root) / "metadata.json").read_text(encoding="utf-8"))
    assert on_disk["dataset_id"] == metadata.dataset_id


def test_import_json_array(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "items.json", json.dumps([{"a": 1}, {"a": 2, "b": "x"}]))
    metadata = hub.import_dataset(src)
    assert metadata.format == DataFormat.JSON
    assert metadata.record_count == 2
    assert set(metadata.fields) == {"a", "b"}
    assert metadata.field_types["a"] == "int"


def test_import_json_records_wrapper(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.json", json.dumps({"records": [{"x": 1}, {"x": 2}]}))
    metadata = hub.import_dataset(src)
    assert metadata.record_count == 2
    assert metadata.fields == ["x"]


def test_import_json_column_oriented(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.json", json.dumps({"a": [1, 2], "b": ["x", "y"]}))
    metadata = hub.import_dataset(src)
    assert metadata.record_count == 2
    assert set(metadata.fields) == {"a", "b"}


def test_import_json_single_object(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.json", json.dumps({"a": 1, "b": "x"}))
    metadata = hub.import_dataset(src)
    assert metadata.record_count == 1


def test_import_json_scalar_becomes_value_record(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.json", "42")
    metadata = hub.import_dataset(src)
    assert metadata.record_count == 1
    data = hub.read_dataset(metadata)
    assert data.records == [{"value": 42}]


def test_import_jsonl(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "events.jsonl", '{"a":1}\n{"a":2}\n\n{"a":3}\n')
    metadata = hub.import_dataset(src)
    assert metadata.format == DataFormat.JSONL
    assert metadata.record_count == 3  # blank lines are skipped


def test_import_jsonl_malformed_line_is_warning(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "events.jsonl", '{"a":1}\nnot json\n')
    metadata = hub.import_dataset(src)
    assert metadata.record_count == 2
    assert metadata.validation.valid is True
    codes = [issue.code for issue in metadata.validation.warnings]
    assert "malformed_record" in codes


def test_import_txt(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "notes.txt", "line one\nline two\n")
    metadata = hub.import_dataset(src)
    assert metadata.format == DataFormat.TXT
    assert metadata.record_count == 2
    assert metadata.fields == ["text"]


def test_import_image_folder(hub: DataHub, tmp_path: Path) -> None:
    _write_image(tmp_path / "images" / "cats" / "cat_1.png")
    _write_image(tmp_path / "images" / "dogs" / "dog_1.png")
    metadata = hub.import_dataset(tmp_path / "images")
    assert metadata.format == DataFormat.IMAGE_FOLDER
    assert metadata.record_count == 2
    assert metadata.file_count == 2
    assert metadata.labels == {"cats": 1, "dogs": 1}
    assert metadata.fields == [
        "path",
        "label",
        "format",
        "width",
        "height",
        "mode",
        "size_bytes",
        "sha256",
    ]
    data = hub.read_dataset(metadata)
    first = data.records[0]
    assert first["width"] == 1
    assert first["height"] == 1
    assert first["format"] == "PNG"
    assert len(first["sha256"]) == 64


def test_inspect_image_uses_pillow_verification(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    image_path = _write_image(tmp_path / "image.png")

    info = images.inspect_image(image_path)

    assert info == {"format": "PNG", "width": 1, "height": 1, "mode": "RGBA"}


def test_inspect_image_rejects_bad_idat_checksum_with_pillow(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    image_path = _write_image(tmp_path / "corrupt.png", _png_bytes(corrupt_idat_checksum=True))

    with pytest.raises(ValueError, match="Invalid image"):
        images.inspect_image(image_path)


def test_inspect_image_falls_back_without_pillow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image_path = _write_image(tmp_path / "image.png")
    monkeypatch.setitem(sys.modules, "PIL", None)

    assert images.inspect_image(image_path) == {
        "format": "PNG",
        "width": 1,
        "height": 1,
        "mode": None,
    }


def test_import_directory_with_single_csv(hub: DataHub, tmp_path: Path) -> None:
    _write(tmp_path / "folder" / "data.csv", "a\n1\n")
    metadata = hub.import_dataset(tmp_path / "folder")
    assert metadata.format == DataFormat.CSV
    assert metadata.record_count == 1


def test_import_directory_with_multiple_csv_rejected(hub: DataHub, tmp_path: Path) -> None:
    _write(tmp_path / "folder" / "a.csv", "x\n1\n")
    _write(tmp_path / "folder" / "b.csv", "x\n2\n")
    with pytest.raises(UnsupportedFormatError):
        hub.import_dataset(tmp_path / "folder")


def test_import_zip_archive(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "inner.csv", "a,b\n1,2\n3,4\n")
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(src, "inner.csv")
    metadata = hub.import_dataset(archive)
    assert metadata.format == DataFormat.CSV
    assert metadata.record_count == 2
    # The original archive is preserved next to the extracted content.
    original = Path(metadata.original_path)
    assert original.name == "data.zip"
    assert original.read_bytes() == archive.read_bytes()
    assert (Path(metadata.root) / "original" / "extracted" / "inner.csv").is_file()


def test_import_tar_gz_archive(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "inner.jsonl", '{"x":1}\n')
    archive = tmp_path / "data.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(src, "inner.jsonl")
    metadata = hub.import_dataset(archive)
    assert metadata.format == DataFormat.JSONL
    assert metadata.record_count == 1


# ---------------------------------------------------------------------------
# Original immutability
# ---------------------------------------------------------------------------


def test_source_file_not_modified(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "a\n1\n")
    before = src.read_bytes()
    hub.import_dataset(src)
    assert src.read_bytes() == before


def test_import_twice_creates_distinct_datasets(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "a\n1\n")
    first = hub.import_dataset(src)
    second = hub.import_dataset(src)
    assert first.dataset_id != second.dataset_id
    assert first.root != second.root
    # Both copies still match the source.
    assert Path(first.raw_path).read_bytes() == src.read_bytes()
    assert Path(second.raw_path).read_bytes() == src.read_bytes()


def test_failed_import_leaves_no_dataset(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "bad.csv", "")
    with pytest.raises(DataValidationError):
        hub.import_dataset(src)
    assert hub.list_datasets() == []


# ---------------------------------------------------------------------------
# Validation without modification
# ---------------------------------------------------------------------------


def test_validate_source_does_not_create_or_modify(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "a,b\n1,\n1,2\n1,2\n")
    before = src.read_bytes()
    report = hub.validate_source(src)
    assert src.read_bytes() == before
    assert not (tmp_path / "hub").exists()  # validation never writes into the hub
    assert report.valid is True  # missing values are warnings, not fatal errors
    assert report.record_count == 3


def test_validate_source_malformed_json(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "bad.json", "{not valid")
    report = hub.validate_source(src)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].code == "data_validation"


def test_validate_source_missing_file(hub: DataHub, tmp_path: Path) -> None:
    report = hub.validate_source(tmp_path / "nope.csv")
    assert report.valid is False


def test_validate_source_size_limit(hub: DataHub, tmp_path: Path) -> None:
    limited = DataHub(tmp_path / "hub2", limits=DataLimits(max_file_size_bytes=10))
    src = _write(tmp_path / "big.csv", "a\n" + "x" * 100 + "\n")
    report = limited.validate_source(src)
    assert report.valid is False
    assert report.errors[0].code == "data_safety"


# ---------------------------------------------------------------------------
# Inspection / metadata / reading
# ---------------------------------------------------------------------------


def test_inspect_source_csv(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "name,age\nAlice,30\nBob,25\n")
    info = hub.inspect_source(src)
    assert info.record_count == 2
    assert info.fields == ["name", "age"]
    assert info.field_types == {"name": "str", "age": "str"}  # CSV values are strings
    assert info.preview == [{"name": "Alice", "age": "30"}, {"name": "Bob", "age": "25"}]
    assert info.file_count == 1


def test_inspect_source_image_folder_labels(hub: DataHub, tmp_path: Path) -> None:
    _write_image(tmp_path / "images" / "cats" / "a.png")
    _write_image(tmp_path / "images" / "dogs" / "b.png")
    _write_image(tmp_path / "images" / "dogs" / "c.png")
    info = hub.inspect_source(tmp_path / "images")
    assert info.labels == {"cats": 1, "dogs": 2}


def test_get_dataset_and_metadata_alias(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "a\n1\n")
    imported = hub.import_dataset(src, name="My Dataset")
    assert imported.name == "My Dataset"
    fetched = hub.get_dataset(imported.dataset_id)
    assert fetched.dataset_id == imported.dataset_id
    aliased = hub.get_metadata(imported.dataset_id)
    assert aliased.checksum == imported.checksum


def test_get_dataset_unknown_raises(hub: DataHub) -> None:
    with pytest.raises(KeyError, match="not found|Not found"):
        hub.get_dataset("does-not-exist")


def test_read_dataset_roundtrip(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "a,b\n1,x\n2,y\n")
    imported = hub.import_dataset(src)
    data = hub.read_dataset(imported.dataset_id)  # accepts a dataset ID
    assert data.format == DataFormat.CSV
    assert data.records == [{"a": "1", "b": "x"}, {"a": "2", "b": "y"}]


def test_list_datasets(hub: DataHub, tmp_path: Path) -> None:
    _write(tmp_path / "a.csv", "x\n1\n")
    _write(tmp_path / "b.json", '[{"y": 2}]')
    hub.import_dataset(tmp_path / "a.csv")
    hub.import_dataset(tmp_path / "b.json")
    datasets = hub.list_datasets()
    assert len(datasets) == 2
    assert {item.format for item in datasets} == {DataFormat.CSV, DataFormat.JSON}


def test_list_datasets_empty_hub(hub: DataHub) -> None:
    assert hub.list_datasets() == []


# ---------------------------------------------------------------------------
# Unsupported and malformed input
# ---------------------------------------------------------------------------


def test_unsupported_extension(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.exe", "MZ...")
    with pytest.raises(UnsupportedFormatError):
        hub.import_dataset(src)


def test_missing_path(hub: DataHub, tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="does not exist"):
        hub.import_dataset(tmp_path / "nope.csv")


def test_explicit_format_override(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.dat", "a,b\n1,2\n")
    metadata = hub.import_dataset(src, format="csv")
    assert metadata.format == DataFormat.CSV


def test_explicit_format_mismatch_rejected(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "a,b\n1,2\n")
    with pytest.raises(DataValidationError, match="does not match"):
        hub.import_dataset(src, format="json")


def test_unknown_explicit_format(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "a\n1\n")
    with pytest.raises(UnsupportedFormatError):
        hub.import_dataset(src, format="parquet")


def test_malformed_json(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "bad.json", "{not valid json")
    with pytest.raises(DataValidationError, match="Unable to parse JSON"):
        hub.import_dataset(src)


def test_empty_csv_no_header(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "empty.csv", "")
    with pytest.raises(DataValidationError, match="no header"):
        hub.import_dataset(src)


def test_csv_duplicate_header_rejected(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "bad.csv", "a,a\n1,2\n")
    with pytest.raises(DataValidationError, match="duplicate fields"):
        hub.import_dataset(src)


def test_csv_malformed_rows_are_flagged_not_fatal(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "ragged.csv", "a,b\n1,2\n3\n4,5,6\n")
    metadata = hub.import_dataset(src)
    assert metadata.record_count == 3
    data = hub.read_dataset(metadata)
    assert data.records[1]["_malformed"] is True
    assert data.records[2]["_malformed"] is True
    codes = [issue.code for issue in data.issues]
    assert codes.count("malformed_record") == 2


def test_empty_directory_rejected(hub: DataHub, tmp_path: Path) -> None:
    folder = tmp_path / "emptydir"
    folder.mkdir()
    with pytest.raises(UnsupportedFormatError):
        hub.import_dataset(folder)


# ---------------------------------------------------------------------------
# Resource limits
# ---------------------------------------------------------------------------


def test_file_size_limit_enforced(tmp_path: Path) -> None:
    limited = DataHub(tmp_path / "hub", limits=DataLimits(max_file_size_bytes=10))
    src = _write(tmp_path / "big.csv", "a\n" + "x" * 100 + "\n")
    with pytest.raises(DataSafetyError, match="size limit"):
        limited.import_dataset(src)


def test_record_limit_enforced(tmp_path: Path) -> None:
    limited = DataHub(tmp_path / "hub", limits=DataLimits(max_records=2))
    src = _write(tmp_path / "many.csv", "a\n1\n2\n3\n")
    with pytest.raises(DataSafetyError, match="record limit"):
        limited.import_dataset(src)


def test_directory_file_count_limit(tmp_path: Path) -> None:
    limited = DataHub(tmp_path / "hub", limits=DataLimits(max_files=2))
    _write(tmp_path / "images" / "a" / "1.png", "")  # placeholder, replaced below
    _write_image(tmp_path / "images" / "a" / "1.png")
    _write_image(tmp_path / "images" / "b" / "2.png")
    _write_image(tmp_path / "images" / "c" / "3.png")
    with pytest.raises(DataSafetyError, match="file-count limit"):
        limited.import_dataset(tmp_path / "images")


# ---------------------------------------------------------------------------
# Archive safety: path traversal and member types
# ---------------------------------------------------------------------------


def test_zip_path_traversal_blocked(hub: DataHub, tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../../evil.txt", "pwn")
    with pytest.raises(DataSafetyError, match="escapes the extraction directory"):
        hub.import_dataset(archive)


def test_zip_absolute_path_blocked(hub: DataHub, tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("/etc/passwd", "pwn")
    with pytest.raises(DataSafetyError, match="Unsafe archive member path"):
        hub.import_dataset(archive)


def test_zip_drive_path_blocked(hub: DataHub, tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("C:/evil.txt", "pwn")
    with pytest.raises(DataSafetyError, match="drive path"):
        hub.import_dataset(archive)


def test_zip_duplicate_paths_blocked(hub: DataHub, tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("data.csv", "a\n1\n")
        bundle.writestr("data.csv", "a\n2\n")
    with pytest.raises(DataSafetyError, match="duplicate paths"):
        hub.import_dataset(archive)


def test_zip_symlink_blocked(hub: DataHub, tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        info = zipfile.ZipInfo("link.txt")
        info.create_system = 3  # Unix
        info.external_attr = 0o120777 << 16  # symlink
        bundle.writestr(info, "/etc/passwd")
    with pytest.raises(DataSafetyError, match="symbolic link"):
        hub.import_dataset(archive)


def test_tar_path_traversal_blocked(hub: DataHub, tmp_path: Path) -> None:
    archive = tmp_path / "evil.tar"
    with tarfile.open(archive, "w") as bundle:
        data = b"pwn"
        info = tarfile.TarInfo("../../evil.txt")
        info.size = len(data)
        bundle.addfile(info, io.BytesIO(data))
    with pytest.raises(DataSafetyError, match="escapes the extraction directory"):
        hub.import_dataset(archive)


def test_tar_symlink_blocked(hub: DataHub, tmp_path: Path) -> None:
    archive = tmp_path / "evil.tar"
    with tarfile.open(archive, "w") as bundle:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        bundle.addfile(info)
    with pytest.raises(DataSafetyError, match="non-regular member"):
        hub.import_dataset(archive)


def test_tar_hardlink_blocked(hub: DataHub, tmp_path: Path) -> None:
    archive = tmp_path / "evil.tar"
    with tarfile.open(archive, "w") as bundle:
        info = tarfile.TarInfo("hardlink")
        info.type = tarfile.LNKTYPE
        info.linkname = "/etc/passwd"
        bundle.addfile(info)
    with pytest.raises(DataSafetyError, match="non-regular member"):
        hub.import_dataset(archive)


def test_corrupt_archive_rejected(hub: DataHub, tmp_path: Path) -> None:
    archive = _write(tmp_path / "corrupt.zip", "this is not a zip file")
    with pytest.raises(DataSafetyError, match="Unable to safely extract"):
        hub.import_dataset(archive)


def test_failed_extraction_leaves_no_dataset(hub: DataHub, tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../evil.txt", "pwn")
    with pytest.raises(DataSafetyError):
        hub.import_dataset(archive)
    assert hub.list_datasets() == []


# ---------------------------------------------------------------------------
# Archive safety: size and count limits
# ---------------------------------------------------------------------------


def test_archive_compressed_size_limit(tmp_path: Path) -> None:
    limited = DataHub(tmp_path / "hub", limits=DataLimits(max_archive_size_bytes=100))
    src = _write(tmp_path / "inner.csv", "a\n" + "x" * 500 + "\n")
    archive = tmp_path / "big.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as bundle:
        bundle.write(src, "inner.csv")
    assert archive.stat().st_size > 100
    with pytest.raises(DataSafetyError, match="compressed-size limit"):
        limited.import_dataset(archive)


def test_archive_extracted_size_limit(tmp_path: Path) -> None:
    limited = DataHub(tmp_path / "hub", limits=DataLimits(max_extracted_bytes=50))
    src = _write(tmp_path / "inner.csv", "a\n" + "x" * 500 + "\n")
    archive = tmp_path / "big.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(src, "inner.csv")
    with pytest.raises(DataSafetyError, match="extracted-size limit"):
        limited.import_dataset(archive)


def test_archive_file_count_limit(tmp_path: Path) -> None:
    limited = DataHub(tmp_path / "hub", limits=DataLimits(max_files=3))
    archive = tmp_path / "many.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for index in range(5):
            bundle.writestr(f"file{index}.txt", f"content {index}\n")
    with pytest.raises(DataSafetyError, match="file-count limit"):
        limited.import_dataset(archive)


def test_archive_member_file_size_limit(tmp_path: Path) -> None:
    limited = DataHub(tmp_path / "hub", limits=DataLimits(max_file_size_bytes=50))
    src = _write(tmp_path / "inner.csv", "a\n" + "x" * 500 + "\n")
    archive = tmp_path / "big.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(src, "inner.csv")
    with pytest.raises(DataSafetyError, match="per-file limit"):
        limited.import_dataset(archive)


# ---------------------------------------------------------------------------
# Schema inference
# ---------------------------------------------------------------------------


def test_schema_inference_json_types(hub: DataHub, tmp_path: Path) -> None:
    src = _write(
        tmp_path / "types.json",
        json.dumps(
            [
                {"name": "Alice", "age": 30, "score": 95.5, "active": True},
                {"name": "Bob", "age": 25, "score": 88.0, "active": False},
            ]
        ),
    )
    metadata = hub.import_dataset(src)
    assert metadata.field_types["name"] == "str"
    assert metadata.field_types["age"] == "int"
    assert metadata.field_types["score"] == "float"
    assert metadata.field_types["active"] == "bool"


def test_checksum_stable_for_same_content(hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.csv", "a\n1\n")
    first = hub.import_dataset(src)
    second = hub.import_dataset(src)
    assert first.checksum == second.checksum
