"""Unit tests for DataCleaner: detection, cleaning, reports, processed versions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from trainkit.data import (
    CleaningConfig,
    CleaningOperation,
    DataCleaner,
    DataFormat,
    DataHub,
    DataValidationError,
    NormalizeConfig,
    load_cleaning_config,
)

PNG_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000"
    "001f15c4890000000d49444154789c6360000002000100"
    "05fe01930a9d240000000049454e44ae426082"
)


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def hub(tmp_path: Path) -> DataHub:
    return DataHub(tmp_path / "hub")


@pytest.fixture
def cleaner(hub: DataHub) -> DataCleaner:
    return DataCleaner(hub)


@pytest.fixture
def csv_dataset(hub: DataHub, tmp_path: Path):
    src = _write(
        tmp_path / "people.csv",
        "name,age,city\nAlice,30,Paris\nBob,,Lyon\nAlice,30,Paris\n,25,Rome\n",
    )
    return hub.import_dataset(src)


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------


def test_config_rejects_duplicate_operations() -> None:
    with pytest.raises(ValidationError):
        CleaningConfig(operations=[CleaningOperation.NORMALIZE, CleaningOperation.NORMALIZE])


def test_config_fill_missing_requires_mapping() -> None:
    with pytest.raises(ValidationError):
        CleaningConfig(operations=[CleaningOperation.FILL_MISSING])


def test_config_rejects_empty_columns() -> None:
    with pytest.raises(ValidationError):
        CleaningConfig(columns=[])


def test_config_rejects_duplicate_columns() -> None:
    with pytest.raises(ValidationError):
        CleaningConfig(columns=["a", "a"])


def test_config_accepts_string_operations() -> None:
    config = CleaningConfig.model_validate({"operations": ["normalize", "drop_missing"]})
    assert config.operations == [CleaningOperation.NORMALIZE, CleaningOperation.DROP_MISSING]


def test_load_cleaning_config_yaml(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "clean.yaml",
        yaml.safe_dump(
            {
                "operations": ["normalize", "drop_missing"],
                "columns": ["age"],
                "fill_missing": {"city": "unknown"},
            }
        ),
    )
    config = load_cleaning_config(path)
    assert config.operations == [CleaningOperation.NORMALIZE, CleaningOperation.DROP_MISSING]
    assert config.columns == ["age"]
    assert config.fill_missing == {"city": "unknown"}


def test_load_cleaning_config_invalid(tmp_path: Path) -> None:
    path = _write(tmp_path / "bad.yaml", "operations: [normalize, normalize]")
    with pytest.raises(DataValidationError, match="Invalid cleaning configuration"):
        load_cleaning_config(path)


def test_load_cleaning_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError):
        load_cleaning_config(tmp_path / "nope.yaml")


# ---------------------------------------------------------------------------
# In-memory detection
# ---------------------------------------------------------------------------


def test_detect_missing_default_tokens(cleaner: DataCleaner) -> None:
    records = [
        {"a": "x", "b": 1},
        {"a": "", "b": 2},
        {"a": "NA", "b": 3},
        {"a": None, "b": 4},
        {"a": "  ", "b": 5},
    ]
    issues = cleaner.detect_missing(records)
    assert [issue.record_index for issue in issues] == [1, 2, 3, 4]
    assert all(issue.code == "missing_value" for issue in issues)
    assert all(issue.field == "a" for issue in issues)


def test_detect_missing_column_restriction(cleaner: DataCleaner) -> None:
    records = [{"a": "", "b": ""}]
    assert cleaner.detect_missing(records, columns=["a"])[0].field == "a"
    assert len(cleaner.detect_missing(records, columns=["a"])) == 1
    assert len(cleaner.detect_missing(records, columns=["b"])) == 1


def test_detect_missing_custom_tokens(cleaner: DataCleaner) -> None:
    records = [{"a": "unknown"}, {"a": "x"}]
    assert cleaner.detect_missing(records, null_tokens=["unknown"])[0].record_index == 0
    assert cleaner.detect_missing(records) == []  # "unknown" is not a default token


def test_detect_duplicates_full_record(cleaner: DataCleaner) -> None:
    records = [{"a": 1}, {"a": 2}, {"a": 1}]
    issues = cleaner.detect_duplicates(records)
    assert len(issues) == 1
    assert issues[0].code == "duplicate_record"
    assert issues[0].record_index == 2
    assert issues[0].details["first_index"] == 0


def test_detect_duplicates_column_restriction(cleaner: DataCleaner) -> None:
    records = [{"a": 1, "b": "x"}, {"a": 1, "b": "y"}]
    assert cleaner.detect_duplicates(records) == []  # full records differ
    issues = cleaner.detect_duplicates(records, columns=["a"])
    assert len(issues) == 1


def test_detect_duplicates_imagefolder_uses_hash(cleaner: DataCleaner) -> None:
    records = [
        {"path": "a/x.png", "sha256": "same"},
        {"path": "b/y.png", "sha256": "same"},
        {"path": "c/z.png", "sha256": "other"},
    ]
    issues = cleaner.detect_duplicates(records, format=DataFormat.IMAGE_FOLDER)
    assert len(issues) == 1
    assert issues[0].record_index == 1


def test_detect_malformed(cleaner: DataCleaner) -> None:
    records = [{"a": 1}, {"a": 2, "_malformed": True, "_error": "bad row"}]
    issues = cleaner.detect_malformed(records)
    assert len(issues) == 1
    assert issues[0].code == "malformed_record"
    assert issues[0].record_index == 1
    assert "bad row" in issues[0].message


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def test_normalize_records_strip_and_collapse(cleaner: DataCleaner) -> None:
    records = [{"text": "  hello   world  ", "n": 5}]
    normalized = cleaner.normalize_records(records)
    assert normalized == [{"text": "hello world", "n": 5}]
    assert records[0]["text"] == "  hello   world  "  # input not mutated


def test_normalize_records_null_tokens(cleaner: DataCleaner) -> None:
    records = [{"a": "", "b": "null", "c": "N/A", "d": "value"}]
    normalized = cleaner.normalize_records(records)
    assert normalized[0]["a"] is None
    assert normalized[0]["b"] is None
    assert normalized[0]["c"] is None
    assert normalized[0]["d"] == "value"


def test_normalize_records_lowercase_columns(cleaner: DataCleaner) -> None:
    config = CleaningConfig(normalize=NormalizeConfig(lowercase_columns=["city"]))
    records = [{"city": "  NEW   YORK ", "other": "Keep Me"}]
    normalized = cleaner.normalize_records(records, config)
    assert normalized[0]["city"] == "new york"
    assert normalized[0]["other"] == "Keep Me"


def test_normalize_records_nested_structures(cleaner: DataCleaner) -> None:
    records = [{"nested": {"text": "  x  "}, "items": [" a ", "b"]}]
    normalized = cleaner.normalize_records(records)
    assert normalized[0]["nested"]["text"] == "x"
    assert normalized[0]["items"] == ["a", "b"]


def test_normalize_config_disables_strip(cleaner: DataCleaner) -> None:
    config = CleaningConfig(
        normalize=NormalizeConfig(strip_strings=False, collapse_whitespace=False)
    )
    records = [{"text": "  x  "}]
    normalized = cleaner.normalize_records(records, config)
    assert normalized[0]["text"] == "  x  "


# ---------------------------------------------------------------------------
# In-memory cleaning operations
# ---------------------------------------------------------------------------


def test_clean_records_drop_missing(cleaner: DataCleaner) -> None:
    records = [{"a": "1", "b": "x"}, {"a": "", "b": "y"}, {"a": "3", "b": "z"}]
    result = cleaner.clean_records(records, {"operations": ["drop_missing"], "columns": ["a"]})
    assert result.records == [{"a": "1", "b": "x"}, {"a": "3", "b": "z"}]
    assert result.before.records == 3
    assert result.after.records == 2
    assert result.before.missing_values == 1
    assert result.after.missing_values == 0
    assert any(issue.code == "dropped_missing" for issue in result.issues)


def test_clean_records_drop_duplicates(cleaner: DataCleaner) -> None:
    records = [{"a": 1}, {"a": 2}, {"a": 1}, {"a": 2}]
    result = cleaner.clean_records(records, {"operations": ["drop_duplicates"]})
    assert result.records == [{"a": 1}, {"a": 2}]
    assert result.before.duplicate_records == 2
    assert result.after.duplicate_records == 0
    assert sum(issue.code == "dropped_duplicate" for issue in result.issues) == 2


def test_clean_records_drop_duplicates_by_columns(cleaner: DataCleaner) -> None:
    records = [{"a": 1, "b": "x"}, {"a": 1, "b": "y"}]
    result = cleaner.clean_records(
        records, {"operations": ["drop_duplicates"], "duplicate_columns": ["a"]}
    )
    assert result.records == [{"a": 1, "b": "x"}]


def test_clean_records_drop_malformed(cleaner: DataCleaner) -> None:
    records = [
        {"a": 1},
        {"a": None, "_malformed": True, "_error": "broken"},
        {"a": 3},
    ]
    result = cleaner.clean_records(records, {"operations": ["drop_malformed"]})
    assert result.records == [{"a": 1}, {"a": 3}]
    assert result.before.malformed_records == 1
    assert result.after.malformed_records == 0
    assert any(issue.code == "dropped_malformed" for issue in result.issues)


def test_clean_records_fill_missing(cleaner: DataCleaner) -> None:
    records = [{"a": "", "b": "x"}, {"a": "2", "b": ""}]
    result = cleaner.clean_records(
        records,
        {
            "operations": ["normalize", "fill_missing"],
            "fill_missing": {"a": "unknown", "b": 0},
        },
    )
    assert result.records == [{"a": "unknown", "b": "x"}, {"a": "2", "b": 0}]
    assert any(issue.code == "filled_missing" for issue in result.issues)
    assert result.after.missing_values == 0


def test_clean_records_operation_order_matters(cleaner: DataCleaner) -> None:
    records = [{"a": ""}, {"a": "x"}, {"a": "x"}]
    # normalize first turns "" into None so drop_missing can remove it
    result = cleaner.clean_records(
        records, {"operations": ["normalize", "drop_missing", "drop_duplicates"]}
    )
    assert result.records == [{"a": "x"}]


def test_clean_records_does_not_mutate_input(cleaner: DataCleaner) -> None:
    records = [{"a": "  x  ", "b": ""}]
    cleaner.clean_records(
        records, {"operations": ["normalize", "fill_missing"], "fill_missing": {"b": "v"}}
    )
    assert records == [{"a": "  x  ", "b": ""}]


def test_validate_records_is_validation_only(cleaner: DataCleaner) -> None:
    records = [{"a": ""}, {"a": "x"}, {"a": "x"}]
    report = cleaner.validate_records(records, {"operations": ["drop_missing", "drop_duplicates"]})
    assert report.validation_only is True
    assert report.before.records == 3
    assert report.after.records == 1
    assert report.operations == [CleaningOperation.DROP_MISSING, CleaningOperation.DROP_DUPLICATES]


# ---------------------------------------------------------------------------
# Dataset cleaning: validation-only
# ---------------------------------------------------------------------------


def test_validate_dataset_writes_nothing(cleaner: DataCleaner, csv_dataset) -> None:
    before = Path(csv_dataset.raw_path).read_bytes()
    report = cleaner.validate_dataset(
        csv_dataset.dataset_id, {"operations": ["drop_missing", "drop_duplicates"]}
    )
    assert report.validation_only is True
    assert report.before.records == 4
    assert report.after.records == 1
    assert Path(csv_dataset.raw_path).read_bytes() == before
    assert cleaner.hub.get_dataset(csv_dataset.dataset_id).versions == []


def test_clean_dataset_validate_only_has_no_version(cleaner: DataCleaner, csv_dataset) -> None:
    result = cleaner.clean_dataset(
        csv_dataset.dataset_id, {"operations": ["drop_missing"]}, validate_only=True
    )
    assert result.validation_only is True
    assert result.version is None
    assert result.quality_report.validation_only is True
    assert cleaner.hub.get_dataset(csv_dataset.dataset_id).versions == []


# ---------------------------------------------------------------------------
# Dataset cleaning: processed versions
# ---------------------------------------------------------------------------


def test_clean_dataset_writes_processed_version(cleaner: DataCleaner, csv_dataset) -> None:
    config = {"operations": ["normalize", "drop_missing", "drop_duplicates"]}
    result = cleaner.clean_dataset(csv_dataset.dataset_id, config)
    assert result.validation_only is False
    version = result.version
    assert version is not None
    assert version.dataset_id == csv_dataset.dataset_id
    assert version.record_count == 1

    version_root = Path(version.root)
    assert (version_root / "data" / "data.csv").is_file()
    assert (version_root / "cleaning_config.json").is_file()
    assert (version_root / "quality_report.json").is_file()
    assert (version_root / "metadata.json").is_file()

    # Cleaned CSV content
    cleaned_text = (version_root / "data" / "data.csv").read_text(encoding="utf-8")
    assert cleaned_text == "name,age,city\nAlice,30,Paris\n"

    # Cleaning config and quality report persisted
    stored_config = json.loads((version_root / "cleaning_config.json").read_text(encoding="utf-8"))
    assert stored_config["operations"] == ["normalize", "drop_missing", "drop_duplicates"]
    stored_report = json.loads((version_root / "quality_report.json").read_text(encoding="utf-8"))
    assert stored_report["before"]["records"] == 4
    assert stored_report["after"]["records"] == 1

    # Dataset metadata now lists the version
    updated = cleaner.hub.get_dataset(csv_dataset.dataset_id)
    assert updated.versions == [version.version_id]
    fetched = cleaner.hub.get_processed_version(csv_dataset.dataset_id, version.version_id)
    assert fetched.checksum == version.checksum


def test_clean_dataset_preserves_original(cleaner: DataCleaner, csv_dataset) -> None:
    original_bytes = Path(csv_dataset.raw_path).read_bytes()
    original = cleaner.hub.read_dataset(csv_dataset.dataset_id)
    cleaner.clean_dataset(
        csv_dataset.dataset_id, {"operations": ["drop_missing", "drop_duplicates"]}
    )
    assert Path(csv_dataset.raw_path).read_bytes() == original_bytes
    after = cleaner.hub.read_dataset(csv_dataset.dataset_id)
    assert after.records == original.records
    assert len(after.records) == 4


def test_clean_dataset_accepts_metadata_object(cleaner: DataCleaner, csv_dataset) -> None:
    result = cleaner.clean_dataset(csv_dataset, {"operations": ["drop_duplicates"]})
    assert result.version is not None
    assert result.quality_report.after.records == 3


def test_clean_dataset_config_from_yaml(cleaner: DataCleaner, csv_dataset, tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "clean.yaml",
        yaml.safe_dump({"operations": ["drop_missing"], "columns": ["age"]}),
    )
    result = cleaner.clean_dataset(csv_dataset.dataset_id, config_path)
    assert result.version is not None
    assert result.quality_report.after.records == 3  # only Bob (missing age) dropped


def test_clean_dataset_config_from_mapping_invalid(cleaner: DataCleaner, csv_dataset) -> None:
    with pytest.raises(DataValidationError, match="Invalid cleaning configuration"):
        cleaner.clean_dataset(csv_dataset.dataset_id, {"operations": ["not_an_operation"]})


def test_clean_dataset_unknown_id_raises(cleaner: DataCleaner) -> None:
    with pytest.raises(KeyError):
        cleaner.clean_dataset("no-such-dataset", {"operations": ["drop_missing"]})


def test_clean_dataset_drop_everything(cleaner: DataCleaner, hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "all_missing.csv", "a,b\n,\n,\n")
    dataset = hub.import_dataset(src)
    result = cleaner.clean_dataset(dataset.dataset_id, {"operations": ["drop_missing"]})
    assert result.version is not None
    assert result.version.record_count == 0
    assert result.quality_report.after.records == 0
    # Header-only CSV remains readable
    text = (Path(result.version.root) / "data" / "data.csv").read_text(encoding="utf-8")
    assert text == "a,b\n"


@pytest.mark.parametrize(
    ("filename", "content", "expected"),
    [
        ("data.json", json.dumps([{"a": 1}, {"a": 1}, {"a": 2}]), None),
        ("data.jsonl", '{"a":1}\n{"a":1}\n{"a":2}\n', None),
        ("data.txt", "hello\nhello\nworld\n", None),
    ],
)
def test_clean_dataset_other_formats(
    cleaner: DataCleaner,
    hub: DataHub,
    tmp_path: Path,
    filename: str,
    content: str,
    expected: object,
) -> None:
    src = _write(tmp_path / filename, content)
    dataset = hub.import_dataset(src)
    result = cleaner.clean_dataset(dataset.dataset_id, {"operations": ["drop_duplicates"]})
    assert result.version is not None
    assert result.quality_report.before.records == 3
    assert result.quality_report.after.records == 2
    extension = dataset.format.value
    processed = (Path(result.version.root) / "data" / f"data.{extension}").read_text(
        encoding="utf-8"
    )
    assert processed  # file was written and is non-empty


def test_clean_dataset_txt_content(cleaner: DataCleaner, hub: DataHub, tmp_path: Path) -> None:
    src = _write(tmp_path / "data.txt", "hello\nhello\nworld\n")
    dataset = hub.import_dataset(src)
    result = cleaner.clean_dataset(dataset.dataset_id, {"operations": ["drop_duplicates"]})
    text = (Path(result.version.root) / "data" / "data.txt").read_text(encoding="utf-8")
    assert text == "hello\nworld\n"


# ---------------------------------------------------------------------------
# ImageFolder cleaning
# ---------------------------------------------------------------------------


def _image_folder(tmp_path: Path) -> Path:
    root = tmp_path / "images"
    for label, name in (("cats", "a.png"), ("dogs", "b.png"), ("dogs", "c.png")):
        path = root / label / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(PNG_BYTES if name != "c.png" else PNG_BYTES + b"different")
    return root


def test_clean_imagefolder_drop_duplicate_content(
    cleaner: DataCleaner, hub: DataHub, tmp_path: Path
) -> None:
    # a.png and b.png are byte-identical -> same content hash
    root = tmp_path / "images"
    for label, name in (("cats", "a.png"), ("dogs", "b.png")):
        path = root / label / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(PNG_BYTES)
    dataset = hub.import_dataset(root)
    assert dataset.record_count == 2

    result = cleaner.clean_dataset(dataset.dataset_id, {"operations": ["drop_duplicates"]})
    assert result.version is not None
    assert result.quality_report.before.records == 2
    assert result.quality_report.after.records == 1
    assert result.version.file_count == 1
    # The original folder still contains both files
    assert len(list(root.rglob("*.png"))) == 2
    # The processed version contains exactly one image
    version_images = list((Path(result.version.root) / "data").rglob("*.png"))
    assert len(version_images) == 1


def test_clean_imagefolder_drop_all_produces_empty_version(
    cleaner: DataCleaner, hub: DataHub, tmp_path: Path
) -> None:
    root = tmp_path / "images"
    path = root / "lonely.png"  # root-level image has an empty label
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_BYTES)
    dataset = hub.import_dataset(root)

    result = cleaner.clean_dataset(
        dataset.dataset_id,
        {"operations": ["drop_missing"], "columns": ["label"]},
    )
    assert result.version is not None
    assert result.version.record_count == 0
    assert result.version.file_count == 0
    assert result.quality_report.after.records == 0


def test_clean_imagefolder_preserves_paths_and_hashes(
    cleaner: DataCleaner, hub: DataHub, tmp_path: Path
) -> None:
    root = _image_folder(tmp_path)
    dataset = hub.import_dataset(root)
    result = cleaner.clean_dataset(dataset.dataset_id, {"operations": ["normalize"]})
    assert result.version is not None
    assert result.quality_report.after.records == 3
    version_images = sorted(
        p.relative_to(Path(result.version.root) / "data").as_posix()
        for p in (Path(result.version.root) / "data").rglob("*.png")
    )
    assert version_images == ["cats/a.png", "dogs/b.png", "dogs/c.png"]
