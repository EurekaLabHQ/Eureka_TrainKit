"""Unit tests for reproducible dataset building and leakage checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trainkit.data import DataHub, DatasetBuilder, SplitRatios
from trainkit.data.errors import DataValidationError


def _records(count: int = 40) -> list[dict[str, object]]:
    return [{"id": index, "x": index / 10, "label": index % 2} for index in range(count)]


def test_custom_ratios_and_result_interfaces() -> None:
    records = _records(20)
    original = json.loads(json.dumps(records))
    result = DatasetBuilder(
        train_ratio=0.5, validation_ratio=0.25, test_ratio=0.25, random_state=7
    ).split(records)

    assert result.version.counts == {"train": 10, "validation": 5, "test": 5}
    assert len(result.train) == 10
    assert len(result.validation) == 5
    assert len(result.test) == 5
    assert result.val is result.validation
    assert result["val"] is result.validation
    assert result[0] is result.train
    train, validation, test = result
    assert train is result.train
    assert validation is result.validation
    assert test is result.test
    assert records == original
    # Returned records are independent of the input dictionaries.
    result.train[0]["x"] = "changed"
    assert records == original


def test_ratio_aliases_and_size_arguments() -> None:
    records = _records(20)
    by_aliases = DatasetBuilder().split(
        records, ratios={"train_ratio": 0.6, "val": 0.2, "test_ratio": 0.2}, seed=3
    )
    by_sizes = DatasetBuilder().split(records, test_size=0.2, val_size=0.2, random_state=3)
    assert by_aliases.version.counts == by_sizes.version.counts
    assert by_aliases.version.ratios.as_dict() == {"train": 0.6, "validation": 0.2, "test": 0.2}


def test_ratio_model_aliases_and_constructor_stratification() -> None:
    ratios = SplitRatios(train_ratio=0.5, val=0.25, test_ratio=0.25)
    assert ratios.as_dict() == {"train": 0.5, "validation": 0.25, "test": 0.25}
    configured = DatasetBuilder(stratify_column="label", random_state=3)
    result = configured.split(_records(40))
    assert result.version.stratify_column == "label"
    unstratified = configured.split(_records(40), stratify=False)
    assert unstratified.version.stratify_column is None


@pytest.mark.parametrize(
    "ratios",
    [
        {"train": 0.8, "validation": 0.1, "test": 0.2},
        {"train": 0.0, "validation": 0.5, "test": 0.5},
        {"train": -0.1, "validation": 0.6, "test": 0.5},
    ],
)
def test_invalid_ratios_are_rejected(ratios: dict[str, float]) -> None:
    with pytest.raises(DataValidationError, match="Invalid split ratios"):
        DatasetBuilder(ratios)


def test_seed_is_reproducible_and_does_not_use_global_random() -> None:
    records = _records(30)
    first = DatasetBuilder(random_state=123).split(records)
    second = DatasetBuilder(random_state=123).split(records)
    different = DatasetBuilder(random_state=456).split(records)
    assert first.version.split_checksum == second.version.split_checksum
    assert first.version.split_checksum != different.version.split_checksum
    assert first.version.random_state == 123


def test_stratified_split_preserves_global_counts_and_class_balance() -> None:
    result = DatasetBuilder(random_state=11).split(
        _records(40), ratios=(0.5, 0.25, 0.25), stratify=True
    )
    assert result.version.counts == {"train": 20, "validation": 10, "test": 10}
    for partition in (result.train, result.validation, result.test):
        assert sum(record["label"] == 0 for record in partition) == len(partition) // 2
        assert sum(record["label"] == 1 for record in partition) == len(partition) // 2
    assert result.version.stratify_column == "label"
    assert result.leakage.valid


def test_stratified_split_with_explicit_target_and_small_input() -> None:
    records = [{"feature": index, "target": index % 3} for index in range(12)]
    result = DatasetBuilder().stratified_split(
        records, target_column="target", ratios=(0.5, 0.25, 0.25), seed=4
    )
    assert sum(result.version.counts.values()) == len(records)
    assert result.version.stratify_column == "target"

    tiny = DatasetBuilder().split([{"x": 1}, {"x": 2}, {"x": 3}], ratios=(0.5, 0.25, 0.25), seed=1)
    assert sum(tiny.version.counts.values()) == 3
    assert tiny.train
    assert tiny.validation
    assert tiny.test


def test_stratification_requires_a_target() -> None:
    with pytest.raises(DataValidationError, match="Stratified splitting requires"):
        DatasetBuilder().split([{"x": 1}, {"x": 2}], stratify=True)
    with pytest.raises(DataValidationError, match="missing"):
        DatasetBuilder().split([{"x": 1}, {"x": 2}], stratify="label")


def test_group_split_keeps_groups_together() -> None:
    records = [{"group": index // 2, "x": index, "label": index % 2} for index in range(20)]
    result = DatasetBuilder().split(
        records,
        group_column="group",
        ratios=(0.5, 0.25, 0.25),
        seed=9,
    )
    groups = [
        {record["group"] for record in partition}
        for partition in (result.train, result.validation, result.test)
    ]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])
    assert result.leakage.valid


def test_group_and_feature_prevention_use_connected_components() -> None:
    records = [
        {"id": index, "group": index % 4, "x": index % 7, "label": index % 2} for index in range(9)
    ]
    result = DatasetBuilder().split(
        records,
        group_column="group",
        prevent_leakage=True,
        stratify=True,
        ratios=(0.5, 0.25, 0.25),
        seed=4,
    )
    assert result.leakage.valid
    groups = [
        {record["group"] for record in partition}
        for partition in (result.train, result.validation, result.test)
    ]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])


def test_duplicate_feature_prevention_and_leakage_detection() -> None:
    records = [
        {"id": 1, "x": 1, "label": 0},
        {"id": 2, "x": 1, "label": 1},
        {"id": 3, "x": 2, "label": 0},
        {"id": 4, "x": 3, "label": 1},
        {"id": 5, "x": 4, "label": 0},
        {"id": 6, "x": 5, "label": 1},
    ]
    result = DatasetBuilder().split(records, prevent_leakage=True, ratios=(0.5, 0.25, 0.25), seed=2)
    assert result.leakage.valid

    report = DatasetBuilder().check_leakage(
        [{"x": 1, "label": 0}],
        [{"x": 1, "label": 1}],
        [{"x": 2, "label": 0}],
        target_column="label",
    )
    assert not report.valid
    assert "feature_leakage" in {issue.code for issue in report.issues}
    assert "duplicate_across_splits" not in {issue.code for issue in report.issues}

    group_report = DatasetBuilder().check_leakage(
        [{"group": "a", "x": 1}],
        [{"group": "a", "x": 2}],
        [{"group": "b", "x": 3}],
        group_column="group",
    )
    assert not group_report.valid
    assert group_report.overlap_groups == 1
    assert "group_leakage" in {issue.code for issue in group_report.issues}


def test_target_leakage_is_rejected() -> None:
    report = DatasetBuilder().check_leakage(
        [{"x": 1, "label": 0}],
        [{"x": 2, "label": 1}],
        [{"x": 3, "label": 0}],
        target_column="label",
        feature_columns=["x", "label"],
    )
    assert not report.valid
    assert report.issues[0].code == "target_leakage"


def test_integrity_reports_errors_warnings_and_checksum() -> None:
    builder = DatasetBuilder()
    report = builder.validate_integrity(
        [{"x": 1, "label": 0}, {"x": 1, "label": 0}, {"x": None, "label": 1}]
    )
    assert report.valid
    assert report.duplicate_records == 1
    assert report.missing_values == 1
    assert report.warnings

    malformed = builder.validate_integrity([{"x": 1, "_malformed": True}])
    assert not malformed.valid
    assert malformed.malformed_records == 1
    assert not builder.validate_integrity([]).valid

    mismatch = builder.validate_integrity([{"x": 1}], expected_checksum="wrong")
    assert not mismatch.valid
    assert mismatch.errors[0].code == "checksum_mismatch"

    with pytest.raises(DataValidationError, match="integrity validation failed"):
        builder.split([{"x": 1, "_malformed": True}])


def test_versions_are_tracked_and_content_addressed() -> None:
    builder = DatasetBuilder(random_state=5)
    first = builder.split(_records(20), dataset_id="demo")
    second = builder.split(_records(20), dataset_id="demo")
    assert first.version.version == 1
    assert second.version.version == 2
    assert first.version.version_id != second.version.version_id
    assert first.version.split_checksum == second.version.split_checksum
    assert [item.version for item in builder.list_versions("demo")] == [1, 2]
    assert builder.get_version(first.version.version_id, "demo") == first.version
    assert builder.versions


def test_versions_persist_and_reload(tmp_path: Path) -> None:
    root = tmp_path / "versions"
    builder = DatasetBuilder(version_root=root, random_state=5)
    result = builder.split(_records(20), dataset_id="demo")
    version_root = Path(result.version.root)
    assert version_root is not None
    assert (version_root / "train.json").is_file()
    assert (version_root / "validation.json").is_file()
    assert (version_root / "test.json").is_file()
    assert (version_root / "metadata.json").is_file()
    assert json.loads((version_root / "train.json").read_text(encoding="utf-8"))

    reloaded = DatasetBuilder(version_root=root)
    versions = reloaded.list_versions("demo")
    assert len(versions) == 1
    assert versions[0].version_id == result.version.version_id
    assert (
        reloaded.get_version(result.version.version_id, "demo").split_checksum
        == result.version.split_checksum
    )
    next_version = reloaded.split(_records(20), dataset_id="demo")
    assert next_version.version.version == 2


def test_hub_build_preserves_original_and_cleaning_versions(tmp_path: Path) -> None:
    source = tmp_path / "data.csv"
    source.write_text("x,label\n1,0\n2,1\n3,0\n4,1\n", encoding="utf-8")
    hub = DataHub(tmp_path / "hub")
    metadata = hub.import_dataset(source)
    original_bytes = Path(metadata.raw_path).read_bytes()
    builder = DatasetBuilder(hub=hub, random_state=2)
    result = builder.build_from_hub(metadata.dataset_id, ratios=(0.5, 0.25, 0.25))

    assert result.version.dataset_id == metadata.dataset_id
    assert Path(result.version.root).parent.name == "builder_versions"
    assert Path(metadata.raw_path).read_bytes() == original_bytes
    assert hub.get_dataset(metadata.dataset_id).versions == []
    assert len(builder.list_versions(metadata.dataset_id)) == 1


def test_featureless_leakage_prevention_keeps_positive_partitions_populated() -> None:
    records = [{"id": index} for index in range(12)]
    result = DatasetBuilder().split(
        records,
        prevent_leakage=True,
        ratios=(0.5, 0.25, 0.25),
        seed=4,
    )

    assert sum(result.version.counts.values()) == len(records)
    assert result.train
    assert result.validation
    assert result.test
    assert result.leakage.valid
