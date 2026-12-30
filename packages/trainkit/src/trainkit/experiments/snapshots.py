"""Experiment-owned, write-once record partitions for local classifiers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..data.builder import DatasetBuildResult
from ..data.errors import DataValidationError
from ..data.formats import sha256_file
from .manager import ExperimentManager


def save_snapshot(
    manager: ExperimentManager,
    experiment_id: str,
    name: str,
    build: DatasetBuildResult,
    encoder: dict[str, Any],
    source: Path | None,
    source_checksum: str | None,
) -> int:
    """Publish the association only after both files have been written."""
    version = build.version
    directory = f"datasets/{version.version_id}"
    root = manager.artifacts.artifact_path(experiment_id, directory)
    root.mkdir(parents=True, exist_ok=False)
    splits = {"train": build.train, "validation": build.validation, "test": build.test}
    # Match DatasetBuilder's canonical JSON so a single hash covers both the
    # exact persisted bytes and the ordered partitions from the original build.
    split_file = root / "splits.json"
    with split_file.open("x", encoding="utf-8") as stream:
        json.dump(
            splits,
            stream,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    if sha256_file(split_file) != version.split_checksum:
        raise DataValidationError("Dataset split checksum mismatch during import")
    manifest = {
        "format": "trainkit-records-v1",
        "name": name,
        "version": version.version_id,
        "created_at": version.created_at.isoformat(),
        "source_format": source.suffix.lower().lstrip(".") if source else "memory",
        "source_checksum": source_checksum or version.content_checksum,
        "content_checksum": version.content_checksum,
        "split": build.metadata,
        "encoder": encoder,
    }
    data = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2).encode()
    with (root / "manifest.json").open("xb") as stream:
        stream.write(data)
    association = manager.metadata.associate_dataset(
        experiment_id,
        name,
        version.version_id,
        source_path=str(source) if source else None,
        artifact_path=f"{directory}/manifest.json",
        metadata={
            "manifest_sha256": hashlib.sha256(data).hexdigest(),
            "records": sum(version.counts.values()),
            "target_column": encoder["target_column"],
            "encoder": encoder,
            "split": build.metadata,
        },
    )
    return association["id"]


def load_snapshot(
    manager: ExperimentManager, dataset: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate the exact bytes and ordered records used to reconstruct the inputs."""
    experiment = dataset["experiment_id"]
    directory = f"datasets/{dataset['version']}"
    if dataset["artifact_path"] != f"{directory}/manifest.json":
        raise DataValidationError("Invalid dataset snapshot path")
    try:
        raw = manager.artifacts.load_artifact(experiment, dataset["artifact_path"])
        if hashlib.sha256(raw).hexdigest() != dataset["metadata"]["manifest_sha256"]:
            raise DataValidationError("Dataset manifest checksum mismatch")
        manifest = json.loads(raw)
        if (manifest["format"], manifest["name"], manifest["version"]) != (
            "trainkit-records-v1",
            dataset["name"],
            dataset["version"],
        ):
            raise DataValidationError("Dataset snapshot version mismatch")
        split_data = manager.artifacts.load_artifact(experiment, f"{directory}/splits.json")
        if hashlib.sha256(split_data).hexdigest() != manifest["split"]["split_checksum"]:
            raise DataValidationError("Dataset split checksum mismatch")
        splits = json.loads(split_data)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataValidationError("Missing or invalid dataset snapshot") from exc
    return manifest, splits
