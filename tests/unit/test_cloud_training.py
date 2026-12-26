"""Offline tests for cloud training job translation and safety checks."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from trainkit.cloud import CloudConfigurationError, CloudJobService, CloudResourceConfig
from trainkit.cloud.training import CloudTrainingService


def _config(tmp_path: Path) -> dict:
    (tmp_path / "data.csv").write_text(
        "feature,label\n1,no\n2,yes\n3,no\n4,yes\n", encoding="utf-8"
    )
    return {
        "project": {"name": "cloud-test", "root": str(tmp_path)},
        "dataset": {
            "name": "small-data",
            "source_type": "csv",
            "source": "data.csv",
            "target_column": "label",
        },
        "model": {"name": "logistic_regression", "framework": "sklearn"},
        "training": {"epochs": 1},
        "hardware": {"device": "cpu"},
        "evaluation": {"metrics": ["accuracy"]},
    }


def _service(tmp_path: Path) -> CloudTrainingService:
    return CloudTrainingService(CloudJobService(tmp_path / "jobs"), workspace=tmp_path)


def test_build_job_rewrites_paths_and_packages_worker(tmp_path: Path) -> None:
    service = _service(tmp_path)
    job = service.build_job(_config(tmp_path))

    assert (
        job.command == "python3 /workspace/trainkit_cloud_worker.py /workspace/training_config.json"
    )
    assert job.config.sandbox_size == "2x4"
    assert job.config.egress_mode == "deny_all"
    assert job.artifacts[0].remote_path == "/workspace/artifacts"
    assert {item.remote_path for item in job.files} == {
        "/workspace/trainkit_cloud_worker.py",
        "/workspace/training_config.json",
        "/workspace/data/dataset.csv",
    }
    config_file = next(
        item for item in job.files if item.remote_path.endswith("training_config.json")
    )
    values = json.loads(config_file.local_path.read_text(encoding="utf-8"))
    assert values["project"]["root"] == "/workspace"
    assert values["dataset"]["source"] == "/workspace/data/dataset.csv"
    assert values["hardware"]["device"] == "cpu"
    assert str(tmp_path) not in json.dumps(values)


def test_memory_dataset_is_written_as_an_upload(tmp_path: Path) -> None:
    values = _config(tmp_path)
    values["dataset"] = {
        "name": "memory-data",
        "source_type": "memory",
        "source": "memory",
        "target_column": "label",
        "options": {"records": [{"feature": 1, "label": "no"}, {"feature": 2, "label": "yes"}]},
    }
    job = _service(tmp_path).build_job(values)
    data_file = next(item for item in job.files if item.remote_path.startswith("/workspace/data/"))
    assert json.loads(data_file.local_path.read_text(encoding="utf-8"))[0]["label"] == "no"


def test_cnn_gpu_hf_and_imagefolder_are_rejected(tmp_path: Path) -> None:
    service = _service(tmp_path)
    cnn = deepcopy(_config(tmp_path))
    cnn["model"] = {"name": "cnn", "framework": "pytorch"}
    with pytest.raises(CloudConfigurationError):
        service.build_job(cnn)

    gpu = _config(tmp_path)
    gpu["hardware"]["device"] = "cuda"
    with pytest.raises(CloudConfigurationError):
        service.build_job(gpu)

    hf = _config(tmp_path)
    hf["dataset"]["source_type"] = "hf"
    hf["dataset"]["source"] = "org/dataset"
    with pytest.raises(CloudConfigurationError):
        service.build_job(hf)

    image_folder = _config(tmp_path)
    image_folder["dataset"]["source"] = str(tmp_path)
    with pytest.raises(CloudConfigurationError):
        service.build_job(image_folder)


def test_setup_commands_require_explicit_network_and_cost_opt_in(tmp_path: Path) -> None:
    resource = CloudResourceConfig(
        setup_commands=["python -m pip install scikit-learn"],
        egress_mode="allowlist",
        egress_destinations=["pypi.org"],
        free_hours_only=False,
        allow_paid=True,
        budget_usd=1.0,
        cost_confirmed=True,
    )
    service = _service(tmp_path)
    with pytest.raises(CloudConfigurationError):
        service.build_job(_config(tmp_path), resource_config=resource)
    job = service.build_job(
        _config(tmp_path), resource_config=resource, allow_dependency_install=True
    )
    assert job.config.setup_commands == ["python -m pip install scikit-learn"]
