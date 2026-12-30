"""Regression tests for the trusted-local checkpoint boundary."""

import pickle
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from trainkit.experiments.service import TrainKitService
from trainkit.models import PyTorchModelAdapter, SklearnModelAdapter
from trainkit.training.checkpoints import load_checkpoint, restore_sklearn_checkpoint
from trainkit.training.errors import CheckpointError


@pytest.mark.parametrize("adapter_type", [SklearnModelAdapter, PyTorchModelAdapter])
def test_adapter_rejects_untrusted_and_remote_files(adapter_type, tmp_path, monkeypatch):
    adapter = adapter_type()
    path = tmp_path / "model.bin"
    path.touch()
    torch = Mock()
    loader = Mock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(pickle, "load", loader)
    with pytest.raises(CheckpointError, match="trusted=True"):
        adapter.load(path)
    with pytest.raises(CheckpointError, match="trusted=True"):
        adapter.load(path, trusted=False)
    with pytest.raises(CheckpointError, match="local"):
        adapter.load(Path("https://host/model.bin"), trusted=True)
    loader.assert_not_called()
    torch.load.assert_not_called()


@pytest.mark.parametrize("suffix", [".pkl", ".pt", ".pth"])
def test_requires_trust_before_deserialization(tmp_path, monkeypatch, suffix):
    path = tmp_path / f"model{suffix}"
    path.touch()
    torch = Mock()
    loader = Mock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(pickle, "load", loader)
    with pytest.raises(CheckpointError, match="trusted=True"):
        load_checkpoint(path)
    loader.assert_not_called()
    torch.load.assert_not_called()


@pytest.mark.parametrize("path", ["https://host/m.pt", Path("s3://bucket/m.pt"), r"\\host\m.pkl"])
def test_trust_does_not_enable_remote_paths(path):
    with pytest.raises(CheckpointError, match="local"):
        load_checkpoint(path, trusted=True)


def test_pickle_and_nested_estimator_require_separate_trust(tmp_path):
    path = tmp_path / "local.pkl"
    path.write_bytes(pickle.dumps({"model_weights": pickle.dumps("estimator")}))
    payload = load_checkpoint(path, trusted=True)
    with pytest.raises(CheckpointError, match="trusted=True"):
        restore_sklearn_checkpoint(payload)
    assert restore_sklearn_checkpoint(payload, trusted=True) == "estimator"


def test_service_confines_registered_paths(tmp_path, monkeypatch):
    service = TrainKitService(tmp_path)
    record = {"created_at": 1, "path": "checkpoints/run/final.pkl"}
    monkeypatch.setattr(service.manager, "get_checkpoints", lambda _: [record])
    store = service.manager.artifacts
    local = store.save_artifact("exp", record["path"], b"")
    assert service._checkpoint_path("exp")[1] == local.resolve()
    outside = store.save_artifact("exp", "other.pkl", b"")
    for path in (str(outside), "other.pkl", "checkpoints/../other.pkl", "s3://bucket/m.pt"):
        record["path"] = path
        with pytest.raises(ValueError, match="checkpoint"):
            service._checkpoint_path("exp")


def test_service_rejects_symlink_escape(tmp_path, monkeypatch):
    service = TrainKitService(tmp_path)
    record = {"created_at": 1, "path": "checkpoints/link.pkl"}
    monkeypatch.setattr(service.manager, "get_checkpoints", lambda _: [record])
    link = service.manager.artifacts.artifact_path("exp", record["path"])
    link.parent.mkdir(parents=True)
    target = tmp_path / "outside.pkl"
    target.touch()
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ValueError, match="redirect through links"):
        service._checkpoint_path("exp")
