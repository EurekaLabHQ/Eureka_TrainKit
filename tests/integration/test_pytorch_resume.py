"""Deterministic CPU trajectories across an epoch boundary and process restart."""

import json
import multiprocessing
from pathlib import Path

import pytest

from trainkit.training import CheckpointError, EarlyStopping, TrainingEngine
from trainkit.training.checkpoints import load_checkpoint

torch = pytest.importorskip("torch")


def _train(directory: Path, epochs: int, checkpoint: Path | None = None, patience: int = 8):
    from trainkit.models import MLP

    torch.manual_seed(19)
    model = MLP(input_dim=1, hidden_dims=[8], dropout=0.25)
    order = []

    def record_batch(module, args):
        if module.training:
            order.extend(args[0][:, 0].tolist())

    model.register_forward_pre_hook(record_batch)
    x = torch.arange(17, dtype=torch.float32).reshape(-1, 1)
    y = x[:, 0].long() % 2
    # Force epoch one to remain best, even as later gradients change the model.
    stopping = EarlyStopping(patience=patience, min_delta=100)
    engine = TrainingEngine(
        model=model,
        model_type="mlp",
        epochs=epochs,
        random_state=17,
        shuffle=True,
        batch_size=4,
        optimizer="adam",
        scheduler="step",
        scheduler_params={"gamma": 0.8},
        device="cpu",
        checkpoint_dir=directory,
        callbacks=[stopping],
    )
    payload = load_checkpoint(checkpoint, trusted=True) if checkpoint else None
    result = engine.train(x, y, validation_data=(x[:6], y[:6]), resume_payload=payload)
    trace = {
        "order": [order[i : i + len(x)] for i in range(0, len(order), len(x))],
        "history": result.history,
    }
    (directory / "trace.json").write_text(json.dumps(trace), encoding="utf-8")
    return result, stopping


def _trace(directory: Path):
    return json.loads((directory / "trace.json").read_text(encoding="utf-8"))


def test_four_epochs_match_two_plus_two_across_process_restart(tmp_path: Path) -> None:
    full, first, rest = (tmp_path / name for name in ("full", "first", "rest"))
    _train(full, 4)
    _train(first, 2)
    process = multiprocessing.get_context("spawn").Process(
        target=_train, args=(rest, 2, first / "final.pt")
    )
    process.start()
    process.join(timeout=90)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Resume process timed out")
    assert process.exitcode == 0
    expected, before, after = map(_trace, (full, first, rest))
    assert len(expected["order"]) == 4
    assert all(sorted(epoch) == list(range(17)) for epoch in expected["order"])
    assert expected["order"] == before["order"] + after["order"]
    for actual, reference in zip(
        before["history"] + after["history"], expected["history"], strict=True
    ):
        assert {"epoch", "step", "loss", "val_loss", "learning_rate"} <= reference.keys()
        assert actual == pytest.approx(reference, rel=1e-6, abs=1e-7)
    for filename in ("checkpoint_epoch_0003.pt", "checkpoint_epoch_0004.pt", "final.pt"):
        actual = load_checkpoint(rest / filename, trusted=True)
        reference = load_checkpoint(full / filename, trusted=True)
        assert reference["optimizer_state_dict"]["state"] and reference["scheduler_state_dict"]
        for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict"):
            torch.testing.assert_close(actual[key], reference[key], rtol=1e-6, atol=1e-7)
        left, right = actual["training_state"], reference["training_state"]
        assert torch.equal(left["dataloader_generator_state"], right["dataloader_generator_state"])
        torch.testing.assert_close(
            left["early_stopping"].pop("best_state_dict"),
            right["early_stopping"].pop("best_state_dict"),
        )
        assert left["early_stopping"] == right["early_stopping"]
        assert torch.equal(actual["random_state"]["torch"], reference["random_state"]["torch"])


def test_early_stopping_continues_from_periodic_checkpoint(tmp_path: Path) -> None:
    full, first, rest = (tmp_path / name for name in ("full", "first", "rest"))
    reference, _ = _train(full, 6, patience=2)
    _, initial = _train(first, 2, patience=2)
    assert initial.num_bad_epochs == 1
    resumed, restored = _train(rest, 4, first / "checkpoint_epoch_0002.pt", patience=2)
    assert resumed.epochs == reference.epochs == 3
    assert restored.should_stop and restored.num_bad_epochs == 2
    assert restored.best_score == initial.best_score
    assert restored.best_epoch == initial.best_epoch == 1
    torch.testing.assert_close(resumed.model.state_dict(), reference.model.state_dict())
    # An already triggered controller must not grant another patience window.
    terminal, stopped = _train(tmp_path / "terminal", 2, rest / "final.pt", patience=2)
    assert stopped.should_stop and terminal.history == []
    assert terminal.steps == resumed.steps and terminal.epochs == resumed.epochs
    torch.testing.assert_close(terminal.model.state_dict(), resumed.model.state_dict())


def test_best_for_inference_and_final_for_resume(tmp_path: Path) -> None:
    result, _ = _train(tmp_path, 2)
    best = load_checkpoint(tmp_path / "best.pt", trusted=True)
    final = load_checkpoint(tmp_path / "final.pt", trusted=True)
    periodic = load_checkpoint(tmp_path / "checkpoint_epoch_0002.pt", trusted=True)
    assert best["checkpoint_kind"] == "inference" and best["epoch"] == 1
    assert best["optimizer_state_dict"] is best["scheduler_state_dict"] is None
    assert final["format_version"] == 2 and final["checkpoint_kind"] == "resume"
    assert TrainingEngine(config=final["config"]).config.early_stopping.patience == 8
    assert final["epoch"] == 2 and final["step"] == 10
    for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict"):
        torch.testing.assert_close(final[key], periodic[key])
    torch.testing.assert_close(result.model.state_dict(), best["model_state_dict"])
    assert any(
        not torch.equal(v, best["model_state_dict"][k])
        for k, v in final["model_state_dict"].items()
    )
    with pytest.raises(CheckpointError, match="Inference-only"):
        _train(tmp_path / "invalid", 1, tmp_path / "best.pt")


def test_incomplete_v2_state_cannot_fall_back_to_legacy(tmp_path: Path) -> None:
    _train(tmp_path, 2)
    path = tmp_path / "final.pt"
    with pytest.raises(CheckpointError, match="configuration differs"):
        _train(tmp_path / "invalid", 1, path, patience=9)
    for key, message in [
        ("dataloader_generator_state", "DataLoader"),
        ("early_stopping", "early-stopping"),
    ]:
        payload = load_checkpoint(path, trusted=True)
        del payload["training_state"][key]
        torch.save(payload, tmp_path / "incomplete.pt")
        with pytest.raises(CheckpointError, match=message):
            _train(tmp_path / "invalid", 1, tmp_path / "incomplete.pt")
