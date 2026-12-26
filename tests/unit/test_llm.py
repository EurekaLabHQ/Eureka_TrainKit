"""Mock-based tests for the optional LLM SFT backend (no model downloads)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trainkit.experiments.service import TrainKitService
from trainkit.llm.config import (
    DatasetFormattingConfig,
    DatasetSourceConfig,
    HardwareConfig,
    LLMFineTuningConfig,
    ModelSourceConfig,
    TrainingConfig,
    load_llm_config,
)
from trainkit.llm.data import DatasetFormatter
from trainkit.llm.errors import LLMConfigurationError, LLMMemoryError
from trainkit.llm.hardware import HardwareMemoryChecker
from trainkit.llm.trainer import LLMFineTuningEngine


class FakeTokenizer:
    eos_token_id = 99
    pad_token_id = 0
    padding_side = "right"

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {
            "input_ids": [
                int(item) if item.lstrip("-").isdigit() else len(item) for item in text.split()
            ]
            if text
            else []
        }

    def save_pretrained(self, directory: str) -> None:
        Path(directory, "tokenizer_config.json").write_text("{}", encoding="utf-8")


class FakeDataset:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def __iter__(self):
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def train_test_split(self, test_size: float, seed: int) -> dict[str, FakeDataset]:
        del seed
        split = max(1, int(len(self.rows) * (1 - test_size)))
        return {"train": FakeDataset(self.rows[:split]), "test": FakeDataset(self.rows[split:])}


class FakeModel:
    def save_pretrained(self, directory: str) -> None:
        Path(directory, "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA"}), encoding="utf-8"
        )


class FakeTrainer:
    def __init__(self, callbacks: list) -> None:
        self.callbacks = callbacks
        self.state = SimpleNamespace(
            log_history=[{"epoch": 1, "step": 1, "loss": 0.5}],
            global_step=1,
            epoch=1,
        )

    def train(self):
        args = SimpleNamespace(output_dir="unused")
        for callback in self.callbacks:
            callback.on_step_end(args, self.state, None)
            callback.on_train_end(args, self.state, None)
        return SimpleNamespace(global_step=1, metrics={"train_loss": 0.25, "epoch": 1})


class FakeRuntime:
    def __init__(self) -> None:
        self.examples: list[dict] = []
        self.loaded_devices: list[str] = []

    def ensure_available(self):
        return SimpleNamespace()

    def load_dataset_source(self, config, *, allow_download: bool):
        return FakeDataset(list(config.records or []))

    def load_tokenizer(self, model, tokenizer):
        return FakeTokenizer()

    def dataset_from_examples(self, examples: list[dict]) -> FakeDataset:
        self.examples = examples
        return FakeDataset(examples)

    def load_model(self, model, quantization, device: str) -> FakeModel:
        self.loaded_devices.append(device)
        return FakeModel()

    def apply_lora(self, model, config):
        return model

    def create_training_arguments(self, config, *, num_examples=None):
        return SimpleNamespace(output_dir=str(config.checkpoint_directory))

    def create_trainer(self, *, callbacks: list, **kwargs) -> FakeTrainer:
        return FakeTrainer(callbacks)

    def save_adapter(self, trainer, model, tokenizer, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(directory))
        tokenizer.save_pretrained(str(directory))


class FakeHardwareChecker:
    def check(self, hardware, quantization, training) -> dict:
        return {"device": "cpu", "status": "verified", "available_memory_bytes": 10**9}


def make_config(tmp_path: Path) -> LLMFineTuningConfig:
    return LLMFineTuningConfig(
        experiment_name="mock-sft",
        model=ModelSourceConfig(source="mock-model"),
        dataset=DatasetSourceConfig(
            records=[
                {"prompt": "1 2", "completion": "3 4"},
                {"prompt": "5 6", "completion": "7 8"},
            ]
        ),
        formatting=DatasetFormattingConfig(max_seq_length=16),
        training=TrainingConfig(epochs=1, batch_size=1),
        hardware=HardwareConfig(
            device="cpu", estimated_training_memory_bytes=1024, memory_safety_margin=1.1
        ),
        output_dir=tmp_path / "output",
    )


def test_mock_sft_workflow_uses_shared_result_and_exports_adapter(tmp_path: Path) -> None:
    runtime = FakeRuntime()
    engine = LLMFineTuningEngine(
        make_config(tmp_path), runtime=runtime, hardware_checker=FakeHardwareChecker()
    )

    result = engine.train()

    assert result.metadata["model_type"] == "lora"
    assert result.steps == 1
    assert result.final_metrics["train_loss"] == 0.25
    assert {event.event_type for event in result.events} >= {
        "train_started",
        "dataset_prepared",
        "adapter_saved",
        "train_completed",
    }
    assert any(-100 in example["labels"] for example in runtime.examples)
    assert "records" not in result.metadata["config"]["dataset"]
    assert Path(result.metadata["adapter_dir"], "adapter_config.json").is_file()
    assert Path(result.metadata["adapter_dir"], "trainkit_llm_config.json").is_file()

    exported = engine.export_adapter(tmp_path / "exported")
    assert (exported / "adapter_config.json").is_file()
    assert (exported / "tokenizer_config.json").is_file()
    assert (exported / "trainkit_llm_export.json").is_file()


def test_service_persists_llm_experiment_and_exports_after_restart(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    service = TrainKitService(workspace)
    outcome = service.start_llm(
        make_config(tmp_path), runtime=FakeRuntime(), hardware_checker=FakeHardwareChecker()
    )

    details = service.manager.history(outcome.experiment_id)
    assert details["status"] == "completed"
    assert details["datasets"]
    assert details["checkpoints"][-1]["metadata"]["export_format"] == "peft_lora_adapter"
    stored_llm = details["config"]["model"]["hyperparameters"]["llm"]
    assert "records" not in stored_llm["dataset"]
    assert stored_llm["dataset"]["record_count"] == 2
    assert details["config"]["dataset"]["options"]["record_count"] == 2

    # A new service instance reads the same SQLite metadata and artifact directory.
    restarted = TrainKitService(workspace)
    exported = restarted.export_llm_adapter(outcome.experiment_id, tmp_path / "service-export")
    assert Path(exported["output"], "adapter_config.json").is_file()


def test_formatter_masks_chat_context_and_truncates_completion() -> None:
    formatter = DatasetFormatter(DatasetFormattingConfig(max_seq_length=4))
    examples = formatter.format_records(
        [
            {
                "messages": [
                    {"role": "user", "content": "1 2"},
                    {"role": "assistant", "content": "3 4"},
                ]
            }
        ],
        FakeTokenizer(),
    )
    assert examples[0]["labels"].count(-100) >= 1
    assert len(examples[0]["input_ids"]) == 4
    assert all(label != -100 for label in examples[0]["labels"][-2:])

    truncated = formatter.format_records(
        [{"prompt": "1", "completion": "2 3 4 5"}], FakeTokenizer()
    )
    assert len(truncated[0]["input_ids"]) == 4
    assert truncated[0]["labels"][0] != -100


def test_hub_download_requires_explicit_confirmation(tmp_path: Path) -> None:
    with pytest.raises(LLMConfigurationError):
        load_llm_config(
            {
                "model": {"source": "org/model", "local_files_only": False},
                "dataset": {"records": [{"prompt": "1", "completion": "2"}]},
            }
        )


def test_memory_check_fails_closed_without_estimate() -> None:
    class Detector:
        def select(self, device, required=False):
            from trainkit.hardware.models import HardwareInfo

            return HardwareInfo("cpu", True, "pytorch")

    checker = HardwareMemoryChecker(detector=Detector(), memory_probe=lambda device: 10**9)
    config = make_config(Path("unused"))
    with pytest.raises(LLMMemoryError) as error:
        checker.check(
            config.hardware.model_copy(update={"estimated_training_memory_bytes": None}),
            config.quantization,
            config.training,
        )
    assert error.value.code == "llm_memory_estimate_required"


def test_quantization_is_rejected_on_cpu() -> None:
    from trainkit.hardware.models import HardwareInfo
    from trainkit.llm.config import QuantizationConfig
    from trainkit.llm.errors import LLMDependencyError

    class Detector:
        def select(self, device, required=False):
            return HardwareInfo("cpu", True, "pytorch")

    checker = HardwareMemoryChecker(detector=Detector(), memory_probe=lambda device: 10**9)
    config = make_config(Path("unused"))
    with pytest.raises(LLMDependencyError) as error:
        checker.check(
            config.hardware,
            QuantizationConfig(load_in_8bit=True),
            config.training,
        )
    assert error.value.code == "llm_unsupported_quantization"


def test_hub_dataset_loader_never_calls_network_without_confirmation() -> None:
    from trainkit.llm.errors import LLMConfigurationError
    from trainkit.llm.runtime import HuggingFaceRuntime

    class Datasets:
        def load_dataset(self, *args, **kwargs):
            raise AssertionError("network loader must not be called")

    runtime = HuggingFaceRuntime()
    runtime.ensure_available = lambda: SimpleNamespace(datasets=Datasets())
    config = DatasetSourceConfig(source="org/data", source_type="hf")
    with pytest.raises(LLMConfigurationError):
        runtime.load_dataset_source(config, allow_download=False)


def test_export_refuses_to_overwrite_non_empty_directory(tmp_path: Path) -> None:
    from trainkit.llm.errors import LLMExportError
    from trainkit.llm.trainer import export_adapter_directory

    source = tmp_path / "source"
    source.mkdir()
    (source / "adapter_config.json").write_text("{}", encoding="utf-8")
    destination = tmp_path / "destination"
    destination.mkdir()
    (destination / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(LLMExportError):
        export_adapter_directory(source, destination)
    assert (destination / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_warmup_ratio_is_translated_for_warmup_steps_versions(tmp_path: Path) -> None:
    from trainkit.llm.runtime import HuggingFaceRuntime

    class Arguments:
        def __init__(self, output_dir, warmup_steps=0, **kwargs):
            self.output_dir = output_dir
            self.warmup_steps = warmup_steps

    runtime = HuggingFaceRuntime()
    runtime._modules = SimpleNamespace(transformers=SimpleNamespace(TrainingArguments=Arguments))
    config = make_config(tmp_path).model_copy(
        update={"training": TrainingConfig(epochs=2, warmup_ratio=0.5)}
    )
    args = runtime.create_training_arguments(config, num_examples=4)
    assert args.warmup_steps == 4


def test_collator_pads_labels_with_ignore_index() -> None:
    pytest.importorskip("torch")

    from trainkit.llm.trainer import SFTDataCollator

    batch = SFTDataCollator(FakeTokenizer())(
        [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]},
            {"input_ids": [3], "attention_mask": [1], "labels": [3]},
        ]
    )
    assert batch["input_ids"].shape == (2, 2)
    assert batch["labels"][1, 1].item() == -100
    assert batch["attention_mask"][1, 1].item() == 0
