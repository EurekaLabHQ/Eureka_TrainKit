"""Optional supervised fine-tuning engine built on shared training contracts."""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from trainkit.core.interfaces import TrainingEvent, TrainingResult
from trainkit.training.checkpoints import _json_safe
from trainkit.training.runtime import EventListener, TrainingLogger

from .config import LLMFineTuningConfig, config_for_storage, load_llm_config
from .data import DatasetFormatter
from .errors import LLMError, LLMExportError, LLMTrainingError
from .hardware import HardwareMemoryChecker
from .runtime import HuggingFaceRuntime


class SFTDataCollator:
    """Pad causal-LM examples while keeping padded labels ignored by loss."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        if not features:
            raise ValueError("cannot collate an empty SFT batch")
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = 0
        max_length = max(len(feature["input_ids"]) for feature in features)
        left = getattr(self.tokenizer, "padding_side", "right") == "left"
        input_rows: list[list[int]] = []
        label_rows: list[list[int]] = []
        mask_rows: list[list[int]] = []
        for feature in features:
            length = len(feature["input_ids"])
            padding = [int(pad_id)] * (max_length - length)
            labels = [-100] * (max_length - length)
            mask = [0] * (max_length - length)
            if left:
                input_rows.append(padding + list(feature["input_ids"]))
                label_rows.append(labels + list(feature["labels"]))
                mask_rows.append(mask + list(feature["attention_mask"]))
            else:
                input_rows.append(list(feature["input_ids"]) + padding)
                label_rows.append(list(feature["labels"]) + labels)
                mask_rows.append(list(feature["attention_mask"]) + mask)
        return {
            "input_ids": torch.tensor(input_rows, dtype=torch.long),
            "labels": torch.tensor(label_rows, dtype=torch.long),
            "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
        }


class _TrainerEventCallback:
    """Adapt Transformers callback notifications to TrainKit events."""

    def __init__(self, engine: LLMFineTuningEngine) -> None:
        self.engine = engine

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.engine._emit(
            "batch_end",
            epoch=_optional_int(getattr(state, "epoch", None)),
            step=int(getattr(state, "global_step", 0)),
            metrics=_last_metrics(getattr(state, "log_history", [])),
        )

    def on_log(
        self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        self.engine._emit(
            "training_log",
            epoch=_optional_int(getattr(state, "epoch", None)),
            step=int(getattr(state, "global_step", 0)),
            metrics=logs or {},
        )

    def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.engine._emit(
            "epoch_end",
            epoch=_optional_int(getattr(state, "epoch", None)),
            step=int(getattr(state, "global_step", 0)),
            metrics=_last_metrics(getattr(state, "log_history", [])),
        )

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        step = int(getattr(state, "global_step", 0))
        path = Path(getattr(args, "output_dir", ".")) / f"checkpoint-{step}"
        self.engine._emit(
            "checkpoint_saved",
            epoch=_optional_int(getattr(state, "epoch", None)),
            step=step,
            details={"path": str(path)},
        )

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.engine._emit(
            "trainer_completed",
            epoch=_optional_int(getattr(state, "epoch", None)),
            step=int(getattr(state, "global_step", 0)),
            metrics=_last_metrics(getattr(state, "log_history", [])),
        )


class LLMFineTuningEngine:
    """Run local LoRA supervised fine-tuning without changing the core engine.

    The engine returns the same ``TrainingResult`` and emits the same
    ``TrainingEvent`` objects as classical and PyTorch training.  Hugging Face
    dependencies are optional and are loaded only when ``train`` is called.
    """

    def __init__(
        self,
        config: str | Path | dict[str, Any] | LLMFineTuningConfig,
        *,
        runtime: Any | None = None,
        hardware_checker: HardwareMemoryChecker | None = None,
        listeners: Iterable[EventListener] | None = None,
        log_file: str | Path | None = None,
    ) -> None:
        self.config = load_llm_config(config)
        self.runtime = runtime or HuggingFaceRuntime()
        self.hardware_checker = hardware_checker or HardwareMemoryChecker()
        self.listeners = list(listeners or [])
        self.logger = TrainingLogger(log_file or self.config.output_dir / "training_log.jsonl")
        self.events: list[TrainingEvent] = []
        self.logs: list[dict[str, Any]] = []
        self._result: TrainingResult | None = None
        self._tokenizer: Any = None

    @property
    def name(self) -> str:
        return "huggingface_lora_sft"

    def train(self) -> TrainingResult:
        """Execute the complete SFT workflow and return a unified result."""

        try:
            self.runtime.ensure_available()
            memory_report = self.hardware_checker.check(
                self.config.hardware, self.config.quantization, self.config.training
            )
            self._emit(
                "train_started",
                details={
                    "experiment_name": self.config.experiment_name,
                    "backend": self.name,
                    "memory": memory_report,
                    "local_files_only": self.config.model.local_files_only,
                },
            )

            source_dataset = self.runtime.load_dataset_source(
                self.config.dataset, allow_download=self.config.allow_download
            )
            tokenizer = self.runtime.load_tokenizer(self.config.model, self.config.tokenizer)
            self._tokenizer = tokenizer
            records = list(source_dataset)
            examples = DatasetFormatter(self.config.formatting).format_records(records, tokenizer)
            train_dataset = self.runtime.dataset_from_examples(examples)
            eval_dataset = None
            if self.config.training.validation_size > 0:
                split = train_dataset.train_test_split(
                    test_size=self.config.training.validation_size,
                    seed=self.config.training.seed,
                )
                train_dataset = split["train"]
                eval_dataset = split["test"]
                self._emit(
                    "dataset_prepared",
                    details={
                        "train_records": len(train_dataset),
                        "validation_records": len(eval_dataset),
                        "max_seq_length": self.config.formatting.max_seq_length,
                    },
                )
            else:
                self._emit(
                    "dataset_prepared",
                    details={"train_records": len(train_dataset), "validation_records": 0},
                )

            model = self.runtime.load_model(
                self.config.model, self.config.quantization, memory_report["device"]
            )
            model = self.runtime.apply_lora(model, self.config.lora)
            args = self.runtime.create_training_arguments(
                self.config, num_examples=len(train_dataset)
            )
            trainer = self.runtime.create_trainer(
                model=model,
                args=args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                data_collator=SFTDataCollator(tokenizer),
                tokenizer=tokenizer,
                callbacks=[_TrainerEventCallback(self)],
            )
            output = trainer.train()
            steps = _output_value(
                output, "global_step", getattr(getattr(trainer, "state", None), "global_step", 0)
            )
            history = _json_safe(
                list(getattr(getattr(trainer, "state", None), "log_history", []) or [])
            )
            final_metrics = _output_value(output, "metrics", {}) or {}
            if not isinstance(final_metrics, dict):
                final_metrics = dict(final_metrics)
            final_record = _json_safe(
                {"epoch": self.config.training.epochs, "step": int(steps or 0), **final_metrics}
            )
            if not history or history[-1] != final_record:
                history.append(final_record)

            adapter_dir = self.config.adapter_directory
            self.runtime.save_adapter(trainer, model, tokenizer, adapter_dir)
            with (adapter_dir / "trainkit_llm_config.json").open("w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "config": _json_safe(config_for_storage(self.config)),
                        "license_notice": LICENSE_NOTICE,
                    },
                    handle,
                    indent=2,
                    ensure_ascii=False,
                )
            checkpoints = _checkpoint_directories(self.config.checkpoint_directory)
            checkpoints.append(str(adapter_dir))
            self._emit(
                "adapter_saved",
                step=int(steps or 0),
                details={"path": str(adapter_dir), "format": "peft_lora_adapter"},
            )
            self._emit(
                "train_completed",
                epoch=_optional_int(getattr(getattr(trainer, "state", None), "epoch", None))
                or math.ceil(self.config.training.epochs),
                step=int(steps or 0),
                metrics=final_metrics,
                details={"adapter_dir": str(adapter_dir), "checkpoints": checkpoints},
            )
            result = TrainingResult(
                model=model,
                metadata={
                    "framework": "transformers",
                    "model_type": "lora",
                    "backend": self.name,
                    "config": config_for_storage(self.config),
                    "memory": memory_report,
                    "adapter_dir": str(adapter_dir),
                    "export_format": "peft_lora_adapter",
                    "base_model": self.config.model.source,
                    "early_stopped": False,
                },
                history=history,
                events=list(self.events),
                checkpoints=checkpoints,
                logs=list(self.logs),
                epochs=math.ceil(self.config.training.epochs),
                steps=int(steps or 0),
            )
            self._result = result
            return result
        except LLMError as exc:
            self._emit("train_failed", details=exc.to_dict())
            raise
        except Exception as exc:
            error = LLMTrainingError(f"LLM fine-tuning failed: {exc}", code="llm_training_failed")
            self._emit("train_failed", details=error.to_dict())
            raise error from exc

    def export_adapter(self, destination: str | Path) -> Path:
        """Export the saved PEFT adapter and tokenizer without merging weights."""

        if self._result is None:
            raise LLMExportError(
                "No trained adapter is available in this engine instance; train or load an experiment first.",
                code="llm_adapter_not_available",
            )
        source = Path(self._result.metadata["adapter_dir"])
        return export_adapter_directory(
            source,
            destination,
            metadata={
                "base_model": self._result.metadata.get("base_model"),
                "config": self._result.metadata.get("config", {}),
                "license_notice": LICENSE_NOTICE,
            },
        )

    def _emit(
        self,
        event_type: str,
        *,
        epoch: int | None = None,
        step: int | None = None,
        metrics: Mapping[str, Any] | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> TrainingEvent:
        numeric_metrics: dict[str, float] = {}
        for key, value in dict(metrics or {}).items():
            try:
                numeric_metrics[key] = float(value)
            except (TypeError, ValueError):
                continue
        event = TrainingEvent(
            event_type=event_type,
            epoch=epoch,
            step=step,
            metrics=numeric_metrics,
            details=_json_safe(dict(details or {})),
        )
        self.events.append(event)
        record = event.to_dict()
        self.logs.append(record)
        self.logger.write(record)
        for listener in tuple(self.listeners):
            try:
                listener(event)
            except Exception:
                continue
        return event


LICENSE_NOTICE = (
    "Adapter export does not grant rights to the base model or dataset. Verify the "
    "base-model and dataset licenses, attribution requirements, and redistribution "
    "terms before sharing. Do not merge or redistribute the base model without its license."
)


def export_adapter_directory(
    source: str | Path, destination: str | Path, *, metadata: Mapping[str, Any] | None = None
) -> Path:
    """Copy an adapter directory to a new destination with licensing metadata."""

    source_path = Path(source)
    destination_path = Path(destination)
    if not source_path.is_dir():
        raise LLMExportError(
            f"Adapter directory does not exist: {source_path}", code="llm_adapter_not_found"
        )
    if source_path.resolve() == destination_path.resolve():
        return destination_path
    if destination_path.exists() and not destination_path.is_dir():
        raise LLMExportError(
            f"Export output path is not a directory: {destination_path}",
            code="llm_export_output_invalid",
            details={"path": str(destination_path)},
        )
    try:
        destination_path.resolve().relative_to(source_path.resolve())
    except ValueError:
        pass
    else:
        raise LLMExportError(
            "Export destination cannot be inside the source adapter directory",
            code="llm_export_output_invalid",
            details={"source": str(source_path), "destination": str(destination_path)},
        )
    if destination_path.exists() and any(destination_path.iterdir()):
        raise LLMExportError(
            f"Refusing to overwrite non-empty export directory: {destination_path}",
            code="llm_export_output_exists",
            details={"path": str(destination_path)},
        )
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(source_path, destination_path, dirs_exist_ok=True)
        with (destination_path / "trainkit_llm_export.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "format": "peft_lora_adapter",
                    "license_notice": LICENSE_NOTICE,
                    "metadata": _json_safe(dict(metadata or {})),
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )
    except OSError as exc:
        raise LLMExportError(
            f"Could not export adapter to {destination_path}: {exc}", code="llm_export_failed"
        ) from exc
    return destination_path


def _output_value(output: Any, name: str, default: Any = None) -> Any:
    if isinstance(output, dict):
        return output.get(name, default)
    return getattr(output, name, default)


def _last_metrics(history: Any) -> dict[str, Any]:
    if not history:
        return {}
    last = history[-1]
    return dict(last) if isinstance(last, dict) else {}


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _checkpoint_directories(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    return [str(path) for path in sorted(directory.glob("checkpoint-*")) if path.is_dir()]


__all__ = [
    "LICENSE_NOTICE",
    "LLMFineTuningEngine",
    "SFTDataCollator",
    "export_adapter_directory",
]
