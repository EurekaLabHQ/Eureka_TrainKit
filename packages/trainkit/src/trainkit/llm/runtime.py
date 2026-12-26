"""Lazy Hugging Face runtime adapter for optional LLM fine-tuning."""

from __future__ import annotations

import importlib
import inspect
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .config import (
    DatasetSourceConfig,
    LLMFineTuningConfig,
    ModelSourceConfig,
    QuantizationConfig,
    TokenizerConfig,
)
from .errors import (
    LLMConfigurationError,
    LLMDataError,
    LLMDependencyError,
    LLMTrainingError,
)


class HuggingFaceRuntime:
    """Encapsulate all external Hugging Face operations behind one adapter.

    Tests can inject a fake runtime into the engine.  No Hugging Face package is
    imported when this module is imported.
    """

    def __init__(self) -> None:
        self._modules: SimpleNamespace | None = None

    def ensure_available(self) -> SimpleNamespace:
        if self._modules is not None:
            return self._modules
        missing: list[str] = []
        import_errors: dict[str, str] = {}
        modules: dict[str, Any] = {}
        for name in ("torch", "transformers", "datasets", "peft"):
            try:
                modules[name] = importlib.import_module(name)
            except Exception as exc:
                missing.append(name)
                import_errors[name] = str(exc) or type(exc).__name__
        if missing:
            raise LLMDependencyError(
                "LLM fine-tuning requires optional dependencies: "
                + ", ".join(missing)
                + ". Install them with 'pip install eureka-trainkit[llm]'.",
                details={"packages": missing, "extra": "llm", "import_errors": import_errors},
            )
        self._modules = SimpleNamespace(**modules)
        return self._modules

    def load_dataset_source(self, config: DatasetSourceConfig, *, allow_download: bool) -> Any:
        datasets = self.ensure_available().datasets
        if config.records is not None:
            records = config.records[: config.max_records] if config.max_records else config.records
            return datasets.Dataset.from_list(records)
        if config.source is None:
            raise LLMDataError("Dataset source is missing", code="llm_dataset_source_missing")

        if config.source_type == "hf":
            if config.local_files_only or not allow_download:
                raise LLMConfigurationError(
                    "Hub dataset access requires dataset.source_type='hf', "
                    "dataset.local_files_only=false, and top-level allow_download=true. "
                    "Use a local dataset or inspect the cached data explicitly.",
                    code="llm_download_confirmation_required",
                    details={"source": config.source},
                )
            kwargs: dict[str, Any] = {
                "name": config.name,
                "split": config.split,
                "revision": config.revision,
                "trust_remote_code": config.trust_remote_code,
            }
            kwargs = {key: value for key, value in kwargs.items() if value is not None}
            try:
                dataset = datasets.load_dataset(config.source, **kwargs)
            except Exception as exc:
                raise LLMDataError(
                    f"Could not load Hub dataset {config.source!r}: {exc}",
                    code="llm_dataset_load_failed",
                    details={"source": config.source},
                ) from exc
        else:
            path = Path(config.source)
            if not path.is_file():
                raise LLMDataError(
                    f"Local dataset file does not exist: {path}. Hub datasets must use "
                    "source_type='hf' and explicit download confirmation.",
                    code="llm_dataset_not_found",
                    details={"path": str(path)},
                )
            suffix = path.suffix.lower()
            if suffix == ".csv":
                kind = "csv"
            elif suffix in {".json", ".jsonl"}:
                kind = "json"
            else:
                raise LLMDataError(
                    f"Unsupported SFT dataset format {suffix!r}; use CSV, JSON, or JSONL.",
                    code="llm_unsupported_dataset_format",
                    details={"path": str(path)},
                )
            try:
                dataset = datasets.load_dataset(kind, data_files=str(path), split="train")
            except Exception as exc:
                raise LLMDataError(
                    f"Could not load local dataset {path}: {exc}",
                    code="llm_dataset_load_failed",
                    details={"path": str(path)},
                ) from exc

        if config.max_records is not None:
            dataset = dataset.select(range(min(config.max_records, len(dataset))))
        return dataset

    def dataset_from_examples(self, examples: list[dict[str, list[int]]]) -> Any:
        return self.ensure_available().datasets.Dataset.from_list(examples)

    def load_tokenizer(self, model: ModelSourceConfig, tokenizer: TokenizerConfig) -> Any:
        transformers = self.ensure_available().transformers
        source = tokenizer.name_or_path or model.source
        kwargs: dict[str, Any] = {
            "local_files_only": model.local_files_only,
            "use_fast": tokenizer.use_fast,
        }
        if model.revision:
            kwargs["revision"] = model.revision
        if model.trust_remote_code:
            kwargs["trust_remote_code"] = True
        try:
            loaded = transformers.AutoTokenizer.from_pretrained(source, **kwargs)
        except Exception as exc:
            raise LLMDataError(
                f"Could not load tokenizer from {source!r}: {exc}",
                code="llm_tokenizer_load_failed",
                details={"source": source, "local_files_only": model.local_files_only},
            ) from exc
        loaded.padding_side = tokenizer.padding_side
        return loaded

    def load_model(
        self,
        model: ModelSourceConfig,
        quantization: QuantizationConfig,
        device: str,
    ) -> Any:
        modules = self.ensure_available()
        kwargs: dict[str, Any] = {"local_files_only": model.local_files_only}
        if model.revision:
            kwargs["revision"] = model.revision
        if model.trust_remote_code:
            kwargs["trust_remote_code"] = True
        dtype = self._torch_dtype(modules.torch, model.torch_dtype, device)
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        if quantization.enabled:
            if device != "cuda":
                raise LLMConfigurationError(
                    "Quantization is only supported on resolved NVIDIA CUDA devices.",
                    code="llm_unsupported_quantization",
                    details={"device": device},
                )
            kwargs["device_map"] = "auto"
            kwargs["load_in_8bit"] = quantization.load_in_8bit
            kwargs["load_in_4bit"] = quantization.load_in_4bit
        try:
            return modules.transformers.AutoModelForCausalLM.from_pretrained(model.source, **kwargs)
        except Exception as exc:
            raise LLMTrainingError(
                f"Could not load model from {model.source!r}: {exc}",
                code="llm_model_load_failed",
                details={"source": model.source, "local_files_only": model.local_files_only},
            ) from exc

    @staticmethod
    def _torch_dtype(torch: Any, requested: str, device: str) -> Any:
        if requested == "auto":
            return None
        if requested == "float16" and device != "cuda":
            raise LLMConfigurationError(
                f"Model dtype float16 is not supported on resolved device {device!r}.",
                code="llm_unsupported_mixed_precision",
                details={"device": device, "dtype": requested},
            )
        if requested == "bfloat16" and device not in {"cuda", "rocm", "xpu"}:
            raise LLMConfigurationError(
                f"Model dtype bfloat16 is not verified on resolved device {device!r}.",
                code="llm_unsupported_mixed_precision",
                details={"device": device, "dtype": requested},
            )
        return getattr(torch, requested)

    def apply_lora(self, model: Any, config: Any) -> Any:
        peft = self.ensure_available().peft
        try:
            lora_config = peft.LoraConfig(**config.model_dump())
            return peft.get_peft_model(model, lora_config)
        except Exception as exc:
            raise LLMTrainingError(
                f"Could not apply LoRA adapter: {exc}",
                code="llm_lora_failed",
                details={"lora": config.model_dump()},
            ) from exc

    def create_training_arguments(
        self, config: LLMFineTuningConfig, *, num_examples: int | None = None
    ) -> Any:
        transformers = self.ensure_available().transformers
        training = config.training
        parameters = inspect.signature(transformers.TrainingArguments.__init__).parameters
        kwargs: dict[str, Any] = {
            "output_dir": str(config.checkpoint_directory),
            "num_train_epochs": training.epochs,
            "per_device_train_batch_size": training.batch_size,
            "gradient_accumulation_steps": training.gradient_accumulation_steps,
            "learning_rate": training.learning_rate,
            "weight_decay": training.weight_decay,
            "logging_strategy": "steps",
            "logging_steps": training.logging_steps,
            "save_strategy": config.checkpoint.save_strategy,
            "save_steps": config.checkpoint.save_steps,
            "save_total_limit": config.checkpoint.save_total_limit,
            "seed": training.seed,
            "fp16": training.fp16,
            "bf16": training.bf16,
            "remove_unused_columns": False,
            "report_to": [],
            "dataloader_num_workers": 0,
            "disable_tqdm": False,
        }
        if "warmup_ratio" in parameters:
            kwargs["warmup_ratio"] = training.warmup_ratio
        elif "warmup_steps" in parameters:
            if training.warmup_ratio and num_examples is None:
                raise LLMConfigurationError(
                    "This Transformers version requires warmup_steps; provide the dataset size "
                    "so warmup_ratio can be converted without being ignored.",
                    code="llm_training_arguments_invalid",
                )
            if training.warmup_ratio:
                steps_per_epoch = max(
                    1,
                    math.ceil(
                        num_examples / (training.batch_size * training.gradient_accumulation_steps)
                    ),
                )
                total_steps = training.max_steps or math.ceil(steps_per_epoch * training.epochs)
                kwargs["warmup_steps"] = int(total_steps * training.warmup_ratio)
            else:
                kwargs["warmup_steps"] = 0
        elif training.warmup_ratio:
            raise LLMConfigurationError(
                "The installed Transformers version supports neither warmup_ratio nor warmup_steps.",
                code="llm_training_arguments_invalid",
            )
        if training.max_steps is not None:
            kwargs["max_steps"] = training.max_steps
        if training.validation_size > 0:
            if "eval_strategy" in parameters:
                kwargs["eval_strategy"] = "steps"
                kwargs["eval_steps"] = training.logging_steps
            elif "evaluation_strategy" in parameters:
                kwargs["evaluation_strategy"] = "steps"
                kwargs["eval_steps"] = training.logging_steps
            else:
                raise LLMConfigurationError(
                    "The installed Transformers version does not support evaluation strategy arguments.",
                    code="llm_training_arguments_invalid",
                )
        accepts_extra = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        )
        unsupported = [] if accepts_extra else sorted(set(kwargs) - set(parameters))
        if unsupported:
            raise LLMConfigurationError(
                "The installed Transformers version does not support: " + ", ".join(unsupported),
                code="llm_training_arguments_invalid",
                details={"arguments": unsupported},
            )
        try:
            return transformers.TrainingArguments(**kwargs)
        except Exception as exc:
            raise LLMConfigurationError(
                f"Transformers rejected the training arguments: {exc}",
                code="llm_training_arguments_invalid",
                details={"arguments": sorted(kwargs)},
            ) from exc

    def create_trainer(
        self,
        *,
        model: Any,
        args: Any,
        train_dataset: Any,
        eval_dataset: Any,
        data_collator: Any,
        tokenizer: Any,
        callbacks: list[Any],
    ) -> Any:
        transformers = self.ensure_available().transformers
        kwargs: dict[str, Any] = {
            "model": model,
            "args": args,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "data_collator": data_collator,
            "callbacks": callbacks,
        }
        parameters = inspect.signature(transformers.Trainer.__init__).parameters
        if "processing_class" in parameters:
            kwargs["processing_class"] = tokenizer
        else:
            kwargs["tokenizer"] = tokenizer
        try:
            return transformers.Trainer(**kwargs)
        except Exception as exc:
            raise LLMTrainingError(
                f"Could not initialize Transformers Trainer: {exc}",
                code="llm_trainer_initialization_failed",
            ) from exc

    def save_adapter(self, trainer: Any, model: Any, tokenizer: Any, directory: Path) -> None:
        if directory.exists() and not directory.is_dir():
            raise LLMTrainingError(
                f"Adapter output path is not a directory: {directory}",
                code="llm_adapter_output_invalid",
                details={"path": str(directory)},
            )
        if directory.exists() and any(directory.iterdir()):
            raise LLMTrainingError(
                f"Refusing to overwrite non-empty adapter directory: {directory}",
                code="llm_adapter_output_exists",
                details={"path": str(directory)},
            )
        directory.mkdir(parents=True, exist_ok=True)
        try:
            if hasattr(model, "save_pretrained"):
                model.save_pretrained(str(directory))
            else:
                trainer.save_model(str(directory))
            tokenizer.save_pretrained(str(directory))
        except Exception as exc:
            raise LLMTrainingError(
                f"Could not save the LoRA adapter and tokenizer: {exc}",
                code="llm_adapter_save_failed",
                details={"path": str(directory)},
            ) from exc


__all__ = ["HuggingFaceRuntime"]
