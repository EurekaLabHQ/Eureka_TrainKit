"""Validated configuration for supervised Hugging Face fine-tuning.

The schema deliberately lives beside the optional backend.  Importing this
module does not import Torch, Transformers, Datasets, PEFT, or bitsandbytes.
"""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .errors import LLMConfigurationError


class LLMConfigModel(BaseModel):
    """Base model with strict, assignment-validated configuration fields."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, str_strip_whitespace=True)


class ModelSourceConfig(LLMConfigModel):
    """A local path or Hub repository containing a causal language model."""

    source: str = Field(min_length=1)
    revision: str | None = None
    local_files_only: bool = True
    trust_remote_code: bool = False
    torch_dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"


class TokenizerConfig(LLMConfigModel):
    """Tokenizer settings; by default the tokenizer comes from the model source."""

    name_or_path: str | None = Field(default=None, min_length=1)
    use_fast: bool = True
    padding_side: Literal["right", "left"] = "right"


class DatasetSourceConfig(LLMConfigModel):
    """A local CSV/JSON/JSONL source, a Hub dataset, or in-memory records."""

    source: str | None = Field(default=None, min_length=1)
    source_type: Literal["auto", "local", "hf"] = "auto"
    split: str = Field(default="train", min_length=1)
    name: str | None = None
    revision: str | None = None
    local_files_only: bool = True
    trust_remote_code: bool = False
    records: list[dict[str, Any]] | None = None
    max_records: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def exactly_one_source(self) -> "DatasetSourceConfig":
        if (self.source is None) == (self.records is None):
            raise ValueError("provide exactly one of dataset.source or dataset.records")
        return self


class DatasetFormattingConfig(LLMConfigModel):
    """Prompt/completion or chat-record formatting rules."""

    prompt_column: str = Field(default="prompt", min_length=1)
    completion_column: str = Field(default="completion", min_length=1)
    messages_column: str = Field(default="messages", min_length=1)
    system_prompt: str | None = None
    max_seq_length: int = Field(default=512, gt=1)


class TrainingConfig(LLMConfigModel):
    """Transformers trainer optimization settings."""

    epochs: float = Field(default=1, gt=0)
    batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=1, gt=0)
    learning_rate: float = Field(default=2e-4, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    warmup_ratio: float = Field(default=0, ge=0, le=1)
    weight_decay: float = Field(default=0, ge=0)
    logging_steps: int = Field(default=1, gt=0)
    validation_size: float = Field(default=0, ge=0, lt=1)
    seed: int = 42
    fp16: bool = False
    bf16: bool = False

    @model_validator(mode="after")
    def one_mixed_precision_mode(self) -> "TrainingConfig":
        if self.fp16 and self.bf16:
            raise ValueError("training.fp16 and training.bf16 are mutually exclusive")
        return self


class LoRAConfig(LLMConfigModel):
    """PEFT LoRA settings for causal language modeling."""

    r: int = Field(default=8, gt=0)
    lora_alpha: int = Field(default=16, gt=0)
    lora_dropout: float = Field(default=0.05, ge=0, le=1)
    target_modules: list[str] | None = None
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type: Literal["CAUSAL_LM"] = "CAUSAL_LM"

    @model_validator(mode="after")
    def valid_target_modules(self) -> "LoRAConfig":
        if self.target_modules is not None:
            if not self.target_modules:
                raise ValueError("lora.target_modules must be non-empty when provided")
            if any(not module.strip() for module in self.target_modules):
                raise ValueError("lora.target_modules entries must not be empty")
        return self


class QuantizationConfig(LLMConfigModel):
    """Explicit bitsandbytes quantization request.

    CPU, ROCm, XPU, and MPS quantization combinations are rejected by the
    hardware checker rather than silently ignored.
    """

    load_in_8bit: bool = False
    load_in_4bit: bool = False

    @model_validator(mode="after")
    def mutually_exclusive(self) -> "QuantizationConfig":
        if self.load_in_8bit and self.load_in_4bit:
            raise ValueError("quantization.load_in_8bit and load_in_4bit are mutually exclusive")
        return self

    @property
    def enabled(self) -> bool:
        return self.load_in_8bit or self.load_in_4bit


class HardwareConfig(LLMConfigModel):
    """Device selection and pre-training memory verification settings."""

    device: Literal["auto", "cpu", "cuda", "rocm", "xpu", "mps"] = "auto"
    required: bool = False
    estimated_training_memory_bytes: int | None = Field(default=None, gt=0)
    memory_safety_margin: float = Field(default=1.2, gt=1, le=10)
    allow_unverified_memory: bool = False


class CheckpointConfig(LLMConfigModel):
    """Trainer checkpoint and final adapter output settings."""

    directory: Path | None = None
    save_strategy: Literal["steps", "epoch", "no"] = "epoch"
    save_steps: int = Field(default=100, gt=0)
    save_total_limit: int | None = Field(default=3, gt=0)


class LLMFineTuningConfig(LLMConfigModel):
    """Top-level validated SFT configuration.

    ``allow_download`` is an explicit confirmation, but it does not by itself
    enable downloads.  A Hub source must also set ``local_files_only=false``
    on the model or dataset.  This prevents a confirmation flag from causing
    an unrelated source to be downloaded accidentally.
    """

    experiment_name: str = Field(default="llm-finetuning", min_length=1)
    model: ModelSourceConfig
    dataset: DatasetSourceConfig
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    formatting: DatasetFormattingConfig = Field(default_factory=DatasetFormattingConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    output_dir: Path = Path("artifacts/llm")
    allow_download: bool = False

    @model_validator(mode="after")
    def downloads_require_explicit_confirmation(self) -> "LLMFineTuningConfig":
        model_hub = not self.model.local_files_only
        dataset_hub = self.dataset.source_type == "hf" and not self.dataset.local_files_only
        if (model_hub or dataset_hub) and not self.allow_download:
            raise ValueError(
                "Hub downloads require allow_download=true and local_files_only=false "
                "on each source being downloaded"
            )
        return self

    @property
    def checkpoint_directory(self) -> Path:
        return self.checkpoint.directory or self.output_dir / "checkpoints"

    @property
    def adapter_directory(self) -> Path:
        return self.output_dir / "adapter"


def config_for_storage(config: LLMFineTuningConfig) -> dict[str, Any]:
    """Return metadata that references, rather than duplicates, inline records.

    The returned mapping is a storage/report payload, not a reloadable SFT
    config. Inline records are written to the experiment artifact store by the
    service and referenced here by record count and artifact directory.
    """
    payload = config.model_dump(mode="json")
    if config.dataset.records is not None:
        dataset = dict(payload["dataset"])
        dataset.pop("records", None)
        dataset.update(
            {
                "source_type": "memory",
                "source": "memory",
                "record_count": len(config.dataset.records),
                "records_artifact": "datasets/llm-dataset",
            }
        )
        payload["dataset"] = dataset
    return payload


def load_llm_config(
    source: str | Path | dict[str, Any] | LLMFineTuningConfig,
) -> LLMFineTuningConfig:
    """Load and validate a config object, mapping, YAML file, or JSON file."""

    if isinstance(source, LLMFineTuningConfig):
        return source
    try:
        if isinstance(source, dict):
            payload = source
        else:
            path = Path(source)
            with path.open("r", encoding="utf-8") as handle:
                payload = yaml.safe_load(handle)
        if not isinstance(payload, dict):
            raise ValueError("the configuration root must be a mapping")
        return LLMFineTuningConfig.model_validate(payload)
    except LLMConfigurationError:
        raise
    except Exception as exc:
        raise LLMConfigurationError(
            f"Invalid LLM fine-tuning configuration: {exc}",
            code="llm_config_validation",
            details={"source": str(source) if not isinstance(source, dict) else "mapping"},
        ) from exc


__all__ = [
    "CheckpointConfig",
    "DatasetFormattingConfig",
    "DatasetSourceConfig",
    "HardwareConfig",
    "LLMFineTuningConfig",
    "LoRAConfig",
    "ModelSourceConfig",
    "QuantizationConfig",
    "TokenizerConfig",
    "TrainingConfig",
    "config_for_storage",
    "load_llm_config",
]
