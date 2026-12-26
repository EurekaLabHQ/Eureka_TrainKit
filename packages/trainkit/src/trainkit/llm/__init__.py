"""Optional Hugging Face supervised fine-tuning backend.

Importing :mod:`trainkit.llm` does not import Torch, Transformers, Datasets, or
PEFT. Install the ``llm`` extra to execute training.
"""

from .config import (
    CheckpointConfig,
    DatasetFormattingConfig,
    DatasetSourceConfig,
    HardwareConfig,
    LLMFineTuningConfig,
    LoRAConfig,
    ModelSourceConfig,
    QuantizationConfig,
    TokenizerConfig,
    TrainingConfig,
    config_for_storage,
    load_llm_config,
)
from .errors import (
    LLMConfigurationError,
    LLMDataError,
    LLMDependencyError,
    LLMError,
    LLMExportError,
    LLMMemoryError,
    LLMTrainingError,
)
from .trainer import LLMFineTuningEngine, SFTDataCollator, export_adapter_directory

__all__ = [
    "CheckpointConfig",
    "DatasetFormattingConfig",
    "DatasetSourceConfig",
    "HardwareConfig",
    "LLMFineTuningConfig",
    "LLMFineTuningEngine",
    "LLMConfigurationError",
    "LLMDataError",
    "LLMDependencyError",
    "LLMError",
    "LLMExportError",
    "LLMMemoryError",
    "LLMTrainingError",
    "LoRAConfig",
    "ModelSourceConfig",
    "QuantizationConfig",
    "SFTDataCollator",
    "TokenizerConfig",
    "TrainingConfig",
    "config_for_storage",
    "export_adapter_directory",
    "load_llm_config",
]
