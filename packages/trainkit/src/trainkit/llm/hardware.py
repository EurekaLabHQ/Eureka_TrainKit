"""Runtime hardware and memory checks for LLM fine-tuning."""

from __future__ import annotations

import importlib.util
import math
import os
from collections.abc import Callable
from typing import Any

from trainkit.core.errors import TrainKitError
from trainkit.hardware.detector import HardwareDetector

from .config import HardwareConfig, QuantizationConfig, TrainingConfig
from .errors import LLMConfigurationError, LLMDependencyError, LLMMemoryError

MemoryProbe = Callable[[str], int | None]


class HardwareMemoryChecker:
    """Resolve a device and verify memory before any model weights are loaded.

    Memory estimates are intentionally explicit.  A missing estimate or an
    unavailable memory API fails closed unless the caller sets
    ``allow_unverified_memory=true`` and accepts the resulting warning.
    """

    def __init__(
        self,
        detector: HardwareDetector | None = None,
        memory_probe: MemoryProbe | None = None,
    ) -> None:
        self.detector = detector or HardwareDetector()
        self.memory_probe = memory_probe or self._system_memory

    def check(
        self,
        hardware: HardwareConfig,
        quantization: QuantizationConfig,
        training: TrainingConfig,
    ) -> dict[str, Any]:
        try:
            selected = self.detector.select(hardware.device, required=hardware.required)
        except TrainKitError as exc:
            raise LLMMemoryError(
                f"Hardware selection failed: {exc.message}",
                code="llm_hardware_unavailable",
                details=exc.to_dict(),
            ) from exc
        except Exception as exc:
            raise LLMMemoryError(
                f"Hardware selection failed: {exc}",
                code="llm_hardware_unavailable",
                details={"exception_type": type(exc).__name__},
            ) from exc

        device = selected.device
        self._validate_combination(device, hardware.device, quantization, training)
        available = self.memory_probe(device)
        estimate = hardware.estimated_training_memory_bytes
        margin = hardware.memory_safety_margin

        if estimate is None:
            if not hardware.allow_unverified_memory:
                raise LLMMemoryError(
                    "Training memory was not verified. Set "
                    "hardware.estimated_training_memory_bytes to a conservative "
                    "estimate, or explicitly set hardware.allow_unverified_memory=true.",
                    code="llm_memory_estimate_required",
                    details={"device": device, "requested_device": hardware.device},
                )
            return {
                "device": device,
                "requested_device": hardware.device,
                "available_memory_bytes": available,
                "estimated_training_memory_bytes": None,
                "required_memory_bytes": None,
                "memory_safety_margin": margin,
                "status": "unverified_accepted",
                "warning": "Memory use was not verified; the caller explicitly accepted this risk.",
                "hardware": selected.to_dict(),
            }

        required = math.ceil(estimate * margin)
        if available is None:
            if not hardware.allow_unverified_memory:
                raise LLMMemoryError(
                    f"Available memory for device {device!r} could not be determined.",
                    code="llm_memory_unavailable",
                    details={"device": device, "required_memory_bytes": required},
                )
            status = "unverified_accepted"
            warning = "Available memory could not be determined; the caller accepted this risk."
        elif required > available:
            raise LLMMemoryError(
                f"Insufficient memory on {device}: approximately {required} bytes required "
                f"with safety margin, but {available} bytes are available.",
                code="llm_insufficient_memory",
                details={
                    "device": device,
                    "available_memory_bytes": available,
                    "estimated_training_memory_bytes": estimate,
                    "required_memory_bytes": required,
                    "memory_safety_margin": margin,
                },
            )
        else:
            status = "verified"
            warning = None

        report: dict[str, Any] = {
            "device": device,
            "requested_device": hardware.device,
            "available_memory_bytes": available,
            "estimated_training_memory_bytes": estimate,
            "required_memory_bytes": required,
            "memory_safety_margin": margin,
            "status": status,
            "hardware": selected.to_dict(),
        }
        if warning:
            report["warning"] = warning
        if selected.device != hardware.device and hardware.device != "auto":
            report["fallback_from"] = hardware.device
            report["fallback_reason"] = selected.get("fallback_reason", "accelerator unavailable")
        return report

    @staticmethod
    def _validate_combination(
        device: str,
        requested: str,
        quantization: QuantizationConfig,
        training: TrainingConfig,
    ) -> None:
        if quantization.enabled and device != "cuda":
            raise LLMDependencyError(
                f"Quantization requested for {requested!r}, but the resolved device is "
                f"{device!r}. 8-bit/4-bit bitsandbytes fine-tuning is supported only "
                "for explicitly validated NVIDIA CUDA combinations; CPU, ROCm, XPU, "
                "and MPS combinations are unsupported.",
                code="llm_unsupported_quantization",
                details={"requested_device": requested, "resolved_device": device},
            )
        if quantization.enabled and importlib.util.find_spec("bitsandbytes") is None:
            raise LLMDependencyError(
                "Quantization requires the optional bitsandbytes package on NVIDIA CUDA.",
                code="llm_quantization_dependency_missing",
                details={"package": "bitsandbytes", "device": device},
            )
        if training.fp16 and device != "cuda":
            raise LLMConfigurationError(
                f"fp16 training is not supported by this backend on {device!r}; "
                "use bf16 where supported or disable mixed precision.",
                code="llm_unsupported_mixed_precision",
                details={"device": device, "precision": "fp16"},
            )
        if training.bf16 and device not in {"cuda", "rocm", "xpu"}:
            raise LLMConfigurationError(
                f"bf16 training is not verified on {device!r}; use a supported "
                "CUDA/ROCm/XPU runtime or disable mixed precision.",
                code="llm_unsupported_mixed_precision",
                details={"device": device, "precision": "bf16"},
            )

    @staticmethod
    def _system_memory(device: str) -> int | None:
        """Best-effort available-memory probe without a hard psutil dependency."""

        try:
            if device in {"cuda", "rocm"}:
                import torch

                if torch.cuda.is_available():
                    free, _ = torch.cuda.mem_get_info()
                    return int(free)
            elif device == "xpu" and hasattr(torch := __import__("torch"), "xpu"):
                if torch.xpu.is_available():
                    free, _ = torch.xpu.mem_get_info()
                    return int(free)
            elif device == "cpu":
                if importlib.util.find_spec("psutil") is not None:
                    import psutil

                    return int(psutil.virtual_memory().available)
                if hasattr(os, "sysconf"):
                    return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"))
        except (ImportError, OSError, AttributeError, RuntimeError):
            return None
        return None


__all__ = ["HardwareMemoryChecker"]
