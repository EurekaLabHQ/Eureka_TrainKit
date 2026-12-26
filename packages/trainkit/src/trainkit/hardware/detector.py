"""Runtime hardware detection with explicit accelerator fallback semantics.

PyTorch is imported lazily. A device is reported as available only after its
runtime API says it is present and, when the runtime supports it, a small
tensor probe succeeds. Installed hardware without a compatible framework is
reported as unavailable rather than assumed compatible.
"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any

from ..core.config import HardwareConfig
from ..core.interfaces import HardwareAdapter as CoreHardwareAdapter
from ..core.interfaces import HardwareContext
from .errors import HardwareUnavailableError
from .models import HardwareInfo, HardwareReport

_UNSET = object()
_SPLIT_DEVICES = ("cpu", "cuda", "rocm", "xpu")


def _call(target: Any, name: str, *args: Any) -> tuple[Any, bool, Exception | None]:
    method = getattr(target, name, None)
    if not callable(method):
        return None, False, None
    try:
        return method(*args), True, None
    except Exception as exc:  # runtime drivers can fail in many ways
        return None, False, exc


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


class HardwareDetector:
    """Detect local CPU, CUDA, ROCm, XPU, and optional MPS capabilities.

    ``torch_module`` is an optional dependency-injection point for tests. By
    default PyTorch is imported lazily. ``system_probe`` additionally checks
    read-only vendor commands for hardware presence; it never treats presence
    as framework compatibility.
    """

    def __init__(
        self,
        torch_module: Any = _UNSET,
        *,
        runtime_probe: bool = True,
        system_probe: bool = True,
        command_runner: Any = None,
    ) -> None:
        self._torch_override = torch_module
        self.runtime_probe = runtime_probe
        self.system_probe = system_probe
        self.command_runner = command_runner

    def _load_torch(self) -> tuple[Any | None, Exception | None]:
        if self._torch_override is not _UNSET:
            return self._torch_override, None
        try:
            return importlib.import_module("torch"), None
        except Exception as exc:
            return None, exc

    @staticmethod
    def _version(torch: Any | None) -> str | None:
        if torch is None:
            return None
        value = getattr(torch, "__version__", None)
        return str(value) if value is not None else None

    def _probe(self, torch: Any, device: str) -> tuple[bool, str]:
        if not self.runtime_probe:
            return True, "skipped"
        zeros = getattr(torch, "zeros", None)
        if not callable(zeros):
            # API availability checks are still runtime checks. This branch
            # mainly supports lightweight mocked torch modules.
            return True, "api-only"
        try:
            tensor = zeros(1, device=device)
            cpu = getattr(tensor, "cpu", None)
            if device != "cpu" and callable(cpu):
                cpu()
            if device.startswith("cuda"):
                synchronize = getattr(getattr(torch, "cuda", None), "synchronize", None)
                if callable(synchronize):
                    synchronize()
            elif device.startswith("xpu"):
                synchronize = getattr(getattr(torch, "xpu", None), "synchronize", None)
                if callable(synchronize):
                    synchronize()
            return True, "tensor"
        except Exception as exc:
            return False, str(exc)

    def _system_hardware_present(self, device: str) -> bool | None:
        if not self.system_probe:
            return None
        commands: Sequence[Sequence[str]] = {
            "cuda": (("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),),
            "rocm": (
                ("rocminfo",),
                ("rocm-smi", "--showid"),
            ),
            "xpu": (
                ("sycl-ls",),
                ("clinfo",),
            ),
        }.get(device, ())
        for command in commands:
            executable = shutil.which(command[0])
            if executable is None:
                continue
            argv = [executable, *command[1:]]
            try:
                if self.command_runner is not None:
                    result = self.command_runner(argv, timeout=2)
                else:
                    result = subprocess.run(
                        argv, capture_output=True, text=True, timeout=2, check=False
                    )
                if getattr(result, "returncode", 0) == 0 and getattr(result, "stdout", ""):
                    return True
            except Exception:
                # Vendor commands are optional probes; a failure must not make
                # the rest of hardware detection unusable.
                continue
        return None

    def _cpu_info(self, torch: Any | None, torch_error: Exception | None) -> HardwareInfo:
        probe_ok, probe_message = (
            self._probe(torch, "cpu") if torch is not None else (False, "unavailable")
        )
        pytorch_available = torch is not None and probe_ok
        backend = "pytorch" if pytorch_available else "python"
        cpu_count = os.cpu_count() or 1
        return HardwareInfo(
            "cpu",
            True,
            backend,
            None,
            name="CPU",
            vendor="generic",
            device_count=1,
            cpu_count=cpu_count,
            hardware_present=True,
            pytorch_available=pytorch_available,
            pytorch_version=self._version(torch),
            pytorch_error=str(torch_error) if torch_error is not None else None,
            capabilities={
                "cpu_count": cpu_count,
                "platform": platform.platform(),
                "pytorch_available": pytorch_available,
                "runtime_probe": probe_message,
            },
        )

    def _unavailable_info(
        self,
        device: str,
        torch: Any | None,
        reason: str,
        *,
        vendor: str,
        hardware_present: bool | None = None,
    ) -> HardwareInfo:
        return HardwareInfo(
            device,
            False,
            "pytorch" if torch is not None else "unavailable",
            None,
            name=device,
            vendor=vendor,
            hardware_present=hardware_present,
            device_count=0,
            pytorch_available=torch is not None,
            pytorch_version=self._version(torch),
            error=reason,
            capabilities={"runtime_probe": "failed" if torch is not None else "unavailable"},
        )

    @staticmethod
    def _memory_info(api: Any) -> tuple[int | None, int | None, Any, Exception | None]:
        total: int | None = None
        free: int | None = None
        properties, ok, error = _call(api, "get_device_properties", 0)
        if ok:
            if isinstance(properties, Mapping):
                total = _as_int(properties.get("total_memory"))
            else:
                total = _as_int(getattr(properties, "total_memory", None))
        memory, memory_ok, memory_error = _call(api, "mem_get_info", 0)
        if memory_ok and isinstance(memory, Sequence) and len(memory) >= 2:
            free = _as_int(memory[0])
            total = total if total is not None else _as_int(memory[1])
        return (
            total,
            free,
            properties if ok else None,
            error or (memory_error if memory_ok is False else None),
        )

    def _accelerator_info(
        self,
        device: str,
        api: Any,
        torch: Any | None,
        *,
        vendor: str,
        probe_device: str,
    ) -> HardwareInfo:
        hardware_present = self._system_hardware_present(device)
        if torch is None or api is None:
            return self._unavailable_info(
                device,
                torch,
                f"PyTorch does not provide a usable {device} runtime",
                vendor=vendor,
                hardware_present=hardware_present,
            )
        available, ok, error = _call(api, "is_available")
        if not ok or not bool(available):
            reason = (
                f"Unable to query {device} availability: {error}"
                if error is not None
                else f"{device} is not available in the installed PyTorch runtime"
            )
            return self._unavailable_info(
                device, torch, reason, vendor=vendor, hardware_present=hardware_present
            )
        count, count_ok, count_error = _call(api, "device_count")
        count = _as_int(count) if count_ok else 1
        if count is None or count <= 0:
            reason = (
                f"Unable to query {device} device count: {count_error}"
                if count_error is not None
                else f"No {device} devices were reported"
            )
            return self._unavailable_info(
                device, torch, reason, vendor=vendor, hardware_present=hardware_present
            )

        name, name_ok, _ = _call(api, "get_device_name", 0)
        if not name_ok or name is None:
            name = device
        total, free, properties, _ = self._memory_info(api)
        capability: str | None = None
        if properties is not None:
            if isinstance(properties, Mapping):
                major = properties.get("major")
                minor = properties.get("minor")
            else:
                major = getattr(properties, "major", None)
                minor = getattr(properties, "minor", None)
            if major is not None and minor is not None:
                capability = f"{major}.{minor}"
        if capability is None:
            raw_capability, capability_ok, _ = _call(api, "get_device_capability", 0)
            if capability_ok and isinstance(raw_capability, Sequence) and len(raw_capability) >= 2:
                capability = f"{raw_capability[0]}.{raw_capability[1]}"
        probe_ok, probe_message = self._probe(torch, probe_device)
        capabilities = {
            "device_name": name,
            "device_count": count,
            "compute_capability": capability,
            "memory_info_available": total is not None or free is not None,
            "runtime_probe": probe_message,
            "vendor": vendor,
        }
        return HardwareInfo(
            device,
            probe_ok,
            "pytorch",
            total,
            name=name,
            vendor=vendor,
            hardware_present=True,
            device_count=count,
            device_name=name,
            compute_capability=capability,
            memory_total_bytes=total,
            memory_free_bytes=free,
            pytorch_available=True,
            pytorch_version=self._version(torch),
            error=None if probe_ok else probe_message,
            capabilities=capabilities,
        )

    @staticmethod
    def _rocm_requested(torch: Any | None) -> bool:
        if torch is None:
            return False
        hip = getattr(getattr(torch, "version", None), "hip", None)
        if hip:
            return True
        rocm = getattr(getattr(torch, "backends", None), "rocm", None)
        available, ok, _ = _call(rocm, "is_available")
        return bool(ok and available)

    def _cuda_info(self, torch: Any | None) -> HardwareInfo:
        if self._rocm_requested(torch):
            return self._unavailable_info(
                "cuda",
                torch,
                "The installed PyTorch runtime is ROCm-based; request 'rocm' instead of 'cuda'",
                vendor="nvidia",
                hardware_present=self._system_hardware_present("cuda"),
            )
        api = getattr(torch, "cuda", None) if torch is not None else None
        return self._accelerator_info("cuda", api, torch, vendor="nvidia", probe_device="cuda")

    def _rocm_info(self, torch: Any | None) -> HardwareInfo:
        if not self._rocm_requested(torch):
            return self._unavailable_info(
                "rocm",
                torch,
                "AMD ROCm is not available in the installed PyTorch runtime",
                vendor="amd",
                hardware_present=self._system_hardware_present("rocm"),
            )
        api = getattr(torch, "cuda", None) if torch is not None else None
        # ROCm PyTorch builds expose AMD devices through the CUDA compatibility
        # API, but the public TrainKit device remains "rocm".
        return self._accelerator_info("rocm", api, torch, vendor="amd", probe_device="cuda")

    def _xpu_info(self, torch: Any | None) -> HardwareInfo:
        api = getattr(torch, "xpu", None) if torch is not None else None
        return self._accelerator_info("xpu", api, torch, vendor="intel", probe_device="xpu")

    def _mps_info(self, torch: Any | None) -> HardwareInfo:
        if torch is None:
            return self._unavailable_info("mps", torch, "PyTorch is not installed", vendor="apple")
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        available, ok, error = _call(mps, "is_available")
        if not ok or not bool(available):
            return self._unavailable_info(
                "mps",
                torch,
                f"MPS is not available: {error}" if error is not None else "MPS is not available",
                vendor="apple",
            )
        probe_ok, probe_message = self._probe(torch, "mps")
        return HardwareInfo(
            "mps",
            probe_ok,
            "pytorch",
            None,
            name="MPS",
            vendor="apple",
            hardware_present=True,
            device_count=1 if probe_ok else 0,
            pytorch_available=True,
            pytorch_version=self._version(torch),
            error=None if probe_ok else probe_message,
            capabilities={"runtime_probe": probe_message, "vendor": "apple"},
        )

    @staticmethod
    def _normalize_device(device: str) -> str:
        value = str(device).strip().lower().replace("-", "_")
        aliases = {
            "gpu": "cuda",
            "nvidia": "cuda",
            "nvidia_cuda": "cuda",
            "amd": "rocm",
            "amd_rocm": "rocm",
            "intel": "xpu",
            "intel_xpu": "xpu",
        }
        value = aliases.get(value, value)
        if value not in {*_SPLIT_DEVICES, "mps", "auto"}:
            raise ValueError(f"Unsupported hardware device: {device!r}")
        return value

    def _detect_with_torch(
        self, torch: Any | None, torch_error: Exception | None
    ) -> dict[str, HardwareInfo]:
        devices = {
            "cpu": self._cpu_info(torch, torch_error),
            "cuda": self._cuda_info(torch),
            "rocm": self._rocm_info(torch),
            "xpu": self._xpu_info(torch),
        }
        mps = self._mps_info(torch)
        if mps.available:
            devices["mps"] = mps
        return devices

    def detect_all(self) -> HardwareReport:
        """Return all device capabilities and the best available selection."""
        torch, torch_error = self._load_torch()
        devices = self._detect_with_torch(torch, torch_error)
        selected = next(
            (
                devices[name]
                for name in ("cuda", "rocm", "xpu", "mps")
                if name in devices and devices[name].available
            ),
            devices["cpu"],
        )
        return HardwareReport(
            devices,
            selected,
            pytorch_available=bool(devices["cpu"].get("pytorch_available")),
            pytorch_version=self._version(torch),
        )

    def detect_device(self, device: str) -> HardwareInfo:
        """Return capability information for one explicitly named device."""
        normalized = self._normalize_device(device)
        if normalized == "auto":
            return self.select("auto")
        torch, torch_error = self._load_torch()
        if normalized == "cpu":
            return self._cpu_info(torch, torch_error)
        if normalized == "cuda":
            return self._cuda_info(torch)
        if normalized == "rocm":
            return self._rocm_info(torch)
        if normalized == "xpu":
            return self._xpu_info(torch)
        return self._mps_info(torch)

    def detect(self, device: str = "auto") -> HardwareInfo | HardwareReport:
        """Detect the selected device, or a full report for ``auto``."""
        if self._normalize_device(device) == "auto":
            return self.detect_all()
        return self.detect_device(device)

    def detect_devices(self) -> dict[str, HardwareInfo]:
        return self.detect_all().devices

    def get_hardware_info(self, device: str = "auto") -> HardwareInfo | HardwareReport:
        return self.detect(device)

    def get_device_info(self, device: str) -> HardwareInfo:
        return self.detect_device(device)

    def select(self, device: str = "auto", *, required: bool = False) -> HardwareInfo:
        """Select a usable device, falling back to CPU unless ``required``.

        ``auto`` chooses the first usable accelerator and otherwise CPU. An
        explicitly requested unavailable accelerator falls back to CPU by
        default; ``required=True`` raises :class:`HardwareUnavailableError`.
        """
        normalized = self._normalize_device(device)
        report = self.detect_all()
        if normalized == "auto":
            return report.selected
        info = report.devices.get(normalized)
        if info is None:
            info = self.detect_device(normalized)
        if info.available:
            return info
        if required:
            raise HardwareUnavailableError(
                normalized,
                f"Required accelerator {normalized!r} failed runtime capability checks",
                details=info.to_dict(),
            )
        cpu = report.devices["cpu"]
        details = cpu.to_dict()
        for key in ("device", "available", "backend", "memory_available"):
            details.pop(key, None)
        details.update(
            {
                "requested_device": normalized,
                "fallback_from": normalized,
                "fallback_reason": info.error or f"{normalized} is unavailable",
            }
        )
        return HardwareInfo("cpu", True, cpu.backend, cpu.memory_available, **details)

    resolve_info = select

    def resolve(
        self, device: str | HardwareConfig = "auto", *, required: bool = False
    ) -> HardwareContext:
        """Resolve a request to the core ``HardwareContext`` contract."""
        if isinstance(device, HardwareConfig):
            config = device
            options = config.options
            option_required = bool(
                options.get("required", options.get("require_accelerator", False))
            )
            if options.get("allow_fallback") is False:
                option_required = True
            required = required or bool(getattr(config, "required", False)) or option_required
            device = config.device
        info = self.select(str(device), required=required)
        details = info.to_dict()
        details["requested_device"] = str(device)
        return HardwareContext(device=info.device, backend=info.backend, details=details)

    def adapter(self) -> RuntimeHardwareAdapter:
        return RuntimeHardwareAdapter(self)


class RuntimeHardwareAdapter(CoreHardwareAdapter):
    """Core hardware adapter backed by :class:`HardwareDetector`."""

    def __init__(self, detector: HardwareDetector | None = None) -> None:
        self.detector = detector or HardwareDetector()

    @property
    def name(self) -> str:
        return "runtime"

    def resolve(self, config: HardwareConfig) -> HardwareContext:
        return self.detector.resolve(config)


HardwareDetectorAdapter = RuntimeHardwareAdapter
PyTorchHardwareAdapter = RuntimeHardwareAdapter
HardwareAdapter = RuntimeHardwareAdapter


def detect_hardware(device: str = "auto", **kwargs: Any) -> HardwareInfo | HardwareReport:
    return HardwareDetector(**kwargs).detect(device)


def get_hardware_info(device: str = "auto", **kwargs: Any) -> HardwareInfo | HardwareReport:
    return HardwareDetector(**kwargs).detect(device)


def detect_devices(**kwargs: Any) -> dict[str, HardwareInfo]:
    return HardwareDetector(**kwargs).detect_devices()


__all__ = [
    "HardwareAdapter",
    "HardwareDetector",
    "HardwareDetectorAdapter",
    "PyTorchHardwareAdapter",
    "RuntimeHardwareAdapter",
    "detect_devices",
    "detect_hardware",
    "get_hardware_info",
]
