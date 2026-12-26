"""Unit and mocked-runtime tests for hardware detection."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from trainkit.core.config import HardwareConfig
from trainkit.core.interfaces import HardwareAdapter as CoreHardwareAdapter
from trainkit.hardware import (
    HardwareDetector,
    HardwareUnavailableError,
    RuntimeHardwareAdapter,
    detect_hardware,
)


class FakeTensor:
    def __init__(self) -> None:
        self.cpu_called = False

    def cpu(self) -> FakeTensor:
        self.cpu_called = True
        return self


class FakeDeviceAPI:
    def __init__(
        self,
        *,
        available: bool = True,
        count: int = 1,
        name: str = "Fake accelerator",
        total_memory: int = 2048,
        fail_query: bool = False,
    ) -> None:
        self.available = available
        self.count = count
        self.name = name
        self.total_memory = total_memory
        self.fail_query = fail_query
        self.synchronized = False

    def is_available(self) -> bool:
        if self.fail_query:
            raise RuntimeError("driver query failed")
        return self.available

    def device_count(self) -> int:
        return self.count

    def get_device_name(self, index: int) -> str:
        return self.name

    def get_device_properties(self, index: int) -> SimpleNamespace:
        return SimpleNamespace(total_memory=self.total_memory, major=8, minor=0)

    def mem_get_info(self, index: int) -> tuple[int, int]:
        return self.total_memory // 2, self.total_memory

    def synchronize(self) -> None:
        self.synchronized = True


def _torch(
    *,
    cuda: FakeDeviceAPI | None = None,
    xpu: FakeDeviceAPI | None = None,
    rocm: bool = False,
    mps: bool = False,
    fail_devices: set[str] | None = None,
) -> SimpleNamespace:
    fail_devices = fail_devices or set()

    def zeros(*args: Any, **kwargs: Any) -> FakeTensor:
        device = kwargs.get("device", args[1] if len(args) > 1 else "cpu")
        if device in fail_devices:
            raise RuntimeError(f"cannot allocate on {device}")
        return FakeTensor()

    return SimpleNamespace(
        __version__="2.1.0",
        cuda=cuda,
        xpu=xpu,
        version=SimpleNamespace(hip="6.0" if rocm else None),
        backends=SimpleNamespace(
            rocm=SimpleNamespace(is_available=lambda: rocm),
            mps=SimpleNamespace(is_available=lambda: mps),
        ),
        zeros=zeros,
    )


def _detector(torch: Any) -> HardwareDetector:
    return HardwareDetector(torch, system_probe=False)


def test_cpu_and_unavailable_accelerators_without_torch() -> None:
    report = HardwareDetector(None, system_probe=False).detect_all()
    assert report.device == "cpu"
    assert report.available is True
    assert report.backend == "python"
    assert report.memory_available is None
    assert report.pytorch_available is False
    assert report["cpu"].available
    for device in ("cuda", "rocm", "xpu"):
        assert not report[device].available
        assert report[device].backend == "unavailable"
    # The mapping is directly JSON serializable and supports the stable schema.
    payload = json.loads(json.dumps(report))
    assert payload["device"] == "cpu"
    assert payload["available"] is True
    assert payload["backend"] == "python"
    assert payload["memory_available"] is None


def test_cpu_backend_uses_pytorch_when_runtime_is_usable() -> None:
    info = _detector(_torch()).detect_device("cpu")
    assert info.available
    assert info.backend == "pytorch"
    assert info.memory_available is None
    assert info.pytorch_available
    assert info.capabilities["runtime_probe"] == "tensor"


def test_cuda_capability_report_and_auto_selection() -> None:
    cuda = FakeDeviceAPI(name="Fake NVIDIA", total_memory=4096)
    report = _detector(_torch(cuda=cuda)).detect_all()
    info = report["cuda"]
    assert info.available
    assert info.backend == "pytorch"
    assert info.device_name == "Fake NVIDIA"
    assert info.vendor == "nvidia"
    assert info.memory_available == 4096
    assert info.memory_free_bytes == 2048
    assert info.compute_capability == "8.0"
    assert info.capabilities["runtime_probe"] == "tensor"
    assert cuda.synchronized
    assert report.device == "cuda"
    assert report.selected is info


def test_unavailable_accelerator_falls_back_to_cpu_unless_required() -> None:
    detector = _detector(_torch(cuda=FakeDeviceAPI(available=False)))
    fallback = detector.select("cuda")
    assert fallback.device == "cpu"
    assert fallback.fallback_from == "cuda"
    assert fallback.requested_device == "cuda"
    assert detector.resolve(HardwareConfig(device="cuda")).device == "cpu"

    with pytest.raises(HardwareUnavailableError) as caught:
        detector.select("cuda", required=True)
    assert caught.value.code == "hardware_unavailable"
    assert caught.value.device == "cuda"

    with pytest.raises(HardwareUnavailableError):
        detector.resolve(HardwareConfig(device="cuda", required=True))
    with pytest.raises(HardwareUnavailableError):
        detector.resolve(HardwareConfig(device="cuda", options={"allow_fallback": False}))


def test_runtime_probe_failure_is_not_reported_as_compatible() -> None:
    detector = _detector(_torch(cuda=FakeDeviceAPI(), fail_devices={"cuda"}))
    info = detector.detect_device("cuda")
    assert not info.available
    assert info.hardware_present
    assert "cannot allocate" in info.error
    assert detector.select("cuda").device == "cpu"


def test_query_errors_and_zero_devices_are_unavailable() -> None:
    query_failure = _detector(_torch(cuda=FakeDeviceAPI(fail_query=True))).detect_device("cuda")
    assert not query_failure.available
    assert "driver query failed" in query_failure.error

    no_devices = _detector(_torch(cuda=FakeDeviceAPI(count=0))).detect_device("cuda")
    assert not no_devices.available
    assert "No cuda devices" in no_devices.error


def test_rocm_uses_cuda_compatibility_api_but_reports_rocm() -> None:
    cuda = FakeDeviceAPI(name="Fake AMD", total_memory=8192)
    report = _detector(_torch(cuda=cuda, rocm=True)).detect_all()
    assert report["rocm"].available
    assert report["rocm"].device == "rocm"
    assert report["rocm"].vendor == "amd"
    assert report["rocm"].memory_available == 8192
    assert not report["cuda"].available
    assert report.device == "rocm"


def test_xpu_capability_report() -> None:
    xpu = FakeDeviceAPI(name="Fake Intel XPU", total_memory=1024)
    report = _detector(_torch(xpu=xpu)).detect_all()
    assert report["xpu"].available
    assert report["xpu"].vendor == "intel"
    assert report["xpu"].device_name == "Fake Intel XPU"
    assert report.device == "xpu"
    assert report["xpu"].capabilities["runtime_probe"] == "tensor"


def test_device_aliases_and_mps() -> None:
    detector = _detector(_torch(cuda=FakeDeviceAPI(), xpu=FakeDeviceAPI(), mps=True))
    assert detector.detect_device("gpu").device == "cuda"
    assert detector.detect_device("amd").device == "rocm"
    assert detector.detect_device("intel_xpu").device == "xpu"
    assert detector.detect_device("mps").available
    assert "mps" in detector.detect_devices()
    with pytest.raises(ValueError, match="Unsupported hardware device"):
        detector.detect_device("tpu")


def test_hardware_presence_does_not_imply_framework_compatibility(monkeypatch) -> None:
    monkeypatch.setattr("trainkit.hardware.detector.shutil.which", lambda name: f"/fake/{name}")
    detector = HardwareDetector(
        None,
        system_probe=True,
        command_runner=lambda argv, timeout: SimpleNamespace(returncode=0, stdout="Fake GPU"),
    )
    info = detector.detect_device("cuda")
    assert info.hardware_present is True
    assert not info.available
    assert info.backend == "unavailable"


def test_runtime_adapter_implements_core_contract() -> None:
    adapter = RuntimeHardwareAdapter(_detector(_torch(cuda=FakeDeviceAPI())))
    assert isinstance(adapter, CoreHardwareAdapter)
    context = adapter.resolve(HardwareConfig(device="cuda"))
    assert context.device == "cuda"
    assert context.backend == "pytorch"
    assert context.details["device"] == "cuda"
    assert adapter.name == "runtime"


def test_convenience_api_and_real_cpu_smoke() -> None:
    info = detect_hardware("cpu", torch_module=None, system_probe=False)
    assert info.device == "cpu"
    assert info.available
    # This test deliberately makes no claim about accelerator compatibility on
    # the host running the suite.
    real = HardwareDetector(system_probe=False).detect_device("cpu")
    assert real.available
