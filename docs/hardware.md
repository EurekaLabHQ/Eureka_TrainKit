# Hardware detection

`trainkit.hardware` provides a unified, JSON-compatible view of local device
capabilities and a core-compatible hardware adapter. Detection is local and
never requires FastAPI, React, or a distributed runtime.

## Quickstart

```python
from trainkit.hardware import HardwareDetector

detector = HardwareDetector()
report = detector.detect_all()

print(report.device)  # selected device: cpu, cuda, rocm, xpu, or mps
print(report.available)  # whether the selected device passed runtime checks
print(report["cuda"].to_dict())
print(report.to_dict())  # plain dictionary for JSON APIs
```

`detect()` returns a full report for `auto`, or one `HardwareInfo` for an
explicit device. `HardwareInfo` and `HardwareReport` support both mapping and
attribute access:

```python
info = detector.detect_device("cpu")
assert info["device"] == info.device == "cpu"
assert info.available is True
```

The stable fields are:

```json
{
  "device": "cpu",
  "available": true,
  "backend": "pytorch",
  "memory_available": null
}
```

`backend` is `pytorch` when a usable PyTorch runtime is detected, `python` for
native CPU fallback when PyTorch is unavailable, and `unavailable` for an
accelerator without a usable PyTorch runtime. `memory_available` is total
device memory in bytes when the runtime reports it; it is `null` for CPU and
when memory information is unknown. Additional fields include device name,
vendor, device count, compute capability, free/total memory, PyTorch version,
and a `capabilities` mapping.

## Runtime checks

Detection uses actual runtime APIs rather than inferring compatibility from
installed hardware:

- **CPU:** OS CPU count and, when PyTorch is installed, a CPU tensor probe.
- **NVIDIA CUDA:** `torch.cuda.is_available()`, device count, device properties,
  memory queries, and a small CUDA tensor probe when supported.
- **AMD ROCm:** ROCm detection through PyTorch's HIP/ROCm indicators and its
  CUDA compatibility API. The public device remains `rocm`.
- **Intel XPU:** `torch.xpu` availability, device information, memory queries,
  and an XPU tensor probe when supported.
- **MPS:** optional Apple MPS detection for existing `HardwareConfig` users.

A vendor command such as `nvidia-smi`, `rocminfo`, `sycl-ls`, or `clinfo` can
report hardware presence when `system_probe=True` (the default). Presence is
kept separate from `available`: hardware without a compatible framework is
reported as unavailable. Set `system_probe=False` to disable external command
checks. A failed tensor probe marks the device unavailable even if its API
reported presence.

PyTorch is imported lazily; it is not a required dependency for CPU detection
or for the rest of TrainKit.

## Selection and fallback

```python
from trainkit.core.config import HardwareConfig
from trainkit.hardware import RuntimeHardwareAdapter

# auto selects the first usable accelerator, then CPU.
selected = detector.select("auto")

# An explicitly requested unavailable accelerator falls back to CPU by default.
fallback = detector.select("cuda")
assert fallback.device == "cpu"
assert fallback.fallback_from == "cuda"

# Require the accelerator instead of falling back.
try:
    detector.select("cuda", required=True)
except Exception as exc:
    print(exc.code)  # hardware_unavailable

adapter = RuntimeHardwareAdapter(detector)
context = adapter.resolve(HardwareConfig(device="cuda", required=False))
```

`HardwareConfig.device` accepts `auto`, `cpu`, `cuda`, `rocm`, `xpu`, and `mps`.
Set `required: true` to disable fallback. The legacy
`options: {"required": true}` and `options: {"allow_fallback": false}` forms are
also honored. `resolve()` returns the existing core `HardwareContext` with the
full information mapping in `details`.

## Testing without accelerators

Pass a fake module as `torch_module` and disable external probes:

```python
detector = HardwareDetector(fake_torch_module, system_probe=False)
```

The unit suite covers CUDA, ROCm, XPU, MPS, runtime probe failures, fallback,
required-device errors, and hardware-present/framework-unavailable cases with
mocks. It also performs a real CPU smoke check. No physical CUDA, ROCm, or XPU
compatibility is claimed without a corresponding hardware test.
