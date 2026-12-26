# Hardware detection example

```bash
python examples/hardware/run_hardware.py
```

The script prints the actual CPU/CUDA/ROCm/XPU capability report for the current
runtime and selects a usable device with CPU fallback. External vendor command
probes are disabled in this example; enable `system_probe=True` in
`HardwareDetector` to also check hardware presence with read-only vendor
commands. See [docs/hardware.md](../../docs/hardware.md) for runtime-check and
fallback semantics. Mocked accelerator tests do not establish physical
accelerator compatibility.
