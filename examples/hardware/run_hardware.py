"""Print actual local hardware capabilities as JSON.

Run from the repository root:

    python examples/hardware/run_hardware.py

No accelerator compatibility is assumed; the output describes this runtime.
"""

import json

from trainkit.hardware import HardwareDetector


def main() -> None:
    detector = HardwareDetector(system_probe=False)
    report = detector.detect_all()
    print(json.dumps(report.to_dict(), indent=2, default=str))
    selected = detector.select("auto")
    print(f"Selected device: {selected.device} ({selected.backend})")


if __name__ == "__main__":
    main()
