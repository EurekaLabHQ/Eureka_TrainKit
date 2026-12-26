"""Runtime hardware detection and device selection.

No accelerator is assumed compatible merely because it is installed. Use
:class:`HardwareDetector` for capability reports and
:class:`RuntimeHardwareAdapter` for the core hardware adapter contract.
"""

from .detector import (
    HardwareAdapter,
    HardwareDetector,
    HardwareDetectorAdapter,
    PyTorchHardwareAdapter,
    RuntimeHardwareAdapter,
    detect_devices,
    detect_hardware,
    get_hardware_info,
)
from .errors import DeviceUnavailableError, HardwareError, HardwareUnavailableError
from .models import DeviceCapability, HardwareInfo, HardwareInformation, HardwareReport

__all__ = [
    "DeviceCapability",
    "DeviceUnavailableError",
    "HardwareAdapter",
    "HardwareDetector",
    "HardwareDetectorAdapter",
    "HardwareError",
    "HardwareInfo",
    "HardwareInformation",
    "HardwareReport",
    "HardwareUnavailableError",
    "PyTorchHardwareAdapter",
    "RuntimeHardwareAdapter",
    "detect_devices",
    "detect_hardware",
    "get_hardware_info",
]
