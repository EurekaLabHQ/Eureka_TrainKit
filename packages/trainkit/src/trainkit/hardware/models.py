"""Dictionary-compatible hardware information models.

The mapping interface keeps the hardware report convenient for CLI/JSON users,
while attribute access keeps it convenient for Python adapter code.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


class HardwareInfo(dict[str, Any]):
    """Runtime capability information for one device.

    The four stable fields are ``device``, ``available``, ``backend``, and
    ``memory_available``. Additional capability fields are included in the
    same mapping. ``memory_available`` is the device's total memory in bytes
    when the runtime reports it, and ``None`` when it is unknown (including
    CPU entries).
    """

    def __init__(
        self,
        device: str,
        available: bool,
        backend: str,
        memory_available: int | None = None,
        **details: Any,
    ) -> None:
        payload: dict[str, Any] = {
            "device": device,
            "available": bool(available),
            "backend": backend,
            "memory_available": memory_available,
        }
        payload.update(details)
        super().__init__(payload)

    @property
    def device(self) -> str:
        return str(self["device"])

    @property
    def available(self) -> bool:
        return bool(self["available"])

    @property
    def backend(self) -> str:
        return str(self["backend"])

    @property
    def memory_available(self) -> int | None:
        value = self.get("memory_available")
        return value if isinstance(value, int) else None

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to_dict(self) -> dict[str, Any]:
        return _plain(dict(self))

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        """Pydantic-style alias for ``to_dict``."""
        return self.to_dict()

    @classmethod
    def model_validate(cls, value: HardwareInfo | Mapping[str, Any]) -> HardwareInfo:
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("HardwareInfo must be constructed from a mapping")
        values = dict(value)
        device = values.pop("device")
        available = values.pop("available")
        backend = values.pop("backend")
        memory_available = values.pop("memory_available", None)
        return cls(device, available, backend, memory_available, **values)


class HardwareReport(HardwareInfo):
    """Selected device information plus all detected devices.

    Selected fields are mirrored at the top level, so a report supports both
    ``report["device"]`` and ``report["devices"]["cuda"]`` access patterns.
    """

    def __init__(
        self,
        devices: Mapping[str, HardwareInfo | Mapping[str, Any]],
        selected: HardwareInfo | Mapping[str, Any],
        *,
        pytorch_available: bool,
        pytorch_version: str | None = None,
    ) -> None:
        device_map = {
            name: value if isinstance(value, HardwareInfo) else HardwareInfo.model_validate(value)
            for name, value in devices.items()
        }
        selected_info = (
            selected
            if isinstance(selected, HardwareInfo)
            else HardwareInfo.model_validate(selected)
        )
        self._devices = device_map
        self._selected = selected_info
        payload = selected_info.to_dict()
        payload.update(
            {
                "devices": {name: info.to_dict() for name, info in device_map.items()},
                "selected": selected_info.to_dict(),
                "pytorch_available": bool(pytorch_available),
                "pytorch_version": pytorch_version,
            }
        )
        super().__init__(**payload)

    @property
    def devices(self) -> dict[str, HardwareInfo]:
        return self._devices

    @property
    def selected(self) -> HardwareInfo:
        return self._selected

    def __getitem__(self, key: str) -> Any:
        if key in self._devices and key not in dict.keys(self):
            return self._devices[key]
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._devices and key not in dict.keys(self):
            return self._devices[key]
        return super().get(key, default)


DeviceCapability = HardwareInfo
HardwareInformation = HardwareInfo


__all__ = [
    "DeviceCapability",
    "HardwareInfo",
    "HardwareInformation",
    "HardwareReport",
]
