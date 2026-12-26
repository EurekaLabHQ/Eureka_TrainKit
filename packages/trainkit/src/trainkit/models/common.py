"""Small data-shape helpers shared by model adapters.

The helpers deliberately accept array-like objects instead of requiring a
particular NumPy, pandas, or torch container at the adapter boundary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def unpack_features(data: Any) -> Any:
    """Extract features from common supervised-data containers."""
    if isinstance(data, Mapping):
        for key in ("X", "x", "features", "inputs", "data"):
            if key in data:
                return data[key]
        for key in ("X_train", "x_train", "train_features"):
            if key in data:
                return data[key]
    if isinstance(data, tuple) and len(data) == 2:
        return data[0]
    return data


def unpack_supervised(data: Any, targets: Any = None) -> tuple[Any, Any]:
    """Return ``(features, targets)`` from arrays or a mapping/tuple."""
    if targets is not None:
        return data, targets
    if isinstance(data, Mapping):
        feature_keys = ("X", "x", "features", "inputs", "X_train", "x_train")
        target_keys = ("y", "target", "targets", "labels", "y_train")
        features = next((data[key] for key in feature_keys if key in data), None)
        labels = next((data[key] for key in target_keys if key in data), None)
        if features is not None and labels is not None:
            return features, labels
    if isinstance(data, tuple) and len(data) == 2:
        return data
    raise ValueError("Expected features and targets, or a (features, targets) pair")


def as_numpy(data: Any) -> Any:
    """Convert array-like input to NumPy without importing NumPy at module load."""
    if hasattr(data, "detach") and hasattr(data, "cpu"):
        data = data.detach().cpu().numpy()
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError("NumPy is required for scikit-learn adapters") from exc
    return np.asarray(data)


def shape_of(data: Any) -> tuple[int, ...]:
    """Return an array-like shape, including for simple nested lists."""
    shape = getattr(data, "shape", None)
    if shape is not None:
        return tuple(int(dimension) for dimension in shape)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        return tuple(int(dimension) for dimension in np.asarray(data).shape)

    def nested_shape(value: Any) -> tuple[int, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            return ()
        if not value:
            return (0,)
        return (len(value), *nested_shape(value[0]))

    return nested_shape(data)


def unique_values(values: Any) -> list[Any]:
    """Return unique scalar labels while preserving their original values."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    result: list[Any] = []
    seen: set[Any] = set()
    for value in values:
        try:
            if value in seen:
                continue
            seen.add(value)
        except TypeError:
            if value in result:
                continue
        result.append(value)
    return result
