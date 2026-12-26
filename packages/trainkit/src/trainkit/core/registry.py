"""Plugin registry for model, dataset, and evaluator adapters.

Adapters register themselves by name at import time. The registry enables
discovery without hard-coded imports — new adapters can be added by
dropping in a new module.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Registry:
    """Thread-safe-ish named plugin registry (single-threaded MVP)."""

    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {
            "trainers": {},
            "datasets": {},
            "evaluators": {},
        }

    def register(self, category: str, name: str, factory: Callable[[], Any]) -> None:
        """Register a factory function under (category, name)."""
        if category not in self._items:
            raise KeyError(f"Unknown category: {category}. Expected one of {list(self._items)}")
        if name in self._items[category]:
            raise ValueError(f"'{name}' already registered in '{category}'")
        self._items[category][name] = factory

    def get(self, category: str, name: str) -> Callable[[], Any]:
        """Look up a factory by (category, name)."""
        if category not in self._items:
            raise KeyError(f"Unknown category: {category}")
        if name not in self._items[category]:
            available = list(self._items[category])
            raise KeyError(f"'{name}' not found in '{category}'. Available: {available}")
        return self._items[category][name]

    def create(self, category: str, name: str, **kwargs: Any) -> Any:
        """Instantiate a plugin by (category, name) with kwargs."""
        factory = self.get(category, name)
        return factory(**kwargs)

    def list(self, category: str) -> list[str]:
        """List all registered names in a category."""
        if category not in self._items:
            raise KeyError(f"Unknown category: {category}")
        return sorted(self._items[category])

    def list_all(self) -> dict[str, list[str]]:
        """List all categories and their registered names."""
        return {cat: sorted(items) for cat, items in self._items.items()}


# Global registry instance — imported and populated by adapter modules.
registry = Registry()
