"""Data processing package — PLANNED, not yet implemented.

Responsibility: dataset adapters (CSV, JSON, Hugging Face), train/test
splitting, and preprocessing pipelines. Implementations must satisfy
``trainkit.core.interfaces.Dataset`` and register via
``trainkit.core.registry`` under the ``datasets`` category.

Original datasets are never modified.
"""
