# Implementation Plan

Phased roadmap. Each phase produces reviewed, tested, installable increments —
no phase is presented as complete until its tests pass.

## Phase 0 — Monorepo foundation (complete)

- Monorepo layout: `apps/`, `packages/`, `configs/`, `examples/`, `tests/`,
  `docs/`, `scripts/`
- Python packaging via root `pyproject.toml` (hatchling, editable install)
- Tooling: Ruff (lint + format), pytest, Prettier + ESLint + TypeScript
- CI: Python tests + lint on Ubuntu; frontend lint/typecheck/build
- Foundational documentation

**Status: complete.**

## Phase 1 — Core engine foundation (complete)

- Core interfaces (Dataset, Trainer, Evaluator, StorageBackend, ArtifactStore)
- Pydantic config models with validation
- Plugin registry
- SQLite metadata store + filesystem artifact store
- ExperimentManager lifecycle
- CLI: `init`, `health`, `experiments list/show/delete`
- 45 original unit tests

**Status: complete** (commit `da9429e`, preserved in history through the
Phase 0 restructure).

## Core engine increment (complete)

- Six Pydantic configuration schemas and canonical `CoreConfig`
- YAML loading/dumping and structured configuration errors
- Unified UUID-based `ExperimentId`
- Dataset, model, training, evaluation, and hardware adapter contracts
- Explicit pipeline state machine with all eight lifecycle states
- Event-based progress reporting and cooperative cancellation
- Structured adapter/pipeline errors and result objects
- Unit tests for configuration, identifiers, transitions, failures, and
  cancellation; runnable in-memory YAML example

**Status: complete** — 69 tests pass; no distributed execution.

## DataHub and DataCleaner increment (complete)

- Local dataset import for CSV, JSON, JSONL, TXT, and ImageFolder, plus safe
  ZIP/tar extraction with traversal, link, encryption, and size-limit checks
- Immutable original copies, dataset metadata, inspection, and read-only
  validation (`DataHub`)
- Configurable cleaning (normalize, drop missing/duplicates/malformed, fill
  missing) with before/after quality reports and processed versions
  (`DataCleaner`)
- `etk data` CLI commands: import, list, show, validate, inspect, clean
- Unit and CLI tests; runnable example under `examples/data_hub/`;
  [docs/data.md](docs/data.md)

**Status: complete** — originals are never modified; validation-only runs
write nothing; no visual annotation platform.

## Phase 2 — Model and dataset adapters (next)

- CSV dataset adapter implementing `DatasetAdapter`
- scikit-learn RandomForest adapter implementing `ModelAdapter`
- Accuracy evaluator implementing `EvaluationBackend`
- Register adapters in the plugin registry
- `etk run CONFIG` command: validate config → train → evaluate → store metrics
- End-to-end test with the sample CSV in `examples/classical_ml/data/`

## Phase 3 — HTTP API

- FastAPI app in `apps/api` exposing the endpoints in `apps/api/README.md`
- Reuse configuration models for request validation
- API tests (FastAPI TestClient)

## Phase 4 — Web dashboard

- Replace the `apps/web` shell with experiment list/detail/run views
- Connect to the Phase 3 API
- Charts with Recharts

## Phase 5 — LLM fine-tuning

- Hugging Face Transformers + PEFT model/training adapters (extra `[dl]`)
- Example under `examples/llm_finetuning/`

## Phase 6 — Hardware backends

- `hardware` package: CPU/CUDA/MPS device selection
- Tested compatibility matrix — compatibility is only documented for
  hardware actually tested

## Rules across all phases

- Small, reviewable changes; tests written alongside implementation.
- Never overwrite working functionality without justification.
- No Kubernetes, Redis, Celery, or distributed infrastructure.
- Original datasets are never modified.
