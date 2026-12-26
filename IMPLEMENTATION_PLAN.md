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

## DatasetBuilder and hardware detection increment (complete)

- Exact train/validation/test allocation with configurable ratios and local
  random seeds
- Stratified classification splits, group-safe splitting, duplicate-feature
  leakage prevention, integrity reports, and cross-partition leakage checks
- In-memory and optional persisted dataset versions with source, content, and
  split checksums under `builder_versions/`
- Runtime CPU, NVIDIA CUDA, AMD ROCm, Intel XPU, and optional MPS detection
  with PyTorch API/tensor probes and capability reporting
- Core `HardwareAdapter` integration, explicit required-device errors, and
  graceful CPU fallback; `HardwareConfig` supports `rocm`, `xpu`, and
  `required`
- Unit and mocked hardware tests plus runnable examples and
  [docs/hardware.md](docs/hardware.md)

**Status: complete** — 215 tests pass. Accelerator behavior is covered by
mocks; physical accelerator compatibility remains subject to hardware tests.

## Training engine increment (complete)

- Scikit-learn logistic regression and random-forest model adapters
- PyTorch MLP and CNN initialization with seeded CPU-compatible training loops
- Optimizer, loss, and learning-rate scheduler configuration
- Epoch/batch tracking, structured events, callbacks, and early stopping
- Atomic model/optimizer/scheduler checkpoints, random state, config metadata,
  JSONL logs, and a unified `TrainingResult`
- Synthetic integration tests and [docs/training.md](docs/training.md)

**Status: complete** — 13 focused tests pass with real CPU ML runtimes; the
minimal suite reports 222 passed and 1 skipped. Physical accelerator validation
remains a separate Phase 6 activity.

## EvalLab and Experiment Management increment (complete)

- Dependency-light accuracy, precision, recall, F1, and confusion-matrix metrics
- Binary, macro, micro, weighted, and per-class averaging with stable labels
- `EvalLabBackend` implementation of the core `EvaluationBackend` contract
- SQLite persistence for metric history, logs, dataset versions, and checkpoints
- Training/evaluation ingestion, historical queries, comparisons, and artifact copying
- JSON and Markdown reproducibility reports plus restart/persistence tests
- [docs/evaluation.md](docs/evaluation.md)

**Status: complete** — 9 new focused tests pass. System Python reports 236
passed with the known unrelated ImageFolder test deselected; the minimal venv
reports 230 passed and 1 skipped with the same deselection. The unfiltered
system run has only that pre-existing ImageFolder metadata failure. No
distributed execution was introduced.

## Official CLI and shared service increment (complete)

- Official `trainkit` Typer entry point with `data`, `dataset`, `model`,
  `hardware`, `train`, `experiment`, and `evaluate` workflows
- Legacy `etk` entry point and plural `experiments` group preserved
- `TrainKitService` owns configuration normalization, data preparation,
  training/evaluation orchestration, checkpoint restore, export, and dataset
  builds; the CLI only formats output and handles errors
- PyTorch checkpoint resume restores weights, optimizer/scheduler/RNG state,
  epoch, and step; scikit-learn resume explicitly performs restored-estimator
  evaluation rather than claiming incremental fitting
- Official CLI reference in [apps/cli/README.md](apps/cli/README.md) and
  end-to-end command/workflow tests

**Status: complete** — 9 official CLI tests pass. System Python reports 245
passed with the known unrelated ImageFolder test deselected; the minimal venv
reports 235 passed and 5 skipped with the same deselection. The unfiltered
system run has only that pre-existing ImageFolder metadata failure. No
distributed execution was introduced.

## Phase 2 — Model and dataset adapters (remaining)

- CSV dataset adapter implementing `DatasetAdapter` for pipeline integrations
- Register EvalLab and other adapters in the plugin registry

## Phase 3 — HTTP API (complete)

- FastAPI app in `apps/api` with project, dataset, model, training, experiment,
  evaluation, artifact, report, and registry endpoints
- Reuse core configuration models and structured error responses
- Local background jobs with WebSocket snapshots, event history, and polling-
  compatible job status; no distributed worker infrastructure
- FastAPI TestClient integration coverage in
  `tests/integration/test_api_dashboard.py`

**Status: complete** — 3 API integration tests pass, including a real CSV
training job, live WebSocket events, evaluation, reports, and checkpoint export.

## Phase 4 — Web dashboard (complete)

- Responsive React + TypeScript + Tailwind interface with eight connected pages
- Real API client, loading/error/empty states, and no hardcoded demo metrics
- Live WebSocket training monitor with polling fallback and Recharts visualizations
- Dataset import/build, pipeline launch, evaluation, history, reports, and model
  registry/export workflows
- Frontend unit tests plus typecheck, ESLint, and production build verification

**Status: complete** — 4 frontend unit tests pass. System Python reports 248
passed with the known unrelated ImageFolder test deselected; the minimal venv
reports 235 passed and 6 skipped with the same deselection. Active API jobs are
process-local; persisted experiment history survives restarts.

## Phase 5 — LLM fine-tuning (optional backend implemented)

- Lazy Hugging Face Transformers + Datasets + PEFT LoRA backend (extra `[llm]`)
- Shared training events/results, memory checks, checkpoint and adapter export
- CLI `llm` commands, persistent experiment metadata, and local example
- Mock-based integration and safety tests; physical model/accelerator validation
  remains separate

**Status: implemented with limitations** — LLM resume, generation evaluation,
and dashboard exposure are not yet implemented. No compatibility is claimed for
untested models or accelerators. See `docs/llm_finetuning.md`.

## Phase 6 — Hardware backend validation

- Runtime detection and the core hardware adapter are implemented
- Validate physical CUDA/ROCm/XPU/MPS compatibility on target machines and
  maintain a tested compatibility matrix — compatibility is only documented
  for hardware actually tested

## Rules across all phases

- Small, reviewable changes; tests written alongside implementation.
- Never overwrite working functionality without justification.
- No Kubernetes, Redis, Celery, or distributed infrastructure.
- Original datasets are never modified.
