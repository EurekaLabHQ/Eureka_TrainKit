# Architecture

## Principles

1. **Core-first** — the engine in `packages/trainkit` is complete and
   frontend-independent; apps are thin shells over it.
2. **Local-first** — local execution uses SQLite + local filesystem and
   synchronous pipeline execution by default. Optional cloud execution is an
   explicit adapter, not a distributed-MVP dependency. No Redis, Celery,
   Kubernetes, or distributed infrastructure is introduced.
3. **Shared interfaces** — CLI, pipeline, and later web/API consumers use the
   same core contracts.
4. **Separation of concerns** — configuration, data processing, model
   adapters, training, evaluation, hardware, and storage are separate modules.
5. **Adapters** — models and hardware backends plug in through interfaces and
   a registry, not through hard-coded imports.
6. **Reproducibility** — every experiment stores its full validated config;
   splits and training use explicit random seeds.
7. **Data immutability** — original datasets are never modified; only
   artifacts under the workspace directory are written.
8. **Honest compatibility** — hardware support is only claimed after testing.

## Layers

```
┌──────────────────────────────────────────────────┐
│ apps/cli  (typer)   apps/api (FastAPI, planned)  │
│ apps/web  (React dashboard, planned)             │
└────────────────────┬─────────────────────────────┘
                     │ uses
┌────────────────────▼─────────────────────────────┐
│ packages/trainkit                                │
│  experiments  — experiment/run metadata lifecycle│
│  core.config  — six Pydantic sections + YAML I/O │
│  core         — interfaces, IDs, errors, events  │
│  core.pipeline— explicit local state machine     │
│  storage      — SQLite metadata + artifact store │
│  data         — DataHub + DataCleaner + DatasetBuilder│
│  hardware     — runtime detection + CPU fallback       │
│  models/training/evaluation                           │
│               — model adapters + training + EvalLab metrics       │
└────────────────────┬─────────────────────────────┘
                     │ depends on
┌────────────────────▼─────────────────────────────┐
│ SQLite (metadata)  +  local filesystem (artifacts)│
└──────────────────────────────────────────────────┘
```

## Module responsibilities

### `packages/trainkit`

| Module | Responsibility | Status |
| ------ | -------------- | ------ |
| `core.config` | `ProjectConfig`, `DatasetConfig`, `ModelConfig`, `TrainingConfig`, `HardwareConfig`, `EvaluationConfig`, `CoreConfig`, YAML loading/validation | Implemented |
| `core.interfaces` | Dataset/model/training/evaluation/hardware contracts and result dataclasses; legacy aliases | Implemented |
| `core.identifiers` | Unified UUID-based `ExperimentId` | Implemented |
| `core.errors` | Structured configuration, transition, adapter, and pipeline errors | Implemented |
| `core.pipeline` | Explicit state machine, event reporting, local orchestrator | Implemented |
| `core.registry` | Named plugin registry (`trainers`, `datasets`, `evaluators`) | Implemented |
| `storage.sqlite` | Experiment/run/metric/log/dataset/checkpoint metadata in SQLite (raw `sqlite3`) | Implemented |
| `storage.filesystem` | Artifact storage under the workspace (checkpoints, logs) | Implemented |
| `experiments.manager` | `ExperimentManager`: lifecycle, evaluation/log ingestion, dataset/checkpoint associations, history, comparisons, and reproducibility reports | Implemented |
| `experiments.service` | `TrainKitService`: shared configuration normalization, data preparation, training/evaluation orchestration, checkpoint resume, export, and dataset builds for apps | Implemented |
| `data` | DataHub (immutable import, inspection, validation, safe archives), DataCleaner (configurable cleaning, quality reports, processed versions), and DatasetBuilder (seeded train/validation/test splits, stratification, integrity, leakage checks, version tracking) | Implemented |
| `data` (training adapter) | Dataset adapter loading and preprocessing for pipeline integrations | Planned |
| `models` | Logistic regression, random forest, PyTorch MLP/CNN factories and adapters; HF/PEFT planned | Implemented for the training increment |
| `training` | Unified engine, native sklearn fit, PyTorch loops, events, callbacks, early stopping, logs, checkpoints, seeding | Implemented (CPU integration tests) |
| `evaluation` | EvalLab accuracy/precision/recall/F1/confusion matrix, averaging strategies, and `EvalLabBackend` pipeline adapter | Implemented |
| `hardware` | Runtime CPU/CUDA/ROCm/XPU/MPS detection, capability reports, core hardware adapter, and CPU fallback | Implemented; physical accelerator compatibility matrix pending |
| `cloud` | Provider-neutral `CloudRunner`, optional Sandcovery adapter, durable cloud jobs, quota controls, artifacts, and remote worker packaging | Implemented with mocked tests; live provider validation pending |

### `apps/`

| App | Responsibility | Status |
| --- | -------------- | ------ |
| `apps/cli` | Official `trainkit` command plus legacy `etk`: local and optional cloud workflows | Implemented |
| `apps/api` | FastAPI REST + WebSocket transport, local background jobs, optional cloud routes, structured errors | Implemented |
| `apps/web` | Responsive React + TypeScript + Tailwind + Recharts dashboard with local and cloud job pages | Implemented |

## Dependency boundaries

Enforced by convention and CI review; imports are checked in PRs.

1. **Apps depend on packages, never the reverse.**
   `trainkit` must not import `trainkit_cli`, `fastapi`, React, or anything
   under `apps/`.
2. **`core` is dependency-light.** `trainkit.core` may depend only on the
   standard library, Pydantic, and PyYAML. It must not import storage,
   experiments, ML libraries, FastAPI, or React.
3. **`storage` is stdlib-only.** `trainkit.storage` uses `sqlite3` and
   `pathlib`; no ML or web dependencies.
4. **`experiments` separates metadata from workflows.** `ExperimentManager`
   sits on core + storage; `TrainKitService` orchestrates local data, training,
   evaluation, and artifact workflows without depending on an app frontend.
5. **Adapters depend on core interfaces.** Pipeline adapters implement
   `core.interfaces`; optional plugins can register in `core.registry`. Heavy
   ML dependencies (torch, transformers, sklearn) live behind optional extras
   (`[dl]`, `[classic]`) and are imported lazily inside adapter modules. The
   runtime hardware detector does not require PyTorch for CPU fallback.
6. **No circular imports.** Dependency direction is strictly:
   `apps → experiments.service → {core, storage, data, training, evaluation, models}`;
   `ExperimentManager` remains core + storage, and adapters depend on core.
7. **Apps contain no training business logic.** CLI commands and API routes
   delegate to `TrainKitService`, `ExperimentManager`, `DataHub`, `DataCleaner`,
   and `HardwareDetector`; the API only adds transport and local job handling.
8. **Pipeline execution is local.** The core orchestrator is synchronous. The
   optional API uses daemon threads for dashboard jobs and does not require a
   worker queue, network service, or distributed runtime.
9. **Cloud is an optional outer adapter.** `trainkit.cloud` depends on the shared
   services and provider-neutral models; core training never imports it. The
   Sandcovery SDK is loaded lazily only when a real provider request is made.

## Configuration and data flow

```
YAML / mapping / CoreConfig (Pydantic validated)
        │
        ▼
PipelineOrchestrator
  VALIDATING → PREPARING → RUNNING → EVALUATING → COMPLETED
        │
        ├── hardware adapter → HardwareContext
        ├── dataset adapter  → DatasetSplit
        ├── training backend → TrainingResult
        └── evaluation backend → EvaluationResult / metrics
        │
        ▼
PipelineEvent stream + PipelineResult + structured errors
```

The official CLI uses the shared application service for end-to-end workflows:

```
YAML / CoreConfig → TrainKitService
  → DatasetBuilder / record encoding
  → TrainingEngine + hardware adapter
  → EvalLabBackend
  → ExperimentManager (SQLite + artifacts)
```

The dashboard uses the same service through local HTTP and WebSocket transport:

```
React pages → FastAPI /api + /ws/events → API job manager
  → TrainKitService → TrainingEngine / EvalLab / ExperimentManager
  → WebSocket job events + SQLite history + filesystem artifacts
```

The existing experiment-registration flow remains available:

```
ExperimentConfig → ExperimentManager.create() → SQLite experiments row
ExperimentManager.start_run() → SQLite runs row
ExperimentManager.record_evaluation(...) → experiment_metrics + experiment_logs
ExperimentManager.associate_dataset/checkpoint(...) → association rows + copied artifacts
ExperimentManager.finish_run(metrics) → run metrics + experiment status
artifacts/ → model checkpoints, dataset versions, logs, reports (filesystem)
```

## Storage schema

See [SPECIFICATION.md](SPECIFICATION.md#storage-schema) for the full table
definitions. Metadata lives in `<workspace>/trainkit.db`; artifacts live in
`<workspace>/artifacts/<experiment_id>/`.

Training writes to `checkpoints/run-<run_id>/`. The manager copies external
checkpoints into the same namespace and registers each training result before
evaluation. SQLite upgrades the legacy experiment/name key in a transaction,
preserving surviving rows and paths. Overwritten historical rows cannot be
recovered. Evaluation and sklearn restore only consume an existing checkpoint.

For local record-based classifiers, `TrainKitService.start()` stages file inputs
once so the source hash and parser see the same bytes. Inline records enter the
same split and encoding pipeline. `DatasetBuilder` produces one version; the
experiment stores its ordered records in `datasets/<version>/splits.json` and
its fitted encoder, column choices, source and content checksums, split checksum,
ratios, seed, counts and timestamp in `manifest.json`. SQLite stores the manifest
SHA-256. The version directory is created exclusively before registration.

`run_inputs` links each local classifier run to a dataset association and, for
evaluation or resume, the selected input checkpoint. The checkpoint's owning run
determines which version to load. The service verifies the manifest and ordered
splits before encoding them. It never consults the original source on restore.
Keep the workspace private: checksums detect corruption assuming trusted metadata.
