# Architecture

## Principles

1. **Core-first** — the engine in `packages/trainkit` is complete and
   frontend-independent; apps are thin shells over it.
2. **Local-first** — everything runs on the developer's machine: SQLite +
   local filesystem. No Redis, Celery, Kubernetes, or distributed infra in
   the MVP.
3. **Shared interfaces** — CLI and web (and later API) consume the exact same
   core interfaces.
4. **Separation of concerns** — data processing, training, evaluation, and
   storage are separate modules.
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
│  experiments  — lifecycle orchestration          │
│  core         — interfaces, config, registry     │
│  storage      — SQLite metadata + artifact store │
│  data/models/training/evaluation/hardware         │
│               — adapters (planned)               │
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
| `core.interfaces` | ABCs: `Dataset`, `Trainer`, `Evaluator`, `StorageBackend`, `ArtifactStore` | Implemented |
| `core.config` | Pydantic v2 models: `DatasetConfig`, `TrainingConfig`, `ExperimentConfig` with validation | Implemented |
| `core.registry` | Named plugin registry (`trainers`, `datasets`, `evaluators`) | Implemented |
| `storage.sqlite` | Experiment/run/metric metadata in SQLite (raw `sqlite3`) | Implemented |
| `storage.filesystem` | Artifact storage under the workspace (checkpoints, logs) | Implemented |
| `experiments.manager` | `ExperimentManager`: create/list/delete experiments, start/finish runs | Implemented |
| `data` | Dataset adapters, splitting, preprocessing | Planned |
| `models` | Trainer adapters (sklearn, PyTorch, HF/PEFT) | Planned |
| `training` | Fit/predict orchestration, checkpointing, seeding | Planned |
| `evaluation` | Metric evaluators | Planned |
| `hardware` | Device selection (CPU/CUDA/MPS), tested compatibility matrix | Planned |

### `apps/`

| App | Responsibility | Status |
| --- | -------------- | ------ |
| `apps/cli` | `etk` command: init workspace, list/show/delete experiments, health | Implemented |
| `apps/api` | HTTP API over the core engine for the dashboard | Planned (Phase 3) |
| `apps/web` | React dashboard shell (Vite + TS + Tailwind) | Scaffold |

## Dependency boundaries

Enforced by convention and CI review; imports are checked in PRs.

1. **Apps depend on packages, never the reverse.**
   `trainkit` must not import `trainkit_cli`, `fastapi`, or anything under
   `apps/`.
2. **`core` is dependency-light.** `trainkit.core` may depend only on the
   standard library and Pydantic. It must not import storage, experiments,
   or ML libraries.
3. **`storage` is stdlib-only.** `trainkit.storage` uses `sqlite3` and
   `pathlib`; no ML or web dependencies.
4. **`experiments` sits on core + storage.** It orchestrates but contains no
   model logic.
5. **Adapters depend on core interfaces.** `data`, `models`, `evaluation`,
   `training`, `hardware` implement `core.interfaces` and register in
   `core.registry`. Heavy ML dependencies (torch, transformers, sklearn)
   live behind optional extras (`[dl]`, `[classic]`) and are imported lazily
   inside adapter modules.
6. **No circular imports.** Dependency direction is strictly:
   `apps → experiments → {core, storage} ← adapters → core`.
7. **CLI contains no business logic.** All commands delegate to
   `ExperimentManager`.

## Configuration and data flow

```
ExperimentConfig (Pydantic, validated)
        │
        ▼
ExperimentManager.create()  ──► SQLite: experiments row (config JSON)
        │
        ▼
ExperimentManager.start_run() ──► SQLite: runs row (status=running)
        │
        ▼  (Phase 2+) adapter pipeline: data → models → training → evaluation
        │
        ▼
ExperimentManager.finish_run(metrics) ──► SQLite: runs row (metrics JSON)
        │                                   experiments row (status=completed)
        ▼
artifacts/  — model checkpoints, logs, reports (filesystem)
```

## Storage schema

See [SPECIFICATION.md](SPECIFICATION.md#storage-schema) for the full table
definitions. Metadata lives in `<workspace>/trainkit.db`; artifacts live in
`<workspace>/artifacts/<experiment_id>/`.
