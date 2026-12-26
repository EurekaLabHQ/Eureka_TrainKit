# Specification

This document defines the contracts TrainKit exposes. Implementations must
match these specs; changes require updating this document and the tests.

## Experiment configuration

Top-level model: `trainkit.core.config.ExperimentConfig` (Pydantic v2,
`extra="forbid"` — unknown fields are rejected).

### `DatasetConfig`

| Field | Type | Required | Rules |
| ----- | ---- | -------- | ----- |
| `name` | str | yes | non-empty |
| `source_type` | `csv` \| `json` \| `hf` \| `memory` | yes | enum |
| `source` | str | yes | non-empty; for `csv`/`json` the file must exist |
| `target_column` | str \| null | no | target column for supervised learning |
| `feature_columns` | list[str] \| null | no | null = all columns except target |

### `TrainingConfig`

| Field | Type | Default | Rules |
| ----- | ---- | ------- | ----- |
| `trainer` | str | — | non-empty; must name a registered trainer adapter |
| `evaluator` | str | — | non-empty; must name a registered evaluator |
| `hyperparameters` | dict | `{}` | model-specific |
| `test_size` | float | `0.2` | `0 < test_size < 1` |
| `random_state` | int \| null | `42` | seed for reproducibility |
| `device` | `auto` \| `cpu` \| `cuda` \| `mps` | `auto` | enum |

### `ExperimentConfig`

| Field | Type | Default |
| ----- | ---- | ------- |
| `name` | str | required, non-empty |
| `description` | str | `""` |
| `dataset` | DatasetConfig | required |
| `training` | TrainingConfig | required |
| `tags` | list[str] | `[]` |

A JSON Schema for this model is generated at
`configs/schemas/experiment.schema.json` via
`python scripts/generate_config_schema.py`.

## CLI specification

Command: `etk` (entry point `trainkit_cli.app:app`).
Workspace resolution: `ETK_WORKSPACE` environment variable, default `.`.

| Command | Description |
| ------- | ----------- |
| `etk init PATH` | Create a workspace (SQLite DB + artifacts dir) at PATH |
| `etk health` | Check metadata and artifact storage; exit 1 on failure |
| `etk experiments list [--status S]` | List experiments, newest first |
| `etk experiments show ID` | Show experiment details and run count |
| `etk experiments delete ID [--yes]` | Delete an experiment (asks unless `--yes`) |

## Storage schema

Database: `<workspace>/trainkit.db` (SQLite, foreign keys on).

### `experiments`

| Column | Type | Notes |
| ------ | ---- | ----- |
| `id` | TEXT | primary key (UUID) |
| `name` | TEXT | not null |
| `description` | TEXT | default `''` |
| `config_json` | TEXT | full serialized `ExperimentConfig` |
| `status` | TEXT | `pending` \| `running` \| `completed` \| `failed` |
| `created_at` | TEXT | ISO-8601 UTC |
| `updated_at` | TEXT | ISO-8601 UTC |
| `completed_at` | TEXT | null until completed/failed |

### `runs`

| Column | Type | Notes |
| ------ | ---- | ----- |
| `id` | TEXT | primary key (UUID) |
| `experiment_id` | TEXT | FK → experiments.id |
| `status` | TEXT | `running` \| `completed` \| `failed` |
| `metrics_json` | TEXT | default `'{}'` |
| `started_at` | TEXT | ISO-8601 UTC |
| `finished_at` | TEXT | null while running |
| `error` | TEXT | null on success |

Index: `idx_runs_experiment` on `runs(experiment_id)`.

### Artifacts

Files under `<workspace>/artifacts/<experiment_id>/<name>`. Nested paths
(such as `checkpoints/epoch1/model.bin`) are supported. Deleting an
experiment removes its metadata; artifact cleanup is a separate operation.

## Plugin registry

`trainkit.core.registry.registry` with categories:

- `trainers` — factories producing `Trainer` implementations
- `datasets` — factories producing `Dataset` implementations
- `evaluators` — factories producing `Evaluator` implementations

Registration is by unique name per category; duplicates raise `ValueError`.

## HTTP API (planned — Phase 3)

See `apps/api/README.md` for the planned endpoint list. The API will reuse
`ExperimentConfig` as request/response models; no training logic in the API
layer.
