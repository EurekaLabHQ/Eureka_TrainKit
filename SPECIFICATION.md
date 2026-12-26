# Specification

This document defines the contracts TrainKit exposes. Implementations must
match these specs; changes require updating this document and the tests.

## Core configuration

The canonical pipeline model is `trainkit.core.config.CoreConfig` (also
available as `TrainKitConfig` and `PipelineConfig`). It is a Pydantic v2 model
with `extra="forbid"`; unknown fields are rejected at the boundary.

`CoreConfig` contains six sections:

| Section | Model | Required |
| ------- | ----- | -------- |
| `project` | `ProjectConfig` | yes |
| `dataset` | `DatasetConfig` | yes |
| `model` | `ModelConfig` | yes |
| `training` | `TrainingConfig` | no; defaults are provided |
| `hardware` | `HardwareConfig` | no; defaults are provided |
| `evaluation` | `EvaluationConfig` | no; defaults are provided |

If `name` is omitted, it is derived from `project.name`. The original
`ExperimentConfig` remains available for experiment registration and accepts
the original `name`/`dataset`/`training` shape.

### `ProjectConfig`

| Field | Type | Default | Rules |
| ----- | ---- | ------- | ----- |
| `name` | str | required | non-empty |
| `description` | str | `""` | — |
| `root` | Path \| null | `null` | base for relative local data paths |
| `tags` | list[str] | `[]` | free-form tags |

### `DatasetConfig`

| Field | Type | Required | Rules |
| ----- | ---- | -------- | ----- |
| `name` | str | yes | non-empty |
| `source_type` | `csv` \| `json` \| `hf` \| `memory` | yes | enum |
| `source` | str | yes | non-empty; local files must exist |
| `target_column` | str \| null | no | target column |
| `feature_columns` | list[str] \| null | no | non-empty, unique names |
| `adapter` | str \| null | no | dataset adapter name |
| `options` | dict | `{}` | adapter-specific options |

### `ModelConfig`

| Field | Type | Default | Rules |
| ----- | ---- | ------- | ----- |
| `name` | str | required | non-empty |
| `adapter` | str \| null | `null` | model adapter name |
| `framework` | str \| null | `null` | optional framework name |
| `hyperparameters` | dict | `{}` | model-specific values |

### `TrainingConfig`

| Field | Type | Default | Rules |
| ----- | ---- | ------- | ----- |
| `trainer` | str \| null | `null` | legacy training backend name |
| `evaluator` | str \| null | `null` | legacy evaluation backend name |
| `hyperparameters` | dict | `{}` | training-specific values |
| `test_size` | float | `0.2` | `0 < test_size < 1` |
| `random_state` | int \| null | `42` | reproducibility seed |
| `device` | `auto` \| `cpu` \| `cuda` \| `rocm` \| `xpu` \| `mps` | `auto` | legacy device preference |
| `epochs` | int | `1` | `>= 1` |
| `batch_size` | int | `32` | `>= 1` |
| `learning_rate` | float \| null | `null` | `> 0` when provided |
| `shuffle` | bool | `true` | — |

### `HardwareConfig`

| Field | Type | Default | Rules |
| ----- | ---- | ------- | ----- |
| `device` | `auto` \| `cpu` \| `cuda` \| `rocm` \| `xpu` \| `mps` | `auto` | requested device |
| `required` | bool | `false` | fail instead of CPU fallback when unavailable |
| `adapter` | str \| null | `null` | hardware adapter name |
| `num_workers` | int | `0` | `>= 0` |
| `mixed_precision` | bool | `false` | — |
| `options` | dict | `{}` | adapter-specific options |

### `EvaluationConfig`

| Field | Type | Default | Rules |
| ----- | ---- | ------- | ----- |
| `evaluator` | str \| null | `null` | evaluation backend name |
| `metrics` | list[str] | `["accuracy"]` | non-empty, unique names |

### YAML API

```python
from trainkit.core import dump_yaml_config, load_config, load_yaml_config

config = load_yaml_config("examples/core_engine/pipeline.yaml")
config = load_config({"project": {"name": "demo"}, ...})
dump_yaml_config(config, "validated.yaml")
```

YAML is parsed with `yaml.safe_load`; JSON is accepted as a YAML subset. For a
file-based configuration, a missing `project.root` defaults to the YAML file's
directory. Relative CSV/JSON sources are resolved against that root and must
exist. Loading and validation failures raise `ConfigError` with `code`,
`message`, `details`, and a structured `errors` list. See
`configs/schemas/*.schema.json` for generated schemas; regenerate them with
`python scripts/generate_config_schema.py`.

## Unified experiment identifier

`trainkit.core.identifiers.ExperimentId` is a validated UUID string subclass.
Use `ExperimentId.generate()` or `new_experiment_id()`; it remains compatible
with existing SQLite and filesystem string APIs. `ExperimentManager.create()`
returns this type. Invalid UUID strings are rejected rather than creating
inconsistent identifiers.

## Adapter contracts

All pipeline adapters are defined in `trainkit.core.interfaces`:

| Contract | Required operations | Result/data types |
| -------- | ------------------- | ----------------- |
| `DatasetAdapter` | `name`, `load(config)`, `split(data, ...)` | `DatasetSplit` |
| `ModelAdapter` | `name`, `fit(...)`, `predict(model, data)` | fitted model / predictions |
| `TrainingBackend` | `name`, `train(model, split, config, hardware)` | `TrainingResult` |
| `EvaluationBackend` | `name`, `evaluate(model, result, split, config)` | `EvaluationResult` |
| `HardwareAdapter` | `name`, `resolve(config)` | `HardwareContext` |

`PipelineAdapters` groups the five contracts. `DatasetSplit`,
`TrainingResult`, `TrainingEvent`, `EvaluationResult`, and `HardwareContext` are dataclasses.
The original `Dataset`, `Trainer`, and `Evaluator` names remain aliases for
backwards compatibility; new pipeline implementations should use the explicit
adapter names above. Adapters must not modify original datasets, and hardware
adapters must only resolve hardware they have actually tested.

## DatasetBuilder contract

`trainkit.data.DatasetBuilder` accepts record sequences, `DatasetData`, or
`DatasetMetadata` (with a DataHub). `split()`/`build()` returns a
`DatasetBuildResult` containing `train`, `validation`, and `test` lists plus
`integrity`, `leakage`, and `version` metadata. It supports:

- `SplitRatios` or mapping/sequence ratios that sum to 1, with train > 0
- `random_state`, `seed`, or `random_seed` for reproducible local RNG use
- optional stratification by an explicit target or `label`/`target`/`class`/`y`
- group-safe splitting and duplicate-feature leakage prevention
- non-destructive integrity and cross-partition leakage reports
- in-memory versions and optional JSON persistence under `builder_versions/`

The result supports iteration, mapping-style access, and `to_dict()`. Original
records and DataHub originals are never modified. See [docs/data.md](docs/data.md#datasetbuilder).

## Hardware detection contract

`trainkit.hardware.HardwareDetector` lazily checks the local runtime and returns
dictionary-compatible `HardwareInfo`/`HardwareReport` objects. Stable fields are
`device`, `available`, `backend`, and `memory_available`; capability details
include vendor, name, count, compute capability, memory, and PyTorch version.
Supported public devices are `cpu`, `cuda` (NVIDIA), `rocm` (AMD), `xpu`
(Intel), and optional `mps`.

A device is available only after runtime API checks and, when supported, a
small tensor probe succeeds. Hardware presence reported by vendor commands is
kept separate from framework compatibility. `select()` chooses an available
accelerator for `auto`, otherwise CPU. An explicitly requested unavailable
accelerator falls back to CPU unless `required=True`, which raises
`HardwareUnavailableError` with code `hardware_unavailable`.
`RuntimeHardwareAdapter` implements the core `HardwareAdapter` contract and
returns `HardwareContext`. `HardwareConfig.device` accepts `rocm` and `xpu`, and
`HardwareConfig.required` controls fallback. See [docs/hardware.md](docs/hardware.md).

## Training engine contract

`trainkit.training.TrainingEngine` provides a synchronous local API for
`logistic_regression`, `random_forest` (scikit-learn), and `mlp`/`cnn`
(PyTorch). The optional `classic` and `dl` extras supply NumPy/scikit-learn and
PyTorch respectively; importing the base package does not require them.

```python
result = TrainingEngine(
    model_type="mlp",
    framework="pytorch",
    epochs=5,
    batch_size=32,
    optimizer="adam",
    loss="cross_entropy",
    scheduler="step",
    early_stopping={"patience": 2},
    checkpoint_dir="artifacts/run",
    device="cpu",
).train(X_train, y_train, validation_data=(X_valid, y_valid))
```

`TrainingEngineConfig` validates epochs, batch size, learning rate, optimizer,
loss, scheduler, early stopping, checkpoint, device, seed, and model parameters.
The existing core `TrainingConfig` and `CoreConfig` are accepted as inputs.
The scikit-learn path uses native estimator `fit` and reports one full-batch
fit as epoch/step 1; the PyTorch path executes actual epoch and mini-batch
loops. Optimizer choices are SGD, Adam, AdamW, and RMSprop. Loss choices are
cross-entropy, MSE, MAE, and binary cross-entropy. Schedulers are step,
exponential, cosine annealing, and reduce-on-plateau.

Both paths return the core `TrainingResult`, extended with `history`, `events`,
`logs`, `checkpoints`, `epochs`, and `steps` while retaining `model` and
`metadata`. `TrainingEvent` contains `event_type`, optional `epoch`/`step`,
metrics, details, and a timestamp. Callback hooks and listener subscriptions
are synchronous and local.

Checkpoints contain model weights, optimizer and scheduler state when
applicable, epoch, global step, available Python/NumPy/torch random states,
metrics, configuration, and inferred PyTorch architecture metadata. PyTorch
uses `.pt`; scikit-learn uses a documented fitted-estimator `.pkl` snapshot.
Writes are atomic. JSONL event logs default to `training_log.jsonl` beneath the
checkpoint directory. Checkpoint loading is restricted to trusted local files.

See [docs/training.md](docs/training.md) for input forms, callback hooks,
scheduler options, restoration helpers, and limitations.

## EvalLab and experiment history

`trainkit.evaluation.EvalLab` provides dependency-light classification metrics:
accuracy, precision, recall, F1, and a labeled confusion matrix. It supports
`binary`, `macro`, `micro`, `weighted`, and per-class (`none`) averaging. The
result exposes `metrics`, `details`, `labels`, `per_class`, and
`confusion_matrix`, plus mapping-style access. `EvalLabBackend` adapts it to the
core `EvaluationBackend` pipeline contract.

`ExperimentManager` persists evaluation metrics and structured logs in SQLite,
tracks dataset versions and checkpoints, and copies source artifacts into the
experiment's local artifact directory without modifying originals. It provides
historical queries, experiment comparisons, training-result ingestion, and JSON
or Markdown reproducibility reports. See [docs/evaluation.md](docs/evaluation.md)
for examples and averaging semantics.

## Pipeline lifecycle

`PipelineState` values are uppercase:

```
PENDING → VALIDATING → PREPARING → RUNNING → EVALUATING → COMPLETED
```

The complete explicit transition table is:

| Current | Allowed targets |
| ------- | --------------- |
| `PENDING` | `VALIDATING`, `FAILED`, `CANCELLED` |
| `VALIDATING` | `PREPARING`, `FAILED`, `CANCELLED` |
| `PREPARING` | `RUNNING`, `FAILED`, `CANCELLED` |
| `RUNNING` | `EVALUATING`, `FAILED`, `CANCELLED` |
| `EVALUATING` | `COMPLETED`, `FAILED`, `CANCELLED` |
| `COMPLETED`, `FAILED`, `CANCELLED` | none (terminal) |

Invalid edges raise `InvalidTransitionError` with `current` and `target`
details. `PipelineStateMachine` can be used independently for state-transition
tests.

`PipelineOrchestrator` executes synchronously in the calling process:

```python
pipeline = PipelineOrchestrator(config, adapters)
unsubscribe = pipeline.subscribe(lambda event: print(event.to_dict()))
result = pipeline.run()  # returns COMPLETED/FAILED/CANCELLED result
# or: result = pipeline.run_or_raise()
```

- `state_changed` events report every transition.
- `progress` events report values from `0.0` to `1.0`.
- `error` and `cancelled` events report terminal outcomes.
- `PipelineResult.error` and `PipelineOrchestrator.error` contain structured
  errors with `code`, `message`, `stage`, and `details`.
- `cancel()` is cooperative between stages; there is no distributed or
  background execution.
- The core has no FastAPI or React dependency.

A runnable example is in `examples/core_engine/run_pipeline.py`.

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
| `etk data import SOURCE [--name N] [--format F] [--hub DIR]` | Import a file, directory, or archive as a new immutable dataset |
| `etk data list [--hub DIR]` | List datasets in the hub |
| `etk data show ID [--hub DIR]` | Show dataset metadata and processed versions |
| `etk data validate SOURCE [--format F]` | Validate a source read-only; exit 1 when invalid |
| `etk data inspect SOURCE [--format F]` | Inspect fields, types, labels, and preview read-only |
| `etk data clean ID [--config FILE] [--validate-only] [--hub DIR]` | Clean into a new processed version, or project changes only |

Data hub resolution: `--hub` option, `ETK_DATA_HUB` environment variable,
default `./data_hub`. See [docs/data.md](docs/data.md) for formats, the
cleaning config schema, and safety limits.

## Storage schema

Database: `<workspace>/trainkit.db` (SQLite, foreign keys on).

### `experiments`

| Column | Type | Notes |
| ------ | ---- | ----- |
| `id` | TEXT | primary key (UUID) |
| `name` | TEXT | not null |
| `description` | TEXT | default `''` |
| `config_json` | TEXT | full serialized `ExperimentConfig` |
| `status` | TEXT | `pending` \| `running` \| `completed` \| `failed` \| `cancelled` |
| `created_at` | TEXT | ISO-8601 UTC |
| `updated_at` | TEXT | ISO-8601 UTC |
| `completed_at` | TEXT | null until completed/failed/cancelled |

### `runs`

| Column | Type | Notes |
| ------ | ---- | ----- |
| `id` | TEXT | primary key (UUID) |
| `experiment_id` | TEXT | FK → experiments.id |
| `status` | TEXT | `running` \| `completed` \| `failed` \| `cancelled` |
| `metrics_json` | TEXT | default `'{}'` |
| `started_at` | TEXT | ISO-8601 UTC |
| `finished_at` | TEXT | null while running |
| `error` | TEXT | null on success |

Index: `idx_runs_experiment` on `runs(experiment_id)`.

### Evaluation and associations

| Table | Purpose |
| --- | --- |
| `experiment_metrics` | Metric name, JSON value, timestamp, and optional run ID |
| `experiment_logs` | Level, message, structured JSON data, timestamp, and optional run ID |
| `experiment_datasets` | Dataset name/version, source/artifact paths, and metadata |
| `experiment_checkpoints` | Checkpoint name/path, run ID, epoch, step, and metadata |

These tables are created with `IF NOT EXISTS`; opening an older database adds
the tables without removing existing experiment or run records.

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
configuration models for request/response validation; no training logic in
the API layer.
