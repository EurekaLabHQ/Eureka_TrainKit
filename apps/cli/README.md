# Eureka TrainKit CLI

The official command is `trainkit`, implemented with Typer. The existing `etk`
entry point and plural `experiments` group remain available for compatibility.

```bash
pip install -e ".[dev]"
trainkit --help
# Optional classical ML dependencies:
pip install -e ".[classic]"
# Optional PyTorch dependencies:
pip install -e ".[dl]"
```

## Workspace

Commands use the workspace selected by, in order:

1. `trainkit --workspace PATH ...`
2. `TRAINKIT_WORKSPACE`
3. `ETK_WORKSPACE` (legacy)
4. the current directory

```bash
trainkit init my-project
trainkit --workspace my-project experiment list
# or:
TRAINKIT_WORKSPACE=my-project trainkit experiment list
```

The workspace contains `trainkit.db`, `artifacts/`, `data_hub/`, dataset build
versions, and exported models. Original input datasets are never overwritten.

## Command reference

| Command | Purpose |
| --- | --- |
| `trainkit init PATH` | Initialize a workspace |
| `trainkit data import SOURCE` | Import a local dataset immutably |
| `trainkit data validate [SOURCE]` | Validate one source, or all hub datasets when omitted |
| `trainkit data list` / `show ID` / `inspect SOURCE` / `clean ID` | Existing data management commands |
| `trainkit dataset build [DATASET_ID]` | Build reproducible train/validation/test splits |
| `trainkit hardware detect [--device DEVICE]` | Report actual runtime capabilities |
| `trainkit model list` | List supported model adapters |
| `trainkit train start --config CONFIG.yaml` | Validate, train, evaluate, and persist a run |
| `trainkit train resume EXPERIMENT_ID` | Resume from a persisted checkpoint |
| `trainkit experiment list [--status STATUS]` | List experiment history |
| `trainkit experiment show EXPERIMENT_ID` | Show config, metrics, runs, logs, and associations |
| `trainkit evaluate EXPERIMENT_ID` | Evaluate the latest or selected checkpoint |
| `trainkit model export EXPERIMENT_ID` | Export a checkpoint to a local file |
| `trainkit health` | Check metadata and artifact storage |

Use `trainkit COMMAND --help` for all options. `dataset build` accepts
`--source`, `--config`, split ratios, `--random-state`, `--stratify-column`,
`--group-column`, and `--prevent-leakage`. With no dataset argument it builds
the most recently imported hub dataset. `data validate` with no source likewise
validates all imported datasets and returns an error when the hub is empty.

### Configuration

Canonical configurations use the core `CoreConfig` sections:

```yaml
project:
  name: my-project
dataset:
  name: people
  source_type: csv
  source: ./dataset.csv
  target_column: target
model:
  name: logistic_regression
  framework: sklearn
training:
  test_size: 0.25
  random_state: 42
evaluation:
  metrics: [accuracy, precision, recall, f1]
```

Legacy `ExperimentConfig` files with `name`, `dataset`, and `training` are also
accepted; the local service derives a model from `training.trainer`. Training
currently supports local CSV/JSON and in-memory records through the shared
service. Hugging Face sources require a separate adapter and are rejected with
a structured error rather than silently ignored.

### Output, progress, and errors

Commands print human-readable summaries. Training emits epoch/step progress and
checkpoint messages from core `TrainingEvent` objects. Add `--json` to commands
that support it for machine-readable output.

Errors include a stable code, message, optional stage, and structured details.
Exit codes are:

- `0`: success
- `1`: validation, configuration, storage, dependency, or runtime failure
- `2`: Typer command-line usage error (for example, a missing required argument)

## Resume semantics

PyTorch resume restores model weights, optimizer and scheduler state, RNG state,
epoch, and step through the core training engine, then runs the configured
number of additional epochs. Native scikit-learn estimators do not support
incremental fitting; `train resume` restores the estimator and performs a new
persisted evaluation instead. This limitation is reported in terminal output
and experiment metadata rather than presented as an incremental fit.

The CLI evaluation service currently targets classification metrics. Regression
training remains available through the Python `TrainingEngine` API; use a
structured error rather than treating regression output as classification
metrics.
