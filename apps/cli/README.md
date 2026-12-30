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
# Optional Hugging Face LoRA fine-tuning dependencies:
pip install -e ".[llm]"
# Optional Sandcovery execution (Python 3.12+):
pip install -e ".[cloud]"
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
| `trainkit llm models` | List optional LoRA SFT backends |
| `trainkit llm validate --config CONFIG.yaml` | Validate SFT config without loading weights |
| `trainkit llm finetune --config CONFIG.yaml` | Train and persist a LoRA SFT run |
| `trainkit llm export EXPERIMENT_ID` | Export a PEFT adapter and tokenizer directory |
| `trainkit cloud run COMMAND` | Submit a bounded generic cloud command |
| `trainkit cloud train --config CONFIG.yaml` | Submit a supported CPU cloud training job |
| `trainkit cloud jobs` / `status ID` / `logs ID` | List, inspect, and stream cloud jobs |
| `trainkit cloud cancel ID` / `cleanup ID` | Cancel or destroy a cloud sandbox |
| `trainkit cloud artifacts ID` | Download persistent cloud artifacts |
| `trainkit cloud quota` / `resume ID` | Inspect limits or resume persisted state |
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

For PyTorch, resume from `final.pt` or a periodic epoch checkpoint. Version 2
restores model, optimizer, scheduler, global RNGs, DataLoader generator, early
stopping, epoch and step. The configured epoch count is an additional budget;
a triggered early stop remains in effect. Use `--checkpoint best.pt` for
evaluation or export only. CLI output and `--json` report the resume mode:
`epoch_boundary` for version 2 or `legacy_approximate` with a warning for version 1.
See [training](../../docs/training.md#resuming-pytorch-training) for limits.

Native scikit-learn estimators do not support
incremental fitting; `train resume` restores the estimator and performs a new
persisted evaluation instead. This limitation is reported in terminal output
and experiment metadata rather than presented as an incremental fit.

The CLI evaluation service currently targets classification metrics. Regression
training remains available through the Python `TrainingEngine` API; use a
structured error rather than treating regression output as classification
metrics.

### Optional LLM fine-tuning

`trainkit llm` is separate from the classification `train` and `evaluate`
commands. It validates a dedicated SFT YAML config, runs LoRA fine-tuning through
the optional `[llm]` extra, persists the run, and exports a PEFT adapter directory.
Model and dataset Hub downloads require explicit `local_files_only: false` and
`allow_download: true` settings. Memory estimates are required unless the user
explicitly accepts unverified memory. See `docs/llm_finetuning.md` for the full
configuration, licensing, and current resume/evaluation limitations.

### Optional cloud execution

`trainkit cloud` uses the same `CloudJobService` as the API and dashboard. The
default is a short-lived `2x4` CPU sandbox with free-hour-only routing, no
egress, bounded TTL/timeouts, and no paid fallback. Set `SANDCOVERY_API_KEY` in
the environment; never put it in a command or configuration file. The official
SDK requires Python 3.12+. Every create displays provider, payer, size, TTL,
estimated vCPU-hours, and cost, and requires `--cost-confirm`; an unconfirmed
request creates nothing. Free routing additionally requires a verified free
estimate and sufficient billing balance.

Cloud training currently accepts local CSV/JSON/JSONL/TXT or in-memory data and
supports logistic regression, random forest, and small PyTorch MLP CPU jobs.
CNN, ImageFolder, GPU, LLM, and Hugging Face download jobs are rejected. The
default `python:3.12` image is not self-contained: use `--image` with an image
containing TrainKit and the selected ML dependencies, or approved setup commands.
Dependency setup commands require `--allow-dependency-install`, explicit egress,
and `--cost-confirm`; non-`deny_all` setup currently requires explicit paid
routing and a budget. See `docs/cloud.md` for complete safety, persistence,
resume details, and the separately gated live integration-test mode.
