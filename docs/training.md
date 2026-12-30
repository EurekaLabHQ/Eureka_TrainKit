# Training engine

TrainKit provides a synchronous, local training engine for classical
classification and small PyTorch models. The core API is independent of FastAPI,
React, worker queues, and distributed infrastructure.

## Installation

The base package does not require the ML libraries. Install the appropriate
extras in your environment:

```bash
pip install -e ".[classic]"  # NumPy + scikit-learn
pip install -e ".[dl]"       # PyTorch (CPU build is sufficient)
```

## Quickstart

### Traditional machine learning

```python
from trainkit.training import TrainingEngine

result = TrainingEngine(
    model_type="logistic_regression",  # or "random_forest"
    model_params={"max_iter": 200},  # estimator-specific parameters
    random_state=42,
    checkpoint_dir="artifacts/example",
).train(X_train, y_train, validation_data=(X_valid, y_valid))

print(result.model)
print(result.history)
print(result.checkpoints)
```

Supported classical models are scikit-learn `LogisticRegression` and
`RandomForestClassifier`. The scikit-learn backend uses each estimator's native
`fit` loop. It records one full-batch fit as epoch 1 and step 1; it does not
fabricate mini-batch updates or multiple epochs. `metadata["requested_epochs"]`
retains the requested value for configuration round-tripping.

### PyTorch MLP and CNN

```python
from trainkit.training import EarlyStoppingConfig, TrainingEngine

result = TrainingEngine(
    model_type="mlp",  # or "cnn"
    framework="pytorch",
    epochs=10,
    batch_size=32,
    learning_rate=0.01,
    optimizer="adam",  # sgd, adam, adamw, rmsprop
    loss="cross_entropy",  # mse, mae, binary_cross_entropy
    scheduler="step",  # step, exponential, cosine, plateau
    scheduler_params={"step_size": 2, "gamma": 0.5},
    early_stopping=EarlyStoppingConfig(
        patience=2,
        monitor="val_loss",
        restore_best_weights=True,
    ),
    checkpoint_dir="artifacts/mlp",
    device="cpu",
    model_params={"hidden_dims": [64, 32]},
).train(X_train, y_train, validation_data=(X_valid, y_valid))
```

CNNs expect `(N, C, H, W)` tensors or `(N, H, W)` single-channel images. MLPs
accept `(N, features)` and flatten higher-dimensional feature maps. Classification
labels may be numeric or strings; string labels are encoded consistently for
training and validation.

The default device is CPU. `device="auto"` uses runtime hardware checks and can
select an available accelerator; an unavailable optional accelerator falls back
to CPU. No physical accelerator compatibility is implied by this API.

## Input and result interfaces

`train()` accepts any of these forms:

```python
engine.train(X, y)
engine.train((X, y), validation_data=(X_val, y_val))
engine.train({"X_train": X, "y_train": y, "X_val": X_val, "y_val": y_val})
engine.train(DatasetSplit(train=(X, y), test=(X_val, y_val)))
engine.train(X_train=X, y_train=y, X_val=X_val, y_val=y_val)
```

Both backends return the same `trainkit.core.interfaces.TrainingResult`:

- `model`: fitted scikit-learn estimator or PyTorch module;
- `history`: one metric record per completed epoch/fit;
- `events`: structured `TrainingEvent` objects;
- `logs`: JSON-friendly event records;
- `checkpoints`: paths written during the run;
- `epochs` and `steps`: completed epoch/fit and optimizer-step counts;
- `metadata`: framework, model, device, optimizer, scheduler, and config details.

`TrainingResult` remains backward compatible with code constructing it using
only `model` and `metadata`.

## Events and callbacks

Subscribe to progress events or provide callback objects:

```python
from trainkit.training import TrainingCallback, TrainingEngine


class Logger(TrainingCallback):
    def on_epoch_end(self, event):
        print(event.epoch, event.metrics)


engine = TrainingEngine(model_type="mlp", callbacks=[Logger()])
engine.subscribe(lambda event: print(event.to_dict()))
result = engine.train(X, y)
```

Events include `train_started`, `epoch_started`, `batch_end`, `epoch_end`,
`checkpoint_saved`, `early_stopping`, `train_completed`, and `train_failed`.
Callback hooks are `on_train_begin`, `on_epoch_begin`, `on_batch_end`,
`on_epoch_end`, `on_checkpoint`, `on_train_end`, and `on_train_failed`.
A callback can set `stop_training = True` during `on_epoch_end` for a cooperative
stop. Listener exceptions are isolated from training; callback exceptions fail
the run with a structured `TrainingError`.

## Checkpoints and logs

Set `checkpoint_dir` to enable local checkpoints. PyTorch writes `.pt` files;
scikit-learn writes `.pkl` files containing a fitted-estimator pickle because
scikit-learn does not expose a common `state_dict` interface. Files are written
atomically. `final.pt`/`final.pkl` is always written when a directory is
provided, periodic files honor `checkpoint_every`, and early stopping can write
`best.pt`.

Each checkpoint contains:

- `model_state_dict` and `model_weights`;
- `optimizer_state_dict` (when applicable);
- `scheduler_state_dict` (when applicable);
- `epoch`, `step`, `random_state`, `metrics`, and `config`;
- inferred `model_params`, `input_dim`, `num_classes`, and `in_channels` for
  reconstructing built-in PyTorch architectures.

### Resuming PyTorch training

Version 2 saves `final.pt` and periodic checkpoints after validation, the
scheduler step and the early-stopping update. They carry `checkpoint_kind: resume`.
Their model weights match the optimizer and scheduler at that epoch. In addition
to the global RNGs, `training_state` holds the training DataLoader generator and
the early-stopping policy, best score and epoch, patience counter, stop flag and
best weights. This allows a later run to restore a best model from an earlier run.

When early stopping finds an improvement it also writes `best.pt` for inference.
Use that file for evaluation or export of the best weights. It cannot resume
training. With `restore_best_weights=True` the returned model and the service's
immediate evaluation use the best weights. Evaluating `final.pt` reads the last
training weights, which can give different metrics.

```python
from trainkit.training import TrainingEngine
from trainkit.training.checkpoints import load_checkpoint

saved = load_checkpoint("artifacts/mlp/final.pt", trusted=True)
engine = TrainingEngine(
    config=saved["config"],
    epochs=2,
    checkpoint_dir="artifacts/continued",
    log_file="artifacts/continued/training_log.jsonl",
)
result = engine.train(X_train, y_train, validation_data=(X_valid, y_valid), resume_payload=saved)
```

Use the same ordered data, model, training settings and runtime. `epochs` is
the additional budget. A checkpoint that already triggered early stopping runs
zero further epochs. For cosine scheduling, set the same explicit `T_max` for
both paths; its default depends on the initial epoch budget. The CPU regression
uses `num_workers=0`, dropout, Adam and StepLR. It checks exact sample order
and compares losses and tensors with `rtol=1e-6`, `atol=1e-7` after a process
restart. Avoid callbacks that change RNG state during logging or checkpointing.

Version 1 checkpoints remain usable for evaluation. Resuming one issues a
warning and reports `resume_mode=legacy_approximate` because loader and
early-stopping state are unavailable. Version 2 reports `epoch_boundary` and
rejects missing resume state.

### Checkpoint trust boundary

Only restore checkpoints you produced and kept in a private local workspace.
Both scikit-learn pickle files and full PyTorch snapshots (`weights_only=False`
for RNG and other training state) can execute code during loading. Remote,
downloaded, shared, or otherwise untrusted checkpoints are unsupported.
Copying a file into the workspace does not establish its provenance.

`trainkit.training.checkpoints.load_checkpoint(path, trusted=True)` requires
explicit confirmation before reading `.pkl`, `.pt`, or `.pth` files. The same
flag is required for `restore_sklearn_checkpoint(payload, trusted=True)` when
restoring serialized estimator bytes. Never derive this flag from file metadata.

The public `SklearnModelAdapter` and `PyTorchModelAdapter` follow the same rule.
After saving a model locally with `adapter.save(path)`, use
`adapter.load(path, trusted=True)` only if you still trust its contents.
Omitting the flag raises `CheckpointError` before either deserializer runs.

Resume, evaluation, and export select registered relative paths inside
`artifacts/<experiment_id>/checkpoints/`. These workflows trust the workspace
owner to protect both the database and files against modification. Path checks
cannot authenticate contents or detect network mounts.

When `checkpoint_dir` is set, events are also appended to
`training_log.jsonl`. Use `log_file` to choose a different JSONL path. Logs and
checkpoints are the only files written by training; input datasets are never
modified.

## Core pipeline adapters

`SklearnTrainingBackend` and `PyTorchTrainingBackend` implement the existing
`TrainingBackend` contract and return the unified result. They can be used with
`PipelineOrchestrator` alongside dataset, model, evaluation, and hardware
adapters. The standalone `TrainingEngine` is the simplest API for direct use.

## Tests and limitations

`tests/integration/test_training_integration.py` runs small synthetic CPU
workflows for logistic regression, random forest, MLP, CNN, callbacks,
checkpoints, MSE loss, and reproducibility. Tests skip individual ML paths when
the corresponding optional dependency is not installed.

Distributed execution, automatic dataset preprocessing, physical accelerator
validation, and a tested hardware compatibility matrix remain separate work.
