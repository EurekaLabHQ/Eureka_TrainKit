# EvalLab and experiment history

## EvalLab

`trainkit.evaluation.EvalLab` computes classification metrics without requiring
NumPy, scikit-learn, or PyTorch. It accepts Python sequences and array-like
objects with `tolist()` or PyTorch-style `detach().cpu().tolist()` methods.
The current scope is classification; regression and text-generation metrics
remain separate adapters.

```python
from trainkit.evaluation import EvalLab

result = EvalLab().evaluate(
    [0, 0, 1, 1, 2, 2],
    [0, 1, 1, 1, 2, 0],
)

print(result.metrics)       # accuracy, precision, recall, f1
print(result.confusion_matrix)
print(result.per_class)
print(result.to_dict())     # flat, JSON-friendly report
```

The result supports both attribute access (`result.metrics`) and mapping-style
access (`result["accuracy"]`). `labels` defines confusion-matrix row/column
order. Labels are sorted when possible, with a type/string fallback for mixed
label types. Empty inputs, mismatched lengths, unsupported metrics, and
unsupported averaging strategies raise `ValueError`.

### Averaging

| Strategy | Behavior |
| --- | --- |
| `binary` | Report the selected positive class; `pos_label` defaults to `1`. |
| `macro` | Unweighted mean of per-class values. |
| `micro` | Aggregate true positives, false positives, and false negatives globally. |
| `weighted` | Weight per-class values by support. |
| `none` | Return a mapping from each label to its value. |

With `average=None`, two-class problems use binary averaging when the positive
label is present; other problems use macro averaging. Explicit `average` and
`pos_label` arguments are available on `precision`, `recall`, `f1`, and
`evaluate`. Zero-division metrics are reported as `0.0`.

Functional helpers (`accuracy_score`, `precision_score`, `recall_score`,
`f1_score`, and `confusion_matrix`) are also exported.

### Pipeline adapter

`EvalLabBackend` implements the core `EvaluationBackend` contract. It reads a
`(features, targets)` test split or a sequence of mappings containing `target`,
`label`, or `y`, calls the model adapter's `predict`, and returns an
`EvaluationResult`:

```python
from trainkit.evaluation import EvalLabBackend

backend = EvalLabBackend(average="macro")
# Pass backend as PipelineAdapters.evaluation.
```

## ExperimentManager history

`ExperimentManager` stores metadata in `<workspace>/trainkit.db` and artifacts
under `<workspace>/artifacts/<experiment_id>/`. Creating a new manager over the
same workspace is sufficient to read previous records; no server or background
process is required.

```python
from trainkit.experiments import ExperimentManager

manager = ExperimentManager("workspace")
experiment_id = manager.create(config)
run_id = manager.start_run(experiment_id)
manager.record_evaluation(experiment_id, result, run_id=run_id)
manager.record_log(experiment_id, "evaluation complete", run_id=run_id)
manager.finish_run(run_id, experiment_id, "completed")

# A later process / application restart:
restarted = ExperimentManager("workspace")
details = restarted.get_details(experiment_id)
print(details["metrics"], details["datasets"], details["checkpoints"])
```

The manager provides:

- `record_metric` / `record_metrics`, `metric_history`, and `get_metrics`.
- `record_log` / `get_logs` for structured logs and evaluation details.
- `record_training_result` to ingest a core `TrainingResult`, including its
  final metrics, logs, events, and checkpoint paths.
- `associate_dataset` to track a dataset name/version and copy its source into
  the experiment artifact directory without modifying the source.
- `associate_checkpoint` to track epoch/step/metadata and copy a checkpoint.
- `query` for status/name/dataset-version history and `history` for aggregate
  details.
- `compare` / `compare_experiments` for metric values, differences, and best
  numeric results. Accuracy-like metrics prefer larger values; names containing
  `loss`, `error`, or `perplexity` prefer smaller values.
- `generate_report` for a JSON reproducibility report containing the validated
  configuration, random state, dataset versions, checkpoints, runs, metrics,
  and Python/TrainKit versions. `generate_markdown_report` writes a readable
  summary.

Source dataset and checkpoint files are only read. Artifact names reject
absolute paths and `..` traversal. Deleting an experiment removes its metadata
records; artifact cleanup remains a separate explicit operation.

## Persistent tables

In addition to `experiments` and `runs`, SQLite contains:

| Table | Purpose |
| --- | --- |
| `experiment_metrics` | Timestamped metric values, optionally associated with a run |
| `experiment_logs` | Leveled messages and structured JSON data |
| `experiment_datasets` | Dataset name/version, source, artifact, and metadata |
| `experiment_checkpoints` | Checkpoint path, run, epoch, step, and metadata |

The schema is initialized with `CREATE TABLE IF NOT EXISTS`, so existing
 experiment/run databases are upgraded without deleting their records.
