# Training engine example

Install the optional dependencies and run from the repository root:

```bash
pip install -e ".[classic,dl]"
python examples/training/run_training.py
```

The example trains logistic regression and, when PyTorch is available, a small
MLP on synthetic CPU data. It prints metric history and epoch/step counts. See
[docs/training.md](../../docs/training.md) for callbacks, schedulers, early
stopping, logs, and checkpoint restoration.
