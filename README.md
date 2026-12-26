# Eureka TrainKit

Lightweight, modular, end-to-end model training framework.

**Build. Train. Evaluate. Improve.**

TrainKit supports traditional machine learning, deep learning, LLM fine-tuning,
a web dashboard, and a command-line interface — all sharing one core engine.

## Repository layout

Monorepo organized as:

```
apps/          Deployable applications (cli, api, web)
packages/      Shared libraries (trainkit core engine)
configs/       Example configs and JSON schemas
examples/      Runnable examples and sample data
tests/         unit / integration / e2e
docs/          Additional documentation
scripts/       Developer utility scripts
```

| Path | Contents | Status |
| ---- | -------- | ------ |
| `packages/trainkit` | Core engine: interfaces, config, registry, storage, experiments | Implemented |
| `packages/trainkit/data` | DataHub, DataCleaner, and DatasetBuilder: local data, splitting, versions | Implemented |
| `packages/trainkit/hardware` | Runtime CPU/CUDA/ROCm/XPU detection and CPU fallback | Implemented (mocked accelerator tests) |
| `packages/trainkit/training` | Scikit-learn and PyTorch training, events, callbacks, logs, checkpoints | Implemented (CPU integration tests) |
| `apps/cli` | Typer CLI (`etk`, incl. `etk data`) | Implemented |
| `apps/api` | FastAPI backend | Planned (Phase 3) |
| `apps/web` | React + TypeScript + Tailwind dashboard shell | Scaffold only |
| `packages/trainkit/models` | Scikit-learn and PyTorch model adapters | Implemented for the training increment |
| `packages/trainkit/evaluation` | EvalLab classification metrics and pipeline adapter | Implemented |

See [ARCHITECTURE.md](ARCHITECTURE.md) for module responsibilities and
dependency boundaries, and [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)
for the phase roadmap.

## Quickstart

Prerequisites: Python 3.10+, Node.js 20+ (for the web app).

```bash
# Python: create a virtualenv and install the package with dev tools
python -m venv .venv
# Windows (Git Bash):
. .venv/Scripts/activate
# Linux/macOS:
# . .venv/bin/activate
pip install -e ".[dev]"

# Run tests and linters
pytest
ruff check .

# CLI
etk --help
etk init /path/to/workspace
etk health
```

Frontend (dashboard shell):

```bash
cd apps/web
npm ci
npm run dev        # start Vite dev server
npm run build      # production build
```

Or bootstrap everything with `scripts/bootstrap.sh`.

Core engine example (YAML configuration + local pipeline events):

```bash
python examples/core_engine/run_pipeline.py
```

DataHub / DataCleaner example (local dataset import, inspection, cleaning):

```bash
python examples/data_hub/run_data_hub.py
etk data import examples/data_hub/data/people.csv
etk data clean <dataset_id> --config examples/data_hub/cleaning/standard.yaml
```

DatasetBuilder and hardware detection examples:

```bash
python examples/data_builder/run_builder.py
python examples/hardware/run_hardware.py
```

Training engine example (requires the `classic` extra; PyTorch path uses `dl`):

```bash
python examples/training/run_training.py
```

EvalLab and persistent experiment history are available through the Python API;
see [docs/evaluation.md](docs/evaluation.md) for metrics, averaging, artifact
associations, comparisons, and reproducibility reports.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — layers, module responsibilities, dependency rules
- [SPECIFICATION.md](SPECIFICATION.md) — config schema, CLI commands, storage schema
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — phased roadmap and status
- [CONTRIBUTING.md](CONTRIBUTING.md) — development workflow and standards
- [docs/data.md](docs/data.md) — DataHub, DataCleaner, and DatasetBuilder guide
- [docs/hardware.md](docs/hardware.md) — runtime hardware detection and fallback
- [docs/training.md](docs/training.md) — training paths, events, callbacks, and checkpoints
- [docs/evaluation.md](docs/evaluation.md) — EvalLab metrics and experiment history/reports

## License

MIT — see [LICENSE](LICENSE).
