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
| `apps/cli` | Official Typer CLI (`trainkit`; legacy `etk` alias) | Implemented |
| `apps/api` | FastAPI REST + WebSocket backend over the shared services | Implemented |
| `apps/web` | React + TypeScript + Tailwind + Recharts dashboard | Implemented |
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
pip install -e ".[dev,api,classic]"

# Run tests and linters
pytest
ruff check .

# Official CLI
trainkit --help
trainkit init /path/to/workspace
trainkit --workspace /path/to/workspace health
# Legacy alias remains available: etk --help
```

Dashboard (FastAPI + React):

```bash
# Terminal 1: API and WebSocket server
export TRAINKIT_WORKSPACE=/path/to/workspace
trainkit-api

# Terminal 2: React development server
cd apps/web
npm ci
npm run dev        # start Vite dev server
npm run build      # production build
```

The dashboard provides dataset management, pipeline configuration, model
studio, live training, evaluation, experiment history, and model registry.
See [apps/api/README.md](apps/api/README.md) and
[apps/web/README.md](apps/web/README.md) for endpoint and development details.

Or bootstrap everything with `scripts/bootstrap.sh`.

Core engine example (YAML configuration + local pipeline events):

```bash
python examples/core_engine/run_pipeline.py
```

Official CLI workflow:

```bash
trainkit data import ./dataset.csv
trainkit data validate
trainkit dataset build
trainkit hardware detect
trainkit model list
trainkit train start --config config.yaml
trainkit experiment list
trainkit evaluate EXPERIMENT_ID
trainkit model export EXPERIMENT_ID
```

See [apps/cli/README.md](apps/cli/README.md) for workspace selection, all
commands, configuration, progress output, exit codes, and resume semantics.

DataHub / DataCleaner example (local dataset import, inspection, cleaning):

```bash
python examples/data_hub/run_data_hub.py
trainkit data import examples/data_hub/data/people.csv
trainkit data clean <dataset_id> --config examples/data_hub/cleaning/standard.yaml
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
- [apps/api/README.md](apps/api/README.md) — REST and WebSocket API reference
- [apps/web/README.md](apps/web/README.md) — dashboard pages and development guide

## License

MIT — see [LICENSE](LICENSE).
