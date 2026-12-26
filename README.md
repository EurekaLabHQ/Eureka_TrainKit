# Eureka TrainKit

Lightweight, modular, end-to-end model training framework.

**Build. Train. Evaluate. Improve.**

TrainKit supports traditional machine learning, deep learning, LLM fine-tuning,
a web dashboard, and a command-line interface — all sharing one core engine.

> **Release status (2026-12-26): v0.1.0 is blocked; do not recommend release.**
> The audit found training, reproducibility, integration, and security blockers.
> Classic CPU workflows and frontend checks pass, but the full test suite and real
> LLM validation are not complete. See [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md),
> [TEST_REPORT.md](TEST_REPORT.md), and [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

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
| `packages/trainkit` | Core engine: interfaces, config, registry, storage, experiments | Implemented; configuration audit findings remain |
| `packages/trainkit/data` | DataHub, DataCleaner, and DatasetBuilder: local data, splitting, versions | Implemented; ImageFolder/API audit findings remain |
| `packages/trainkit/hardware` | Runtime CPU/CUDA/ROCm/XPU detection and CPU fallback | Implemented (mocked accelerator tests) |
| `packages/trainkit/training` | Scikit-learn and PyTorch training, events, callbacks, logs, checkpoints | Implemented; audit blockers in PyTorch evaluate/resume |
| `packages/trainkit/llm` | Optional Hugging Face LoRA SFT, memory checks, adapter export | Mock-tested only; real fine-tuning not validated |
| `packages/trainkit/cloud` | Optional Sandcovery runner, quota controls, durable cloud jobs, artifacts | Mock-tested only; no real provider integration claimed |
| `apps/cli` | Official Typer CLI (`trainkit`; legacy `etk` alias) | Implemented; classic workflows tested, audit findings remain |
| `apps/api` | FastAPI REST + WebSocket backend over the shared services | Implemented; integration and security audit findings remain |
| `apps/web` | React + TypeScript + Tailwind + Recharts dashboard | Implemented; evaluation integration finding remains |
| `packages/trainkit/models` | Scikit-learn and PyTorch model adapters | Implemented for the training increment |
| `packages/trainkit/evaluation` | EvalLab classification metrics and pipeline adapter | Implemented; API/frontend integration finding remains |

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

Optional LLM LoRA fine-tuning (requires the `llm` extra and a local model):

```bash
trainkit llm validate --config examples/llm_finetuning/config.example.yaml
trainkit llm finetune --config examples/llm_finetuning/config.example.yaml
trainkit llm export EXPERIMENT_ID --output ./exported-adapter
```

Hub downloads require explicit source and confirmation settings; see the LLM
guide for memory, hardware, and licensing requirements.

Optional Sandcovery execution is available on Python 3.12+ with the `cloud`
extra. It uses bounded, free-hour-only CPU sandboxes by default and never
silently falls back to paid routing:

```bash
pip install -e ".[cloud,classic]"
export SANDCOVERY_API_KEY="..."
trainkit cloud jobs
trainkit cloud train --config config.yaml --cost-confirm
```

Local execution remains unchanged when the optional SDK or credentials are
unavailable. The default cloud image is plain Python; cloud training requires
`--image` with TrainKit and the selected ML dependencies, or approved setup
commands. Every create requires review of the displayed preflight and
`--cost-confirm`; unverified free quota fails closed. See [docs/cloud.md](docs/cloud.md)
for resource limits, paid-routing
confirmation, CLI/API/dashboard commands, artifact persistence, and unsupported
workloads.

## Documentation

- [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) — v0.1.0 release decision and clearance criteria
- [TEST_REPORT.md](TEST_REPORT.md) — test commands, results, and focused reproductions
- [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) — confirmed defects and unsupported combinations
- [ARCHITECTURE.md](ARCHITECTURE.md) — layers, module responsibilities, dependency rules
- [SPECIFICATION.md](SPECIFICATION.md) — config schema, CLI commands, storage schema
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — phased roadmap and status
- [CONTRIBUTING.md](CONTRIBUTING.md) — development workflow and standards
- [docs/data.md](docs/data.md) — DataHub, DataCleaner, and DatasetBuilder guide
- [docs/hardware.md](docs/hardware.md) — runtime hardware detection and fallback
- [docs/training.md](docs/training.md) — training paths, events, callbacks, and checkpoints
- [docs/evaluation.md](docs/evaluation.md) — EvalLab metrics and experiment history/reports
- [docs/llm_finetuning.md](docs/llm_finetuning.md) — optional LoRA SFT, safety checks, and licensing
- [docs/cloud.md](docs/cloud.md) — optional Sandcovery execution, quotas, persistence, and limitations
- [apps/api/README.md](apps/api/README.md) — REST and WebSocket API reference
- [apps/web/README.md](apps/web/README.md) — dashboard pages and development guide

## License

MIT — see [LICENSE](LICENSE).
