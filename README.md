# Eureka TrainKit

Lightweight, modular, end-to-end model training framework.

**Build. Train. Evaluate. Improve.**

## Features

- Traditional Machine Learning (scikit-learn)
- Deep Learning (PyTorch)
- Large Language Models (Hugging Face Transformers, PEFT)
- Model fine-tuning
- Web Dashboard (planned)
- Command-Line Interface

## Architecture

```
┌─────────────────────────────────────┐
│         CLI  /  Web Dashboard       │
├─────────────────────────────────────┤
│         Core Engine (shared)        │
│  ├── Interfaces (Trainer, Dataset…) │
│  ├── Config (Pydantic validation)   │
│  ├── Registry (plugin discovery)    │
│  └── Experiments (lifecycle)        │
├─────────────────────────────────────┤
│         Storage Layer               │
│  ├── SQLite (metadata)              │
│  └── Filesystem (artifacts)         │
├─────────────────────────────────────┤
│         Adapters                    │
│  ├── Models (sklearn, torch, HF)    │
│  ├── Datasets (CSV, HF, custom)     │
│  └── Hardware (CPU, GPU, MPS)       │
└─────────────────────────────────────┘
```

## Installation

```bash
pip install -e ".[dev]"
```

With optional extras:

```bash
# Deep learning support
pip install -e ".[dl]"

# Traditional ML support
pip install -e ".[classic]"
```

## Usage

```bash
# Initialize a new project
etk init my-project

# List experiments
etk experiments list
```

## Development

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=eureka_trainkit
```

## License

MIT
