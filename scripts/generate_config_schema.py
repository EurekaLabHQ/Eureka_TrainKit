"""Generate JSON schemas for TrainKit configs into configs/schemas/.

Run from the repository root with the package installed:

    python scripts/generate_config_schema.py
"""

import json
from pathlib import Path

from trainkit.core.config import (
    CoreConfig,
    DatasetConfig,
    EvaluationConfig,
    ExperimentConfig,
    HardwareConfig,
    ModelConfig,
    ProjectConfig,
    TrainingConfig,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {
    "project": ProjectConfig,
    "dataset": DatasetConfig,
    "model": ModelConfig,
    "training": TrainingConfig,
    "hardware": HardwareConfig,
    "evaluation": EvaluationConfig,
    "experiment": ExperimentConfig,
    "core": CoreConfig,
}


def main() -> None:
    output_dir = ROOT / "configs" / "schemas"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, model in SCHEMAS.items():
        out = output_dir / f"{name}.schema.json"
        schema = model.model_json_schema()
        out.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
