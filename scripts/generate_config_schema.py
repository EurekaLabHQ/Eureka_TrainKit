"""Generate JSON schemas for TrainKit configs into configs/schemas/.

Run from the repository root with the package installed:

    python scripts/generate_config_schema.py
"""

import json
from pathlib import Path

from trainkit.core.config import ExperimentConfig

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "configs" / "schemas" / "experiment.schema.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    schema = ExperimentConfig.model_json_schema()
    out.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
