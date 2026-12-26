# Example configurations

These JSON files validate against `ExperimentConfig`
(`configs/schemas/experiment.schema.json`).

- `iris_hf_experiment.json` — Hugging Face dataset source; valid from any
  working directory.
- `sample_csv_experiment.json` — CSV source; **run from the repository root**
  so the relative path `examples/classical_ml/data/sample.csv` resolves.

Note: the trainer/evaluator names refer to adapters planned for Phase 2 —
config registration works today, training does not yet.

Validate an example (from the repo root, with the package installed):

```bash
python -c "import json; from trainkit.core.config import ExperimentConfig; \
ExperimentConfig.model_validate_json(open('configs/examples/iris_hf_experiment.json').read())"
```
