# Classical ML examples

Planned example: train a scikit-learn RandomForest on the bundled sample CSV
(`data/sample.csv`) and evaluate accuracy. **Status: planned — Phase 2 of
`IMPLEMENTATION_PLAN.md`; trainer adapters are not implemented yet.**

## What works today

Registering an experiment (config validation + metadata storage) works
without any training adapters:

```bash
# From the repository root, with the package installed:
python examples/classical_ml/register_experiment.py
```

This validates `configs/examples/sample_csv_experiment.json`-style config and
stores it in a local `.example-workspace/` directory.

## Planned

```bash
pip install -e ".[classic]"
etk run configs/examples/sample_csv_experiment.json
```
