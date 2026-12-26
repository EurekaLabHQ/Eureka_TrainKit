"""Register an example experiment — no training required.

Validates an ExperimentConfig and stores it in a local workspace under
`.example-workspace/`. Run from the repository root:

    python examples/classical_ml/register_experiment.py
"""

from pathlib import Path

from trainkit.core.config import DatasetConfig, ExperimentConfig, TrainingConfig
from trainkit.experiments import ExperimentManager


def main() -> None:
    config = ExperimentConfig(
        name="sample-csv-example",
        description="Registered from examples/classical_ml",
        dataset=DatasetConfig(
            name="sample",
            source_type="csv",
            source="examples/classical_ml/data/sample.csv",
            target_column="target",
        ),
        training=TrainingConfig(
            trainer="sklearn-random-forest",
            evaluator="accuracy",
            hyperparameters={"n_estimators": 50},
        ),
        tags=["example", "classical-ml"],
    )
    manager = ExperimentManager(Path(".example-workspace"))
    experiment_id = manager.create(config)
    print(f"Registered experiment: {experiment_id}")
    for exp in manager.list():
        print(f"  [{exp['status']}] {exp['name']} ({exp['id'][:8]})")


if __name__ == "__main__":
    main()
