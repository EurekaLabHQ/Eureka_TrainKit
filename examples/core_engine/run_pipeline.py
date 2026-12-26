"""Run the core engine with in-memory adapters and a YAML configuration.

Run from the repository root (or any directory):

    python examples/core_engine/run_pipeline.py

This is a contract demonstration, not a real machine-learning trainer.
"""

from pathlib import Path
from typing import Any

from trainkit.core import (
    DatasetAdapter,
    DatasetConfig,
    DatasetSplit,
    EvaluationBackend,
    EvaluationConfig,
    EvaluationResult,
    HardwareAdapter,
    HardwareConfig,
    HardwareContext,
    ModelAdapter,
    ModelConfig,
    PipelineAdapters,
    PipelineEvent,
    PipelineOrchestrator,
    TrainingBackend,
    TrainingConfig,
    TrainingResult,
    load_yaml_config,
)
from trainkit.core.config import CoreConfig


class DemoDataset(DatasetAdapter):
    @property
    def name(self) -> str:
        return "memory"

    def load(self, config: DatasetConfig) -> Any:
        return [
            {"x": 0.1, "target": 0},
            {"x": 0.2, "target": 0},
            {"x": 0.8, "target": 1},
            {"x": 0.9, "target": 1},
        ]

    def split(
        self,
        data: Any,
        *,
        test_size: float = 0.2,
        random_state: int | None = None,
    ) -> DatasetSplit:
        split_at = max(1, min(len(data) - 1, int(len(data) * (1 - test_size))))
        return DatasetSplit(train=data[:split_at], test=data[split_at:])


class DemoModel(ModelAdapter):
    @property
    def name(self) -> str:
        return "demo"

    def fit(
        self,
        data: Any,
        *,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        hardware_config: HardwareConfig,
    ) -> Any:
        negative = [row["x"] for row in data if row["target"] == 0]
        positive = [row["x"] for row in data if row["target"] == 1]
        threshold = (max(negative) + min(positive)) / 2 if negative and positive else 0.5
        return {"threshold": threshold}

    def predict(self, model: Any, data: Any) -> Any:
        return [int(row["x"] >= model["threshold"]) for row in data]


class DemoTraining(TrainingBackend):
    @property
    def name(self) -> str:
        return "demo-backend"

    def train(
        self,
        model: ModelAdapter,
        split: DatasetSplit,
        config: CoreConfig,
        hardware: HardwareContext,
    ) -> TrainingResult:
        trained = model.fit(
            split.train,
            model_config=config.model,
            training_config=config.training,
            hardware_config=config.hardware,
        )
        return TrainingResult(model=trained, metadata={"device": hardware.device})


class DemoEvaluation(EvaluationBackend):
    @property
    def name(self) -> str:
        return "demo-evaluator"

    def evaluate(
        self,
        model: ModelAdapter,
        result: TrainingResult,
        split: DatasetSplit,
        config: EvaluationConfig,
    ) -> EvaluationResult:
        predictions = model.predict(result.model, split.test)
        targets = [row["target"] for row in split.test]
        accuracy = (
            sum(
                int(prediction == target)
                for prediction, target in zip(predictions, targets, strict=True)
            )
            / len(targets)
            if targets
            else 0.0
        )
        metrics = {}
        for metric in config.metrics:
            if metric != "accuracy":
                raise ValueError(f"Demo evaluation only supports accuracy, not {metric}")
            metrics[metric] = accuracy
        return EvaluationResult(metrics=metrics, details={"predictions": predictions})


class LocalHardware(HardwareAdapter):
    @property
    def name(self) -> str:
        return "local"

    def resolve(self, config: HardwareConfig) -> HardwareContext:
        if config.device not in ("auto", "cpu"):
            raise ValueError("The demo hardware adapter supports CPU only")
        return HardwareContext(device="cpu", backend=self.name)


def build_adapters() -> PipelineAdapters:
    return PipelineAdapters(
        dataset=DemoDataset(),
        model=DemoModel(),
        training=DemoTraining(),
        evaluation=DemoEvaluation(),
        hardware=LocalHardware(),
    )


def main() -> None:
    config = load_yaml_config(Path(__file__).with_name("pipeline.yaml"))
    pipeline = PipelineOrchestrator(config, build_adapters())

    def report(event: PipelineEvent) -> None:
        progress = f" {event.progress:.0%}" if event.progress is not None else ""
        print(f"{event.state.value:10} {event.event_type:13}{progress} {event.message}")

    pipeline.subscribe(report)
    result = pipeline.run_or_raise()
    print(f"Completed {result.experiment_id} with metrics: {result.metrics}")


if __name__ == "__main__":
    main()
