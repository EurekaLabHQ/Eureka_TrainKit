"""Unit tests for pipeline state transitions, events, and failures."""

from dataclasses import replace
from typing import Any

import pytest

from trainkit.core.config import (
    CoreConfig,
    DatasetConfig,
    EvaluationConfig,
    HardwareConfig,
    ModelConfig,
    TrainingConfig,
)
from trainkit.core.errors import AdapterError, InvalidTransitionError
from trainkit.core.interfaces import (
    DatasetAdapter,
    DatasetSplit,
    EvaluationBackend,
    EvaluationResult,
    HardwareAdapter,
    HardwareContext,
    ModelAdapter,
    PipelineAdapters,
    TrainingBackend,
    TrainingResult,
)
from trainkit.core.pipeline import (
    PipelineOrchestrator,
    PipelineState,
    PipelineStateMachine,
)


class FakeDataset(DatasetAdapter):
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


class FakeModel(ModelAdapter):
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
        return {"threshold": 0.5}

    def predict(self, model: Any, data: Any) -> Any:
        return [int(row["x"] >= model["threshold"]) for row in data]


class FakeTraining(TrainingBackend):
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


class FailingTraining(FakeTraining):
    def train(
        self,
        model: ModelAdapter,
        split: DatasetSplit,
        config: CoreConfig,
        hardware: HardwareContext,
    ) -> TrainingResult:
        raise RuntimeError("training exploded")


class FakeEvaluation(EvaluationBackend):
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
        accuracy = sum(int(p == t) for p, t in zip(predictions, targets, strict=True)) / len(
            targets
        )
        return EvaluationResult(metrics={"accuracy": accuracy})


class FakeHardware(HardwareAdapter):
    @property
    def name(self) -> str:
        return "local"

    def resolve(self, config: HardwareConfig) -> HardwareContext:
        return HardwareContext(
            device="cpu" if config.device == "auto" else config.device, backend=self.name
        )


def config_mapping() -> dict[str, Any]:
    return {
        "project": {"name": "pipeline-test"},
        "dataset": {
            "name": "demo-data",
            "source_type": "memory",
            "source": "inline",
            "adapter": "memory",
        },
        "model": {"name": "demo-model", "adapter": "demo"},
        "training": {"trainer": "demo-backend", "test_size": 0.25},
        "hardware": {"device": "cpu", "adapter": "local"},
        "evaluation": {"evaluator": "demo-evaluator", "metrics": ["accuracy"]},
    }


def make_adapters() -> PipelineAdapters:
    return PipelineAdapters(
        dataset=FakeDataset(),
        model=FakeModel(),
        training=FakeTraining(),
        evaluation=FakeEvaluation(),
        hardware=FakeHardware(),
    )


def make_pipeline(config: CoreConfig | None = None) -> PipelineOrchestrator:
    return PipelineOrchestrator(
        config or CoreConfig.model_validate(config_mapping()), make_adapters()
    )


class TestPipelineStateMachine:
    def test_invalid_transition_is_structured(self) -> None:
        machine = PipelineStateMachine()
        machine.transition(PipelineState.VALIDATING)
        with pytest.raises(InvalidTransitionError) as caught:
            machine.transition(PipelineState.RUNNING)
        assert caught.value.code == "invalid_transition"
        assert caught.value.details == {"current": "VALIDATING", "target": "RUNNING"}

    def test_terminal_states_are_immutable(self) -> None:
        machine = PipelineStateMachine()
        for state in (
            PipelineState.VALIDATING,
            PipelineState.PREPARING,
            PipelineState.RUNNING,
            PipelineState.EVALUATING,
            PipelineState.COMPLETED,
        ):
            machine.transition(state)
        with pytest.raises(InvalidTransitionError):
            machine.transition(PipelineState.FAILED)

    def test_cancel_from_pending(self) -> None:
        machine = PipelineStateMachine()
        machine.cancel()
        assert machine.state == PipelineState.CANCELLED
        with pytest.raises(InvalidTransitionError):
            machine.cancel()


class TestPipelineOrchestrator:
    def test_successful_run_emits_progress_and_metrics(self) -> None:
        pipeline = make_pipeline()
        events = []
        pipeline.subscribe(events.append)

        result = pipeline.run()

        assert result.ok
        assert result.state == PipelineState.COMPLETED
        assert result.metrics == {"accuracy": 1.0}
        state_events = [event for event in events if event.event_type == "state_changed"]
        assert [event.state for event in state_events] == [
            PipelineState.VALIDATING,
            PipelineState.PREPARING,
            PipelineState.RUNNING,
            PipelineState.EVALUATING,
            PipelineState.COMPLETED,
        ]
        assert any(event.event_type == "progress" for event in events)
        assert pipeline.events == tuple(events)

    def test_adapter_failure_returns_structured_error(self) -> None:
        adapters = replace(make_adapters(), training=FailingTraining())
        pipeline = PipelineOrchestrator(CoreConfig.model_validate(config_mapping()), adapters)

        result = pipeline.run()

        assert result.state == PipelineState.FAILED
        assert result.error["code"] == "adapter_error"
        assert pipeline.error.stage == PipelineState.RUNNING.value
        assert any(event.event_type == "error" for event in pipeline.events)

    def test_run_or_raise_raises_structured_error(self) -> None:
        adapters = replace(make_adapters(), training=FailingTraining())
        pipeline = PipelineOrchestrator(CoreConfig.model_validate(config_mapping()), adapters)
        with pytest.raises(AdapterError):
            pipeline.run_or_raise()
        assert pipeline.state == PipelineState.FAILED

    def test_adapter_mismatch_fails_during_validation(self) -> None:
        values = config_mapping()
        values["dataset"]["adapter"] = "wrong-adapter"
        pipeline = make_pipeline(CoreConfig.model_validate(values))

        result = pipeline.run()

        assert result.state == PipelineState.FAILED
        state_events = [event for event in pipeline.events if event.event_type == "state_changed"]
        assert [event.state for event in state_events] == [
            PipelineState.VALIDATING,
            PipelineState.FAILED,
        ]

    def test_cancellation_is_cooperative(self) -> None:
        pipeline = make_pipeline()

        def cancel_on_hardware_ready(event: Any) -> None:
            if event.event_type == "progress" and event.progress == 0.3:
                pipeline.cancel()

        pipeline.subscribe(cancel_on_hardware_ready)
        result = pipeline.run()

        assert result.state == PipelineState.CANCELLED
        assert result.error["code"] == "cancelled"
