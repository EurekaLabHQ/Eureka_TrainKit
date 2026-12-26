"""Local, synchronous pipeline orchestration.

The state machine is deliberately independent of FastAPI, React, and worker
infrastructure. Adapters execute in the calling process; cancellation is
cooperative between stages.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from .config import CoreConfig
from .errors import (
    AdapterError,
    ErrorCode,
    InvalidTransitionError,
    PipelineCancelledError,
    PipelineError,
    TrainKitError,
)
from .identifiers import ExperimentId
from .interfaces import (
    DatasetSplit,
    EvaluationResult,
    HardwareContext,
    PipelineAdapters,
    TrainingResult,
)


class PipelineState(str, Enum):
    """Canonical pipeline lifecycle states."""

    PENDING = "PENDING"
    VALIDATING = "VALIDATING"
    PREPARING = "PREPARING"
    RUNNING = "RUNNING"
    EVALUATING = "EVALUATING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def parse(cls, value: "PipelineState | str") -> "PipelineState":
        """Parse a state case-insensitively."""
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().upper()
        try:
            return cls[normalized]
        except KeyError as exc:
            raise ValueError(f"Unknown pipeline state: {value!r}") from exc


TERMINAL_STATES = frozenset(
    {PipelineState.COMPLETED, PipelineState.FAILED, PipelineState.CANCELLED}
)

# Every allowed edge is explicit. In particular, PENDING cannot jump directly
# to RUNNING or COMPLETED, and terminal states cannot be left.
TRANSITIONS: dict[PipelineState, frozenset[PipelineState]] = {
    PipelineState.PENDING: frozenset(
        {PipelineState.VALIDATING, PipelineState.FAILED, PipelineState.CANCELLED}
    ),
    PipelineState.VALIDATING: frozenset(
        {PipelineState.PREPARING, PipelineState.FAILED, PipelineState.CANCELLED}
    ),
    PipelineState.PREPARING: frozenset(
        {PipelineState.RUNNING, PipelineState.FAILED, PipelineState.CANCELLED}
    ),
    PipelineState.RUNNING: frozenset(
        {PipelineState.EVALUATING, PipelineState.FAILED, PipelineState.CANCELLED}
    ),
    PipelineState.EVALUATING: frozenset(
        {PipelineState.COMPLETED, PipelineState.FAILED, PipelineState.CANCELLED}
    ),
    PipelineState.COMPLETED: frozenset(),
    PipelineState.FAILED: frozenset(),
    PipelineState.CANCELLED: frozenset(),
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class PipelineEvent:
    """An immutable progress or lifecycle notification."""

    event_type: str
    experiment_id: str
    state: PipelineState
    timestamp: datetime = field(default_factory=_utcnow)
    message: str = ""
    progress: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None

    @property
    def type(self) -> str:
        """Alias for event consumers that use ``type``."""
        return self.event_type

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly event representation."""
        return {
            "event_type": self.event_type,
            "experiment_id": self.experiment_id,
            "state": self.state.value,
            "timestamp": self.timestamp.isoformat(),
            "message": self.message,
            "progress": self.progress,
            "details": self.details,
            "error": self.error,
        }


EventListener = Callable[[PipelineEvent], None]


@dataclass(frozen=True)
class PipelineResult:
    """Final or intermediate result returned by the orchestrator."""

    experiment_id: str
    state: PipelineState
    metrics: dict[str, float] = field(default_factory=dict)
    training: TrainingResult | None = None
    evaluation: EvaluationResult | None = None
    error: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.state == PipelineState.COMPLETED


class PipelineStateMachine:
    """Explicit state transitions, event history, and structured failures."""

    def __init__(
        self,
        experiment_id: ExperimentId | str | None = None,
        *,
        listeners: Iterable[EventListener] | None = None,
    ) -> None:
        if experiment_id is None:
            self.experiment_id = ExperimentId.generate()
        elif isinstance(experiment_id, ExperimentId):
            self.experiment_id = experiment_id
        else:
            self.experiment_id = ExperimentId(experiment_id)
        self._state = PipelineState.PENDING
        self._listeners = list(listeners or [])
        self._events: list[PipelineEvent] = []
        self._error: PipelineError | None = None

    @property
    def state(self) -> PipelineState:
        return self._state

    @property
    def events(self) -> tuple[PipelineEvent, ...]:
        return tuple(self._events)

    @property
    def error(self) -> PipelineError | None:
        return self._error

    def subscribe(self, listener: EventListener) -> Callable[[], None]:
        """Register a listener and return an unsubscribe function."""
        self._listeners.append(listener)

        def unsubscribe() -> None:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

        return unsubscribe

    def _emit(
        self,
        event_type: str,
        *,
        message: str = "",
        progress: float | None = None,
        details: Mapping[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> PipelineEvent:
        event = PipelineEvent(
            event_type=event_type,
            experiment_id=str(self.experiment_id),
            state=self._state,
            message=message,
            progress=progress,
            details=dict(details or {}),
            error=error,
        )
        self._events.append(event)
        for listener in tuple(self._listeners):
            try:
                listener(event)
            except Exception:
                # Observers must not corrupt the pipeline's state or execution.
                continue
        return event

    def transition(
        self,
        target: PipelineState | str,
        *,
        message: str = "",
        details: Mapping[str, Any] | None = None,
    ) -> PipelineEvent:
        """Apply one explicitly allowed transition."""
        try:
            target_state = PipelineState.parse(target)
        except ValueError as exc:
            raise PipelineError(
                f"Unknown pipeline state: {target}",
                code=ErrorCode.INVALID_TRANSITION,
                stage=self._state.value,
                details={"target": str(target)},
            ) from exc
        if target_state not in TRANSITIONS[self._state]:
            raise InvalidTransitionError(self._state.value, target_state.value)
        previous = self._state
        self._state = target_state
        event_details = dict(details or {})
        event_details.update({"from": previous.value, "to": target_state.value})
        return self._emit("state_changed", message=message, details=event_details)

    def progress(
        self,
        value: float,
        message: str = "",
        *,
        details: Mapping[str, Any] | None = None,
    ) -> PipelineEvent:
        """Emit a progress value in the range 0..1."""
        if not 0.0 <= value <= 1.0:
            raise ValueError("progress must be between 0 and 1")
        return self._emit("progress", message=message, progress=float(value), details=details)

    def fail(self, error: PipelineError | TrainKitError | Exception) -> PipelineEvent:
        """Record a structured error and move an active pipeline to FAILED."""
        if not isinstance(error, PipelineError):
            if isinstance(error, TrainKitError):
                error = PipelineError(
                    error.message,
                    code=error.code,
                    stage=error.stage,
                    details=error.details,
                )
            else:
                error = PipelineError(str(error), details={"exception_type": type(error).__name__})
        if error.stage is None:
            error.stage = self._state.value
        self._error = error
        if self._state not in TERMINAL_STATES:
            self.transition(PipelineState.FAILED, message=error.message, details=error.details)
        return self._emit(
            "error",
            message=error.message,
            details={"stage": self._state.value},
            error=error.to_dict(),
        )

    def cancel(self) -> PipelineEvent:
        """Cancel an active pipeline; terminal states are immutable."""
        if self._state in TERMINAL_STATES:
            raise InvalidTransitionError(self._state.value, PipelineState.CANCELLED.value)
        self.transition(PipelineState.CANCELLED, message="Pipeline cancelled")
        return self._emit("cancelled", message="Pipeline cancelled")

    def snapshot(self) -> dict[str, Any]:
        """Return a serializable state snapshot."""
        return {
            "experiment_id": str(self.experiment_id),
            "state": self._state.value,
            "error": self._error.to_dict() if self._error is not None else None,
        }


def _coerce_split(value: Any) -> DatasetSplit:
    if isinstance(value, DatasetSplit):
        return value
    if isinstance(value, tuple) and len(value) == 2:
        return DatasetSplit(train=value[0], test=value[1])
    raise AdapterError(
        "Dataset adapter must return DatasetSplit or a (train, test) tuple",
        stage=PipelineState.PREPARING.value,
    )


def _coerce_training_result(value: Any) -> TrainingResult:
    if isinstance(value, TrainingResult):
        return value
    # Accept a raw model object for small adapters; the orchestrator remains
    # the owner of the result contract.
    return TrainingResult(model=value)


def _coerce_evaluation_result(value: Any) -> EvaluationResult:
    if isinstance(value, EvaluationResult):
        return value
    if isinstance(value, Mapping):
        try:
            metrics = {str(key): float(metric) for key, metric in value.items()}
        except (TypeError, ValueError) as exc:
            raise AdapterError(
                "Evaluation metrics must be numeric",
                stage=PipelineState.EVALUATING.value,
            ) from exc
        return EvaluationResult(metrics=metrics)
    raise AdapterError(
        "Evaluation backend must return EvaluationResult or a metric mapping",
        stage=PipelineState.EVALUATING.value,
    )


class PipelineOrchestrator:
    """Execute a validated configuration through the local pipeline stages."""

    def __init__(
        self,
        config: CoreConfig,
        adapters: PipelineAdapters,
        *,
        experiment_id: ExperimentId | str | None = None,
        listeners: Iterable[EventListener] | None = None,
    ) -> None:
        if not isinstance(config, CoreConfig):
            raise TypeError("PipelineOrchestrator requires a CoreConfig")
        if not isinstance(adapters, PipelineAdapters):
            raise TypeError("adapters must be a PipelineAdapters instance")
        self.config = config
        self.adapters = adapters
        self.state_machine = PipelineStateMachine(experiment_id, listeners=listeners)
        self._training_result: TrainingResult | None = None
        self._evaluation_result: EvaluationResult | None = None
        self._metrics: dict[str, float] = {}

    @property
    def experiment_id(self) -> ExperimentId:
        return self.state_machine.experiment_id

    @property
    def state(self) -> PipelineState:
        return self.state_machine.state

    @property
    def events(self) -> tuple[PipelineEvent, ...]:
        return self.state_machine.events

    @property
    def error(self) -> PipelineError | None:
        return self.state_machine.error

    def subscribe(self, listener: EventListener) -> Callable[[], None]:
        return self.state_machine.subscribe(listener)

    def transition(
        self,
        target: PipelineState | str,
        *,
        message: str = "",
        details: Mapping[str, Any] | None = None,
    ) -> PipelineEvent:
        """Expose explicit transitions for advanced local drivers."""
        return self.state_machine.transition(target, message=message, details=details)

    def cancel(self) -> PipelineEvent:
        """Request cooperative cancellation."""
        return self.state_machine.cancel()

    def _validate_adapters(self) -> None:
        checks = (
            ("dataset", self.config.dataset.adapter, self.adapters.dataset.name),
            ("model", self.config.model.adapter, self.adapters.model.name),
            ("training", self.config.training.trainer, self.adapters.training.name),
            ("hardware", self.config.hardware.adapter, self.adapters.hardware.name),
            ("evaluation", self.config.evaluation.evaluator, self.adapters.evaluation.name),
        )
        for label, expected, actual in checks:
            if expected is not None and expected != actual:
                raise AdapterError(
                    f"{label} adapter mismatch: expected {expected!r}, got {actual!r}",
                    stage=self.state.value,
                    details={"adapter": label, "expected": expected, "actual": actual},
                )
        legacy_evaluator = self.config.training.evaluator
        if (
            legacy_evaluator
            and self.config.evaluation.evaluator is None
            and legacy_evaluator != self.adapters.evaluation.name
        ):
            raise AdapterError(
                f"evaluation adapter mismatch: expected {legacy_evaluator!r}, "
                f"got {self.adapters.evaluation.name!r}",
                stage=self.state.value,
                details={"adapter": "evaluation", "expected": legacy_evaluator},
            )

    def _ensure_active(self, stage: str) -> None:
        if self.state == PipelineState.CANCELLED:
            raise PipelineCancelledError(stage)

    def _result(self, error: dict[str, Any] | None = None) -> PipelineResult:
        return PipelineResult(
            experiment_id=str(self.experiment_id),
            state=self.state,
            metrics=dict(self._metrics),
            training=self._training_result,
            evaluation=self._evaluation_result,
            error=error,
        )

    def _handle_failure(self, error: PipelineError, *, raise_on_error: bool) -> PipelineResult:
        self.state_machine.fail(error)
        result = self._result(error.to_dict())
        if raise_on_error:
            raise error
        return result

    def run(self, *, raise_on_error: bool = False) -> PipelineResult:
        """Run locally and return a result, including structured failures.

        Set ``raise_on_error=True`` (or use :meth:`run_or_raise`) when the
        caller prefers exceptions over failed result objects.
        """
        if self.state == PipelineState.CANCELLED:
            return self._result(self.error.to_dict() if self.error else None)
        if self.state != PipelineState.PENDING:
            raise InvalidTransitionError(self.state.value, PipelineState.VALIDATING.value)

        self._training_result = None
        self._evaluation_result = None
        self._metrics = {}
        self.state_machine.transition(PipelineState.VALIDATING, message="Validating configuration")
        try:
            self._validate_adapters()
            self._ensure_active("validation")
            self.state_machine.progress(0.1, "Configuration and adapters valid")

            self.state_machine.transition(
                PipelineState.PREPARING, message="Preparing data and hardware"
            )
            self._ensure_active("preparation")
            hardware = self.adapters.hardware.resolve(self.config.hardware)
            if not isinstance(hardware, HardwareContext):
                raise AdapterError(
                    "Hardware adapter must return HardwareContext",
                    stage=self.state.value,
                )
            self.state_machine.progress(
                0.3, "Hardware resolved", details={"device": hardware.device}
            )
            self._ensure_active("preparation")
            split = _coerce_split(
                self.adapters.dataset.prepare(self.config.dataset, self.config.training)
            )
            self.state_machine.progress(0.5, "Dataset prepared")
            self._ensure_active("preparation")

            self.state_machine.transition(PipelineState.RUNNING, message="Training")
            self._ensure_active("training")
            self._training_result = _coerce_training_result(
                self.adapters.training.train(self.adapters.model, split, self.config, hardware)
            )
            self.state_machine.progress(0.75, "Training finished")
            self._ensure_active("training")

            self.state_machine.transition(PipelineState.EVALUATING, message="Evaluating")
            self._ensure_active("evaluation")
            self._evaluation_result = _coerce_evaluation_result(
                self.adapters.evaluation.evaluate(
                    self.adapters.model,
                    self._training_result,
                    split,
                    self.config.evaluation,
                )
            )
            self._metrics = dict(self._evaluation_result.metrics)
            self.state_machine.progress(0.95, "Evaluation finished")
            self._ensure_active("evaluation")
            self.state_machine.transition(PipelineState.COMPLETED, message="Pipeline completed")
            return self._result()
        except PipelineError as exc:
            return self._handle_failure(exc, raise_on_error=raise_on_error)
        except TrainKitError as exc:
            error = PipelineError(
                exc.message,
                code=exc.code,
                stage=self.state.value,
                details=exc.details,
            )
            return self._handle_failure(error, raise_on_error=raise_on_error)
        except Exception as exc:
            error = AdapterError(
                f"{type(exc).__name__}: {exc}",
                stage=self.state.value,
                details={"exception_type": type(exc).__name__},
            )
            return self._handle_failure(error, raise_on_error=raise_on_error)

    def start(self, *, raise_on_error: bool = False) -> PipelineResult:
        """Alias for :meth:`run`."""
        return self.run(raise_on_error=raise_on_error)

    def run_or_raise(self) -> PipelineResult:
        """Run and raise the structured error instead of returning a failure."""
        return self.run(raise_on_error=True)


# Concise alias for users who prefer ``Pipeline`` as the orchestrator name.
Pipeline = PipelineOrchestrator
