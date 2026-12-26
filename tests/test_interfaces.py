"""Tests for core interfaces, registry, and experiment manager."""

from pathlib import Path
from typing import Any

import pytest

from eureka_trainkit.core.interfaces import (
    ArtifactStore,
    Dataset,
    Evaluator,
    StorageBackend,
    Trainer,
)
from eureka_trainkit.core.registry import Registry
from eureka_trainkit.experiments.manager import ExperimentManager


# -- Interface conformance: concrete implementations must satisfy ABCs ----


class ConcreteDataset(Dataset):
    @property
    def name(self) -> str:
        return "concrete"

    def load(self) -> Any:
        return {"data": [1, 2, 3]}

    def split(self, test_size: float = 0.2, random_state: int | None = None):
        return ([1, 2], [3])

    def schema(self) -> dict[str, str]:
        return {"a": "int", "b": "int"}


class ConcreteTrainer(Trainer):
    @property
    def name(self) -> str:
        return "concrete-trainer"

    def fit(self, X_train: Any, y_train: Any, **kwargs: Any) -> Any:
        return {"trained": True}

    def predict(self, X: Any) -> Any:
        return [0, 1]

    def save(self, path: Path) -> None:
        path.write_text("model")

    def load(self, path: Path) -> None:
        pass


class ConcreteEvaluator(Evaluator):
    @property
    def name(self) -> str:
        return "concrete-eval"

    def evaluate(self, y_true: Any, y_pred: Any) -> float:
        return 1.0

    def evaluate_all(self, y_true: Any, y_pred: Any) -> dict[str, float]:
        return {"accuracy": 1.0}


class TestInterfaceConformance:
    def test_dataset_instantiable(self) -> None:
        ds = ConcreteDataset()
        assert ds.name == "concrete"
        assert ds.load() == {"data": [1, 2, 3]}

    def test_trainer_instantiable(self) -> None:
        tr = ConcreteTrainer()
        assert tr.name == "concrete-trainer"

    def test_evaluator_instantiable(self) -> None:
        ev = ConcreteEvaluator()
        assert ev.evaluate([1], [1]) == 1.0

    def test_cannot_instantiate_abstract(self) -> None:
        with pytest.raises(TypeError):
            Dataset()  # type: ignore
        with pytest.raises(TypeError):
            Trainer()  # type: ignore
        with pytest.raises(TypeError):
            Evaluator()  # type: ignore
        with pytest.raises(TypeError):
            StorageBackend()  # type: ignore
        with pytest.raises(TypeError):
            ArtifactStore()  # type: ignore


# -- Registry -------------------------------------------------------------


class TestRegistry:
    def test_register_and_get(self) -> None:
        reg = Registry()
        reg.register("trainers", "my-trainer", lambda: ConcreteTrainer())
        factory = reg.get("trainers", "my-trainer")
        assert factory().name == "concrete-trainer"

    def test_create_with_kwargs(self) -> None:
        reg = Registry()
        reg.register("trainers", "configurable", lambda **kw: {"config": kw})
        result = reg.create("trainers", "configurable", lr=0.01)
        assert result["config"]["lr"] == 0.01

    def test_duplicate_registration_raises(self) -> None:
        reg = Registry()
        reg.register("trainers", "dup", lambda: None)
        with pytest.raises(ValueError, match="already registered"):
            reg.register("trainers", "dup", lambda: None)

    def test_unknown_category_raises(self) -> None:
        reg = Registry()
        with pytest.raises(KeyError, match="Unknown category"):
            reg.register("bogus", "x", lambda: None)

    def test_unknown_name_raises(self) -> None:
        reg = Registry()
        with pytest.raises(KeyError, match="not found"):
            reg.get("trainers", "nope")

    def test_list_categories(self) -> None:
        reg = Registry()
        reg.register("trainers", "a", lambda: None)
        reg.register("trainers", "b", lambda: None)
        reg.register("evaluators", "acc", lambda: None)
        assert reg.list("trainers") == ["a", "b"]
        assert reg.list("evaluators") == ["acc"]
        all_items = reg.list_all()
        assert set(all_items) == {"trainers", "datasets", "evaluators"}


# -- Experiment Manager ---------------------------------------------------


class TestExperimentManager:
    @pytest.fixture
    def manager(self, tmp_path: Path) -> ExperimentManager:
        return ExperimentManager(tmp_path / "workspace")

    def test_workspace_created(self, manager: ExperimentManager, tmp_path: Path) -> None:
        assert manager.workspace.exists()
        assert (manager.workspace / "trainkit.db").exists()
        assert (manager.workspace / "artifacts").exists()

    def test_health_check(self, manager: ExperimentManager) -> None:
        health = manager.health_check()
        assert health["metadata"] is True
        assert health["artifacts"] is True

    def test_create_and_get_experiment(self, manager: ExperimentManager) -> None:
        from eureka_trainkit.core.config import (
            DatasetConfig,
            ExperimentConfig,
            TrainingConfig,
        )

        config = ExperimentConfig(
            name="test-exp",
            dataset=DatasetConfig(
                name="iris", source_type="hf", source="uci-ml/iris"
            ),
            training=TrainingConfig(trainer="rf", evaluator="accuracy"),
        )
        exp_id = manager.create(config)
        assert exp_id is not None

        exp = manager.get(exp_id)
        assert exp["name"] == "test-exp"
        assert exp["status"] == "pending"

    def test_list_experiments(self, manager: ExperimentManager) -> None:
        from eureka_trainkit.core.config import (
            DatasetConfig,
            ExperimentConfig,
            TrainingConfig,
        )

        for i in range(3):
            config = ExperimentConfig(
                name=f"exp-{i}",
                dataset=DatasetConfig(
                    name="iris", source_type="hf", source="uci-ml/iris"
                ),
                training=TrainingConfig(trainer="rf", evaluator="accuracy"),
            )
            manager.create(config)
        assert len(manager.list()) == 3

    def test_run_lifecycle(self, manager: ExperimentManager) -> None:
        from eureka_trainkit.core.config import (
            DatasetConfig,
            ExperimentConfig,
            TrainingConfig,
        )

        config = ExperimentConfig(
            name="run-test",
            dataset=DatasetConfig(
                name="iris", source_type="hf", source="uci-ml/iris"
            ),
            training=TrainingConfig(trainer="rf", evaluator="accuracy"),
        )
        exp_id = manager.create(config)

        run_id = manager.start_run(exp_id)
        assert manager.get(exp_id)["status"] == "running"

        manager.finish_run(
            run_id, exp_id, "completed", metrics={"accuracy": 0.97}
        )
        assert manager.get(exp_id)["status"] == "completed"

        run = manager.get_run(run_id)
        assert run["status"] == "completed"
        assert run["metrics"]["accuracy"] == 0.97

    def test_start_run_nonexistent_experiment(self, manager: ExperimentManager) -> None:
        with pytest.raises(KeyError, match="not found"):
            manager.start_run("nonexistent")

    def test_delete_experiment(self, manager: ExperimentManager) -> None:
        from eureka_trainkit.core.config import (
            DatasetConfig,
            ExperimentConfig,
            TrainingConfig,
        )

        config = ExperimentConfig(
            name="del-test",
            dataset=DatasetConfig(
                name="iris", source_type="hf", source="uci-ml/iris"
            ),
            training=TrainingConfig(trainer="rf", evaluator="accuracy"),
        )
        exp_id = manager.create(config)
        assert manager.delete(exp_id) is True
        assert manager.get(exp_id) is None
