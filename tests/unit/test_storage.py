"""Tests for SQLite metadata storage and filesystem artifact store."""

from pathlib import Path

import pytest

from trainkit.storage.filesystem import FilesystemArtifactStore
from trainkit.storage.sqlite import SQLiteStorage


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "test.db"


@pytest.fixture
def storage(db_path: Path) -> SQLiteStorage:
    return SQLiteStorage(db_path)


class TestSQLiteStorage:
    def test_health_check(self, storage: SQLiteStorage) -> None:
        assert storage.health_check() is True

    def test_create_and_get_experiment(self, storage: SQLiteStorage) -> None:
        storage.create_experiment(
            experiment_id="exp-1",
            name="test-exp",
            description="A test",
            config={"dataset": {"name": "iris"}},
        )
        exp = storage.get_experiment("exp-1")
        assert exp is not None
        assert exp["name"] == "test-exp"
        assert exp["status"] == "pending"
        assert exp["config"]["dataset"]["name"] == "iris"

    def test_get_nonexistent_returns_none(self, storage: SQLiteStorage) -> None:
        assert storage.get_experiment("nope") is None

    def test_list_experiments(self, storage: SQLiteStorage) -> None:
        storage.create_experiment("e1", "first", config={})
        storage.create_experiment("e2", "second", config={})
        exps = storage.list_experiments()
        assert len(exps) == 2

    def test_list_filter_by_status(self, storage: SQLiteStorage) -> None:
        storage.create_experiment("e1", "first", config={})
        storage.update_experiment_status("e1", "completed")
        storage.create_experiment("e2", "second", config={})
        completed = storage.list_experiments(status="completed")
        assert len(completed) == 1
        assert completed[0]["id"] == "e1"

    def test_update_status_sets_completed_at(self, storage: SQLiteStorage) -> None:
        storage.create_experiment("e1", "test", config={})
        storage.update_experiment_status("e1", "completed")
        exp = storage.get_experiment("e1")
        assert exp["status"] == "completed"
        assert exp["completed_at"] is not None

    def test_delete_experiment(self, storage: SQLiteStorage) -> None:
        storage.create_experiment("e1", "test", config={})
        assert storage.delete_experiment("e1") is True
        assert storage.get_experiment("e1") is None
        assert storage.delete_experiment("e1") is False

    def test_run_lifecycle(self, storage: SQLiteStorage) -> None:
        storage.create_experiment("e1", "test", config={})
        storage.create_run("run-1", "e1")
        run = storage.get_run("run-1")
        assert run is not None
        assert run["status"] == "running"

        storage.finish_run("run-1", "completed", metrics={"accuracy": 0.95})
        run = storage.get_run("run-1")
        assert run["status"] == "completed"
        assert run["metrics"]["accuracy"] == 0.95
        assert run["finished_at"] is not None

    def test_list_runs_for_experiment(self, storage: SQLiteStorage) -> None:
        storage.create_experiment("e1", "test", config={})
        storage.create_run("r1", "e1")
        storage.create_run("r2", "e1")
        runs = storage.list_runs("e1")
        assert len(runs) == 2

    def test_run_with_error(self, storage: SQLiteStorage) -> None:
        storage.create_experiment("e1", "test", config={})
        storage.create_run("r1", "e1")
        storage.finish_run("r1", "failed", error="OOM")
        run = storage.get_run("r1")
        assert run["status"] == "failed"
        assert run["error"] == "OOM"


@pytest.fixture
def artifact_store(tmp_path: Path) -> FilesystemArtifactStore:
    return FilesystemArtifactStore(tmp_path / "artifacts")


class TestFilesystemArtifactStore:
    @staticmethod
    def _assert_rejected(store: FilesystemArtifactStore, experiment: str, name: str) -> None:
        for method, args in (
            (store.artifact_path, ()),
            (store.save_artifact, (b"changed",)),
            (store.save_text, ("changed",)),
            (store.load_artifact, ()),
            (store.load_text, ()),
            (store.delete_artifact, ()),
        ):
            with pytest.raises(ValueError):
                method(experiment, name, *args)

    @pytest.mark.parametrize(
        "name",
        [
            "",
            ".",
            "..",
            "../escaped.txt",
            "logs/../escaped.txt",
            r"..\escaped.txt",
            "/absolute",
            r"\rooted",
            r"C:\outside",
            "C:relative",
            r"\\server\share\file",
            "logs/file:stream",
            "logs/NUL",
            "logs/.. /file",
        ],
    )
    def test_invalid_names(self, artifact_store: FilesystemArtifactStore, name: str) -> None:
        self._assert_rejected(artifact_store, "exp", name)
        assert not list(artifact_store.root.iterdir())

    @pytest.mark.parametrize("experiment", ["", ".", "..", "../other", "a/b", r"a\b", "C:exp"])
    def test_invalid_ids(self, artifact_store: FilesystemArtifactStore, experiment: str) -> None:
        self._assert_rejected(artifact_store, experiment, "file")
        with pytest.raises(ValueError):
            artifact_store.list_artifacts(experiment)
        assert not list(artifact_store.root.iterdir())

    def test_native_absolute_paths(
        self, artifact_store: FilesystemArtifactStore, tmp_path: Path
    ) -> None:
        outside = tmp_path / "file"
        outside.write_bytes(b"original")
        self._assert_rejected(artifact_store, "exp", str(outside))
        self._assert_rejected(artifact_store, str(tmp_path), "file")
        with pytest.raises(ValueError):
            artifact_store.list_artifacts(str(tmp_path))
        assert outside.read_bytes() == b"original"

    @pytest.mark.parametrize("component", ["exp", "exp/sub", "exp/sub/file"])
    def test_link_escape(self, artifact_store: FilesystemArtifactStore, component: str) -> None:
        target = artifact_store.save_artifact("other", "sub/file", b"original")
        link = artifact_store.root / component
        link.parent.mkdir(parents=True, exist_ok=True)
        destination = artifact_store.root / "other" / Path(component).relative_to("exp")
        try:
            link.symlink_to(destination, target_is_directory=destination.is_dir())
        except OSError:
            pytest.skip("Symlink creation unavailable")
        self._assert_rejected(artifact_store, "exp", "sub/file")
        with pytest.raises(ValueError):
            artifact_store.list_artifacts("exp")
        assert target.read_bytes() == b"original"
        assert link.is_symlink()

    def test_health_check_preserves_existing_file(
        self, artifact_store: FilesystemArtifactStore
    ) -> None:
        existing = artifact_store.root / ".healthcheck"
        existing.write_bytes(b"original")
        assert artifact_store.health_check()
        assert existing.read_bytes() == b"original"

    def test_save_and_load_binary(self, artifact_store: FilesystemArtifactStore) -> None:
        path = artifact_store.save_artifact("exp-1", "model.bin", b"\x00\x01\x02")
        assert path.exists()
        assert artifact_store.load_artifact("exp-1", "model.bin") == b"\x00\x01\x02"

    def test_save_and_load_text(self, artifact_store: FilesystemArtifactStore) -> None:
        artifact_store.save_text("exp-1", "log.txt", "hello world")
        assert artifact_store.load_text("exp-1", "log.txt") == "hello world"

    def test_list_artifacts(self, artifact_store: FilesystemArtifactStore) -> None:
        artifact_store.save_text("exp-1", "a.txt", "a")
        artifact_store.save_text("exp-1", "sub/b.txt", "b")
        artifacts = artifact_store.list_artifacts("exp-1")
        assert len(artifacts) == 2
        assert "a.txt" in artifacts

    def test_list_empty_experiment(self, artifact_store: FilesystemArtifactStore) -> None:
        assert artifact_store.list_artifacts("nonexistent") == []

    def test_load_missing_raises(self, artifact_store: FilesystemArtifactStore) -> None:
        with pytest.raises(FileNotFoundError):
            artifact_store.load_artifact("exp-1", "nope.bin")

    def test_delete_artifact(self, artifact_store: FilesystemArtifactStore) -> None:
        artifact_store.save_text("exp-1", "del.txt", "x")
        artifact_store.delete_artifact("exp-1", "del.txt")
        assert artifact_store.list_artifacts("exp-1") == []

    def test_health_check(self, artifact_store: FilesystemArtifactStore) -> None:
        assert artifact_store.health_check() is True

    def test_nested_paths(self, artifact_store: FilesystemArtifactStore) -> None:
        artifact_store.save_text("exp-1", "checkpoints/epoch1/model.bin", "weights")
        assert artifact_store.load_text("exp-1", "checkpoints/epoch1/model.bin") == "weights"
