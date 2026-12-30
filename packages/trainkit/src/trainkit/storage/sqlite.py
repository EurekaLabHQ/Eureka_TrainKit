"""SQLite-backed experiment metadata store.

Stores experiment records, run history, evaluation metrics, logs, dataset
versions, and checkpoint associations. Raw ``sqlite3`` keeps the core
 dependency-light; each operation uses its own connection so a new storage
instance can read data written by an earlier process.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    description  TEXT NOT NULL DEFAULT '',
    config_json  TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending',
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    id            TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'running',
    metrics_json  TEXT NOT NULL DEFAULT '{}',
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    error         TEXT,
    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
);

CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment_id);

CREATE TABLE IF NOT EXISTS experiment_metrics (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    run_id        TEXT,
    name          TEXT NOT NULL,
    value_json    TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    FOREIGN KEY (experiment_id) REFERENCES experiments(id),
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE INDEX IF NOT EXISTS idx_metrics_experiment ON experiment_metrics(experiment_id, name);
CREATE INDEX IF NOT EXISTS idx_metrics_run ON experiment_metrics(run_id);

CREATE TABLE IF NOT EXISTS experiment_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    run_id        TEXT,
    level         TEXT NOT NULL DEFAULT 'info',
    message       TEXT NOT NULL,
    data_json     TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    FOREIGN KEY (experiment_id) REFERENCES experiments(id),
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE INDEX IF NOT EXISTS idx_logs_experiment ON experiment_logs(experiment_id, created_at);

CREATE TABLE IF NOT EXISTS experiment_datasets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    name          TEXT NOT NULL,
    version       TEXT NOT NULL,
    source_path   TEXT,
    artifact_path TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    FOREIGN KEY (experiment_id) REFERENCES experiments(id),
    UNIQUE (experiment_id, name, version)
);

CREATE INDEX IF NOT EXISTS idx_datasets_experiment ON experiment_datasets(experiment_id);
"""

_CHECKPOINT_TABLE = """
CREATE TABLE IF NOT EXISTS experiment_checkpoints (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    run_id        TEXT,
    name          TEXT NOT NULL,
    path          TEXT NOT NULL,
    epoch         INTEGER,
    step          INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    FOREIGN KEY (experiment_id) REFERENCES experiments(id),
    FOREIGN KEY (run_id) REFERENCES runs(id),
    UNIQUE (experiment_id, run_id, name)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_RUN_QUERY = """SELECT runs.*, inputs.dataset_id, datasets.version AS dataset_version,
                       inputs.checkpoint_id AS source_checkpoint_id
                FROM runs LEFT JOIN run_inputs AS inputs ON inputs.run_id = runs.id
                LEFT JOIN experiment_datasets AS datasets ON datasets.id = inputs.dataset_id"""


def _dumps(value: Any) -> str:
    """Serialize metadata without dropping Path or other scalar values."""
    # Do not sort keys: evaluation details may contain mixed-type class labels.
    return json.dumps(value, default=str)


class SQLiteStorage:
    """SQLite metadata store implementing experiment and artifact persistence."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _connection(self):
        """Commit/rollback and always close, including on Windows."""
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        # CREATE TABLE IF NOT EXISTS also upgrades databases created by the
        # earlier experiment/run-only schema without destroying their rows.
        with self._connection() as conn:
            conn.executescript(_SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(_CHECKPOINT_TABLE)
            # SQLite cannot drop a UNIQUE constraint in place. Detect the old
            # key under the write lock so concurrent openers migrate only once.
            keys = [
                [
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM pragma_index_info(?) ORDER BY seqno", (index["name"],)
                    )
                ]
                for index in conn.execute("PRAGMA index_list(experiment_checkpoints)")
                if index["unique"] and not index["partial"]
            ]
            if ["experiment_id", "name"] in keys:
                conn.execute("ALTER TABLE experiment_checkpoints RENAME TO old_checkpoints")
                conn.execute(_CHECKPOINT_TABLE)
                conn.execute("""INSERT INTO experiment_checkpoints
                    (id, experiment_id, run_id, name, path, epoch, step, metadata_json, created_at)
                    SELECT id, experiment_id, run_id, name, path, epoch, step, metadata_json, created_at
                    FROM old_checkpoints""")
                conn.execute("DROP TABLE old_checkpoints")
            # NULLs are distinct in SQLite. Keep legacy runless associations idempotent.
            conn.execute("""CREATE UNIQUE INDEX IF NOT EXISTS idx_checkpoints_runless
                            ON experiment_checkpoints(experiment_id, name) WHERE run_id IS NULL""")
            if not conn.execute("PRAGMA table_info(run_inputs)").fetchone():
                conn.execute("""CREATE TABLE run_inputs (
                    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
                    dataset_id INTEGER NOT NULL REFERENCES experiment_datasets(id),
                    checkpoint_id INTEGER REFERENCES experiment_checkpoints(id)
                )""")
                # Older service runs shared one dataset. Never infer a choice
                # between multiple versions, or retry this inference on reopen.
                conn.execute("""INSERT INTO run_inputs (run_id, dataset_id)
                    SELECT runs.id, MIN(d.id) FROM runs
                    JOIN experiment_datasets d ON d.experiment_id = runs.experiment_id
                    GROUP BY runs.id HAVING COUNT(*) = 1""")

    # -- health -------------------------------------------------------

    def health_check(self) -> bool:
        try:
            with self._connection() as conn:
                conn.execute("SELECT 1")
            return True
        except sqlite3.Error:
            return False

    # -- experiments --------------------------------------------------

    def create_experiment(
        self,
        experiment_id: str,
        name: str,
        config: dict[str, Any],
        description: str = "",
    ) -> None:
        now = _now()
        with self._connection() as conn:
            conn.execute(
                """INSERT INTO experiments
                   (id, name, description, config_json, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, 'pending', ?, ?)""",
                (experiment_id, name, description, _dumps(config), now, now),
            )

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_experiment(row)

    def list_experiments(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM experiments WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM experiments ORDER BY created_at DESC").fetchall()
        return [self._row_to_experiment(r) for r in rows]

    def query_experiments(
        self, status: str | None = None, name: str | None = None
    ) -> list[dict[str, Any]]:
        """Query historical records using optional exact filters."""
        experiments = self.list_experiments(status=status)
        if name is not None:
            experiments = [item for item in experiments if item["name"] == name]
        return experiments

    def update_experiment_status(self, experiment_id: str, status: str) -> None:
        now = _now()
        completed = now if status in ("completed", "failed", "cancelled") else None
        with self._connection() as conn:
            conn.execute(
                """UPDATE experiments
                   SET status = ?, updated_at = ?, completed_at = COALESCE(?, completed_at)
                   WHERE id = ?""",
                (status, now, completed, experiment_id),
            )

    def delete_experiment(self, experiment_id: str) -> bool:
        # Explicit child deletes also work with databases created before the
        # association tables had ON DELETE CASCADE.
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM run_inputs WHERE run_id IN (SELECT id FROM runs WHERE experiment_id = ?)",
                (experiment_id,),
            )
            for table in (
                "experiment_metrics",
                "experiment_logs",
                "experiment_datasets",
                "experiment_checkpoints",
                "runs",
            ):
                conn.execute(f"DELETE FROM {table} WHERE experiment_id = ?", (experiment_id,))
            cur = conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
            return cur.rowcount > 0

    @staticmethod
    def _row_to_experiment(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "config": json.loads(row["config_json"]),
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "completed_at": row["completed_at"],
        }

    # -- runs ---------------------------------------------------------

    def create_run(self, run_id: str, experiment_id: str) -> None:
        with self._connection() as conn:
            conn.execute(
                """INSERT INTO runs (id, experiment_id, status, started_at)
                   VALUES (?, ?, 'running', ?)""",
                (run_id, experiment_id, _now()),
            )

    def bind_run_inputs(
        self, run_id: str, dataset_id: int, checkpoint_id: int | None = None
    ) -> None:
        """Bind a run once, requiring the selected checkpoint's original dataset."""
        with self._connection() as conn:
            result = conn.execute(
                """INSERT INTO run_inputs (run_id, dataset_id, checkpoint_id)
                SELECT r.id, d.id, ? FROM runs r
                JOIN experiment_datasets d ON d.experiment_id = r.experiment_id
                WHERE r.id = ? AND d.id = ? AND (? IS NULL OR EXISTS (
                    SELECT 1 FROM experiment_checkpoints c
                    JOIN run_inputs original ON original.run_id = c.run_id
                    WHERE c.id = ? AND c.experiment_id = r.experiment_id
                      AND original.dataset_id = d.id
                ))""",
                (checkpoint_id, run_id, dataset_id, checkpoint_id, checkpoint_id),
            )
            if result.rowcount != 1:
                raise ValueError(
                    "Run, dataset and checkpoint must belong to the same experiment and version"
                )

    def finish_run(
        self,
        run_id: str,
        status: str,
        metrics: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """UPDATE runs
                   SET status = ?, metrics_json = ?, finished_at = ?, error = ?
                   WHERE id = ?""",
                (status, _dumps(metrics or {}), _now(), error, run_id),
            )

    def update_run_metrics(self, run_id: str, metrics: dict[str, Any]) -> None:
        with self._connection() as conn:
            row = conn.execute("SELECT metrics_json FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(f"Run not found: {run_id}")
            current = json.loads(row["metrics_json"])
            current.update(metrics)
            conn.execute(
                "UPDATE runs SET metrics_json = ? WHERE id = ?",
                (_dumps(current), run_id),
            )

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "dataset_id": row["dataset_id"],
            "dataset_version": row["dataset_version"],
            "source_checkpoint_id": row["source_checkpoint_id"],
            "experiment_id": row["experiment_id"],
            "status": row["status"],
            "metrics": json.loads(row["metrics_json"]),
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "error": row["error"],
        }

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(_RUN_QUERY + " WHERE runs.id = ?", (run_id,)).fetchone()
        return self._row_to_run(row) if row is not None else None

    def list_runs(self, experiment_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                _RUN_QUERY + " WHERE runs.experiment_id = ? ORDER BY started_at DESC",
                (experiment_id,),
            ).fetchall()
        return [self._row_to_run(row) for row in rows]

    # -- metrics ------------------------------------------------------

    @staticmethod
    def _row_to_metric(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "experiment_id": row["experiment_id"],
            "run_id": row["run_id"],
            "name": row["name"],
            "value": json.loads(row["value_json"]),
            "created_at": row["created_at"],
        }

    def record_metric(
        self,
        experiment_id: str,
        name: str,
        value: Any,
        run_id: str | None = None,
    ) -> int:
        if not name or not name.strip():
            raise ValueError("Metric name must not be empty")
        with self._connection() as conn:
            cur = conn.execute(
                """INSERT INTO experiment_metrics
                   (experiment_id, run_id, name, value_json, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (experiment_id, run_id, name, _dumps(value), _now()),
            )
            return int(cur.lastrowid)

    def record_metrics(
        self,
        experiment_id: str,
        metrics: dict[str, Any],
        run_id: str | None = None,
    ) -> list[int]:
        return [
            self.record_metric(experiment_id, name, value, run_id=run_id)
            for name, value in metrics.items()
        ]

    def list_metrics(self, experiment_id: str, run_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM experiment_metrics WHERE experiment_id = ?"
        params: list[Any] = [experiment_id]
        if run_id is not None:
            query += " AND run_id = ?"
            params.append(run_id)
        query += " ORDER BY created_at ASC, id ASC"
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_metric(row) for row in rows]

    def get_metrics(self, experiment_id: str, run_id: str | None = None) -> dict[str, Any]:
        """Return the latest value for each metric name."""
        latest: dict[str, Any] = {}
        for row in self.list_metrics(experiment_id, run_id=run_id):
            latest[row["name"]] = row["value"]
        return latest

    # -- logs ---------------------------------------------------------

    @staticmethod
    def _row_to_log(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "experiment_id": row["experiment_id"],
            "run_id": row["run_id"],
            "level": row["level"],
            "message": row["message"],
            "data": json.loads(row["data_json"]),
            "created_at": row["created_at"],
        }

    def record_log(
        self,
        experiment_id: str,
        message: str,
        *,
        level: str = "info",
        run_id: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """INSERT INTO experiment_logs
                   (experiment_id, run_id, level, message, data_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (experiment_id, run_id, level, message, _dumps(data or {}), _now()),
            )
            return int(cur.lastrowid)

    add_log = record_log

    def list_logs(self, experiment_id: str, run_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM experiment_logs WHERE experiment_id = ?"
        params: list[Any] = [experiment_id]
        if run_id is not None:
            query += " AND run_id = ?"
            params.append(run_id)
        query += " ORDER BY created_at ASC, id ASC"
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_log(row) for row in rows]

    get_logs = list_logs

    # -- dataset versions ---------------------------------------------

    @staticmethod
    def _row_to_dataset(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "experiment_id": row["experiment_id"],
            "name": row["name"],
            "version": row["version"],
            "source_path": row["source_path"],
            "artifact_path": row["artifact_path"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }

    def associate_dataset(
        self,
        experiment_id: str,
        name: str,
        version: str,
        *,
        source_path: str | None = None,
        artifact_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._connection() as conn:
            result = conn.execute(
                """INSERT INTO experiment_datasets
                   (experiment_id, name, version, source_path, artifact_path, metadata_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (experiment_id, name, version) DO UPDATE SET
                       source_path = excluded.source_path,
                       artifact_path = excluded.artifact_path,
                       metadata_json = excluded.metadata_json
                   WHERE NOT EXISTS (SELECT 1 FROM run_inputs WHERE dataset_id = experiment_datasets.id)""",
                (
                    experiment_id,
                    name,
                    version,
                    source_path,
                    artifact_path,
                    _dumps(metadata or {}),
                    _now(),
                ),
            )
            if result.rowcount != 1:
                raise ValueError("Cannot replace a dataset version used by a run")
            row = conn.execute(
                """SELECT * FROM experiment_datasets
                   WHERE experiment_id = ? AND name = ? AND version = ?""",
                (experiment_id, name, version),
            ).fetchone()
        return self._row_to_dataset(row)

    def list_datasets(self, experiment_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT * FROM experiment_datasets
                   WHERE experiment_id = ? ORDER BY name, version""",
                (experiment_id,),
            ).fetchall()
        return [self._row_to_dataset(row) for row in rows]

    get_datasets = list_datasets

    # -- checkpoints --------------------------------------------------

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "experiment_id": row["experiment_id"],
            "run_id": row["run_id"],
            "name": row["name"],
            "path": row["path"],
            "epoch": row["epoch"],
            "step": row["step"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }

    def associate_checkpoint(
        self,
        experiment_id: str,
        name: str,
        path: str,
        *,
        run_id: str | None = None,
        epoch: int | None = None,
        step: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._connection() as conn:
            conn.execute(
                """INSERT INTO experiment_checkpoints
                   (experiment_id, run_id, name, path, epoch, step, metadata_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT DO UPDATE SET
                       path = excluded.path,
                       epoch = COALESCE(excluded.epoch, experiment_checkpoints.epoch),
                       step = COALESCE(excluded.step, experiment_checkpoints.step),
                       metadata_json = excluded.metadata_json""",
                (
                    experiment_id,
                    run_id,
                    name,
                    path,
                    epoch,
                    step,
                    _dumps(metadata or {}),
                    _now(),
                ),
            )
            row = conn.execute(
                """SELECT * FROM experiment_checkpoints
                   WHERE experiment_id = ? AND run_id IS ? AND name = ?""",
                (experiment_id, run_id, name),
            ).fetchone()
        return self._row_to_checkpoint(row)

    def list_checkpoints(self, experiment_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT * FROM experiment_checkpoints
                   WHERE experiment_id = ? ORDER BY created_at, id""",
                (experiment_id,),
            ).fetchall()
        return [self._row_to_checkpoint(row) for row in rows]

    get_checkpoints = list_checkpoints

    # -- aggregate views ----------------------------------------------

    def get_experiment_details(self, experiment_id: str) -> dict[str, Any] | None:
        experiment = self.get_experiment(experiment_id)
        if experiment is None:
            return None
        experiment.update(
            {
                "runs": self.list_runs(experiment_id),
                "metrics": self.get_metrics(experiment_id),
                "metric_history": self.list_metrics(experiment_id),
                "logs": self.list_logs(experiment_id),
                "datasets": self.list_datasets(experiment_id),
                "checkpoints": self.list_checkpoints(experiment_id),
            }
        )
        return experiment


__all__ = ["SQLiteStorage"]
