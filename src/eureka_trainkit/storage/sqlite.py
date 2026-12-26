"""SQLite-backed experiment metadata store.

Stores experiment records, run history, and metrics. Uses raw sqlite3
to keep dependencies minimal. Thread-safe via per-call connections.
"""

import json
import sqlite3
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
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteStorage:
    """SQLite metadata store implementing experiment/run persistence."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    # -- health -------------------------------------------------------

    def health_check(self) -> bool:
        try:
            with self._connect() as conn:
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
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO experiments
                   (id, name, description, config_json, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, 'pending', ?, ?)""",
                (experiment_id, name, description, json.dumps(config), now, now),
            )

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_experiment(row)

    def list_experiments(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM experiments WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM experiments ORDER BY created_at DESC"
                ).fetchall()
        return [self._row_to_experiment(r) for r in rows]

    def update_experiment_status(self, experiment_id: str, status: str) -> None:
        now = _now()
        completed = now if status in ("completed", "failed") else None
        with self._connect() as conn:
            conn.execute(
                """UPDATE experiments
                   SET status = ?, updated_at = ?, completed_at = COALESCE(?, completed_at)
                   WHERE id = ?""",
                (status, now, completed, experiment_id),
            )

    def delete_experiment(self, experiment_id: str) -> bool:
        with self._connect() as conn:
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
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO runs (id, experiment_id, status, started_at)
                   VALUES (?, ?, 'running', ?)""",
                (run_id, experiment_id, _now()),
            )

    def finish_run(
        self,
        run_id: str,
        status: str,
        metrics: dict[str, float] | None = None,
        error: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """UPDATE runs
                   SET status = ?, metrics_json = ?, finished_at = ?, error = ?
                   WHERE id = ?""",
                (status, json.dumps(metrics or {}), _now(), error, run_id),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "experiment_id": row["experiment_id"],
            "status": row["status"],
            "metrics": json.loads(row["metrics_json"]),
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "error": row["error"],
        }

    def list_runs(self, experiment_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs WHERE experiment_id = ? ORDER BY started_at DESC",
                (experiment_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "experiment_id": r["experiment_id"],
                "status": r["status"],
                "metrics": json.loads(r["metrics_json"]),
                "started_at": r["started_at"],
                "finished_at": r["finished_at"],
                "error": r["error"],
            }
            for r in rows
        ]
