"""Filesystem-backed artifact store.

Stores model checkpoints, logs, plots, and output files under a local
directory. Original datasets are never written to — artifacts go to a
dedicated directory only.
"""

from pathlib import Path


class FilesystemArtifactStore:
    """Local directory-based artifact storage."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _experiment_dir(self, experiment_id: str) -> Path:
        d = self.root / experiment_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_artifact(self, experiment_id: str, name: str, data: bytes) -> Path:
        """Save binary artifact. Returns the stored path."""
        path = self._experiment_dir(experiment_id) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def save_text(self, experiment_id: str, name: str, text: str) -> Path:
        """Save text artifact (logs, metrics reports)."""
        return self.save_artifact(experiment_id, name, text.encode("utf-8"))

    def load_artifact(self, experiment_id: str, name: str) -> bytes:
        """Load binary artifact."""
        path = self.root / experiment_id / name
        if not path.exists():
            raise FileNotFoundError(f"Artifact not found: {experiment_id}/{name}")
        return path.read_bytes()

    def load_text(self, experiment_id: str, name: str) -> str:
        """Load text artifact."""
        return self.load_artifact(experiment_id, name).decode("utf-8")

    def list_artifacts(self, experiment_id: str) -> list[str]:
        """List all artifact names for an experiment (relative paths)."""
        exp_dir = self.root / experiment_id
        if not exp_dir.exists():
            return []
        return [
            str(p.relative_to(exp_dir))
            for p in sorted(exp_dir.rglob("*"))
            if p.is_file()
        ]

    def delete_artifact(self, experiment_id: str, name: str) -> None:
        """Remove an artifact."""
        path = self.root / experiment_id / name
        if path.exists():
            path.unlink()

    def artifact_path(self, experiment_id: str, name: str) -> Path:
        """Get the full path to an artifact (for passing to trainers)."""
        return self.root / experiment_id / name

    def health_check(self) -> bool:
        try:
            test = self.root / ".healthcheck"
            test.write_text("ok")
            test.unlink()
            return True
        except OSError:
            return False
