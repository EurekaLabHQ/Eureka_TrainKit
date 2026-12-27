"""Filesystem-backed artifact store.

Stores model checkpoints, logs, plots, and output files under a local
directory. Original datasets are never written to — artifacts go to a
dedicated directory only.
"""

import ntpath
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryFile


def _relative_parts(value: str | Path) -> list[str]:
    """Validate both separator styles before the host OS can normalize them."""
    parts = str(value).replace("\\", "/").split("/")
    for part in parts:
        if part in {"", ".", ".."}:
            raise ValueError("Expected a relative artifact path without traversal")
        reserved = (
            ntpath.isreserved(part)
            if hasattr(ntpath, "isreserved")
            else PureWindowsPath(part).is_reserved()
        )
        if reserved or part.endswith((".", " ")) or ":" in part or "\x00" in part:
            raise ValueError("Invalid artifact path component")
    return parts


def _child(directory: Path, part: str) -> Path:
    """Keep each component directly under its parent, including on Windows."""
    candidate = directory / part
    if candidate.is_symlink() or candidate.resolve() != candidate:
        raise ValueError("Artifact paths must not redirect through links")
    return candidate


class FilesystemArtifactStore:
    """Local directory-based artifact storage."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _experiment_dir(self, experiment_id: str) -> Path:
        parts = _relative_parts(experiment_id)
        if len(parts) != 1:
            raise ValueError("Experiment ID must be a single directory name")
        return _child(self.root, parts[0])

    def save_artifact(self, experiment_id: str, name: str, data: bytes) -> Path:
        """Save binary artifact. Returns the stored path."""
        path = self.artifact_path(experiment_id, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def save_text(self, experiment_id: str, name: str, text: str) -> Path:
        """Save text artifact (logs, metrics reports)."""
        return self.save_artifact(experiment_id, name, text.encode("utf-8"))

    def load_artifact(self, experiment_id: str, name: str) -> bytes:
        """Load binary artifact."""
        path = self.artifact_path(experiment_id, name)
        if not path.exists():
            raise FileNotFoundError(f"Artifact not found: {experiment_id}/{name}")
        return path.read_bytes()

    def load_text(self, experiment_id: str, name: str) -> str:
        """Load text artifact."""
        return self.load_artifact(experiment_id, name).decode("utf-8")

    def list_artifacts(self, experiment_id: str) -> list[str]:
        """List all artifact names for an experiment (relative paths)."""
        exp_dir = self._experiment_dir(experiment_id)
        if not exp_dir.exists():
            return []
        files = []
        pending = [exp_dir]
        while pending:
            for entry in pending.pop().iterdir():
                if _relative_parts(entry.name) != [entry.name]:
                    raise ValueError("Invalid artifact directory entry")
                path = _child(entry.parent, entry.name)
                if path.is_dir():
                    pending.append(path)
                elif path.is_file():
                    files.append(str(path.relative_to(exp_dir)))
        return sorted(files)

    def delete_artifact(self, experiment_id: str, name: str) -> None:
        """Remove an artifact."""
        path = self.artifact_path(experiment_id, name)
        if path.exists():
            path.unlink()

    def artifact_path(self, experiment_id: str, name: str) -> Path:
        """Get the full path to an artifact (for passing to trainers)."""
        path = self._experiment_dir(experiment_id)
        for part in _relative_parts(name):
            path = _child(path, part)
        return path

    def health_check(self) -> bool:
        try:
            with TemporaryFile(dir=self.root) as test:
                test.write(b"ok")
            return True
        except OSError:
            return False
