"""Safe, size-limited ZIP and tar extraction.

Archives are never extracted with ``extractall``. Member paths and types are
validated, and files are copied with exclusive creation into a new directory.
"""

import shutil
import stat
import tarfile
import zipfile
from pathlib import Path
from typing import BinaryIO

from .errors import DataSafetyError
from .models import DataLimits

_ARCHIVE_SUFFIXES = {".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz"}


def is_archive(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in _ARCHIVE_SUFFIXES)


def _safe_relative_path(name: str) -> Path:
    if "\x00" in name:
        raise DataSafetyError("Archive member contains a NUL byte")
    normalized = name.replace("\\", "/")
    if not normalized or normalized.startswith("/") or normalized.startswith("\\\\"):
        raise DataSafetyError(f"Unsafe archive member path: {name!r}")
    if len(normalized) >= 2 and normalized[1] == ":":
        raise DataSafetyError(f"Archive member contains a drive path: {name!r}")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise DataSafetyError(f"Archive member escapes the extraction directory: {name!r}")
    return Path(*parts)


def _check_file_limits(size: int, total: int, count: int, limits: DataLimits) -> int:
    if size < 0 or size > limits.max_file_size_bytes:
        raise DataSafetyError(
            f"Archive member exceeds the per-file limit: {size} bytes",
            details={"size_bytes": size, "limit_bytes": limits.max_file_size_bytes},
        )
    total += size
    count += 1
    if count > limits.max_files:
        raise DataSafetyError(
            f"Archive exceeds the file-count limit: {limits.max_files}",
            details={"max_files": limits.max_files},
        )
    if total > limits.max_extracted_bytes:
        raise DataSafetyError(
            f"Archive exceeds the extracted-size limit: {limits.max_extracted_bytes} bytes",
            details={"max_extracted_bytes": limits.max_extracted_bytes},
        )
    return total


def _copy_stream(source: BinaryIO, target: Path, limit: int) -> int:
    written = 0
    with target.open("xb") as output:
        while True:
            chunk = source.read(min(1024 * 1024, limit - written + 1))
            if not chunk:
                break
            written += len(chunk)
            if written > limit:
                raise DataSafetyError(
                    f"Archive member exceeds the per-file limit: {limit} bytes",
                    details={"limit_bytes": limit},
                )
            output.write(chunk)
    return written


def _extract_zip(archive: Path, destination: Path, limits: DataLimits) -> list[Path]:
    extracted: list[Path] = []
    total = 0
    seen: set[Path] = set()
    with zipfile.ZipFile(archive) as bundle:
        infos = bundle.infolist()
        if len(infos) > limits.max_files:
            raise DataSafetyError(
                f"Archive exceeds the file-count limit: {limits.max_files}",
                details={"max_files": limits.max_files},
            )
        for info in infos:
            relative = _safe_relative_path(info.filename)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise DataSafetyError(f"Archive contains a symbolic link: {info.filename!r}")
            if info.flag_bits & 0x1:
                raise DataSafetyError(f"Encrypted archives are not supported: {info.filename!r}")
            if info.is_dir():
                continue
            if relative in seen:
                raise DataSafetyError(f"Archive contains duplicate paths: {relative}")
            seen.add(relative)
            total = _check_file_limits(info.file_size, total, len(extracted), limits)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source:
                written = _copy_stream(source, target, limits.max_file_size_bytes)
            total += written - info.file_size
            if total > limits.max_extracted_bytes:
                raise DataSafetyError("Archive exceeds the actual extracted-size limit")
            extracted.append(relative)
    return extracted


def _extract_tar(archive: Path, destination: Path, limits: DataLimits) -> list[Path]:
    extracted: list[Path] = []
    total = 0
    seen: set[Path] = set()
    with tarfile.open(archive, mode="r:*") as bundle:
        members = bundle.getmembers()
        if len(members) > limits.max_files:
            raise DataSafetyError(
                f"Archive exceeds the file-count limit: {limits.max_files}",
                details={"max_files": limits.max_files},
            )
        for member in members:
            relative = _safe_relative_path(member.name)
            if member.isdir():
                continue
            if not member.isfile():
                raise DataSafetyError(f"Archive contains a non-regular member: {member.name!r}")
            if relative in seen:
                raise DataSafetyError(f"Archive contains duplicate paths: {relative}")
            seen.add(relative)
            total = _check_file_limits(member.size, total, len(extracted), limits)
            source = bundle.extractfile(member)
            if source is None:
                raise DataSafetyError(f"Unable to read archive member: {member.name!r}")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with source:
                written = _copy_stream(source, target, limits.max_file_size_bytes)
            total += written - member.size
            if total > limits.max_extracted_bytes:
                raise DataSafetyError("Archive exceeds the actual extracted-size limit")
            extracted.append(relative)
    return extracted


def safe_extract_archive(archive: Path, destination: Path, limits: DataLimits) -> list[Path]:
    """Extract an archive into a new directory and return relative file paths.

    The destination must not exist. Any failure removes only that newly created
    destination; the source archive is never modified.
    """
    archive = Path(archive)
    destination = Path(destination)
    if not archive.is_file():
        raise DataSafetyError(f"Archive does not exist: {archive}")
    archive_size = archive.stat().st_size
    if archive_size > limits.max_archive_size_bytes:
        raise DataSafetyError(
            f"Archive exceeds the compressed-size limit: {limits.max_archive_size_bytes} bytes",
            details={"size_bytes": archive_size, "limit_bytes": limits.max_archive_size_bytes},
        )
    if destination.exists():
        raise DataSafetyError(f"Extraction destination already exists: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    try:
        if archive.suffix.lower() == ".zip":
            return _extract_zip(archive, destination, limits)
        return _extract_tar(archive, destination, limits)
    except DataSafetyError:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    except (OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
        shutil.rmtree(destination, ignore_errors=True)
        raise DataSafetyError(f"Unable to safely extract archive {archive}: {exc}") from exc
