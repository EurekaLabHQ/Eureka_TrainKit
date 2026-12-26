"""ImageFolder discovery and image metadata inspection.

Pillow is used when available for full verification. A small header-based
fallback supports common formats without making Pillow a required dependency.
"""

from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _fallback_info(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        data = handle.read(64 * 1024)
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return {
            "format": "PNG",
            "width": int.from_bytes(data[16:20], "big"),
            "height": int.from_bytes(data[20:24], "big"),
            "mode": None,
        }
    if data.startswith((b"GIF87a", b"GIF89a")) and len(data) >= 10:
        return {
            "format": "GIF",
            "width": int.from_bytes(data[6:8], "little"),
            "height": int.from_bytes(data[8:10], "little"),
            "mode": None,
        }
    if data.startswith(b"BM") and len(data) >= 26:
        return {
            "format": "BMP",
            "width": int.from_bytes(data[18:22], "little", signed=True),
            "height": int.from_bytes(data[22:26], "little", signed=True),
            "mode": None,
        }
    if data.startswith(b"\xff\xd8\xff"):
        return {"format": "JPEG", "width": None, "height": None, "mode": None}
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return {"format": "WEBP", "width": None, "height": None, "mode": None}
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return {"format": "TIFF", "width": None, "height": None, "mode": None}
    raise ValueError("Unrecognized or truncated image header")


def inspect_image(path: Path) -> dict[str, Any]:
    """Return image format/dimensions or raise ``ValueError``.

    Pillow performs full verification when installed. The fallback validates
    the header and extracts dimensions for PNG, GIF, and BMP; other supported
    formats are identified by their signatures without pixel decoding.
    """
    try:
        from PIL import Image
    except ImportError:
        return _fallback_info(path)

    try:
        with Image.open(path) as image:
            info = {
                "format": image.format,
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
            }
            image.verify()
        return info
    except Exception as exc:
        raise ValueError(f"Invalid image: {exc}") from exc
