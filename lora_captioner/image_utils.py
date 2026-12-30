"""Image scanning, safe path checks, VLM encoding, and thumbnail generation.

Source images on disk are strictly read-only and never modified.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageOps

from .i18n import tr

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"})


def resolve_safe_path(root: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside root, rejecting traversal attempts."""
    root_resolved = root.expanduser().resolve()
    if not rel_path or os.path.isabs(rel_path):
        raise ValueError(tr(f"Invalid relative path: {rel_path}", f"非法相对路径: {rel_path}"))
    candidate = (root_resolved / rel_path).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(tr(f"Path traversal rejected: {rel_path}", f"路径越界被拒绝: {rel_path}")) from exc
    return candidate


def scan_images(folder: str | Path, recursive: bool = False) -> List[Path]:
    """Return sorted list of supported image files in folder."""
    root = Path(folder).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(tr(f"Directory does not exist: {root}", f"目录不存在: {root}"))
    if not root.is_dir():
        raise NotADirectoryError(tr(f"Path is not a directory: {root}", f"路径不是目录: {root}"))

    iterator = root.rglob("*") if recursive else root.iterdir()
    files = [
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    files.sort(key=lambda p: os.path.normcase(str(p.relative_to(root))))
    return files


def caption_path_for(image_path: Path) -> Path:
    """Return sidecar .txt path matching image_path."""
    return image_path.with_suffix(".txt")


def _safe_exif_orientation(img: Image.Image) -> int:
    """Return EXIF orientation tag (274), falling back to 1 on malformed metadata."""
    try:
        orient = img.getexif().get(274, 1) if hasattr(img, "getexif") else 1
        return int(orient)
    except Exception:
        return 1


def _prepare_rgb_image(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation and convert alpha/palette/CMYK images to RGB."""
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        return bg
    if img.mode in ("LA",):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def get_image_size(image_path: Path) -> Tuple[int, int]:
    """Read image dimensions without decoding full pixel data."""
    with Image.open(image_path) as img:
        w, h = img.size
        exif_orient = _safe_exif_orientation(img)
        if exif_orient in (5, 6, 7, 8):
            return h, w
        return w, h


def encode_image_for_vlm(
    image_path: Path,
    max_image_side: int = 1024,
    image_format: str = "JPEG",
    jpeg_quality: int = 90,
) -> str:
    """Encode an image into a data URL for OpenAI-compatible Vision APIs.

    The original file on disk is never modified.
    """
    max_side = max(0, int(max_image_side or 0))
    fmt = "PNG" if str(image_format or "JPEG").upper() == "PNG" else "JPEG"

    with Image.open(image_path) as img:
        orig_fmt = (img.format or "").upper()
        width, height = img.size
        exif_orient = _safe_exif_orientation(img)
        needs_resize = max_side > 0 and max(width, height) > max_side

        if (
            not needs_resize
            and orig_fmt in ("PNG", "JPEG")
            and exif_orient in (None, 1)
            and orig_fmt == fmt
        ):
            mime = "image/png" if orig_fmt == "PNG" else "image/jpeg"
            raw = image_path.read_bytes()
            return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

        rgb = _prepare_rgb_image(img)
        if needs_resize:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        if fmt == "PNG":
            rgb.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            rgb.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
            mime = "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def make_thumbnail_bytes(image_path: Path, max_side: int = 420) -> Tuple[bytes, str]:
    """Generate a lightweight JPEG thumbnail in memory for gallery previews.

    Uses JPEG draft-mode downsampling and BILINEAR resampling for fast cold loads
    while leaving VLM encoding quality untouched.
    """
    with Image.open(image_path) as img:
        if (img.format or "").upper() == "JPEG":
            try:
                img.draft("RGB", (max_side, max_side))
            except Exception:
                pass
        rgb = _prepare_rgb_image(img)
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=82)
        return buf.getvalue(), "image/jpeg"
