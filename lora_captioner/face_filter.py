"""Optional face screening plugin backed by InsightFace / ArcFace.

This module keeps zero heavy top-level imports so the core package stays lightweight.
Install optional dependencies when enabling face screening:
    pip install -e ".[face]"
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps

from .i18n import tr

Image.MAX_IMAGE_PIXELS = None

DEFAULT_FACE_MODEL = "buffalo_l"
REQUIRED_MODULES = ("numpy", "onnxruntime", "insightface")
INSTALL_SPECS = {
    "numpy": "numpy>=1.24.0",
    "onnxruntime": "onnxruntime>=1.16.0",
    "insightface": "insightface>=0.7.3",
}
INSTALL_HINT = 'pip install -e ".[face]"'


@dataclass
class FaceFilterOptions:
    drop_no_face: bool = True
    drop_multi_face: bool = True
    min_similarity: float = 0.0  # 0 = disabled; typical 0.28 - 0.45 for ArcFace
    min_face_area_pct: float = 0.0  # 0 = disabled; e.g., 1.5 (%)
    min_det_score: float = 0.50
    max_abs_yaw: float = 0.0  # 0 = disabled; e.g., 65 (deg)


@dataclass
class FaceResult:
    face_count: int = 0
    significant_face_count: int = 0
    face_area_ratio: float = 0.0  # 0..1
    det_score: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    est_framing: str = ""
    est_angle: str = ""
    embedding: Optional[List[float]] = None
    error: str = ""


_PROVIDERS_CACHE: Optional[List[str]] = None


def invalidate_face_probe_cache() -> None:
    """Clear cached onnxruntime execution provider list."""
    global _PROVIDERS_CACHE
    _PROVIDERS_CACHE = None


def probe_face_backend(model_name: str = DEFAULT_FACE_MODEL) -> Dict[str, Any]:
    """Detect optional face-screening dependencies without raising errors."""
    global _PROVIDERS_CACHE
    missing: List[str] = []
    for mod in REQUIRED_MODULES:
        try:
            spec = importlib.util.find_spec(mod)
        except Exception:
            spec = None
        if spec is None:
            missing.append(mod)

    available = len(missing) == 0
    providers: List[str] = []
    if available:
        if _PROVIDERS_CACHE is None:
            try:
                import onnxruntime as ort  # type: ignore

                _PROVIDERS_CACHE = list(ort.get_available_providers())
            except Exception:
                _PROVIDERS_CACHE = []
        providers = list(_PROVIDERS_CACHE)
    install_packages = [INSTALL_SPECS.get(m, m) for m in missing]
    return {
        "available": available,
        "missing": missing,
        "install_packages": install_packages,
        "providers": providers,
        "model_name": model_name or DEFAULT_FACE_MODEL,
        "install_hint": INSTALL_HINT,
        "python_executable": sys.executable,
        "message": (
            ""
            if available
            else tr(
                f"Optional face plugin not installed (missing: {', '.join(missing)}). Click Install below or run: {INSTALL_HINT}",
                f"尚未安装可选扫脸插件（缺少: {', '.join(missing)}）。可点击下方「一键安装」，或手动执行: {INSTALL_HINT}",
            )
        ),
    }


def install_missing_face_packages(
    missing: Optional[Sequence[str]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Install only missing optional face-plugin packages into the current Python interpreter.

    Avoids upgrading already-installed numpy/onnxruntime-gpu wheels.
    Returns (ok, output_tail, refreshed_backend_status).
    """
    status = probe_face_backend()
    pkgs_missing = list(missing) if missing is not None else list(status["missing"])
    # Restrict strictly to allow-listed module names
    safe_missing = [m for m in pkgs_missing if m in INSTALL_SPECS]
    if not safe_missing:
        importlib.invalidate_caches()
        return True, "", probe_face_backend()

    specs = [INSTALL_SPECS[m] for m in safe_missing]
    cmd = [sys.executable, "-m", "pip", "install", "--no-input", *specs]
    if log_cb:
        log_cb("Running: " + " ".join(cmd))

    lines: List[str] = []
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            if line:
                lines.append(line)
                if log_cb:
                    log_cb(line)
        rc = proc.wait()
    except Exception as exc:
        err_msg = str(exc)
        return False, err_msg, probe_face_backend()

    importlib.invalidate_caches()
    invalidate_face_probe_cache()
    refreshed = probe_face_backend()
    tail = "\n".join(lines[-20:])
    if rc == 0 and refreshed["available"]:
        return True, tail, refreshed
    return False, tail or f"pip exited with code {rc}", refreshed


def estimate_framing_and_angle(
    area_ratio: float,
    yaw: float,
    pitch: float,
) -> Tuple[str, str]:
    """Heuristically map face bbox area ratio and head pose angles to framing & angle tags."""
    if area_ratio <= 0:
        return "", ""

    if area_ratio >= 0.22:
        framing = "extreme_close_up"
    elif area_ratio >= 0.08:
        framing = "close_up"
    elif area_ratio >= 0.025:
        framing = "medium"
    else:
        framing = "full_body"

    abs_yaw = abs(float(yaw))
    if abs_yaw >= 55.0:
        angle = "side"
    elif abs_yaw >= 20.0:
        angle = "three_quarter"
    elif float(pitch) <= -18.0:
        angle = "low_angle"
    elif float(pitch) >= 18.0:
        angle = "top_down"
    else:
        angle = "front"

    return framing, angle


def normalize_embedding(vec: Sequence[float]) -> Optional[List[float]]:
    if not vec:
        return None
    norm_sq = sum(float(x) * float(x) for x in vec)
    if norm_sq <= 1e-12:
        return None
    inv = 1.0 / math.sqrt(norm_sq)
    return [float(x) * inv for x in vec]


def cosine_similarity(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(dot / (na * nb))


def compute_centroid_embedding(embeddings: Sequence[Sequence[float]]) -> Optional[List[float]]:
    """Return L2-normalized centroid vector across reference embeddings."""
    valid = [e for e in embeddings if e]
    if not valid:
        return None
    dim = len(valid[0])
    same_dim = [e for e in valid if len(e) == dim]
    if not same_dim:
        return None
    acc = [0.0] * dim
    for e in same_dim:
        for i, val in enumerate(e):
            acc[i] += float(val)
    return normalize_embedding(acc)


def _load_rgb_array_for_face(path: Path, max_side: int = 1280) -> Tuple[Any, int, int]:
    """Read image via Pillow (Unicode-safe on Windows) and convert to BGR numpy array."""
    import numpy as np  # type: ignore

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            if im.mode == "P":
                im = im.convert("RGBA")
            bg.paste(im, mask=im.split()[-1] if "A" in im.mode else None)
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        if max_side > 0 and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        w, h = im.size
        rgb = np.asarray(im, dtype=np.uint8)
        bgr = rgb[:, :, ::-1].copy()
        return bgr, w, h


def _parse_insightface_faces(
    faces: Sequence[Any],
    img_w: int,
    img_h: int,
    min_det_score: float = 0.50,
    significant_ratio_to_primary: float = 0.20,
) -> FaceResult:
    """Convert raw InsightFace detections into a clean FaceResult."""
    img_area = float(max(1, img_w * img_h))
    scored: List[Tuple[float, float, float, float, float, float, Any]] = []
    for f in faces:
        det = float(getattr(f, "det_score", 0.0) or 0.0)
        if det < min_det_score:
            continue
        bbox = getattr(f, "bbox", None)
        if bbox is None or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        area = bw * bh
        if area <= 0.0:
            continue
        area_ratio = min(1.0, area / img_area)
        pose = getattr(f, "pose", None)
        pitch = float(pose[0]) if pose is not None and len(pose) >= 1 else 0.0
        yaw = float(pose[1]) if pose is not None and len(pose) >= 2 else 0.0
        scored.append((area * det, area_ratio, det, yaw, pitch, area, f))

    if not scored:
        return FaceResult(face_count=0, significant_face_count=0)

    scored.sort(key=lambda t: t[0], reverse=True)
    _, p_area_ratio, p_det, p_yaw, p_pitch, p_area, p_face = scored[0]
    sig_count = sum(1 for item in scored if item[5] >= p_area * significant_ratio_to_primary)

    raw_emb = getattr(p_face, "normed_embedding", None)
    if raw_emb is None:
        raw_emb = getattr(p_face, "embedding", None)
    emb = normalize_embedding([float(v) for v in raw_emb]) if raw_emb is not None else None
    framing, angle = estimate_framing_and_angle(p_area_ratio, p_yaw, p_pitch)
    return FaceResult(
        face_count=len(scored),
        significant_face_count=sig_count,
        face_area_ratio=round(p_area_ratio, 4),
        det_score=round(p_det, 3),
        yaw=round(p_yaw, 1),
        pitch=round(p_pitch, 1),
        est_framing=framing,
        est_angle=angle,
        embedding=emb,
    )


class FaceAnalyzer:
    """Lazy-loading InsightFace wrapper suitable for a background worker thread."""

    def __init__(self, model_name: str = DEFAULT_FACE_MODEL, det_size: int = 640) -> None:
        status = probe_face_backend(model_name)
        if not status["available"]:
            raise RuntimeError(status["message"])
        self.model_name = status["model_name"]
        self.det_size = max(320, int(det_size))
        self._app: Any = None
        self._providers = self._choose_providers(status["providers"])

    @staticmethod
    def _choose_providers(available: Sequence[str]) -> List[str]:
        preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        chosen = [p for p in preferred if p in available]
        return chosen or ["CPUExecutionProvider"]

    def _ensure_loaded(self) -> Any:
        if self._app is not None:
            return self._app
        from insightface.app import FaceAnalysis  # type: ignore

        app = FaceAnalysis(name=self.model_name, providers=self._providers)
        ctx_id = 0 if "CUDAExecutionProvider" in self._providers else -1
        app.prepare(ctx_id=ctx_id, det_size=(self.det_size, self.det_size))
        self._app = app
        return app

    def analyze_image(self, path: Path, min_det_score: float = 0.50) -> FaceResult:
        app = self._ensure_loaded()
        bgr, w, h = _load_rgb_array_for_face(path, max_side=1280)
        faces = app.get(bgr)
        return _parse_insightface_faces(faces, img_w=w, img_h=h, min_det_score=min_det_score)


def run_face_scan(
    root: Path,
    rel_paths: Sequence[str],
    min_det_score: float = 0.50,
    model_name: str = DEFAULT_FACE_MODEL,
    analyzer: Optional[Any] = None,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int, str, str], None]] = None,
) -> Tuple[Dict[str, FaceResult], bool]:
    """Analyze faces across rel_paths inside root.

    An optional custom `analyzer` (exposing `.analyze_image(path, min_det_score)`) can be injected for testing.
    """
    eng = analyzer if analyzer is not None else FaceAnalyzer(model_name=model_name)
    results: Dict[str, FaceResult] = {}
    total = len(rel_paths)

    for idx, rel in enumerate(rel_paths, 1):
        if cancel_event and cancel_event.is_set():
            return results, True
        img_path = root / rel
        try:
            res = eng.analyze_image(img_path, min_det_score=min_det_score)
            results[rel] = res
            if progress_cb:
                progress_cb(idx, total, rel, "done")
        except Exception as exc:
            results[rel] = FaceResult(error=str(exc))
            if progress_cb:
                progress_cb(idx, total, rel, "failed")
    return results, False
