"""Dataset curation engine: sharpness metrics, resumable VLM QC, bucketing, triage, and export.

Uses only Python stdlib + Pillow (optional numpy fast-path for Laplacian variance).
Source images on disk are strictly read-only and never modified.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps

from .config import AppConfig, PROJECT_ROOT
from .i18n import tr
from .image_utils import encode_image_for_vlm, resolve_safe_path, scan_images
from .text_utils import clean_caption
from .vlm_client import call_vision_raw

REPORTS_DIR = PROJECT_ROOT / "datasets" / "reports"
REVIEW_DIR = PROJECT_ROOT / "datasets" / "review"
FINAL_DIR = PROJECT_ROOT / "datasets" / "final"

# Serializes in-process CSV/meta/decisions reads vs atomic replaces on Windows.
_CSV_IO_LOCK = threading.RLock()


def _atomic_replace(tmp: Path, dst: Path, retries: int = 10, base_delay: float = 0.05) -> None:
    """Replace dst with tmp, retrying transient Windows sharing/AV PermissionErrors."""
    for attempt in range(retries):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if attempt >= retries - 1:
                raise
            time.sleep(base_delay * (attempt + 1))


def _temp_sibling(dst: Path) -> Path:
    return dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")

BUCKETS: List[Tuple[str, str]] = [
    ("train_candidates", "Train Candidates (clean, uncropped, sharp, matches target)"),
    ("watermark_review", "Watermark Review (otherwise clean; inspect for cleanup/crop)"),
    ("needs_review", "Needs Review (clean & matches target; low sharpness/crop/blur)"),
    ("target_mismatch", "Target Mismatch (clean; reusable for other topics)"),
    ("rejected", "Rejected (hard defects or mismatch with defects)"),
]
BUCKET_LABELS: Dict[str, str] = {k: v for k, v in BUCKETS}
BUCKET_LABELS["unchecked"] = "Unchecked"
BUCKET_LABELS["skipped"] = "Skipped / Failed"
VALID_BUCKET_OVERRIDES = {k for k, _ in BUCKETS}

FRAMING_VALUES = ["extreme_close_up", "close_up", "medium", "full_body"]
ANGLE_VALUES = ["front", "three_quarter", "side", "back", "top_down", "low_angle"]

CSV_FIELDNAMES = [
    "file",
    "w",
    "h",
    "sharpness",
    "skip",
    "action_clear",
    "target_match",
    "target_score",
    "match_reason",
    "occluded_or_cropped",
    "blur_or_artifact",
    "has_watermark_or_text",
    "framing",
    "angle",
    "note",
    "caption",
    "bucket_override",
]

CURATION_PRESETS: List[Dict[str, str]] = [
    {
        "id": "action_pose",
        "name": "Action / Pose Clarity",
        "description": "For action/pose LoRAs: checks action visibility, occlusion, framing, and angle diversity.",
        "prompt": (
            "Inspect this image as a candidate for training a LoRA on a specific action/pose. "
            "Judge strictly: whether the target action/pose is clearly visible (`target_match` and `action_clear`), "
            "rate suitability from 1 to 5 in `target_score`, explain briefly in `match_reason`, "
            "and check occlusion/cropping, motion blur or JPEG artifacts, and watermarks/text (state watermark location & size in `note`)."
        ),
    },
    {
        "id": "character_portrait",
        "name": "Character / Subject",
        "description": "For character LoRAs: checks face/subject clarity, natural lighting, and minimal occlusion.",
        "prompt": (
            "Inspect this image as a candidate for training a character/subject LoRA. "
            "Judge whether the subject identity/appearance is clearly visible and unobstructed (`target_match` and `action_clear`), "
            "rate suitability 1 to 5 in `target_score`, explain briefly in `match_reason`, "
            "and check cropping, blur/compression artifacts, and watermarks/text (state watermark location & size in `note`)."
        ),
    },
    {
        "id": "style_aesthetic",
        "name": "Style / Lighting / Framing",
        "description": "For style or lighting LoRAs: checks visual style consistency, color/lighting, and composition quality.",
        "prompt": (
            "Inspect this image as a candidate for training a style, lighting, or composition LoRA. "
            "Judge whether its visual style, lighting, and framing match the target criteria (`target_match` and `action_clear`), "
            "rate suitability 1 to 5 in `target_score`, explain briefly in `match_reason`, "
            "and check severe cropping, blur/artifacts, and watermarks/text (state watermark location & size in `note`)."
        ),
    },
    {
        "id": "object_product",
        "name": "Object / Outfit / Prop",
        "description": "For object, outfit, or prop LoRAs: checks item detail, texture, and completeness.",
        "prompt": (
            "Inspect this image as a candidate for training an object, outfit, or prop LoRA. "
            "Judge whether the target item is clearly visible with intact shape and texture (`target_match` and `action_clear`), "
            "rate suitability 1 to 5 in `target_score`, explain briefly in `match_reason`, "
            "and check cropping/occlusion, blur/artifacts, and watermarks/text (state watermark location & size in `note`)."
        ),
    },
    {
        "id": "custom",
        "name": "Custom Target Criteria",
        "description": "Evaluates target_match and target_score freely based on your extra criteria prompt.",
        "prompt": (
            "Inspect this image objectively as a candidate LoRA training sample according to the additional criteria below. "
            "Set `target_match` and `action_clear` to whether it matches the stated goal, rate suitability 1 to 5 in `target_score`, "
            "summarize why in `match_reason`, and check occlusion/cropping, blur/artifacts, and watermarks/text (state watermark location & size in `note`)."
        ),
    },
]
CURATION_PRESET_MAP: Dict[str, Dict[str, str]] = {p["id"]: p for p in CURATION_PRESETS}

CURATION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action_clear": {"type": "boolean"},
        "target_match": {"type": "boolean"},
        "target_score": {"type": "integer", "minimum": 1, "maximum": 5},
        "match_reason": {"type": "string"},
        "occluded_or_cropped": {"type": "boolean"},
        "blur_or_artifact": {"type": "boolean"},
        "has_watermark_or_text": {"type": "boolean"},
        "framing": {"type": "string", "enum": FRAMING_VALUES},
        "angle": {"type": "string", "enum": ANGLE_VALUES},
        "note": {"type": "string"},
        "caption": {"type": "string"},
    },
    "required": [
        "action_clear",
        "target_match",
        "target_score",
        "match_reason",
        "occluded_or_cropped",
        "blur_or_artifact",
        "has_watermark_or_text",
        "framing",
        "angle",
        "note",
        "caption",
    ],
    "additionalProperties": False,
}

DEFAULT_CURATION_PROMPT = (
    CURATION_PRESET_MAP["action_pose"]["prompt"]
    + " Keep 'note' and 'match_reason' concise (under 20 words each). "
    "In 'caption', concisely and objectively describe shot framing, camera angle, "
    "subject appearance, clothing, lighting, and background in 1-2 short sentences (under 60 words)."
)


def build_curation_prompt(preset_id: str = "action_pose", extra_prompt: str = "") -> str:
    preset = CURATION_PRESET_MAP.get(preset_id) or CURATION_PRESET_MAP["action_pose"]
    base = (
        preset["prompt"]
        + " Keep 'note' and 'match_reason' concise (under 20 words each). "
        "In 'caption', concisely and objectively describe shot framing, camera angle, "
        "subject appearance, clothing, lighting, and background in 1-2 short sentences (under 60 words)."
    )
    extra = (extra_prompt or "").strip()
    if extra:
        return f"{base}\n\nAdditional target criteria:\n{extra}"
    return base

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"true", "1", "yes", "y"}


def parse_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def folder_slug(folder: Path) -> str:
    resolved = str(folder.expanduser().resolve())
    tail = re.sub(r"[^A-Za-z0-9_-]+", "_", folder.name).strip("_") or "dataset"
    digest = hashlib.sha256(resolved.encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{tail}_{digest}"


def safe_folder_label(folder: Path) -> str:
    """Return a readable filename-safe folder label that preserves Unicode/CJK names."""
    label = re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", folder.name).strip("._ ")
    return label or "dataset"


def _numbered_curation_reports(label: str, reports_dir: Path) -> List[Tuple[int, Path]]:
    if not reports_dir.exists() or not reports_dir.is_dir():
        return []
    pat = re.compile(rf"^curation_report_{re.escape(label)}_(\d+)\.csv$", re.IGNORECASE)
    found: List[Tuple[int, Path]] = []
    for p in reports_dir.iterdir():
        if not p.is_file():
            continue
        m = pat.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda pair: pair[0])
    return found


def next_curation_csv_path(folder: Path, reports_dir: Optional[Path] = None) -> Path:
    """Return the next auto-incremented curation report path: curation_report_<name>_<N>.csv."""
    base_dir = reports_dir if reports_dir is not None else REPORTS_DIR
    label = safe_folder_label(folder)
    existing = _numbered_curation_reports(label, base_dir)
    next_idx = (existing[-1][0] + 1) if existing else 1
    return base_dir / f"curation_report_{label}_{next_idx}.csv"


def default_curation_paths(folder: Path, reports_dir: Optional[Path] = None) -> Tuple[Path, Path]:
    base_dir = reports_dir if reports_dir is not None else REPORTS_DIR
    label = safe_folder_label(folder)
    existing = _numbered_curation_reports(label, base_dir)
    if existing:
        csv_p = existing[-1][1]
        return (csv_p, selection_path_for_csv(csv_p, legacy_folder=folder))

    # Backward compat: reuse an existing legacy hash-named report if present.
    legacy_csv = base_dir / f"curation_{folder_slug(folder)}.csv"
    if legacy_csv.exists():
        return (legacy_csv, selection_path_for_csv(legacy_csv, legacy_folder=folder))

    csv_p = base_dir / f"curation_report_{label}_1.csv"
    return (csv_p, selection_path_for_csv(csv_p, legacy_folder=folder))


def selection_path_for_csv(csv_path: Path, legacy_folder: Optional[Path] = None) -> Path:
    """Bind selection JSON directly to its CSV report so multiple themes never collide."""
    csv_p = Path(csv_path).expanduser().resolve()
    bound = csv_p.with_name(f"{csv_p.stem}.selection.json")
    if bound.exists():
        return bound
    # Backward compat: reuse old per-folder selection_<slug>.json only if matching default CSV.
    if legacy_folder is not None:
        slug = folder_slug(legacy_folder)
        if csv_p.name == f"curation_{slug}.csv":
            legacy = REPORTS_DIR / f"selection_{slug}.json"
            if legacy.exists():
                return legacy
    return bound


def meta_path_for_csv(csv_path: Path) -> Path:
    """Bind curation metadata (preset/extra prompt/thresholds) to its CSV report."""
    csv_p = Path(csv_path).expanduser().resolve()
    return csv_p.with_name(f"{csv_p.stem}.meta.json")


def load_curation_meta(csv_path: Path) -> Dict[str, Any]:
    """Load saved run parameters bound to a CSV report, or {} if unavailable."""
    meta_p = meta_path_for_csv(csv_path)
    if not meta_p.exists():
        return {}
    try:
        raw = json.loads(meta_p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def save_curation_meta_atomic(csv_path: Path, meta: Dict[str, Any]) -> Path:
    """Atomically write run parameters alongside a CSV report."""
    meta_p = meta_path_for_csv(csv_path)
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_sibling(meta_p)
    try:
        with _CSV_IO_LOCK:
            with tmp.open("w", encoding="utf-8", newline="\n") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            _atomic_replace(tmp, meta_p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return meta_p


def compute_image_metrics(image_path: Path, norm_max_side: int = 1024) -> Tuple[int, int, float]:
    """Compute EXIF-aware (width, height, center-60% ROI Laplacian variance)."""
    with Image.open(image_path) as img:
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass
        w, h = img.size
        if max(w, h) <= 0:
            return 0, 0, 0.0

        norm_side = max(64, int(norm_max_side or 1024))
        scale = norm_side / max(w, h)
        if scale != 1.0:
            nw = max(3, int(round(w * scale)))
            nh = max(3, int(round(h * scale)))
            resample = Image.Resampling.BOX if scale < 1.0 else Image.Resampling.BICUBIC
            img = img.resize((nw, nh), resample)
        else:
            nw, nh = w, h

        gray = img.convert("L")
        y0, y1 = int(nh * 0.2), int(nh * 0.8)
        x0, x1 = int(nw * 0.2), int(nw * 0.8)
        roi = gray.crop((x0, y0, max(x0 + 3, x1), max(y0 + 3, y1)))
        sharpness = _laplacian_variance(roi)
        return w, h, round(sharpness, 2)


def _laplacian_variance(gray_roi: Image.Image) -> float:
    """Compute exact 3x3 4-neighbor Laplacian variance (matching cv2.Laplacian ksize=1)."""
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(gray_roi, dtype=np.float64)
        if arr.shape[0] < 3 or arr.shape[1] < 3:
            return 0.0
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        return float(lap.var())
    except ImportError:
        pass

    rw, rh = gray_roi.size
    if rw < 3 or rh < 3:
        return 0.0
    data = memoryview(gray_roi.tobytes())
    total = 0.0
    total_sq = 0.0
    count = (rh - 2) * (rw - 2)
    for y in range(1, rh - 1):
        row = y * rw
        up = row - rw
        dn = row + rw
        for x in range(1, rw - 1):
            val = data[up + x] + data[dn + x] + data[row + x - 1] + data[row + x + 1] - 4 * data[row + x]
            total += val
            total_sq += val * val
    mean = total / count
    var = (total_sq / count) - (mean * mean)
    return max(0.0, var)


def normalize_bucket_override(value: Any) -> str:
    raw = str(value or "").strip().lower()
    return raw if raw in VALID_BUCKET_OVERRIDES else ""


def classify_row_auto(row: Dict[str, Any], sharp_threshold: float = 25.0) -> str:
    """Orthogonal bucket decision tree using structured fields only (no regex on free-text note)."""
    skip = str(row.get("skip") or "").strip()
    if skip:
        return "skipped"
    wm = parse_bool(row.get("has_watermark_or_text"))
    occ = parse_bool(row.get("occluded_or_cropped"))
    blur = parse_bool(row.get("blur_or_artifact"))
    sharp = parse_float(row.get("sharpness"), 0.0)

    raw_tm = row.get("target_match")
    raw_ac = row.get("action_clear")
    has_match_field = "target_match" in row and raw_tm is not None and str(raw_tm).strip() != ""
    has_action_field = "action_clear" in row and raw_ac is not None and str(raw_ac).strip() != ""
    if has_match_field:
        matched = parse_bool(raw_tm)
    elif has_action_field:
        matched = parse_bool(raw_ac)
    else:
        matched = True

    if not matched:
        return "target_mismatch" if (not wm and not occ and not blur) else "rejected"
    if wm:
        return "rejected" if (blur or occ) else "watermark_review"
    if blur or occ or sharp < sharp_threshold:
        return "needs_review"
    return "train_candidates"


def classify_row(row: Dict[str, Any], sharp_threshold: float = 25.0) -> str:
    """Return manual bucket override when valid, otherwise apply rule-based classification."""
    override = normalize_bucket_override(row.get("bucket_override"))
    if override:
        return override
    return classify_row_auto(row, sharp_threshold=sharp_threshold)


def _normalize_row_key(key: str) -> str:
    return (key or "").replace("\\", "/").strip().lower()


def load_curation_csv(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load curation CSV indexed by normalized relative path (POSIX, lowercase)."""
    if not csv_path or not csv_path.exists():
        return {}
    rows: Dict[str, Dict[str, Any]] = {}
    with _CSV_IO_LOCK:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                fname = str(r.get("file") or "").strip()
                if not fname:
                    continue
                rows[_normalize_row_key(fname)] = dict(r)
    return rows


def save_curation_csv_atomic(csv_path: Path, rows: Sequence[Dict[str, Any]]) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_sibling(csv_path)
    try:
        with _CSV_IO_LOCK:
            with tmp.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
                writer.writeheader()
                for r in rows:
                    writer.writerow(r)
                f.flush()
                os.fsync(f.fileno())
            _atomic_replace(tmp, csv_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return csv_path


def load_decisions(selection_path: Path) -> Dict[str, str]:
    """Load per-image triage decisions ('train' | 'val' | 'skip')."""
    if not selection_path or not selection_path.exists():
        return {}
    try:
        raw = json.loads(selection_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    decisions: Dict[str, str] = {}
    if isinstance(raw, dict):
        # Support both {rel_path: "train"} and exported {"train": [...], "val": [...], "skip": [...]}
        if any(k in raw for k in ("train", "val", "skip")) and all(
            isinstance(raw.get(k, []), list) for k in ("train", "val", "skip") if k in raw
        ):
            for split in ("train", "val", "skip"):
                for fn in raw.get(split, []):
                    if isinstance(fn, str) and fn.strip():
                        decisions[_normalize_row_key(fn)] = split
        else:
            for k, v in raw.items():
                if isinstance(k, str) and v in ("train", "val", "skip"):
                    decisions[_normalize_row_key(k)] = v
    return decisions


def save_decisions_atomic(selection_path: Path, decisions: Dict[str, str]) -> Path:
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = {k: v for k, v in sorted(decisions.items()) if v in ("train", "val", "skip")}
    tmp = _temp_sibling(selection_path)
    try:
        with _CSV_IO_LOCK:
            with tmp.open("w", encoding="utf-8", newline="\n") as f:
                json.dump(cleaned, f, ensure_ascii=False, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            _atomic_replace(tmp, selection_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return selection_path


def _lookup_by_rel_or_name(mapping: Dict[str, Any], rel: str, name: str) -> Any:
    k_rel = _normalize_row_key(rel)
    if k_rel in mapping:
        return mapping[k_rel]
    k_name = _normalize_row_key(name)
    return mapping.get(k_name)


def build_curation_snapshot(
    root: Path,
    images: Sequence[Path],
    csv_rows: Dict[str, Dict[str, Any]],
    decisions: Dict[str, str],
    sharp_threshold: float = 25.0,
) -> Dict[str, Any]:
    """Build combined item list + bucket/decision/angle/framing/matrix stats for the Web UI."""
    items: List[Dict[str, Any]] = []
    res_counter: Counter[str] = Counter()
    canon_res_counter: Counter[str] = Counter()

    raw_items_meta: List[Tuple[Path, str, Optional[Dict[str, Any]], str]] = []
    for img_path in images:
        rel = img_path.relative_to(root).as_posix()
        row = _lookup_by_rel_or_name(csv_rows, rel, img_path.name)
        decision = _lookup_by_rel_or_name(decisions, rel, img_path.name) or ""
        w = parse_int(row.get("w")) if row else 0
        h = parse_int(row.get("h")) if row else 0
        if w > 0 and h > 0:
            res_counter[f"{w}x{h}"] += 1
            canon_res_counter[f"{min(w, h)}x{max(w, h)}"] += 1
        raw_items_meta.append((img_path, rel, row, decision))

    bucket_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    angle_counts: Counter[str] = Counter()
    framing_counts: Counter[str] = Counter()
    matrix: Dict[str, Dict[str, int]] = {}

    for img_path, rel, row, decision in raw_items_meta:
        if row:
            w = parse_int(row.get("w"))
            h = parse_int(row.get("h"))
            sharp = round(parse_float(row.get("sharpness")), 2)
            skip = str(row.get("skip") or "").strip()
            bucket_override = normalize_bucket_override(row.get("bucket_override"))
            auto_bucket = classify_row_auto(row, sharp_threshold=sharp_threshold)
            bucket = bucket_override or auto_bucket
            checked = True
            action_clear = parse_bool(row.get("action_clear"))
            raw_tm = row.get("target_match")
            has_tm = "target_match" in row and raw_tm is not None and str(raw_tm).strip() != ""
            target_match = parse_bool(raw_tm) if has_tm else action_clear
            target_score = parse_int(row.get("target_score"), 0)
            match_reason = str(row.get("match_reason") or "").strip()
            occluded = parse_bool(row.get("occluded_or_cropped"))
            blur = parse_bool(row.get("blur_or_artifact"))
            has_wm = parse_bool(row.get("has_watermark_or_text"))
            framing = str(row.get("framing") or "").strip()
            angle = str(row.get("angle") or "").strip()
            note = str(row.get("note") or "").strip()
            caption = str(row.get("caption") or "").strip()
        else:
            w = h = 0
            sharp = 0.0
            skip = ""
            bucket_override = ""
            auto_bucket = "unchecked"
            bucket = "unchecked"
            checked = False
            action_clear = target_match = occluded = blur = has_wm = False
            target_score = 0
            match_reason = ""
            framing = angle = note = caption = ""

        res_key = f"{w}x{h}" if w and h else ""
        canon_key = f"{min(w, h)}x{max(w, h)}" if w and h else ""
        bucket_counts[bucket] += 1
        decision_counts[decision or "unset"] += 1
        if framing:
            framing_counts[framing] += 1
        if angle:
            angle_counts[angle] += 1
        if framing and angle:
            matrix.setdefault(framing, {})
            matrix[framing][angle] = matrix[framing].get(angle, 0) + 1

        items.append(
            {
                "rel_path": rel,
                "name": img_path.name,
                "checked": checked,
                "w": w,
                "h": h,
                "res_key": res_key,
                "res_group_count": res_counter[res_key] if res_key else 0,
                "canon_res_count": canon_res_counter[canon_key] if canon_key else 0,
                "sharpness": sharp,
                "skip": skip,
                "bucket": bucket,
                "auto_bucket": auto_bucket,
                "bucket_override": bucket_override,
                "bucket_label": BUCKET_LABELS.get(bucket, bucket),
                "decision": decision,
                "action_clear": action_clear,
                "target_match": target_match,
                "target_score": target_score,
                "match_reason": match_reason,
                "occluded_or_cropped": occluded,
                "blur_or_artifact": blur,
                "has_watermark_or_text": has_wm,
                "framing": framing,
                "angle": angle,
                "note": note,
                "caption": caption,
            }
        )

    return {
        "total": len(items),
        "checked_count": len(items) - bucket_counts["unchecked"],
        "sharp_threshold": sharp_threshold,
        "buckets": [[k, label] for k, label in BUCKETS],
        "presets": CURATION_PRESETS,
        "framing_values": FRAMING_VALUES,
        "angle_values": ANGLE_VALUES,
        "bucket_counts": dict(bucket_counts),
        "decision_counts": dict(decision_counts),
        "angle_counts": dict(angle_counts),
        "framing_counts": dict(framing_counts),
        "matrix": matrix,
        "items": items,
    }


def _parse_json_object(raw_content: str) -> Dict[str, Any]:
    text = (raw_content or "").strip()
    if "<think>" in text.lower() and "</think>" in text.lower():
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    text = _JSON_FENCE_RE.sub("", text).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            parsed = json.loads(text[start : end + 1])
        else:
            raise
    if not isinstance(parsed, dict):
        raise ValueError(tr("VLM JSON output is not an object.", "VLM 返回的 JSON 不是对象。"))
    return parsed


@dataclass
class CurationOptions:
    folder: str
    csv_path: str
    recursive: bool = True
    min_side: int = 512
    max_side: int = 1024
    sharp_threshold: float = 25.0
    disable_reasoning: bool = False
    overwrite: bool = False
    concurrency: int = 1
    max_retries: int = 2
    max_tokens: int = 1024
    preset_id: str = "action_pose"
    extra_prompt: str = ""
    base_csv_path: str = ""
    only_rel_paths: Optional[List[str]] = None


@dataclass
class CurationItemResult:
    rel_path: str
    status: str  # done | skipped_existing | low_res | error | cancelled
    row: Optional[Dict[str, Any]] = None
    error: str = ""
    elapsed_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def inspect_single_image_qc(
    root: Path,
    image_path: Path,
    cfg: AppConfig,
    options: CurationOptions,
    cancel_event: Optional[threading.Event] = None,
) -> CurationItemResult:
    rel = image_path.relative_to(root).as_posix()
    t0 = time.monotonic()

    if cancel_event and cancel_event.is_set():
        return CurationItemResult(rel_path=rel, status="cancelled")

    try:
        w, h, sharp = compute_image_metrics(image_path, norm_max_side=options.max_side)
        if w <= 0 or h <= 0:
            raise ValueError(tr("Could not read image dimensions.", "无法读取图片尺寸。"))
    except Exception as exc:
        row = {"file": rel, "w": 0, "h": 0, "sharpness": 0.0, "skip": f"decode_error: {exc}"}
        return CurationItemResult(rel_path=rel, status="error", row=row, error=str(exc), elapsed_sec=round(time.monotonic() - t0, 2))

    if options.min_side > 0 and min(w, h) < options.min_side:
        row = {"file": rel, "w": w, "h": h, "sharpness": sharp, "skip": "low_res"}
        return CurationItemResult(rel_path=rel, status="low_res", row=row, elapsed_sec=round(time.monotonic() - t0, 2))

    if cancel_event and cancel_event.is_set():
        return CurationItemResult(rel_path=rel, status="cancelled")

    prompt = build_curation_prompt(options.preset_id, options.extra_prompt)

    try:
        data_url = encode_image_for_vlm(
            image_path,
            max_image_side=options.max_side,
            image_format=cfg.image_format,
            jpeg_quality=cfg.jpeg_quality,
        )
    except Exception as exc:
        row = {"file": rel, "w": w, "h": h, "sharpness": sharp, "skip": f"encode_error: {exc}"}
        return CurationItemResult(rel_path=rel, status="error", row=row, error=str(exc), elapsed_sec=round(time.monotonic() - t0, 2))

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "curation_check",
            "strict": True,
            "schema": CURATION_SCHEMA,
        },
    }

    last_err: Optional[Exception] = None
    attempts = max(1, int(options.max_retries))
    for attempt in range(attempts):
        if cancel_event and cancel_event.is_set():
            return CurationItemResult(rel_path=rel, status="cancelled")
        extra_overrides: Dict[str, Any] = {}
        if options.disable_reasoning:
            extra_overrides["reasoning_effort"] = "none"
            extra_overrides["reasoning_budget_tokens"] = 0
        if attempt > 0:
            extra_overrides["frequency_penalty"] = 0.2
        try:
            content, finish_reason = call_vision_raw(
                cfg=cfg,
                data_url=data_url,
                user_prompt=prompt,
                temperature_override=0.0 if attempt == 0 else 0.2,
                max_tokens_override=options.max_tokens if attempt == 0 else max(1536, options.max_tokens + 512),
                response_format=response_format,
                extra_body_overrides=extra_overrides or None,
                retries_override=1,
            )
            if finish_reason == "length":
                last_err = ValueError(
                    tr(
                        f"JSON truncated (finish_reason=length): {content[-120:]!r}",
                        f"JSON 被截断 (finish_reason=length): {content[-120:]!r}",
                    )
                )
                continue
            parsed = _parse_json_object(content)
            action_clear_val = parse_bool(parsed.get("action_clear"))
            tm_raw = parsed.get("target_match")
            target_match_val = action_clear_val if tm_raw is None else parse_bool(tm_raw)
            score_raw = parse_int(parsed.get("target_score"), 0)
            if score_raw:
                score_raw = max(1, min(5, score_raw))
            row = {
                "file": rel,
                "w": w,
                "h": h,
                "sharpness": sharp,
                "skip": "",
                "action_clear": action_clear_val,
                "target_match": target_match_val,
                "target_score": score_raw or "",
                "match_reason": str(parsed.get("match_reason") or "").strip(),
                "occluded_or_cropped": parse_bool(parsed.get("occluded_or_cropped")),
                "blur_or_artifact": parse_bool(parsed.get("blur_or_artifact")),
                "has_watermark_or_text": parse_bool(parsed.get("has_watermark_or_text")),
                "framing": str(parsed.get("framing") or "").strip(),
                "angle": str(parsed.get("angle") or "").strip(),
                "note": str(parsed.get("note") or "").strip(),
                "caption": clean_caption(str(parsed.get("caption") or "")),
            }
            return CurationItemResult(
                rel_path=rel,
                status="done",
                row=row,
                elapsed_sec=round(time.monotonic() - t0, 2),
            )
        except Exception as exc:
            last_err = exc

    err_msg = str(last_err or tr("Unknown error", "未知错误"))
    row = {"file": rel, "w": w, "h": h, "sharpness": sharp, "skip": f"vlm_error: {err_msg}"}
    return CurationItemResult(
        rel_path=rel,
        status="error",
        row=row,
        error=err_msg,
        elapsed_sec=round(time.monotonic() - t0, 2),
    )


CurationProgressCb = Callable[[CurationItemResult, int, int], None]


def run_curation_batch(
    cfg: AppConfig,
    options: CurationOptions,
    progress_cb: Optional[CurationProgressCb] = None,
    cancel_event: Optional[threading.Event] = None,
    images: Optional[Sequence[Path]] = None,
) -> Dict[str, Any]:
    """Run resumable structured VLM QC and persist results incrementally to CSV."""
    t_start = time.monotonic()
    root = Path(options.folder).expanduser().resolve()
    csv_path = Path(options.csv_path).expanduser().resolve()

    existing_rows = load_curation_csv(csv_path)
    target_images = list(images) if images is not None else scan_images(root, recursive=options.recursive)
    if options.only_rel_paths is not None:
        wanted = {_normalize_row_key(p) for p in options.only_rel_paths}
        target_images = [p for p in target_images if _normalize_row_key(p.relative_to(root).as_posix()) in wanted]
    elif options.overwrite:
        # Full overwrite run: clear stale CSV rows up front so the UI resets all items to unchecked immediately.
        existing_rows = {}
        save_curation_csv_atomic(csv_path, [])

    total = len(target_images)
    stats = {"total": total, "done": 0, "skipped": 0, "low_res": 0, "failed": 0, "cancelled": 0}
    lock = threading.Lock()
    completed = 0

    def _record(res: CurationItemResult) -> None:
        nonlocal completed
        with lock:
            if res.status != "cancelled":
                completed += 1
            if res.row is not None:
                rel_key = _normalize_row_key(res.rel_path)
                base_key = _normalize_row_key(Path(res.rel_path).name)
                if base_key != rel_key and base_key in existing_rows:
                    existing_rows.pop(base_key, None)
                existing_rows[rel_key] = res.row
                save_curation_csv_atomic(csv_path, list(existing_rows.values()))
            if res.status == "done":
                stats["done"] += 1
            elif res.status == "skipped_existing":
                stats["skipped"] += 1
            elif res.status == "low_res":
                stats["low_res"] += 1
            elif res.status == "error":
                stats["failed"] += 1
            elif res.status == "cancelled":
                stats["cancelled"] += 1
            cur = completed
        if progress_cb:
            progress_cb(res, cur, total)

    base_rows = load_curation_csv(Path(options.base_csv_path).expanduser().resolve()) if (options.base_csv_path or "").strip() else {}

    to_process: List[Path] = []
    for img_path in target_images:
        rel = img_path.relative_to(root).as_posix()
        prev = _lookup_by_rel_or_name(existing_rows, rel, img_path.name)
        if prev and not options.overwrite:
            skip_val = str(prev.get("skip") or "").strip()
            # Resume: skip already-completed rows and known low_res rows; retry vlm_error rows.
            if not skip_val or skip_val == "low_res":
                _record(CurationItemResult(rel_path=rel, status="skipped_existing"))
                continue
        if base_rows:
            base = _lookup_by_rel_or_name(base_rows, rel, img_path.name)
            if base:
                base_skip = str(base.get("skip") or "").strip()
                base_hard_fail = (
                    base_skip == "low_res"
                    or parse_bool(base.get("blur_or_artifact"))
                    or parse_bool(base.get("occluded_or_cropped"))
                )
                if base_hard_fail:
                    carried = dict(base)
                    carried["file"] = rel
                    carried["target_match"] = False
                    carried["target_score"] = 1
                    carried["match_reason"] = carried.get("match_reason") or "skipped_via_base_qc"
                    _record(CurationItemResult(rel_path=rel, status="low_res" if base_skip == "low_res" else "skipped_existing", row=carried))
                    continue
        to_process.append(img_path)

    workers = max(1, min(16, int(options.concurrency or cfg.concurrency or 1)))
    if workers == 1:
        for img_path in to_process:
            if cancel_event and cancel_event.is_set():
                rel = img_path.relative_to(root).as_posix()
                _record(CurationItemResult(rel_path=rel, status="cancelled"))
                continue
            _record(inspect_single_image_qc(root, img_path, cfg, options, cancel_event))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(inspect_single_image_qc, root, img_path, cfg, options, cancel_event)
                for img_path in to_process
            ]
            try:
                for fut in as_completed(futs):
                    _record(fut.result())
            except Exception:
                if cancel_event is not None:
                    cancel_event.set()
                for fut in futs:
                    fut.cancel()
                raise

    stats["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    stats["csv_path"] = str(csv_path)
    return stats


def _place_file(src: Path, dst: Path, copy_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _is_safe_subdir_name(name: str) -> bool:
    s = (name or "").strip()
    return bool(s) and s not in (".", "..") and "/" not in s and "\\" not in s


def count_files_in_dir(path: Path) -> int:
    if not path.exists() or not path.is_dir():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file() or p.is_symlink())


def validate_overwrite_target(
    target: Path,
    source_root: Optional[Path] = None,
    protected_dirs: Sequence[Path] = (),
) -> None:
    """Block destructive overwrite against filesystem roots, source dirs, or shared base dirs."""
    resolved = target.expanduser().resolve()
    if resolved == resolved.parent:
        raise ValueError(f"Refusing to overwrite filesystem root: {resolved}")
    if source_root is not None:
        src = source_root.expanduser().resolve()
        if resolved == src or resolved in src.parents:
            raise ValueError(f"Refusing to overwrite source directory or its parent: {resolved}")
    for p in protected_dirs:
        prot = p.expanduser().resolve()
        if resolved == prot:
            raise ValueError(f"Refusing to overwrite protected root directory: {resolved}")


def _remove_dir(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_symlink() or path.is_file():
        path.unlink()
        return True
    shutil.rmtree(path)
    return True


def _clear_dir_contents(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    removed = False
    for child in list(path.iterdir()):
        if child.is_symlink() or child.is_file():
            child.unlink()
        else:
            shutil.rmtree(child)
        removed = True
    return removed


def find_existing_export_targets(dirs: Sequence[Path]) -> List[Dict[str, Any]]:
    conflicts: List[Dict[str, Any]] = []
    for d in dirs:
        if not d.exists() or not d.is_dir():
            continue
        if not any(d.iterdir()):
            continue
        conflicts.append(
            {
                "path": str(d),
                "name": d.name,
                "file_count": count_files_in_dir(d),
            }
        )
    return conflicts


def all_known_bucket_names() -> List[str]:
    return [k for k, _ in BUCKETS] + ["unchecked", "skipped"]


def inspect_selection_export_conflicts(dataset_out: Path) -> List[Dict[str, Any]]:
    out_root = dataset_out.expanduser().resolve()
    return find_existing_export_targets([out_root / "train", out_root / "val"])


def inspect_buckets_export_conflicts(
    out_dir: Path,
    only_buckets: Optional[Sequence[str]] = None,
    clean_all: bool = False,
) -> List[Dict[str, Any]]:
    target_root = out_dir.expanduser().resolve()
    if clean_all:
        return find_existing_export_targets([target_root])
    names = list(only_buckets) if only_buckets else all_known_bucket_names()
    dirs = [target_root / n for n in names if _is_safe_subdir_name(n)]
    return find_existing_export_targets(dirs)


def _collect_existing_stems(target_dir: Path) -> set[str]:
    if not target_dir.exists():
        return set()
    stems: set[str] = set()
    for entry in target_dir.iterdir():
        if entry.is_file():
            stems.add(entry.with_suffix("").name.lower())
    return stems


def _resolve_non_colliding_path(target_dir: Path, filename: str, used_stems: set[str]) -> Path:
    """Return a path inside target_dir avoiding existing files and sidecar .txt stems."""
    candidate = target_dir / filename
    stem_key = candidate.with_suffix("").name.lower()
    if not candidate.exists() and stem_key not in used_stems:
        used_stems.add(stem_key)
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    n = 2
    while True:
        alt = target_dir / f"{stem}_{n}{suffix}"
        alt_key = alt.with_suffix("").name.lower()
        if not alt.exists() and alt_key not in used_stems:
            used_stems.add(alt_key)
            return alt
        n += 1


def export_selection(
    root: Path,
    images: Sequence[Path],
    csv_rows: Dict[str, Dict[str, Any]],
    decisions: Dict[str, str],
    dataset_out: Path,
    copy_mode: str = "copy",
    write_captions: bool = True,
    overwrite: bool = False,
    append: bool = False,
    protected_dirs: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Export triaged train/val images (collision-safe for recursive folders) with optional .txt captions."""
    out_root = dataset_out.expanduser().resolve()
    cleared: List[str] = []
    if overwrite and not append:
        validate_overwrite_target(out_root, source_root=root, protected_dirs=protected_dirs)
        for split in ("train", "val"):
            sub = out_root / split
            if _remove_dir(sub):
                cleared.append(str(sub))

    mode = "hardlink" if copy_mode == "hardlink" else "copy"
    exported: Dict[str, int] = {"train": 0, "val": 0}
    used_names: Dict[str, set[str]] = {"train": set(), "val": set()}
    used_stems: Dict[str, set[str]] = {
        "train": _collect_existing_stems(out_root / "train") if append else set(),
        "val": _collect_existing_stems(out_root / "val") if append else set(),
    }

    for img_path in images:
        rel = img_path.relative_to(root).as_posix()
        split = _lookup_by_rel_or_name(decisions, rel, img_path.name)
        if split not in ("train", "val"):
            continue
        target_dir = out_root / split
        safe_src = resolve_safe_path(root, rel)

        out_name = safe_src.name
        if out_name.lower() in used_names[split]:
            out_name = re.sub(r"[\\/]+", "__", rel)
        used_names[split].add(out_name.lower())

        dst_img = (
            _resolve_non_colliding_path(target_dir, out_name, used_stems[split])
            if append
            else target_dir / out_name
        )
        _place_file(safe_src, dst_img, mode)
        exported[split] += 1

        if write_captions:
            row = _lookup_by_rel_or_name(csv_rows, rel, img_path.name)
            cap = str((row or {}).get("caption") or "").strip()
            if cap:
                dst_txt = dst_img.with_suffix(".txt")
                dst_txt.write_text(cap + "\n", encoding="utf-8", newline="\n")

    return {
        "output_dir": str(out_root),
        "train_dir": str(out_root / "train"),
        "val_dir": str(out_root / "val"),
        "train_count": exported["train"],
        "val_count": exported["val"],
        "copy_mode": mode,
        "write_captions": write_captions,
        "append": bool(append),
        "cleared_dirs": cleared,
    }


def export_buckets(
    root: Path,
    images: Sequence[Path],
    csv_rows: Dict[str, Dict[str, Any]],
    out_dir: Path,
    sharp_threshold: float = 25.0,
    copy_mode: str = "copy",
    only_buckets: Optional[Sequence[str]] = None,
    overwrite: bool = False,
    clean_all: bool = False,
    append: bool = False,
    protected_dirs: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Copy or hardlink images into per-bucket subdirectories (source images remain untouched)."""
    target_root = out_dir.expanduser().resolve()
    allowed = [b for b in only_buckets if _is_safe_subdir_name(b)] if only_buckets else None
    allowed_set = set(allowed) if allowed is not None else None
    cleared: List[str] = []
    if overwrite and not append:
        validate_overwrite_target(target_root, source_root=root, protected_dirs=protected_dirs)
        if clean_all:
            if _clear_dir_contents(target_root):
                cleared.append(str(target_root))
        else:
            to_clear = allowed if allowed is not None else all_known_bucket_names()
            for name in to_clear:
                sub = target_root / name
                if _remove_dir(sub):
                    cleared.append(str(sub))

    mode = "hardlink" if copy_mode == "hardlink" else "copy"
    bucket_counts: Counter[str] = Counter()
    used_names: Dict[str, set[str]] = {}
    used_stems: Dict[str, set[str]] = {}

    for img_path in images:
        rel = img_path.relative_to(root).as_posix()
        row = _lookup_by_rel_or_name(csv_rows, rel, img_path.name)
        bucket = classify_row(row, sharp_threshold=sharp_threshold) if row else "unchecked"
        if allowed_set is not None and bucket not in allowed_set:
            continue

        safe_src = resolve_safe_path(root, rel)
        seen = used_names.setdefault(bucket, set())
        out_name = safe_src.name
        if out_name.lower() in seen:
            out_name = re.sub(r"[\\/]+", "__", rel)
        seen.add(out_name.lower())

        bucket_dir = target_root / bucket
        if append:
            stems = used_stems.get(bucket)
            if stems is None:
                stems = _collect_existing_stems(bucket_dir)
                used_stems[bucket] = stems
            dst_img = _resolve_non_colliding_path(bucket_dir, out_name, stems)
        else:
            dst_img = bucket_dir / out_name
        _place_file(safe_src, dst_img, mode)
        bucket_counts[bucket] += 1

    return {
        "output_dir": str(target_root),
        "copy_mode": mode,
        "total_exported": sum(bucket_counts.values()),
        "bucket_counts": dict(bucket_counts),
        "append": bool(append),
        "cleared_dirs": cleared,
    }
