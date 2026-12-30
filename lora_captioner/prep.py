"""Dataset preprocessing engine: exact/near deduplication, balanced sampling, and resized export.

Uses only Python stdlib + Pillow.
Source images on disk are strictly read-only and never modified.
"""

from __future__ import annotations

import csv
import hashlib
import os
import shutil
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps

from .face_filter import compute_centroid_embedding, cosine_similarity, probe_face_backend
from .i18n import tr
from .image_utils import resolve_safe_path

Image.MAX_IMAGE_PIXELS = None

EXACT_BUCKET = "dup_exact"
NEAR_BUCKET = "dup_near"


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_dhash(gray: Image.Image) -> int:
    small = gray.resize((9, 8), Image.Resampling.BILINEAR)
    px = small.tobytes()
    bits = 0
    for y in range(8):
        row = y * 9
        for x in range(8):
            bits = (bits << 1) | (1 if px[row + x + 1] > px[row + x] else 0)
    return bits


def compute_sharpness(gray: Image.Image) -> float:
    w, h = gray.size
    if w < 4 or h < 4:
        return 0.0
    scale = min(1.0, 512.0 / max(w, h))
    if scale < 1.0:
        gray = gray.resize((max(4, int(w * scale)), max(4, int(h * scale))), Image.Resampling.BILINEAR)
    px = gray.tobytes()
    gw, gh = gray.size
    x0, x1 = max(1, int(gw * 0.15)), min(gw - 1, int(gw * 0.85))
    y0, y1 = max(1, int(gh * 0.15)), min(gh - 1, int(gh * 0.85))
    vals: List[int] = []
    for y in range(y0, y1, 2):
        row_off = y * gw
        for x in range(x0, x1, 2):
            idx = row_off + x
            lap = 4 * px[idx] - px[idx - 1] - px[idx + 1] - px[idx - gw] - px[idx + gw]
            vals.append(lap)
    if not vals:
        return 0.0
    mean = sum(vals) / len(vals)
    return sum((v - mean) ** 2 for v in vals) / len(vals)


def _apply_exif_orient_num(img: Image.Image, orient: int) -> Image.Image:
    if orient == 2:
        return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if orient == 3:
        return img.transpose(Image.Transpose.ROTATE_180)
    if orient == 4:
        return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if orient == 5:
        return img.transpose(Image.Transpose.TRANSPOSE)
    if orient == 6:
        return img.transpose(Image.Transpose.ROTATE_270)
    if orient == 7:
        return img.transpose(Image.Transpose.TRANSVERSE)
    if orient == 8:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img


def inspect_image_fast(path: Path) -> Dict[str, Any]:
    """Read dimensions, EXIF-corrected orientation, 64-bit dHash, and center-ROI sharpness fast."""
    with Image.open(path) as im:
        exif = im.getexif() if hasattr(im, "getexif") else None
        orient = int(exif.get(274, 1) or 1) if exif else 1
        raw_w, raw_h = im.size
        if orient in (5, 6, 7, 8):
            w, h = raw_h, raw_w
        else:
            w, h = raw_w, raw_h

        # Fast DCT draft decode for large JPEGs keeps memory/CPU low on 50-100MP photos.
        if (im.format or "").upper() == "JPEG":
            im.draft("L", (1024, 1024))
        gray = im.convert("L")
        if orient != 1:
            gray = _apply_exif_orient_num(gray, orient)
        if max(gray.size) > 1024:
            gray.thumbnail((1024, 1024), Image.Resampling.BILINEAR)

        dh = compute_dhash(gray)
        sharp = compute_sharpness(gray)

    orientation = "portrait" if w < h else ("landscape" if w > h else "square")
    return {
        "width": w,
        "height": h,
        "orientation": orientation,
        "dhash": dh,
        "sharpness": round(sharp, 2),
    }


@dataclass
class PrepItem:
    rel_path: str
    group_dir: str
    size_bytes: int
    width: int = 0
    height: int = 0
    orientation: str = "square"
    sharpness: float = 0.0
    sha256: str = ""
    dhash_hex: str = ""
    dhash_int: Optional[int] = None
    cluster_id: str = ""
    dup_kind: str = "unique"  # unique | exact | near
    hamming_to_keep: int = 0
    is_cluster_primary: bool = False
    # Decision status: keep | dup | face_filtered | sampled_out | excluded_dir | manual_skip | error
    status: str = "keep"
    manual_override: str = ""  # "" | "keep" | "skip"
    error: str = ""
    # Optional face-screening metadata (populated only when user runs the face plugin)
    face_scanned: bool = False
    face_count: int = 0
    significant_face_count: int = 0
    face_area_ratio: float = 0.0
    face_det_score: float = 0.0
    face_yaw: float = 0.0
    face_pitch: float = 0.0
    face_est_framing: str = ""
    face_est_angle: str = ""
    face_sim: Optional[float] = None
    face_embedding: Optional[List[float]] = None
    face_flag: str = ""  # "" | ok | no_face | multi_face | low_sim | small_face | high_yaw | error
    face_error: str = ""
    is_face_ref: bool = False

    @property
    def area(self) -> int:
        return self.width * self.height

    def quality_key(self) -> Tuple[int, float, int, str]:
        return (self.area, self.sharpness, self.size_bytes, self.rel_path)

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "name": os.path.basename(self.rel_path),
            "group_dir": self.group_dir,
            "size_bytes": self.size_bytes,
            "width": self.width,
            "height": self.height,
            "orientation": self.orientation,
            "sharpness": self.sharpness,
            "dhash_hex": self.dhash_hex,
            "cluster_id": self.cluster_id,
            "dup_kind": self.dup_kind,
            "hamming_to_keep": self.hamming_to_keep,
            "is_cluster_primary": self.is_cluster_primary,
            "status": self.status,
            "manual_override": self.manual_override,
            "error": self.error,
            "face_scanned": self.face_scanned,
            "face_count": self.face_count,
            "significant_face_count": self.significant_face_count,
            "face_area_ratio": self.face_area_ratio,
            "face_det_score": self.face_det_score,
            "face_yaw": self.face_yaw,
            "face_pitch": self.face_pitch,
            "face_est_framing": self.face_est_framing,
            "face_est_angle": self.face_est_angle,
            "face_sim": self.face_sim,
            "face_flag": self.face_flag,
            "face_error": self.face_error,
            "is_face_ref": self.is_face_ref,
        }


@dataclass
class PrepScanOptions:
    dhash_threshold: int = 6
    exact_only: bool = False


@dataclass
class PrepSampleOptions:
    target_total: int = 0
    default_dir_cap: int = 0
    landscape_ratio_pct: float = 0.0
    drop_blur_pct: float = 0.0
    strategy: str = "fps"  # fps | sharpness
    excluded_dirs: List[str] = field(default_factory=list)
    dir_quotas: Dict[str, int] = field(default_factory=dict)
    # Optional face filtering controls (active only for items with face_scanned=True)
    drop_no_face: bool = False
    drop_multi_face: bool = False
    min_face_sim: float = 0.0
    min_face_area_pct: float = 0.0
    max_abs_yaw: float = 0.0


@dataclass
class PrepExportOptions:
    output_dir: str
    mode: str = "resize"  # resize | copy | hardlink
    max_side: int = 1536
    jpeg_quality: int = 95
    naming: str = "group_seq"  # group_seq | preserve
    write_manifest: bool = True
    overwrite: bool = False
    append: bool = False


def _group_dir_for(rel_path: str) -> str:
    parent = os.path.dirname(rel_path.replace("\\", "/"))
    return parent if parent else "."


def analyze_images(
    root: Path,
    image_paths: Sequence[Path],
    options: Optional[PrepScanOptions] = None,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int, str, str], None]] = None,
) -> Tuple[List[PrepItem], bool]:
    """Scan images, detect exact (SHA-256) and near (dHash) duplicate clusters.

    Returns (items, was_cancelled).
    """
    opts = options or PrepScanOptions()
    threshold = max(0, min(20, int(opts.dhash_threshold)))
    total = len(image_paths)

    items: List[PrepItem] = []
    size_groups: Dict[int, List[int]] = defaultdict(list)

    for idx, p in enumerate(image_paths):
        if cancel_event and cancel_event.is_set():
            return [], True
        rel = p.relative_to(root).as_posix()
        try:
            sz = p.stat().st_size
        except OSError as exc:
            items.append(
                PrepItem(
                    rel_path=rel,
                    group_dir=_group_dir_for(rel),
                    size_bytes=0,
                    status="error",
                    error=str(exc),
                )
            )
            continue
        item = PrepItem(rel_path=rel, group_dir=_group_dir_for(rel), size_bytes=sz)
        items.append(item)
        size_groups[sz].append(len(items) - 1)

    # Phase 1: SHA-256 only for colliding sizes (fast exact dedupe)
    for sz, idxs in size_groups.items():
        if cancel_event and cancel_event.is_set():
            return [], True
        if len(idxs) == 1:
            items[idxs[0]].sha256 = f"uniq_{sz}_{idxs[0]}"
            continue
        for i in idxs:
            if cancel_event and cancel_event.is_set():
                return [], True
            p = root / items[i].rel_path
            try:
                items[i].sha256 = compute_sha256(p)
            except OSError as exc:
                items[i].status = "error"
                items[i].error = str(exc)

    # Phase 2: Fast decode dimensions, dHash, sharpness
    for i, item in enumerate(items):
        if cancel_event and cancel_event.is_set():
            return [], True
        if item.error:
            if progress_cb:
                progress_cb(i + 1, total, item.rel_path, "failed")
            continue
        p = root / item.rel_path
        try:
            info = inspect_image_fast(p)
            item.width = info["width"]
            item.height = info["height"]
            item.orientation = info["orientation"]
            item.dhash_int = info["dhash"]
            item.dhash_hex = f"{info['dhash']:016x}"
            item.sharpness = info["sharpness"]
            if progress_cb:
                progress_cb(i + 1, total, item.rel_path, "done")
        except Exception as exc:
            item.status = "error"
            item.error = str(exc)
            if progress_cb:
                progress_cb(i + 1, total, item.rel_path, "failed")

    # Phase 3: Exact + near duplicate clustering via Union-Find
    valid_idxs = [i for i, it in enumerate(items) if not it.error]
    uf = _UnionFind(len(items))

    sha_buckets: Dict[str, List[int]] = defaultdict(list)
    for i in valid_idxs:
        sha_buckets[items[i].sha256].append(i)
    for idxs in sha_buckets.values():
        if len(idxs) > 1:
            first = idxs[0]
            for j in idxs[1:]:
                uf.union(first, j)

    if not opts.exact_only and threshold > 0:
        hashed_idxs = [i for i in valid_idxs if items[i].dhash_int is not None]
        # Simple O(N^2) integer XOR bit_count is very fast in Python 3.11+ for a few thousand images.
        # For > 8000 images, bucket by 16-bit prefix slices (pigeonhole principle isn't exact for d>3,
        # so we still do direct comparison up to reasonable scale with early exact grouping).
        exact_reps: List[int] = []
        seen_dh: Dict[int, int] = {}
        for i in hashed_idxs:
            dh = int(items[i].dhash_int)
            if dh in seen_dh:
                uf.union(seen_dh[dh], i)
            else:
                seen_dh[dh] = i
                exact_reps.append(i)
        n_rep = len(exact_reps)
        hashes = [int(items[i].dhash_int) for i in exact_reps]
        for a in range(n_rep):
            ha = hashes[a]
            ia = exact_reps[a]
            for b in range(a + 1, n_rep):
                if (ha ^ hashes[b]).bit_count() <= threshold:
                    uf.union(ia, exact_reps[b])

    clusters_map: Dict[int, List[int]] = defaultdict(list)
    for i in valid_idxs:
        clusters_map[uf.find(i)].append(i)

    # Sort multi-member clusters deterministically by size desc then primary name
    multi_clusters = [idxs for idxs in clusters_map.values() if len(idxs) > 1]
    multi_clusters.sort(key=lambda idxs: (-len(idxs), items[idxs[0]].rel_path))

    for c_num, idxs in enumerate(multi_clusters, 1):
        cid = f"c{c_num:04d}"
        idxs.sort(key=lambda i: (-items[i].area, -items[i].sharpness, -items[i].size_bytes, items[i].rel_path))
        primary_idx = idxs[0]
        primary = items[primary_idx]
        primary.cluster_id = cid
        primary.is_cluster_primary = True
        primary.dup_kind = "unique"
        primary.hamming_to_keep = 0
        primary.status = "keep"

        for j in idxs[1:]:
            it = items[j]
            it.cluster_id = cid
            it.is_cluster_primary = False
            if it.sha256 == primary.sha256:
                it.dup_kind = "exact"
                it.hamming_to_keep = 0
            else:
                it.dup_kind = "near"
                if it.dhash_int is not None and primary.dhash_int is not None:
                    it.hamming_to_keep = hamming_distance(it.dhash_int, primary.dhash_int)
            it.status = "dup"

    return items, False


def _fps_pick(
    candidates: List[PrepItem],
    count: int,
    already: List[PrepItem],
    strategy: str,
) -> List[PrepItem]:
    if count <= 0 or not candidates:
        return []
    if len(candidates) <= count:
        return list(candidates)

    if strategy == "sharpness":
        ranked = sorted(candidates, key=lambda x: x.quality_key(), reverse=True)
        return ranked[:count]

    remaining = list(candidates)
    chosen: List[PrepItem] = []
    if not already:
        remaining.sort(key=lambda x: (x.sharpness, x.area), reverse=True)
        chosen.append(remaining.pop(0))
    while len(chosen) < count and remaining:
        refs = already + chosen
        best_idx = 0
        best_score = (-1, -1.0, -1)
        for idx, cand in enumerate(remaining):
            if cand.dhash_int is None:
                min_d = 0
            else:
                dists = [
                    hamming_distance(cand.dhash_int, r.dhash_int)
                    for r in refs
                    if r.dhash_int is not None
                ]
                min_d = min(dists) if dists else 64
            score = (min_d, cand.sharpness, cand.area)
            if score > best_score:
                best_score = score
                best_idx = idx
        chosen.append(remaining.pop(best_idx))
    return chosen


def _select_from_group(
    group_items: List[PrepItem],
    quota: int,
    landscape_ratio_pct: float,
    drop_blur_pct: float,
    strategy: str,
) -> Tuple[set[str], set[str]]:
    """Return (selected_rel_paths, dropped_rel_paths) for a single directory group."""
    if not group_items:
        return set(), set()

    pool = list(group_items)
    dropped_blur: set[str] = set()
    blur_pct = max(0.0, min(80.0, float(drop_blur_pct or 0.0)))
    if blur_pct > 0 and len(pool) >= 4:
        drop_n = int(len(pool) * (blur_pct / 100.0))
        if drop_n > 0:
            ranked_low = sorted(pool, key=lambda x: (x.sharpness, x.area))
            for it in ranked_low[:drop_n]:
                dropped_blur.add(it.rel_path)
            pool = [it for it in pool if it.rel_path not in dropped_blur]

    if quota <= 0 or len(pool) <= quota:
        return {it.rel_path for it in pool}, dropped_blur

    l_ratio = max(0.0, min(100.0, float(landscape_ratio_pct or 0.0))) / 100.0
    if l_ratio > 0:
        landscapes = [it for it in pool if it.orientation == "landscape"]
        others = [it for it in pool if it.orientation != "landscape"]
        target_l = min(len(landscapes), round(quota * l_ratio))
        target_o = quota - target_l
        if target_o > len(others):
            target_o = len(others)
            target_l = min(len(landscapes), quota - target_o)
        picked_l = _fps_pick(landscapes, target_l, [], strategy)
        picked_o = _fps_pick(others, target_o, picked_l, strategy)
        picked = picked_l + picked_o
    else:
        picked = _fps_pick(pool, quota, [], strategy)

    selected = {it.rel_path for it in picked}
    dropped = dropped_blur | {it.rel_path for it in pool if it.rel_path not in selected}
    return selected, dropped


def recompute_face_similarities(
    items: Sequence[PrepItem],
    ref_rel_paths: Optional[Sequence[str]] = None,
) -> List[str]:
    """Update `face_sim` and `is_face_ref` across scanned items using explicit refs or auto centroid."""
    explicit_set = {p.replace("\\", "/") for p in (ref_rel_paths or []) if p}
    ref_embs: List[List[float]] = []
    used_refs: List[str] = []

    if explicit_set:
        for it in items:
            if it.rel_path in explicit_set and it.face_scanned and it.face_embedding:
                ref_embs.append(it.face_embedding)
                used_refs.append(it.rel_path)

    if not ref_embs:
        # Auto centroid: prefer clean single-face detections with solid confidence
        auto_cands = [
            it
            for it in items
            if it.face_scanned
            and it.significant_face_count == 1
            and it.face_det_score >= 0.60
            and it.face_embedding
            and not it.face_error
        ]
        if not auto_cands:
            auto_cands = [it for it in items if it.face_scanned and it.face_embedding and not it.face_error]
        ref_embs = [it.face_embedding for it in auto_cands if it.face_embedding]

    centroid = compute_centroid_embedding(ref_embs)
    used_set = set(used_refs)
    for it in items:
        it.is_face_ref = it.rel_path in used_set
        if not it.face_scanned or not it.face_embedding or centroid is None:
            it.face_sim = None
        else:
            it.face_sim = round(cosine_similarity(it.face_embedding, centroid), 4)
    return used_refs


def _evaluate_face_flag(it: PrepItem, options: PrepSampleOptions) -> Tuple[str, bool]:
    """Return (flag, should_filter_out) for a face-scanned item."""
    if not it.face_scanned:
        return "", False
    if it.face_error:
        return "error", False
    if it.face_count == 0:
        return "no_face", bool(options.drop_no_face)
    if it.significant_face_count >= 2:
        if options.drop_multi_face:
            return "multi_face", True
        return "multi_face", False
    min_area = max(0.0, float(options.min_face_area_pct or 0.0)) / 100.0
    if min_area > 0 and it.face_area_ratio < min_area:
        return "small_face", True
    max_yaw = max(0.0, float(options.max_abs_yaw or 0.0))
    if max_yaw > 0 and abs(it.face_yaw) > max_yaw:
        return "high_yaw", True
    min_sim = float(options.min_face_sim or 0.0)
    if min_sim > 0 and it.face_sim is not None and it.face_sim < min_sim:
        return "low_sim", True
    return "ok", False


def apply_sampling_rules(
    items: Sequence[PrepItem],
    options: PrepSampleOptions,
) -> None:
    """Recompute item statuses in-place respecting manual overrides, clusters, face rules, exclusions, and quotas."""
    excluded_set = set(options.excluded_dirs or [])
    default_cap = max(0, int(options.default_dir_cap or 0))
    target_total = max(0, int(options.target_total or 0))
    strategy = "sharpness" if options.strategy == "sharpness" else "fps"

    # Reset auto statuses while preserving errors and manual overrides
    base_candidates: Dict[str, List[PrepItem]] = defaultdict(list)
    for it in items:
        flag, filter_out = _evaluate_face_flag(it, options)
        it.face_flag = flag
        if it.error:
            it.status = "error"
            continue
        if it.group_dir in excluded_set and it.manual_override != "keep":
            it.status = "excluded_dir"
            continue
        if it.manual_override == "skip":
            it.status = "manual_skip"
            continue
        if it.manual_override == "keep":
            it.status = "keep"
            continue
        if it.dup_kind in ("exact", "near") and not it.is_cluster_primary:
            it.status = "dup"
            continue
        if filter_out:
            it.status = "face_filtered"
            continue
        it.status = "keep"
        base_candidates[it.group_dir].append(it)

    # First apply per-directory caps (manual dir quota overrides default_dir_cap)
    after_dir_cap: Dict[str, List[PrepItem]] = {}
    for gdir, g_items in base_candidates.items():
        manual_q = options.dir_quotas.get(gdir)
        if manual_q is not None and int(manual_q) >= 0:
            quota = int(manual_q)
        else:
            quota = default_cap
        # Manual quota == 0 means unlimited unless explicitly excluded via excluded_dirs
        sel_paths, _ = _select_from_group(
            g_items,
            quota=quota,
            landscape_ratio_pct=options.landscape_ratio_pct,
            drop_blur_pct=options.drop_blur_pct,
            strategy=strategy,
        )
        kept_group: List[PrepItem] = []
        for it in g_items:
            if it.rel_path in sel_paths:
                it.status = "keep"
                kept_group.append(it)
            else:
                it.status = "sampled_out"
        if kept_group:
            after_dir_cap[gdir] = kept_group

    # If target_total is set, rebalance across remaining groups proportionally with max fairness
    if target_total > 0:
        manual_kept_count = sum(1 for it in items if it.manual_override == "keep" and not it.error)
        remaining_budget = max(0, target_total - manual_kept_count)
        total_avail = sum(len(v) for v in after_dir_cap.values())
        if total_avail > remaining_budget:
            if remaining_budget == 0:
                for g_items in after_dir_cap.values():
                    for it in g_items:
                        it.status = "sampled_out"
            else:
                # Water-filling / proportional allocation so small sets are not crushed
                group_names = sorted(after_dir_cap.keys())
                alloc: Dict[str, int] = {g: 0 for g in group_names}
                caps = {g: len(after_dir_cap[g]) for g in group_names}
                left = remaining_budget
                while left > 0:
                    active = [g for g in group_names if alloc[g] < caps[g]]
                    if not active:
                        break
                    share = max(1, left // len(active))
                    progressed = False
                    for g in active:
                        if left <= 0:
                            break
                        give = min(share, caps[g] - alloc[g], left)
                        if give > 0:
                            alloc[g] += give
                            left -= give
                            progressed = True
                    if not progressed:
                        break
                for g in group_names:
                    sel_paths, _ = _select_from_group(
                        after_dir_cap[g],
                        quota=alloc[g],
                        landscape_ratio_pct=options.landscape_ratio_pct,
                        drop_blur_pct=0.0,  # already applied above
                        strategy=strategy,
                    )
                    for it in after_dir_cap[g]:
                        it.status = "keep" if it.rel_path in sel_paths else "sampled_out"


def build_base_prep_items(
    root: Path,
    image_paths: Sequence[Path],
    size_getter: Optional[Callable[[Path], Tuple[int, int]]] = None,
    with_metrics: bool = False,
) -> List[PrepItem]:
    """Create lightweight `keep` PrepItems without running SHA-256 or duplicate clustering."""
    root_resolved = root.resolve()
    items: List[PrepItem] = []
    for path in image_paths:
        rel_path = path.resolve().relative_to(root_resolved).as_posix()
        parent = os.path.dirname(rel_path)
        group_dir = parent if parent else "."
        try:
            st_size = path.stat().st_size
        except OSError as exc:
            items.append(
                PrepItem(
                    rel_path=rel_path,
                    group_dir=group_dir,
                    size_bytes=0,
                    status="error",
                    error=str(exc),
                )
            )
            continue

        if with_metrics:
            try:
                info = inspect_image_fast(path)
                items.append(
                    PrepItem(
                        rel_path=rel_path,
                        group_dir=group_dir,
                        size_bytes=st_size,
                        width=int(info["width"]),
                        height=int(info["height"]),
                        orientation=str(info["orientation"]),
                        sharpness=float(info["sharpness"]),
                        dhash_int=int(info["dhash"]),
                        dhash_hex=f"{int(info['dhash']):016x}",
                        dup_kind="unique",
                        status="keep",
                    )
                )
            except Exception as exc:
                items.append(
                    PrepItem(
                        rel_path=rel_path,
                        group_dir=group_dir,
                        size_bytes=st_size,
                        status="error",
                        error=str(exc),
                    )
                )
        else:
            w, h = 0, 0
            try:
                if size_getter is not None:
                    w, h = size_getter(path)
                else:
                    with Image.open(path) as im:
                        w, h = im.size
            except Exception:
                w, h = 0, 0
            orientation = "portrait" if w < h else ("landscape" if w > h else "square")
            items.append(
                PrepItem(
                    rel_path=rel_path,
                    group_dir=group_dir,
                    size_bytes=st_size,
                    width=int(w),
                    height=int(h),
                    orientation=orientation,
                    dup_kind="unique",
                    status="keep",
                )
            )
    return items


def ensure_prep_metrics(root: Path, items: Sequence[PrepItem]) -> None:
    """Populate dHash and sharpness on demand for items initialized without metrics."""
    root_resolved = root.resolve()
    for it in items:
        if it.error or it.dhash_int is not None:
            continue
        try:
            src = resolve_safe_path(root_resolved, it.rel_path)
            info = inspect_image_fast(src)
            it.width = int(info["width"])
            it.height = int(info["height"])
            it.orientation = str(info["orientation"])
            it.sharpness = float(info["sharpness"])
            it.dhash_int = int(info["dhash"])
            it.dhash_hex = f"{int(info['dhash']):016x}"
        except Exception as exc:
            it.error = str(exc)


def build_prep_snapshot(
    root: Path,
    items: Sequence[PrepItem],
    recursive: bool,
    scan_options: PrepScanOptions,
    sample_options: PrepSampleOptions,
    face_ref_paths: Optional[Sequence[str]] = None,
    include_face_backend: bool = False,
) -> Dict[str, Any]:
    counts: Dict[str, int] = {
        "total": len(items),
        "keep": 0,
        "dup_exact": 0,
        "dup_near": 0,
        "face_filtered": 0,
        "face_scanned": 0,
        "face_no_face": 0,
        "face_multi": 0,
        "face_low_sim": 0,
        "face_small": 0,
        "face_high_yaw": 0,
        "sampled_out": 0,
        "excluded_dir": 0,
        "manual_skip": 0,
        "error": 0,
        "portrait": 0,
        "landscape": 0,
        "square": 0,
    }
    group_map: Dict[str, Dict[str, Any]] = {}
    cluster_map: Dict[str, List[PrepItem]] = defaultdict(list)

    for it in items:
        if it.face_scanned:
            counts["face_scanned"] += 1
            if it.face_flag == "no_face":
                counts["face_no_face"] += 1
            elif it.face_flag == "multi_face":
                counts["face_multi"] += 1
            elif it.face_flag == "low_sim":
                counts["face_low_sim"] += 1
            elif it.face_flag == "small_face":
                counts["face_small"] += 1
            elif it.face_flag == "high_yaw":
                counts["face_high_yaw"] += 1
        if it.status == "keep":
            counts["keep"] += 1
            if it.orientation in ("portrait", "landscape", "square"):
                counts[it.orientation] += 1
        elif it.status == "dup":
            if it.dup_kind == "exact":
                counts["dup_exact"] += 1
            else:
                counts["dup_near"] += 1
        elif it.status in counts:
            counts[it.status] += 1

        if it.cluster_id:
            cluster_map[it.cluster_id].append(it)

        g = group_map.setdefault(
            it.group_dir,
            {
                "group_dir": it.group_dir,
                "total": 0,
                "unique": 0,
                "keep": 0,
                "dup": 0,
                "portrait": 0,
                "landscape": 0,
                "excluded": it.group_dir in set(sample_options.excluded_dirs or []),
                "quota": sample_options.dir_quotas.get(it.group_dir, 0),
            },
        )
        g["total"] += 1
        if not it.error and (it.dup_kind == "unique" or it.is_cluster_primary):
            g["unique"] += 1
        if it.status == "keep":
            g["keep"] += 1
            if it.orientation == "portrait":
                g["portrait"] += 1
            elif it.orientation == "landscape":
                g["landscape"] += 1
        elif it.status == "dup":
            g["dup"] += 1

    clusters: List[Dict[str, Any]] = []
    for cid in sorted(cluster_map.keys()):
        members = sorted(
            cluster_map[cid],
            key=lambda m: (0 if m.is_cluster_primary else 1, -m.area, -m.sharpness, m.rel_path),
        )
        has_exact = any(m.dup_kind == "exact" for m in members)
        has_near = any(m.dup_kind == "near" for m in members)
        kind = "exact" if has_exact and not has_near else ("near" if has_near and not has_exact else "mixed")
        clusters.append(
            {
                "cluster_id": cid,
                "kind": kind,
                "count": len(members),
                "keep_count": sum(1 for m in members if m.status == "keep"),
                "members": [m.to_public_dict() for m in members],
            }
        )

    counts["clusters"] = len(clusters)
    counts["dup_total"] = counts["dup_exact"] + counts["dup_near"]

    groups = [group_map[k] for k in sorted(group_map.keys())]
    return {
        "folder": str(root),
        "recursive": recursive,
        "scanned": len(items) > 0,
        "counts": counts,
        "groups": groups,
        "clusters": clusters,
        "items": [it.to_public_dict() for it in items],
        "scan_options": asdict(scan_options),
        "sample_options": asdict(sample_options),
        "face_ref_paths": list(face_ref_paths or []),
        "face_backend": probe_face_backend() if include_face_backend else None,
    }


def _safe_group_slug(group_dir: str, idx: int) -> str:
    return f"g{idx:02d}"


def _write_resized_jpeg(src: Path, dst: Path, max_side: int, quality: int) -> Tuple[int, int]:
    tmp = dst.with_name(f".{dst.name}.tmp")
    with Image.open(src) as im:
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
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        w, h = im.size
        im.save(tmp, format="JPEG", quality=max(60, min(100, int(quality))), subsampling=0, optimize=True)
    os.replace(tmp, dst)
    return w, h


def _copy_or_link(src: Path, dst: Path, mode: str) -> None:
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def check_prep_export_target(
    root: Path,
    items: Sequence[PrepItem],
    options: PrepExportOptions,
) -> Tuple[Path, List[PrepItem], Optional[Dict[str, Any]]]:
    """Validate export destination and return (out_dir, kept_items, optional_conflict_response)."""
    raw_out = (options.output_dir or "").strip().strip('"')
    if not raw_out:
        raise ValueError(tr("Output directory is required.", "请填写导出目录。"))
    out_dir = Path(raw_out).expanduser().resolve()
    root_resolved = root.expanduser().resolve()

    if out_dir == root_resolved:
        raise ValueError(
            tr(
                "Output directory cannot be the same as the source folder.",
                "导出目录不能与源图片目录相同。",
            )
        )
    try:
        out_dir.relative_to(root_resolved)
        raise ValueError(
            tr(
                "Output directory cannot be placed inside the source folder.",
                "导出目录不能位于源图片目录内部。",
            )
        )
    except ValueError as exc:
        if "cannot be placed inside" in str(exc) or "不能位于源图片目录内部" in str(exc):
            raise

    kept = [it for it in items if it.status == "keep" and not it.error]
    if not kept:
        raise ValueError(tr("No images are currently marked as Keep.", "当前没有标记为保留的图片。"))

    if out_dir.exists():
        existing = list(out_dir.iterdir())
        if existing and not options.overwrite and not options.append:
            return (
                out_dir,
                kept,
                {
                    "status": "conflict",
                    "output_dir": str(out_dir),
                    "existing_count": len(existing),
                    "message": tr(
                        f"Output directory is not empty ({len(existing)} entries). Confirm overwrite to continue.",
                        f"导出目录非空（已有 {len(existing)} 项），请确认覆盖后继续。",
                    ),
                },
            )
    return out_dir, kept, None


def export_prep_selection(
    root: Path,
    items: Sequence[PrepItem],
    options: PrepExportOptions,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int, str, str], None]] = None,
) -> Dict[str, Any]:
    """Export all `keep` items to a separate output directory without touching source images."""
    root_resolved = root.expanduser().resolve()
    out_dir, kept, conflict = check_prep_export_target(root_resolved, items, options)
    if conflict is not None:
        return conflict

    if out_dir.exists() and options.overwrite and not options.append:
        for entry in list(out_dir.iterdir()):
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)
    mode = options.mode if options.mode in ("resize", "copy", "hardlink") else "resize"
    naming = options.naming if options.naming in ("group_seq", "preserve") else "group_seq"
    max_side = max(0, int(options.max_side or 0))
    quality = max(60, min(100, int(options.jpeg_quality or 95)))

    # Track existing file stems (case-insensitive) when appending so images and
    # sidecar .txt captions never collide even across mixed extensions.
    used_stems: set[str] = set()
    if options.append and out_dir.exists():
        for existing_file in out_dir.rglob("*"):
            if existing_file.is_file():
                used_stems.add(existing_file.relative_to(out_dir).with_suffix("").as_posix().lower())

    # Stable group ordering for clean filenames
    groups_sorted = sorted({it.group_dir for it in kept})
    group_slug = {g: _safe_group_slug(g, idx) for idx, g in enumerate(groups_sorted, 1)}
    group_seq_counter: Dict[str, int] = defaultdict(int)

    manifest_rows: List[Dict[str, Any]] = []
    total_bytes = 0
    exported_count = 0
    ordered_kept = sorted(kept, key=lambda x: (x.group_dir, x.rel_path))
    total_count = len(ordered_kept)
    cancelled = False

    for idx, it in enumerate(ordered_kept, 1):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        src = resolve_safe_path(root_resolved, it.rel_path)
        if not src.exists():
            if progress_cb is not None:
                progress_cb(idx, total_count, it.rel_path, "skipped")
            continue
        if naming == "preserve":
            dst_rel = Path(it.rel_path)
            if mode == "resize":
                dst_rel = dst_rel.with_suffix(".jpg")
            dst = out_dir / dst_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            cand_stem = dst.relative_to(out_dir).with_suffix("").as_posix().lower()
            if dst.exists() or cand_stem in used_stems:
                stem = dst.stem
                suffix = dst.suffix
                n = 2
                while True:
                    candidate = dst.with_name(f"{stem}_{n}{suffix}")
                    cand_stem = candidate.relative_to(out_dir).with_suffix("").as_posix().lower()
                    if not candidate.exists() and cand_stem not in used_stems:
                        dst = candidate
                        break
                    n += 1
            used_stems.add(cand_stem)
        else:
            ext = ".jpg" if mode == "resize" else (src.suffix.lower() or ".jpg")
            while True:
                group_seq_counter[it.group_dir] += 1
                seq = group_seq_counter[it.group_dir]
                candidate = out_dir / f"{group_slug[it.group_dir]}_{seq:03d}{ext}"
                cand_stem = candidate.relative_to(out_dir).with_suffix("").as_posix().lower()
                if not candidate.exists() and cand_stem not in used_stems:
                    dst = candidate
                    used_stems.add(cand_stem)
                    break

        if mode == "resize":
            out_w, out_h = _write_resized_jpeg(src, dst, max_side=max_side, quality=quality)
        else:
            _copy_or_link(src, dst, mode)
            out_w, out_h = it.width, it.height

        sz = dst.stat().st_size
        total_bytes += sz
        exported_count += 1
        manifest_rows.append(
            {
                "dst_name": dst.relative_to(out_dir).as_posix(),
                "group_id": group_slug[it.group_dir],
                "src_group_dir": it.group_dir,
                "src_rel_path": it.rel_path,
                "width": it.width,
                "height": it.height,
                "out_width": out_w,
                "out_height": out_h,
                "orientation": it.orientation,
                "sharpness": it.sharpness,
                "out_bytes": sz,
                "face_count": it.face_count if it.face_scanned else "",
                "face_area_ratio": it.face_area_ratio if it.face_scanned else "",
                "face_yaw": it.face_yaw if it.face_scanned else "",
                "face_pitch": it.face_pitch if it.face_scanned else "",
                "face_sim": "" if it.face_sim is None else it.face_sim,
                "est_framing": it.face_est_framing,
                "est_angle": it.face_est_angle,
            }
        )
        if progress_cb is not None:
            progress_cb(idx, total_count, it.rel_path, "done")

    manifest_path = ""
    if options.write_manifest and manifest_rows:
        m_path = out_dir / "prep_manifest.csv"
        tmp_m = m_path.with_name(".prep_manifest.csv.tmp")
        fields = [
            "dst_name",
            "group_id",
            "src_group_dir",
            "src_rel_path",
            "width",
            "height",
            "out_width",
            "out_height",
            "orientation",
            "sharpness",
            "out_bytes",
            "face_count",
            "face_area_ratio",
            "face_yaw",
            "face_pitch",
            "face_sim",
            "est_framing",
            "est_angle",
        ]
        out_fields = list(fields)
        rows_to_write = list(manifest_rows)
        if options.append and m_path.exists():
            try:
                with m_path.open("r", newline="", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    prev_fields = list(reader.fieldnames or [])
                    prev_rows = list(reader)
                for col in prev_fields:
                    if col and col not in out_fields:
                        out_fields.append(col)
                rows_to_write = prev_rows + rows_to_write
            except OSError:
                pass
        with tmp_m.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=out_fields)
            writer.writeheader()
            writer.writerows(rows_to_write)
        os.replace(tmp_m, m_path)
        manifest_path = str(m_path)

    return {
        "status": "cancelled" if cancelled else "ok",
        "cancelled": cancelled,
        "output_dir": str(out_dir),
        "exported_count": exported_count,
        "total_bytes": total_bytes,
        "mode": mode,
        "naming": naming,
        "append": bool(options.append),
        "manifest_path": manifest_path,
    }


@dataclass
class PrepMoveDupesOptions:
    move_to: str
    exact_only: bool = False
    include_sidecar: bool = True
    write_report: bool = True


def _load_dedupe_script():
    """Reuse helpers from scripts/dedupe_images.py without duplicating move/report logic."""
    try:
        from scripts import dedupe_images as mod  # type: ignore

        return mod
    except ImportError:
        import importlib.util

        script_path = Path(__file__).resolve().parent.parent / "scripts" / "dedupe_images.py"
        if not script_path.exists():
            raise RuntimeError(
                tr(
                    f"Missing helper script: {script_path}",
                    f"找不到复用脚本: {script_path}",
                )
            )
        spec = importlib.util.spec_from_file_location("lora_captioner_dedupe_images", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(tr("Failed to load dedupe_images.py", "加载 dedupe_images.py 失败"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def check_prep_move_target(
    root: Path,
    items: Sequence[PrepItem],
    options: PrepMoveDupesOptions,
) -> Tuple[Path, List[PrepItem]]:
    """Validate quarantine destination and return (move_to, matching_duplicate_items)."""
    raw_dest = (options.move_to or "").strip().strip('"')
    if not raw_dest:
        raise ValueError(tr("Quarantine folder path is required.", "请填写重复样本隔离目录。"))
    move_to = Path(raw_dest).expanduser().resolve()
    root_resolved = root.expanduser().resolve()
    if move_to == root_resolved:
        raise ValueError(
            tr(
                "Quarantine folder cannot be the same as the source folder.",
                "隔离目录不能与源图片目录相同。",
            )
        )

    dupes = [
        it
        for it in items
        if not it.error
        and it.status == "dup"
        and it.manual_override != "keep"
        and (not options.exact_only or it.dup_kind == "exact")
    ]
    if not dupes:
        raise ValueError(
            tr(
                "No duplicate images match the current move criteria.",
                "当前没有符合条件的重复样本可移动。",
            )
        )
    return move_to, dupes


def move_prep_duplicates(
    root: Path,
    items: Sequence[PrepItem],
    options: PrepMoveDupesOptions,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int, str, str], None]] = None,
) -> Dict[str, Any]:
    """Move detected duplicate originals into a quarantine directory using scripts/dedupe_images.py helpers."""
    root_resolved = root.expanduser().resolve()
    move_to, dupes = check_prep_move_target(root_resolved, items, options)

    dedupe_mod = _load_dedupe_script()
    primaries: Dict[str, PrepItem] = {
        it.cluster_id: it for it in items if it.cluster_id and it.is_cluster_primary
    }

    move_to.mkdir(parents=True, exist_ok=True)
    moved_rels: List[str] = []
    report_rows: List[Dict[str, object]] = []
    exact_count = 0
    near_count = 0
    sidecar_count = 0
    skipped_count = 0
    total_count = len(dupes)
    cancelled = False

    for idx, it in enumerate(dupes, 1):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        src = resolve_safe_path(root_resolved, it.rel_path)
        if not src.exists():
            skipped_count += 1
            if progress_cb is not None:
                progress_cb(idx, total_count, it.rel_path, "skipped")
            continue
        dst, sidecar_moved = dedupe_mod.move_duplicate_file(
            src=src,
            rel_path=it.rel_path,
            move_to=move_to,
            include_sidecar=bool(options.include_sidecar),
        )
        moved_rels.append(it.rel_path)
        if sidecar_moved:
            sidecar_count += 1
        if it.dup_kind == "exact":
            exact_count += 1
            match_type = "exact_sha256"
            dist = 0
        else:
            near_count += 1
            match_type = "near_dhash"
            dist = int(it.hamming_to_keep)
        keeper = primaries.get(it.cluster_id)
        report_rows.append(
            {
                "cluster_id": it.cluster_id,
                "action": f"moved:{dst.relative_to(move_to).as_posix()}",
                "match_type": match_type,
                "dhash_dist": dist,
                "file": it.rel_path,
                "w": it.width,
                "h": it.height,
                "size_kb": round(it.size_bytes / 1024, 1),
                "sharpness": it.sharpness,
                "sha256": (it.sha256 or "")[:16],
                "kept_file": keeper.rel_path if keeper else "",
            }
        )
        if progress_cb is not None:
            progress_cb(idx, total_count, it.rel_path, "done")

    report_path = ""
    if options.write_report and report_rows:
        r_path = move_to / "dedupe_move_report.csv"
        dedupe_mod.write_report(r_path, report_rows)
        report_path = str(r_path)

    return {
        "status": "cancelled" if cancelled else "ok",
        "cancelled": cancelled,
        "move_to": str(move_to),
        "moved_count": len(moved_rels),
        "exact_count": exact_count,
        "near_count": near_count,
        "sidecar_count": sidecar_count,
        "skipped_count": skipped_count,
        "report_path": report_path,
        "moved_rel_paths": moved_rels,
    }


def prune_moved_items(items: List[PrepItem], moved_rel_paths: Sequence[str]) -> List[PrepItem]:
    """Remove moved items and dissolve single-member clusters so UI counts stay accurate."""
    moved_set = set(moved_rel_paths)
    remaining = [it for it in items if it.rel_path not in moved_set]
    by_cluster: Dict[str, List[PrepItem]] = defaultdict(list)
    for it in remaining:
        if it.cluster_id:
            by_cluster[it.cluster_id].append(it)
    for members in by_cluster.values():
        if len(members) <= 1:
            for m in members:
                m.cluster_id = ""
                m.dup_kind = "unique"
                m.hamming_to_keep = 0
                m.is_cluster_primary = False
    return remaining
