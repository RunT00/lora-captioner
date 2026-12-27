#!/usr/bin/env python3
"""Find and optionally quarantine/delete exact and near-duplicate images.

Uses only Python stdlib + Pillow (already required by lora-captioner).
Dry-run by default: source images are never modified unless --move-to or --delete is passed.

Examples:
    # Preview exact + near-duplicate clusters and write a CSV report
    python scripts/dedupe_images.py --images ./datasets/raw --report ./datasets/reports/dedupe_report.csv

    # Move duplicates (keeping the best copy per cluster) to a quarantine folder
    python scripts/dedupe_images.py --images ./datasets/raw --move-to ./datasets/raw/_dupes

    # Only exact byte duplicates (SHA-256)
    python scripts/dedupe_images.py --images ./datasets/raw --exact-only --move-to ./datasets/raw/_dupes_exact
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, TextIO, Tuple

from PIL import Image, ImageOps

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})


@dataclass
class ImageInfo:
    path: Path
    rel_path: str
    size_bytes: int
    sha256: str
    width: int
    height: int
    dhash: Optional[int]
    sharpness: float
    error: str = ""

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def aspect(self) -> float:
        return (self.width / self.height) if self.height > 0 else 0.0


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


def _compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash_and_sharpness(img: Image.Image) -> Tuple[int, float]:
    """Compute 64-bit horizontal gradient dHash and lightweight center-ROI sharpness."""
    gray = img.convert("L")

    # 64-bit dHash on 9x8 grayscale thumbnail
    small = gray.resize((9, 8), Image.Resampling.BILINEAR)
    px = small.tobytes()
    bits = 0
    for y in range(8):
        row = y * 9
        for x in range(8):
            bits = (bits << 1) | (1 if px[row + x + 1] > px[row + x] else 0)

    # Lightweight tie-breaker sharpness normalized to 512px max side
    w, h = gray.size
    scale = min(1.0, 512.0 / max(w, h)) if max(w, h) > 0 else 1.0
    if scale < 1.0:
        nw, nh = max(3, int(round(w * scale))), max(3, int(round(h * scale)))
        thumb = gray.resize((nw, nh), Image.Resampling.BOX)
    else:
        nw, nh = w, h
        thumb = gray
    x0, x1 = int(nw * 0.2), int(nw * 0.8)
    y0, y1 = int(nh * 0.2), int(nh * 0.8)
    roi = thumb.crop((x0, y0, max(x0 + 3, x1), max(y0 + 3, y1)))
    rw, rh = roi.size
    if rw < 3 or rh < 3:
        return bits, 0.0
    data = memoryview(roi.tobytes())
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
    var = max(0.0, (total_sq / count) - (mean * mean))
    return bits, round(var, 2)


def scan_images(
    root: Path,
    recursive: bool = False,
    exclude_dir: Optional[Path] = None,
) -> List[Path]:
    exclude_resolved = exclude_dir.expanduser().resolve() if exclude_dir else None
    iterator = root.rglob("*") if recursive else root.iterdir()
    files: List[Path] = []
    for p in iterator:
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if exclude_resolved is not None:
            try:
                p.resolve().relative_to(exclude_resolved)
                continue
            except ValueError:
                pass
        files.append(p)
    files.sort(key=lambda p: p.relative_to(root).as_posix().lower())
    return files


def _format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    hours, rem = divmod(secs, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _format_count(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 100_000:
        return f"{value / 1_000:.1f}K"
    return f"{int(round(value))}"


def _supports_unicode_blocks(stream: TextIO) -> bool:
    encoding = getattr(stream, "encoding", None) or ""
    if not encoding:
        return False
    try:
        "█░".encode(encoding)
        return True
    except (LookupError, UnicodeEncodeError):
        return False


class _ProgressBar:
    """Lightweight stdlib-only progress bar (inline on TTY, milestone lines otherwise)."""

    def __init__(
        self,
        total: int,
        desc: str,
        unit: str = "it",
        enabled: bool = True,
        stream: Optional[TextIO] = None,
        bar_width: int = 24,
        min_interval: float = 0.1,
    ) -> None:
        self.total = max(0, int(total))
        self.desc = desc
        self.unit = unit
        self.stream: TextIO = stream if stream is not None else sys.stderr
        self.enabled = bool(enabled) and self.total > 0
        self.is_tty = bool(self.enabled and hasattr(self.stream, "isatty") and self.stream.isatty())
        self.bar_width = max(10, bar_width)
        self.min_interval = min_interval
        self.current = 0
        self._start = time.monotonic()
        self._last_render = 0.0
        self._last_len = 0
        self._last_milestone = -1
        self._closed = False
        if self.is_tty and _supports_unicode_blocks(self.stream):
            self._fill_char, self._empty_char = "█", "░"
        else:
            self._fill_char, self._empty_char = "#", "-"
        if self.enabled and self.is_tty:
            self._render(force=True)

    def update(self, step: int = 1) -> None:
        if not self.enabled or self._closed or step <= 0:
            return
        self.current = min(self.total, self.current + step)
        now = time.monotonic()
        if self.is_tty:
            if self.current >= self.total or (now - self._last_render) >= self.min_interval:
                self._render(force=True)
        else:
            pct_step = (self.current * 10) // self.total
            if self.current >= self.total or pct_step > self._last_milestone:
                self._last_milestone = pct_step
                self._render_plain(now)

    def close(self) -> None:
        if not self.enabled or self._closed:
            return
        self._closed = True
        if self.is_tty:
            self._render(force=True)
            self.stream.write("\n")
            self.stream.flush()
        elif self.current < self.total or self._last_milestone < 10:
            self._render_plain(time.monotonic())

    def _stats(self, now: float) -> Tuple[float, float, str]:
        elapsed = max(1e-6, now - self._start)
        frac = min(1.0, self.current / self.total)
        rate = self.current / elapsed
        if self.current >= self.total:
            timing = _format_duration(elapsed)
        elif rate > 0:
            timing = f"ETA {_format_duration((self.total - self.current) / rate)}"
        else:
            timing = "ETA --:--"
        return frac, rate, timing

    def _format_rate(self, rate: float) -> str:
        if rate >= 100:
            return f"{_format_count(rate)} {self.unit}/s"
        return f"{rate:.1f} {self.unit}/s"

    def _render(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_render) < self.min_interval:
            return
        self._last_render = now
        frac, rate, timing = self._stats(now)
        filled = int(round(self.bar_width * frac))
        bar = self._fill_char * filled + self._empty_char * (self.bar_width - filled)
        count_str = f"{_format_count(self.current)}/{_format_count(self.total)}"
        line = f"{self.desc} [{bar}] {frac * 100:5.1f}% ({count_str}) | {self._format_rate(rate)} | {timing}"
        term_width = shutil.get_terminal_size((100, 20)).columns
        if len(line) >= term_width and term_width > 20:
            line = line[: term_width - 1]
        pad = " " * max(0, self._last_len - len(line))
        self._last_len = len(line)
        self.stream.write(f"\r{line}{pad}")
        self.stream.flush()

    def _render_plain(self, now: float) -> None:
        frac, rate, timing = self._stats(now)
        count_str = f"{_format_count(self.current)}/{_format_count(self.total)}"
        self.stream.write(
            f"{self.desc}: {frac * 100:5.1f}% ({count_str}) | {self._format_rate(rate)} | {timing}\n"
        )
        self.stream.flush()


def analyze_images(
    root: Path,
    files: Sequence[Path],
    exact_only: bool = False,
    show_progress: bool = False,
) -> List[ImageInfo]:
    infos: List[ImageInfo] = []
    bar = _ProgressBar(len(files), desc="Analyzing", unit="img", enabled=show_progress)
    try:
        for p in files:
            rel = p.relative_to(root).as_posix()
            size_bytes = p.stat().st_size
            sha = _compute_sha256(p)
            width = 0
            height = 0
            dhash: Optional[int] = None
            sharpness = 0.0
            err = ""
            if not exact_only:
                try:
                    with Image.open(p) as im:
                        im = ImageOps.exif_transpose(im)
                        width, height = im.size
                        dhash, sharpness = _compute_dhash_and_sharpness(im)
                except Exception as exc:
                    err = str(exc)
            else:
                try:
                    with Image.open(p) as im:
                        im = ImageOps.exif_transpose(im)
                        width, height = im.size
                except Exception as exc:
                    err = str(exc)
            infos.append(
                ImageInfo(
                    path=p,
                    rel_path=rel,
                    size_bytes=size_bytes,
                    sha256=sha,
                    width=width,
                    height=height,
                    dhash=dhash,
                    sharpness=sharpness,
                    error=err,
                )
            )
            bar.update(1)
    finally:
        bar.close()
    return infos


def cluster_duplicates(
    infos: Sequence[ImageInfo],
    exact_only: bool = False,
    threshold: int = 6,
    max_aspect_diff: float = 0.25,
    show_progress: bool = False,
) -> Tuple[List[List[int]], Dict[Tuple[int, int], Tuple[str, int]]]:
    """Return duplicate clusters (size >= 2) and pair match metadata."""
    n = len(infos)
    uf = _UnionFind(n)
    pair_reason: Dict[Tuple[int, int], Tuple[str, int]] = {}

    # 1. Exact SHA-256 matches
    by_sha: Dict[str, List[int]] = defaultdict(list)
    for idx, info in enumerate(infos):
        by_sha[info.sha256].append(idx)
    for group in by_sha.values():
        if len(group) > 1:
            base = group[0]
            for other in group[1:]:
                uf.union(base, other)
                pair_reason[(min(base, other), max(base, other))] = ("exact_sha256", 0)

    # 2. Perceptual dHash matches (only between different SHA-256 representatives)
    if not exact_only and threshold >= 0:
        reps: List[int] = [g[0] for g in by_sha.values() if infos[g[0]].dhash is not None]
        num_reps = len(reps)
        total_pairs = num_reps * (num_reps - 1) // 2
        bar = _ProgressBar(
            total_pairs,
            desc="Matching",
            unit="pair",
            enabled=show_progress and total_pairs >= 10_000,
        )
        try:
            for i in range(num_reps):
                ia = reps[i]
                a = infos[ia]
                ha = a.dhash
                assert ha is not None
                for j in range(i + 1, num_reps):
                    ib = reps[j]
                    b = infos[ib]
                    hb = b.dhash
                    assert hb is not None
                    dist = (ha ^ hb).bit_count()
                    if dist > threshold:
                        continue
                    if max_aspect_diff > 0 and a.aspect > 0 and b.aspect > 0:
                        ratio_diff = abs(a.aspect - b.aspect) / max(a.aspect, b.aspect)
                        if ratio_diff > max_aspect_diff:
                            continue
                    uf.union(ia, ib)
                    pair_reason[(min(ia, ib), max(ia, ib))] = ("near_dhash", dist)
                bar.update(num_reps - 1 - i)
        finally:
            bar.close()

    groups: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        groups[uf.find(idx)].append(idx)

    clusters = [sorted(g) for g in groups.values() if len(g) > 1]
    clusters.sort(key=lambda g: (-len(g), infos[g[0]].rel_path.lower()))
    return clusters, pair_reason


def _match_info_to_keeper(
    keeper_idx: int,
    member_idx: int,
    infos: Sequence[ImageInfo],
    pair_reason: Dict[Tuple[int, int], Tuple[str, int]],
) -> Tuple[str, int]:
    if infos[keeper_idx].sha256 == infos[member_idx].sha256:
        return "exact_sha256", 0
    key = (min(keeper_idx, member_idx), max(keeper_idx, member_idx))
    if key in pair_reason:
        return pair_reason[key]
    ka = infos[keeper_idx].dhash
    mb = infos[member_idx].dhash
    if ka is not None and mb is not None:
        return "near_dhash", (ka ^ mb).bit_count()
    return "cluster_transitive", -1


def pick_keeper(cluster: Sequence[int], infos: Sequence[ImageInfo], keep_mode: str) -> int:
    if keep_mode == "first":
        return min(cluster, key=lambda idx: infos[idx].rel_path.lower())
    # Default: keep largest pixel area -> largest file size -> highest sharpness -> earliest name
    return max(
        cluster,
        key=lambda idx: (
            infos[idx].area,
            infos[idx].size_bytes,
            infos[idx].sharpness,
            -idx,
        ),
    )


def _unique_dest(dst: Path) -> Path:
    if not dst.exists():
        return dst
    stem = dst.stem
    suffix = dst.suffix
    i = 1
    while True:
        cand = dst.with_name(f"{stem}__dup{i}{suffix}")
        if not cand.exists():
            return cand
        i += 1


def move_duplicate_file(
    src: Path,
    rel_path: str,
    move_to: Path,
    include_sidecar: bool = False,
) -> Tuple[Path, bool]:
    """Move a duplicate image into move_to preserving rel_path and avoiding collisions.

    Returns (destination_path, sidecar_moved).
    """
    dst = _unique_dest(move_to / rel_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    sidecar_moved = False
    if include_sidecar:
        sidecar = src.with_suffix(".txt")
        if sidecar.exists():
            shutil.move(str(sidecar), str(dst.with_suffix(".txt")))
            sidecar_moved = True
    return dst, sidecar_moved


def write_report(
    report_path: Path,
    rows: Sequence[Dict[str, object]],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "cluster_id",
        "action",
        "match_type",
        "dhash_dist",
        "file",
        "w",
        "h",
        "size_kb",
        "sharpness",
        "sha256",
        "kept_file",
    ]
    with report_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect exact (SHA-256) and near-duplicate (64-bit dHash) images. Dry-run by default."
    )
    parser.add_argument("--images", required=True, help="Input image folder")
    parser.add_argument("--recursive", action="store_true", help="Scan subdirectories recursively")
    parser.add_argument(
        "--exact-only",
        action="store_true",
        help="Only detect byte-identical duplicates (SHA-256); disable perceptual dHash matching",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=6,
        help="Max 64-bit dHash Hamming distance for near-duplicates (default: 6; try 0-4 strict, 6-8 balanced)",
    )
    parser.add_argument(
        "--max-aspect-diff",
        type=float,
        default=0.25,
        help="Max relative aspect-ratio difference allowed for dHash matches (default: 0.25; 0 to disable)",
    )
    parser.add_argument(
        "--keep",
        choices=["best", "first"],
        default="best",
        help="Which image to keep per cluster: 'best' (area > bytes > sharpness) or 'first' (filename)",
    )
    parser.add_argument(
        "--report",
        default="",
        help="Optional CSV report path (e.g. ./datasets/reports/dedupe_report.csv)",
    )
    action_group = parser.add_mutually_exclusive_group()
    action_group.add_argument(
        "--move-to",
        default="",
        help="Move duplicate files into this quarantine directory (recommended over --delete)",
    )
    action_group.add_argument(
        "--delete",
        action="store_true",
        help="Permanently delete duplicate files (use with care; default is dry-run)",
    )
    parser.add_argument(
        "--include-sidecar",
        action="store_true",
        help="Also move/delete matching .txt caption sidecars when moving/deleting duplicates",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar output",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.images).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        print(f"[ERR] Image directory not found: {root}", file=sys.stderr)
        return 1

    move_to = Path(args.move_to).expanduser().resolve() if args.move_to.strip() else None
    if move_to is not None and move_to == root:
        print("[ERR] --move-to must be a different directory from --images.", file=sys.stderr)
        return 1

    files = scan_images(root, recursive=args.recursive, exclude_dir=move_to)
    print(f"Scanning {len(files)} images in {root} ...", flush=True)
    show_progress = not args.no_progress
    infos = analyze_images(root, files, exact_only=args.exact_only, show_progress=show_progress)

    decode_errors = [i for i in infos if i.error]
    if decode_errors:
        print(f"[WARN] {len(decode_errors)} image(s) failed to decode (still checked via SHA-256):")
        for info in decode_errors[:10]:
            print(f"  - {info.rel_path}: {info.error}")

    clusters, pair_reason = cluster_duplicates(
        infos,
        exact_only=args.exact_only,
        threshold=args.threshold,
        max_aspect_diff=args.max_aspect_diff,
        show_progress=show_progress,
    )

    mode = "MOVE" if move_to else ("DELETE" if args.delete else "DRY-RUN")
    total_dups = sum(len(c) - 1 for c in clusters)
    exact_dups = 0
    near_dups = 0
    report_rows: List[Dict[str, object]] = []

    print(f"\nFound {len(clusters)} duplicate cluster(s) ({total_dups} extra file(s)) | mode={mode}")
    for cid, cluster in enumerate(clusters, 1):
        keeper_idx = pick_keeper(cluster, infos, args.keep)
        keeper = infos[keeper_idx]
        print(
            f"\n[Cluster #{cid}] ({len(cluster)} files) "
            f"KEEP: {keeper.rel_path} ({keeper.width}x{keeper.height}, {keeper.size_bytes/1024:.1f} KB, sharp={keeper.sharpness:.1f})"
        )
        report_rows.append(
            {
                "cluster_id": cid,
                "action": "keep",
                "match_type": "keeper",
                "dhash_dist": 0,
                "file": keeper.rel_path,
                "w": keeper.width,
                "h": keeper.height,
                "size_kb": round(keeper.size_bytes / 1024, 1),
                "sharpness": keeper.sharpness,
                "sha256": keeper.sha256[:16],
                "kept_file": keeper.rel_path,
            }
        )
        for member_idx in cluster:
            if member_idx == keeper_idx:
                continue
            member = infos[member_idx]
            match_type, dist = _match_info_to_keeper(keeper_idx, member_idx, infos, pair_reason)
            if match_type == "exact_sha256":
                exact_dups += 1
            else:
                near_dups += 1
            dist_label = f"dist={dist}" if dist >= 0 else "transitive"
            print(
                f"  DUP ({match_type}, {dist_label}): {member.rel_path} "
                f"({member.width}x{member.height}, {member.size_bytes/1024:.1f} KB, sharp={member.sharpness:.1f})"
            )

            action_label = "dry_run_dup"
            if move_to is not None:
                dst, _ = move_duplicate_file(
                    member.path,
                    member.rel_path,
                    move_to,
                    include_sidecar=bool(args.include_sidecar),
                )
                action_label = f"moved:{dst.relative_to(move_to).as_posix()}"
            elif args.delete:
                member.path.unlink()
                action_label = "deleted"
                if args.include_sidecar:
                    sidecar = member.path.with_suffix(".txt")
                    if sidecar.exists():
                        sidecar.unlink()

            report_rows.append(
                {
                    "cluster_id": cid,
                    "action": action_label,
                    "match_type": match_type,
                    "dhash_dist": dist if dist >= 0 else "",
                    "file": member.rel_path,
                    "w": member.width,
                    "h": member.height,
                    "size_kb": round(member.size_bytes / 1024, 1),
                    "sharpness": member.sharpness,
                    "sha256": member.sha256[:16],
                    "kept_file": keeper.rel_path,
                }
            )

    if args.report.strip():
        report_path = Path(args.report).expanduser().resolve()
        write_report(report_path, report_rows)
        print(f"\nReport written -> {report_path}")

    print(
        f"\nSummary: total={len(infos)}, clusters={len(clusters)}, "
        f"exact_dups={exact_dups}, near_dups={near_dups}, remaining={len(infos) - total_dups}"
    )
    if mode == "DRY-RUN" and total_dups > 0:
        print("No files were modified. Re-run with --move-to <dir> (recommended) or --delete to apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
