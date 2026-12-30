"""FastAPI backend for the local LoRA Captioner Web Gallery."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..config import (
    AppConfig,
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    load_config,
    save_config,
)
from ..curation import (
    CURATION_PRESETS,
    CurationItemResult,
    CurationOptions,
    FINAL_DIR,
    REVIEW_DIR,
    VALID_BUCKET_OVERRIDES,
    _lookup_by_rel_or_name,
    build_curation_snapshot,
    classify_row,
    default_curation_paths,
    export_buckets,
    export_selection,
    inspect_buckets_export_conflicts,
    inspect_selection_export_conflicts,
    load_curation_csv,
    load_curation_meta,
    load_decisions,
    next_curation_csv_path,
    run_curation_batch,
    save_curation_csv_atomic,
    save_curation_meta_atomic,
    save_decisions_atomic,
    selection_path_for_csv,
    validate_overwrite_target,
)
from ..engine import CaptionOptions, ItemResult, caption_single_image, resolve_prompts, run_batch
from ..i18n import reset_lang, set_lang, tr
from ..image_utils import (
    IMAGE_EXTENSIONS,
    caption_path_for,
    get_image_size,
    make_thumbnail_bytes,
    resolve_safe_path,
    scan_images,
)
from ..presets import (
    LOCAL_PRESETS_PATH,
    delete_local_preset,
    list_presets_with_meta,
    upsert_local_preset,
)
from ..text_utils import (
    ISSUE_LABELS,
    bulk_edit_captions,
    check_caption_issues,
    read_caption,
    run_qc,
    write_caption_atomic,
)
from ..vlm_client import list_models
from .. import lora_metadata as lora_meta
from ..face_filter import (
    DEFAULT_FACE_MODEL,
    install_missing_face_packages,
    probe_face_backend,
    run_face_scan,
)
from ..prep import (
    PrepExportOptions,
    PrepItem,
    PrepMoveDupesOptions,
    PrepSampleOptions,
    PrepScanOptions,
    analyze_images,
    apply_sampling_rules,
    build_base_prep_items,
    build_prep_snapshot,
    check_prep_export_target,
    check_prep_move_target,
    ensure_prep_metrics,
    export_prep_selection,
    move_prep_duplicates,
    prune_moved_items,
    recompute_face_similarities,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
PROTECTED_SAFETENSORS_META_KEYS = frozenset(
    {
        "modelspec.hash_sha256",
        "modelspec.architecture",
        "modelspec.sai_model_spec",
        "modelspec.implementation",
        "modelspec.date",
        "ot_branch",
        "ot_revision",
    }
)
EMBEDDED_CONFIG_META_KEYS = frozenset(
    {
        "ot_config",
        "ss_datasets",
        "ss_dataset_dirs",
        "ss_reg_dataset_dirs",
        "ss_sd_model_name",
        "ss_vae_name",
        "training_config",
        "ai_toolkit_config",
        "config",
    }
)
_ABS_PATH_VALUE_RE = re.compile(
    r"(?:[A-Za-z]:\\|[A-Za-z]:/[^/\s\"']|/(?:Users|home|root|mnt|media)/)",
    re.IGNORECASE,
)


_NOISE_MATCH_TOKENS = frozenset(
    {
        "lora",
        "krea",
        "krea2",
        "flux",
        "flux1",
        "flux2",
        "sdxl",
        "sd15",
        "sd3",
        "moss",
        "qwen",
        "step",
        "steps",
        "ep",
        "epoch",
        "epochs",
        "rank",
        "ckpt",
        "raw",
        "turbo",
        "comfy",
        "final",
        "model",
        "v1",
        "v2",
        "v3",
    }
)


_VERSION_TOKEN_RE = re.compile(r"^(?:v|ver)\d+$", re.IGNORECASE)


def _extract_version_tokens(text: str) -> set[str]:
    parts = re.split(r"[^A-Za-z0-9\u4e00-\u9fff]+", (text or "").lower())
    return {p for p in parts if _VERSION_TOKEN_RE.fullmatch(p)}


def _match_tokens(text: str) -> set[str]:
    parts = re.split(r"[^A-Za-z0-9\u4e00-\u9fff]+", (text or "").lower())
    out: set[str] = set()
    for p in parts:
        if not p or len(p) < 2:
            continue
        if p in _NOISE_MATCH_TOKENS:
            continue
        if _VERSION_TOKEN_RE.fullmatch(p):
            continue
        if re.fullmatch(r"r\d{1,3}|\d+", p):
            continue
        out.add(p)
    return out


def _best_subdir_match(
    root_dir: Path,
    query_tokens: set[str],
    prefer_workspace: bool = False,
    raw_query: str = "",
) -> Optional[Path]:
    if not root_dir.is_dir() or not query_tokens:
        return None
    raw_lower = (raw_query or "").strip().lower()
    query_versions = _extract_version_tokens(raw_lower)
    best_path: Optional[Path] = None
    best_score = 0.0
    for d in root_dir.iterdir():
        if not d.is_dir():
            continue
        name_lower = d.name.lower()
        cand_tokens = _match_tokens(d.name)
        exact_overlap = len(query_tokens & cand_tokens)
        sub_hits = sum(
            1
            for qt in query_tokens
            if qt not in cand_tokens and len(qt) >= 3 and qt in name_lower
        )
        score = exact_overlap * 2.0 + sub_hits * 1.0
        if score <= 0:
            continue
        # Only refine score after at least one non-noise subject token matched.
        if raw_lower and name_lower == raw_lower:
            score += 10.0
        cand_versions = _extract_version_tokens(name_lower)
        if query_versions:
            if query_versions & cand_versions:
                score += 1.5 * len(query_versions & cand_versions)
            elif cand_versions:
                score -= 0.5
        elif cand_versions:
            # Prefer unversioned folder when query has no version suffix.
            score -= 0.1
        if prefer_workspace and ((d / "config").is_dir() or (d / "samples").is_dir()):
            score += 0.5
        # Slight penalty for overly long unrelated names
        score -= len(cand_tokens) * 0.02
        if score > best_score:
            best_score = score
            best_path = d
    return best_path


def _find_embedded_config_keys(meta: Dict[str, str]) -> List[str]:
    hits: List[str] = []
    for k, v in meta.items():
        if k in PROTECTED_SAFETENSORS_META_KEYS:
            continue
        if k in EMBEDDED_CONFIG_META_KEYS:
            hits.append(k)
            continue
        s = str(v or "").strip()
        if s.startswith(("http://", "https://")) and " " not in s and "{" not in s:
            continue
        if _ABS_PATH_VALUE_RE.search(s):
            hits.append(k)
    return sorted(hits)


@dataclass
class JobState:
    job_id: str
    folder: str
    status: str = "running"  # running | done | cancelled | error
    total: int = 0
    completed: int = 0
    done: int = 0
    skipped: int = 0
    failed: int = 0
    cancelled: int = 0
    current: str = ""
    last_error: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    recent_updates: List[Dict[str, Any]] = field(default_factory=list)
    item_statuses: Dict[str, str] = field(default_factory=dict)
    manually_recaptioned: set = field(default_factory=set)
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> Dict[str, Any]:
        end = self.finished_at or time.time()
        return {
            "job_id": self.job_id,
            "folder": self.folder,
            "status": self.status,
            "total": self.total,
            "completed": self.completed,
            "done": self.done,
            "skipped": self.skipped,
            "failed": self.failed,
            "cancelled": self.cancelled,
            "current": self.current,
            "last_error": self.last_error,
            "elapsed_sec": round(max(0.0, end - self.started_at), 1),
            "recent_updates": self.recent_updates[-40:],
            "item_statuses": dict(self.item_statuses),
        }


@dataclass
class RecaptionTask:
    task_id: str
    folder: str
    rel_path: str
    feedback: str = ""
    status: str = "queued"  # queued | running | done | error | cancelled
    queued_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: str = ""
    result: Optional[Dict[str, Any]] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    runner: Optional[Callable[[threading.Event], Tuple[Optional[Dict[str, Any]], str]]] = None


class _ImageSizeCache:
    """Thread-safe bounded LRU cache mapping (path, size, mtime_ns) -> (width, height)."""

    def __init__(self, max_entries: int = 20_000) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: "OrderedDict[tuple[str, int, int], tuple[int, int]]" = OrderedDict()

    def get_or_read(self, img_path: Path) -> tuple[int, int]:
        try:
            st = img_path.stat()
        except OSError:
            return 0, 0
        key = (str(img_path), st.st_size, st.st_mtime_ns)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached
        try:
            w, h = get_image_size(img_path)
        except Exception:
            return 0, 0
        if w > 0 and h > 0:
            with self._lock:
                self._entries[key] = (w, h)
                self._entries.move_to_end(key)
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
        return w, h

    def peek(self, img_path: Path) -> tuple[int, int]:
        """Return cached (width, height) without opening or decoding the image."""
        try:
            st = img_path.stat()
        except OSError:
            return 0, 0
        key = (str(img_path), st.st_size, st.st_mtime_ns)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached
        return 0, 0

    def invalidate_path(self, img_path: Path) -> None:
        target = str(img_path)
        with self._lock:
            stale = [k for k in self._entries if k[0] == target]
            for k in stale:
                self._entries.pop(k, None)


class _ThumbnailCache:
    """Thread-safe bounded LRU thumbnail cache backed by memory and optional disk storage."""

    def __init__(
        self,
        max_entries: int = 1000,
        max_bytes: int = 32 * 1024 * 1024,
        cache_dir: Optional[Path] = None,
        max_disk_entries: int = 5000,
        max_disk_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._max_bytes = max(1024 * 1024, int(max_bytes))
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._max_disk_entries = max(1, int(max_disk_entries))
        self._max_disk_bytes = max(1024 * 1024, int(max_disk_bytes))
        self._lock = threading.Lock()
        self._disk_writes_since_prune = 0
        self._entries: "OrderedDict[tuple[str, int, int, int], tuple[bytes, str, str]]" = OrderedDict()
        self._total_bytes = 0

    def _disk_path_for(self, key: tuple[str, int, int, int]) -> Optional[Path]:
        if self._cache_dir is None:
            return None
        digest = hashlib.sha256(f"{key[0]}|{key[1]}|{key[2]}|{key[3]}".encode("utf-8")).hexdigest()
        return self._cache_dir / f"{digest}.jpg"

    def _put_memory(self, key: tuple[str, int, int, int], data: bytes, mime: str, etag: str) -> None:
        size = len(data)
        if size > self._max_bytes:
            return
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._total_bytes -= len(old[0])
            self._entries[key] = (data, mime, etag)
            self._total_bytes += size
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries or self._total_bytes > self._max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self._total_bytes -= len(evicted[0])

    def _prune_disk_if_needed(self, force: bool = False) -> None:
        if self._cache_dir is None or not self._cache_dir.exists():
            return
        with self._lock:
            self._disk_writes_since_prune += 1
            if not force and self._disk_writes_since_prune < 64:
                return
            self._disk_writes_since_prune = 0
        try:
            items: List[tuple[float, int, Path]] = []
            total = 0
            for p in self._cache_dir.iterdir():
                if not p.is_file() or p.suffix.lower() != ".jpg":
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                items.append((st.st_mtime, st.st_size, p))
                total += st.st_size
            if len(items) <= self._max_disk_entries and total <= self._max_disk_bytes:
                return
            items.sort(key=lambda t: t[0])  # oldest first
            remaining = len(items)
            for _, sz, p in items:
                if remaining <= self._max_disk_entries and total <= self._max_disk_bytes:
                    break
                try:
                    p.unlink()
                    remaining -= 1
                    total -= sz
                except OSError:
                    pass
        except OSError:
            pass

    def get(self, key: tuple[str, int, int, int]) -> Optional[tuple[bytes, str, str]]:
        val, _ = self.get_with_source(key)
        return val

    def get_with_source(self, key: tuple[str, int, int, int]) -> tuple[Optional[tuple[bytes, str, str]], str]:
        with self._lock:
            val = self._entries.get(key)
            if val is not None:
                self._entries.move_to_end(key)
                return val, "HIT"
        disk_path = self._disk_path_for(key)
        if disk_path is not None and disk_path.exists():
            try:
                data = disk_path.read_bytes()
                if data:
                    try:
                        os.utime(disk_path, None)
                    except OSError:
                        pass
                    etag = f'"{key[1]:x}-{key[2]:x}-{key[3]}"'
                    self._put_memory(key, data, "image/jpeg", etag)
                    return (data, "image/jpeg", etag), "DISK-HIT"
            except OSError:
                pass
        return None, "MISS"

    def put(self, key: tuple[str, int, int, int], data: bytes, mime: str, etag: str) -> None:
        self._put_memory(key, data, mime, etag)
        disk_path = self._disk_path_for(key)
        if disk_path is not None and mime == "image/jpeg" and len(data) <= self._max_disk_bytes:
            try:
                disk_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = disk_path.with_name(f".{disk_path.stem}.{threading.get_ident()}.tmp")
                tmp_path.write_bytes(data)
                os.replace(tmp_path, disk_path)
                self._prune_disk_if_needed()
            except OSError:
                pass

    def invalidate_path(
        self,
        img_path: Path,
        size: Optional[int] = None,
        mtime_ns: Optional[int] = None,
    ) -> None:
        target = str(img_path)
        max_sides: set[int] = {420}
        with self._lock:
            stale = [k for k in self._entries if k[0] == target]
            for k in stale:
                max_sides.add(k[3])
                evicted = self._entries.pop(k, None)
                if evicted is not None:
                    self._total_bytes -= len(evicted[0])
        if size is not None and mtime_ns is not None and self._cache_dir is not None:
            for side in max_sides:
                dp = self._disk_path_for((target, size, mtime_ns, side))
                if dp is not None:
                    try:
                        dp.unlink()
                    except OSError:
                        pass


class WorkspaceState:
    def __init__(
        self,
        config_path: Optional[Path] = None,
        initial_folder: str = "",
        presets_path: Optional[Path] = None,
    ) -> None:
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.presets_path = Path(presets_path) if presets_path else LOCAL_PRESETS_PATH
        self.caption_overrides_path = self.config_path.with_name("caption_overrides.local.json")
        self.caption_translations_path = self.config_path.with_name("caption_translations.local.json")
        self.cfg: AppConfig = load_config(self.config_path)
        self.folder: Optional[Path] = None
        self.recursive: bool = False
        self.trigger_word: str = ""
        self.lock = threading.Lock()
        self.recaption_cond = threading.Condition(self.lock)
        self.recaption_queue: "deque[RecaptionTask]" = deque()
        self.recaption_active: Optional[RecaptionTask] = None
        self.recaption_tasks_by_id: Dict[str, RecaptionTask] = {}
        self.recaption_worker_running: bool = False
        self.recaption_batch_active: bool = False
        self.recaption_batch_workers: int = 1
        self.recaption_batch_current: str = ""
        self.size_cache = _ImageSizeCache()
        self.thumb_cache = _ThumbnailCache(
            cache_dir=self.config_path.parent / ".lora_captioner_cache" / "thumbs"
        )
        self.job: Optional[JobState] = None
        self.curation_job: Optional[JobState] = None
        self.curation_recheck_cond = threading.Condition(self.lock)
        self.curation_recheck_queue: "deque[RecaptionTask]" = deque()
        self.curation_recheck_active: Optional[RecaptionTask] = None
        self.curation_recheck_tasks_by_id: Dict[str, RecaptionTask] = {}
        self.curation_recheck_worker_running: bool = False
        self.curation_csv_path: Optional[Path] = None
        self.curation_selection_path: Optional[Path] = None
        self.curation_sharp_threshold: float = max(0.0, float(self.cfg.curation_sharp_threshold))
        self.prep_job: Optional[JobState] = None
        self.prep_folder: Optional[Path] = None
        self.prep_recursive: bool = False
        self.prep_items: List[PrepItem] = []
        self.prep_scan_options: PrepScanOptions = PrepScanOptions()
        self.prep_sample_options: PrepSampleOptions = PrepSampleOptions()
        self.prep_face_job: Optional[JobState] = None
        self.prep_face_install_job: Optional[JobState] = None
        self.prep_export_job: Optional[JobState] = None
        self.prep_export_result: Optional[Dict[str, Any]] = None
        self.prep_move_job: Optional[JobState] = None
        self.prep_move_result: Optional[Dict[str, Any]] = None
        self.prep_face_ref_paths: List[str] = []
        if initial_folder:
            p = Path(initial_folder).expanduser().resolve()
            if p.exists() and p.is_dir():
                self.folder = p
                self.cfg.add_recent_folder(str(p))

    def ensure_curation_paths(self, root: Path) -> tuple[Path, Path]:
        def_csv, def_sel = default_curation_paths(root)
        csv_p = self.curation_csv_path if self.curation_csv_path else def_csv
        sel_p = self.curation_selection_path if self.curation_selection_path else def_sel
        return csv_p, sel_p

    def require_folder(self) -> Path:
        if not self.folder or not self.folder.exists():
            raise HTTPException(
                status_code=400,
                detail=tr("Please open a valid image folder first.", "请先打开一个有效的图片文件夹。"),
            )
        return self.folder


class OpenFolderBody(BaseModel):
    folder: str
    recursive: bool = False
    trigger_word: str = ""


class SaveCaptionBody(BaseModel):
    rel_path: str
    caption: str
    trigger_word: str = ""


class StartJobBody(BaseModel):
    folder: Optional[str] = None
    preset_id: str = "krea2_character"
    trigger_word: str = ""
    trigger_mode: str = "prefix"
    trigger_separator: str = ", "
    system_prompt: Optional[str] = None
    user_prompt: Optional[str] = None
    extra_instructions: str = ""
    recursive: Optional[bool] = None
    overwrite: bool = False
    concurrency: Optional[int] = None
    max_image_side: Optional[int] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    disable_reasoning: bool = False
    reasoning_budget_tokens: Optional[int] = None
    include_zh_translation: bool = False
    only_rel_paths: Optional[List[str]] = None


class CaptionIgnoreIssuesBody(BaseModel):
    rel_path: str
    ignore: bool = True
    trigger_word: str = ""


class ClearTranslationBody(BaseModel):
    rel_path: str
    trigger_word: str = ""


class RecaptionOneBody(BaseModel):
    rel_path: str
    preset_id: str = "krea2_character"
    trigger_word: str = ""
    trigger_mode: str = "prefix"
    trigger_separator: str = ", "
    system_prompt: Optional[str] = None
    user_prompt: Optional[str] = None
    extra_instructions: str = ""
    max_image_side: Optional[int] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    disable_reasoning: bool = False
    reasoning_budget_tokens: Optional[int] = None
    include_zh_translation: bool = False
    revision_feedback: str = ""
    current_caption: str = ""


class CancelRecaptionBody(BaseModel):
    task_id: str


class BulkEditBody(BaseModel):
    find: str = ""
    replace: str = ""
    use_regex: bool = False
    prepend_trigger: str = ""
    separator: str = ", "
    remove_phrases: List[str] = Field(default_factory=list)
    dry_run: bool = True


class ConfigUpdateBody(BaseModel):
    api_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    timeout_sec: Optional[int] = None
    max_image_side: Optional[int] = None
    image_format: Optional[str] = None
    jpeg_quality: Optional[int] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    concurrency: Optional[int] = None
    retries: Optional[int] = None
    default_preset: Optional[str] = None
    trigger_mode: Optional[str] = None
    trigger_separator: Optional[str] = None
    curation_preset: Optional[str] = None
    curation_extra_prompt: Optional[str] = None
    curation_min_side: Optional[int] = None
    curation_sharp_threshold: Optional[float] = None
    curation_disable_reasoning: Optional[bool] = None
    curation_last_csv: Optional[str] = None
    curation_saved_prompts: Optional[List[Dict[str, Any]]] = None
    batch_saved_extra_instructions: Optional[List[Dict[str, Any]]] = None


class CurationStartBody(BaseModel):
    folder: Optional[str] = None
    recursive: Optional[bool] = None
    csv_path: str = ""
    base_csv_path: str = ""
    preset_id: str = "action_pose"
    min_side: int = 512
    max_side: int = 1024
    sharp_threshold: float = 25.0
    disable_reasoning: bool = False
    overwrite: bool = False
    only_non_candidates: bool = False
    concurrency: Optional[int] = None
    max_tokens: int = 1024
    extra_prompt: str = ""
    only_rel_paths: Optional[List[str]] = None


class CurationRecheckOneBody(CurationStartBody):
    rel_path: str


class CurationLoadCsvBody(BaseModel):
    csv_path: str
    sharp_threshold: Optional[float] = None


class CurationDecisionBody(BaseModel):
    rel_paths: List[str]
    decision: str = ""  # train | val | skip | ""


class CurationBucketBody(BaseModel):
    rel_paths: List[str]
    bucket: str = ""  # key in VALID_BUCKET_OVERRIDES or "" to reset to auto


class CurationExportBody(BaseModel):
    dataset_out: str = ""
    copy_mode: str = "copy"  # copy | hardlink
    write_captions: bool = True
    overwrite: bool = False
    append: bool = False


class CurationExportBucketsBody(BaseModel):
    out_dir: str = ""
    copy_mode: str = "copy"  # copy | hardlink
    only_buckets: Optional[List[str]] = None
    overwrite: bool = False
    clean_all: bool = False
    append: bool = False


class PrepScanBody(BaseModel):
    folder: Optional[str] = None
    recursive: Optional[bool] = None
    dhash_threshold: int = 6
    exact_only: bool = False


class PrepSampleBody(BaseModel):
    target_total: int = 0
    default_dir_cap: int = 0
    landscape_ratio_pct: float = 0.0
    drop_blur_pct: float = 0.0
    strategy: str = "fps"  # fps | sharpness
    excluded_dirs: List[str] = Field(default_factory=list)
    dir_quotas: Dict[str, int] = Field(default_factory=dict)
    drop_no_face: bool = False
    drop_multi_face: bool = False
    min_face_sim: float = 0.0
    min_face_area_pct: float = 0.0
    max_abs_yaw: float = 0.0


class PrepFaceScanBody(BaseModel):
    model_name: str = DEFAULT_FACE_MODEL
    min_det_score: float = 0.50
    only_unscanned: bool = True
    drop_no_face: bool = True
    drop_multi_face: bool = True
    min_face_sim: float = 0.0
    min_face_area_pct: float = 0.0
    max_abs_yaw: float = 0.0


class PrepFaceRefBody(BaseModel):
    rel_paths: List[str] = Field(default_factory=list)
    mode: str = "set"  # set | add | remove | clear


class PrepDecisionBody(BaseModel):
    rel_paths: List[str] = Field(default_factory=list)
    action: str = "keep"  # keep | skip | clear | promote


class PrepExportBody(BaseModel):
    output_dir: str = ""
    mode: str = "resize"  # resize | copy | hardlink
    max_side: int = 1536
    jpeg_quality: int = 95
    naming: str = "group_seq"  # group_seq | preserve
    write_manifest: bool = True
    overwrite: bool = False
    append: bool = False


class PrepMoveDupesBody(BaseModel):
    move_to: str = ""
    exact_only: bool = False
    include_sidecar: bool = True
    write_report: bool = True


class UpsertPresetBody(BaseModel):
    id: str
    name: str
    model_family: str = "general"
    category: str = "general"
    style: str = "natural"
    description: str = ""
    system_prompt: str
    user_prompt: str = ""


class DeleteImageBody(BaseModel):
    rel_path: str
    delete_sidecar: bool = True


class LoraScanBody(BaseModel):
    path: str
    recursive: bool = True


class LoraRefreshBody(BaseModel):
    paths: List[str] = Field(default_factory=list)
    scan_paths: List[str] = Field(default_factory=list)
    recursive: bool = True


class LoraInspectBody(BaseModel):
    path: str


class LoraGenerateMetaBody(BaseModel):
    lora_path: str
    workspace: str = ""
    dataset: str = ""
    val_dataset: str = ""
    samples_dir: str = ""
    trainer: str = ""
    trigger_word: str = ""
    use_vlm: bool = True
    max_samples: int = 3
    max_captions: int = 30
    disable_reasoning: bool = False
    extra_instructions: str = ""
    # Metadata Settings overrides
    temperature: float = 0.2
    max_tokens: int = 1024
    sample_max_side: int = 768
    caption_max_chars: int = 400
    trigger_threshold: float = 0.7
    output_language: str = "en"
    title_max_chars: int = 60
    description_sentences: str = "2-3"
    usage_hint_sentences: str = "1-2"
    custom_prompt_rules: str = ""
    include_val_captions: bool = False
    include_val_images: bool = False
    default_author: str = ""
    default_license: str = ""
    default_recommended_weight: str = ""


class LoraSaveMetaBody(BaseModel):
    lora_path: str
    updates: Dict[str, str] = Field(default_factory=dict)
    delete_keys: List[str] = Field(default_factory=list)


class LoraAutoMatchBody(BaseModel):
    lora_path: str
    workspace_root: str = ""
    datasets_root: str = ""


class LoraCheckPathsBody(BaseModel):
    workspace: str = ""
    dataset: str = ""
    val_dataset: str = ""
    samples_dir: str = ""
    workspace_root: str = ""
    datasets_root: str = ""


def _caption_hash(text: str) -> str:
    return hashlib.sha1((text or "").strip().encode("utf-8")).hexdigest()[:16]


def _norm_override_key(p: Path | str) -> str:
    return str(p).replace("\\", "/").rstrip("/").lower()


def _load_caption_overrides(path: Path) -> Dict[str, Dict[str, str]]:
    if not path or not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {
                str(k): {str(rk): str(rv) for rk, rv in v.items()}
                for k, v in raw.items()
                if isinstance(v, dict)
            }
    except Exception:
        pass
    return {}


def _save_caption_overrides(path: Path, data: Dict[str, Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _load_caption_translations(path: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    if not path or not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            out: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for folder_k, folder_v in raw.items():
                if not isinstance(folder_v, dict):
                    continue
                entries: Dict[str, Dict[str, Any]] = {}
                for rel_k, entry in folder_v.items():
                    if not isinstance(entry, dict):
                        continue
                    zh = str(entry.get("zh") or "").strip()
                    ch = str(entry.get("caption_hash") or "").strip()
                    cleared = bool(entry.get("cleared"))
                    if zh:
                        entries[str(rel_k)] = {"zh": zh, "caption_hash": ch}
                    elif cleared and ch:
                        entries[str(rel_k)] = {"zh": "", "caption_hash": ch, "cleared": True}
                if entries:
                    out[str(folder_k)] = entries
            return out
    except Exception:
        pass
    return {}


def _translation_lookup_for_folder(
    all_trans: Dict[str, Dict[str, Dict[str, Any]]],
    folder_key: str,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Return (folder_map, caption_hash_fallback_map) for safe cross-folder matching."""
    folder_map = all_trans.get(folder_key, {})
    hash_fallback: Dict[str, Dict[str, Any]] = {}
    for fk, entries in all_trans.items():
        if fk == folder_key:
            continue
        for entry in entries.values():
            if not isinstance(entry, dict) or entry.get("cleared"):
                continue
            zh = str(entry.get("zh") or "").strip()
            ch = str(entry.get("caption_hash") or "").strip()
            if zh and ch and ch not in hash_fallback:
                hash_fallback[ch] = {"zh": zh, "caption_hash": ch}
    return folder_map, hash_fallback


def _load_translation_lookup(
    path: Path,
    folder_key: str,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    return _translation_lookup_for_folder(_load_caption_translations(path), folder_key)


def _propagate_translations_on_export(
    state: WorkspaceState,
    src_root: Path,
    out_root: Path,
) -> None:
    """Copy matching source-folder translations into exported train/ and val/ folder keys."""
    src_key = _norm_override_key(src_root)
    with state.lock:
        all_trans = _load_caption_translations(state.caption_translations_path)
        src_map = all_trans.get(src_key)
        if not src_map:
            return
        by_basename: Dict[str, Dict[str, Any]] = {}
        by_flat: Dict[str, Dict[str, Any]] = {}
        for rel_k, entry in src_map.items():
            if not isinstance(entry, dict) or entry.get("cleared") or not str(entry.get("zh") or "").strip():
                continue
            base = Path(rel_k).name.lower()
            by_basename.setdefault(base, entry)
            by_flat[re.sub(r"[\\/]+", "__", rel_k).lower()] = entry
        changed = False
        for split in ("train", "val"):
            split_dir = out_root / split
            if not split_dir.exists() or not split_dir.is_dir():
                continue
            dst_key = _norm_override_key(split_dir.resolve())
            dst_map = dict(all_trans.get(dst_key, {}))
            split_changed = False
            for img in scan_images(split_dir, recursive=False):
                dst_rel = img.name.lower()
                if dst_rel in dst_map:
                    continue
                entry = by_flat.get(dst_rel) or by_basename.get(dst_rel)
                if entry:
                    dst_map[dst_rel] = dict(entry)
                    split_changed = True
            if split_changed:
                all_trans[dst_key] = dst_map
                changed = True
        if changed:
            _save_caption_translations(state.caption_translations_path, all_trans)


def _save_caption_translations(path: Path, data: Dict[str, Dict[str, Dict[str, str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _update_caption_translation(
    state: WorkspaceState,
    root: Path,
    rel_path: str,
    zh_text: str,
    caption_text: str,
    tombstone_if_fallback: bool = False,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    folder_key = _norm_override_key(root)
    rel_key = rel_path.replace("\\", "/").lower()
    zh_clean = (zh_text or "").strip()
    cap_hash = _caption_hash(caption_text) if caption_text else ""
    with state.lock:
        all_trans = _load_caption_translations(state.caption_translations_path)
        folder_map = dict(all_trans.get(folder_key, {}))
        _, hash_fallback = _translation_lookup_for_folder(all_trans, folder_key)
        if zh_clean:
            folder_map[rel_key] = {"zh": zh_clean, "caption_hash": cap_hash}
        elif tombstone_if_fallback and cap_hash and cap_hash in hash_fallback:
            folder_map[rel_key] = {"zh": "", "caption_hash": cap_hash, "cleared": True}
        else:
            folder_map.pop(rel_key, None)
        if folder_map:
            all_trans[folder_key] = folder_map
        else:
            all_trans.pop(folder_key, None)
        _save_caption_translations(state.caption_translations_path, all_trans)
        return _translation_lookup_for_folder(all_trans, folder_key)


def _build_item_payload(
    root: Path,
    img_path: Path,
    trigger_word: str = "",
    ignored_map: Optional[Dict[str, str]] = None,
    size_cache: Optional[_ImageSizeCache] = None,
    translations_map: Optional[Dict[str, Dict[str, Any]]] = None,
    hash_fallback_map: Optional[Dict[str, Dict[str, Any]]] = None,
    read_size: bool = True,
) -> Dict[str, Any]:
    rel = img_path.relative_to(root).as_posix()
    txt_path = caption_path_for(img_path)
    exists = txt_path.exists()
    text = read_caption(img_path) if exists else ""
    cur_hash = _caption_hash(text)
    raw_issues = check_caption_issues(text, exists=exists, trigger_word=trigger_word)
    ignored_hash = (ignored_map or {}).get(rel.lower())
    is_ignored = bool(raw_issues and text and ignored_hash and ignored_hash == cur_hash)
    issues = [] if is_ignored else raw_issues
    ignored_issues = raw_issues if is_ignored else []
    trans_entry = (translations_map or {}).get(rel.lower())
    if isinstance(trans_entry, dict) and trans_entry.get("cleared"):
        if str(trans_entry.get("caption_hash") or "") == cur_hash:
            trans_entry = None
        else:
            trans_entry = (hash_fallback_map or {}).get(cur_hash) if text else None
    elif trans_entry is None and text and hash_fallback_map:
        trans_entry = hash_fallback_map.get(cur_hash)
    zh_translation = str(trans_entry.get("zh") or "") if isinstance(trans_entry, dict) else ""
    zh_hash = str(trans_entry.get("caption_hash") or "") if isinstance(trans_entry, dict) else ""
    zh_outdated = bool(zh_translation and zh_hash and zh_hash != cur_hash)
    if size_cache is not None:
        w, h = size_cache.get_or_read(img_path) if read_size else size_cache.peek(img_path)
    elif read_size:
        try:
            w, h = get_image_size(img_path)
        except Exception:
            w, h = 0, 0
    else:
        w, h = 0, 0
    return {
        "rel_path": rel,
        "name": img_path.name,
        "width": w,
        "height": h,
        "has_txt": exists,
        "caption": text,
        "zh_translation": zh_translation,
        "zh_outdated": zh_outdated,
        "char_count": len(text),
        "issues": issues,
        "issue_labels": [ISSUE_LABELS.get(c, c) for c in issues],
        "ignored_issues": ignored_issues,
        "ignored_issue_labels": [ISSUE_LABELS.get(c, c) for c in ignored_issues],
        "issue_ignored": is_ignored,
        "status": "missing" if not text else ("issue" if issues else "ok"),
    }


def _enable_windows_dpi_awareness() -> None:
    """Enable per-monitor DPI awareness on Windows before creating Tk dialogs."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        user32 = getattr(ctypes.windll, "user32", None)
        if user32 is not None and hasattr(user32, "SetProcessDpiAwarenessContext"):
            fn = user32.SetProcessDpiAwarenessContext
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_bool
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
            if fn(ctypes.c_void_p(-4)):
                return
        shcore = getattr(ctypes.windll, "shcore", None)
        if shcore is not None and hasattr(shcore, "SetProcessDpiAwareness"):
            # PROCESS_PER_MONITOR_DPI_AWARE = 2, PROCESS_SYSTEM_DPI_AWARE = 1
            for level in (2, 1):
                if shcore.SetProcessDpiAwareness(level) == 0:
                    return
        if user32 is not None and hasattr(user32, "SetProcessDPIAware"):
            user32.SetProcessDPIAware()
    except (AttributeError, OSError, ValueError):
        pass


def create_app(
    config_path: Optional[Path] = None,
    initial_folder: str = "",
    presets_path: Optional[Path] = None,
) -> FastAPI:
    state = WorkspaceState(
        config_path=config_path,
        initial_folder=initial_folder,
        presets_path=presets_path,
    )
    app = FastAPI(title="LoRA Captioner", version=__version__)

    @app.middleware("http")
    async def _i18n_middleware(request: Request, call_next):
        raw_lang = request.headers.get("X-Lang") or request.headers.get("Accept-Language") or "en"
        token = set_lang(raw_lang)
        try:
            return await call_next(request)
        finally:
            reset_lang(token)

    @app.get("/api/bootstrap")
    def api_bootstrap() -> Dict[str, Any]:
        return {
            "version": __version__,
            "config": state.cfg.to_public_dict(),
            "presets": list_presets_with_meta(state.presets_path),
            "curation_presets": CURATION_PRESETS,
            "folder": str(state.folder) if state.folder else "",
            "recursive": state.recursive,
            "job": state.job.to_dict() if state.job else None,
            "curation_job": state.curation_job.to_dict() if state.curation_job else None,
            "prep_job": state.prep_job.to_dict() if state.prep_job else None,
            "prep_face_job": state.prep_face_job.to_dict() if state.prep_face_job else None,
            "prep_export_job": state.prep_export_job.to_dict() if state.prep_export_job else None,
            "prep_move_job": state.prep_move_job.to_dict() if state.prep_move_job else None,
            "meta_default_rules": lora_meta.DEFAULT_VLM_RULES,
        }

    @app.get("/api/presets")
    def api_list_presets() -> Dict[str, Any]:
        return {"presets": list_presets_with_meta(state.presets_path)}

    @app.post("/api/presets")
    def api_upsert_preset(body: UpsertPresetBody) -> Dict[str, Any]:
        try:
            saved = upsert_local_preset(body.model_dump(), extra_path=state.presets_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "preset": saved.to_dict(),
            "presets": list_presets_with_meta(state.presets_path),
        }

    @app.delete("/api/presets/{preset_id}")
    def api_delete_preset(preset_id: str) -> Dict[str, Any]:
        try:
            outcome = delete_local_preset(preset_id, extra_path=state.presets_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if outcome == "deleted" and state.cfg.default_preset == preset_id:
            state.cfg.default_preset = "krea2_character"
            save_config(state.cfg, state.config_path)
        return {
            "outcome": outcome,
            "presets": list_presets_with_meta(state.presets_path),
        }

    @app.get("/api/config")
    def api_get_config() -> Dict[str, Any]:
        return state.cfg.to_public_dict()

    @app.post("/api/config")
    def api_save_config(body: ConfigUpdateBody) -> Dict[str, Any]:
        updates = body.model_dump(exclude_none=True)
        if updates.get("api_key") == "****":
            updates.pop("api_key", None)
        merged = state.cfg.to_dict()
        for k, v in updates.items():
            merged[k] = v
        state.cfg = AppConfig.from_dict(merged)
        save_config(state.cfg, state.config_path)
        return state.cfg.to_public_dict()

    @app.get("/api/models")
    def api_models(api_url: Optional[str] = None, api_key: Optional[str] = None) -> Dict[str, Any]:
        url = api_url or state.cfg.api_url
        key = api_key if (api_key and api_key != "****") else state.cfg.api_key
        try:
            models = list_models(url, key, timeout_sec=min(20, state.cfg.timeout_sec))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"models": models}

    @app.post("/api/pick-folder")
    def api_pick_folder() -> Dict[str, str]:
        try:
            _enable_windows_dpi_awareness()
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askdirectory(
                title=tr("Select image dataset folder", "选择图片数据集文件夹")
            )
            root.destroy()
            return {"folder": selected or ""}
        except Exception as exc:
            raise HTTPException(
                status_code=501,
                detail=tr(
                    f"System folder picker unavailable; paste path directly: {exc}",
                    f"系统弹窗不可用，请直接粘贴路径: {exc}",
                ),
            ) from exc

    @app.post("/api/folder/open")
    def api_open_folder(body: OpenFolderBody) -> Dict[str, Any]:
        raw = (body.folder or "").strip().strip('"')
        if not raw:
            raise HTTPException(status_code=400, detail=tr("Please enter a folder path.", "请输入文件夹路径。"))
        root = Path(raw).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise HTTPException(
                status_code=404,
                detail=tr(f"Directory does not exist: {root}", f"目录不存在: {root}"),
            )
        images = scan_images(root, recursive=body.recursive)
        same_folder = state.folder is not None and state.folder == root
        state.folder = root
        state.recursive = body.recursive
        state.trigger_word = body.trigger_word or ""
        if not same_folder:
            state.curation_csv_path, state.curation_selection_path = default_curation_paths(root)
            if state.prep_folder != root:
                state.prep_items = []
                state.prep_folder = None
                state.prep_sample_options = PrepSampleOptions()
                state.prep_face_ref_paths = []
        state.cfg.add_recent_folder(str(root))
        save_config(state.cfg, state.config_path)
        folder_key = _norm_override_key(root)
        ignored_map = _load_caption_overrides(state.caption_overrides_path).get(folder_key, {})
        trans_map, trans_fallback = _load_translation_lookup(state.caption_translations_path, folder_key)
        items = [
            _build_item_payload(
                root,
                p,
                state.trigger_word,
                ignored_map,
                state.size_cache,
                trans_map,
                trans_fallback,
                read_size=False,
            )
            for p in images
        ]
        return {
            "folder": str(root),
            "recursive": body.recursive,
            "total": len(items),
            "recent_folders": state.cfg.recent_folders,
            "items": items,
        }

    @app.get("/api/dataset")
    def api_get_dataset(trigger_word: str = Query(default="")) -> Dict[str, Any]:
        root = state.require_folder()
        tw = trigger_word if trigger_word != "" else state.trigger_word
        images = scan_images(root, recursive=state.recursive)
        folder_key = _norm_override_key(root)
        ignored_map = _load_caption_overrides(state.caption_overrides_path).get(folder_key, {})
        trans_map, trans_fallback = _load_translation_lookup(state.caption_translations_path, folder_key)
        items = [
            _build_item_payload(
                root,
                p,
                tw,
                ignored_map,
                state.size_cache,
                trans_map,
                trans_fallback,
                read_size=False,
            )
            for p in images
        ]
        return {"folder": str(root), "total": len(items), "items": items}

    @app.get("/api/image")
    def api_image(path: str = Query(...)) -> Response:
        root = state.require_folder()
        try:
            target = resolve_safe_path(root, path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=tr("Image not found.", "图片不存在。"))
        return FileResponse(target)

    @app.get("/api/thumb")
    def api_thumb(request: Request = None, path: str = Query(...)) -> Response:  # type: ignore[assignment]
        root = state.require_folder()
        try:
            target = resolve_safe_path(root, path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=tr("Image not found.", "图片不存在。"))
        max_side = 420
        try:
            st = target.stat()
        except OSError as exc:
            raise HTTPException(status_code=404, detail=tr("Image not found.", "图片不存在。")) from exc
        etag = f'"{st.st_size:x}-{st.st_mtime_ns:x}-{max_side}"'
        headers = {
            "Cache-Control": "public, max-age=300",
            "ETag": etag,
        }
        inm = request.headers.get("if-none-match") if request is not None else None
        if inm and etag in [part.strip() for part in inm.split(",")]:
            return Response(status_code=304, headers={**headers, "X-Thumb-Cache": "304"})
        cache_key = (str(target), st.st_size, st.st_mtime_ns, max_side)
        cached, cache_source = state.thumb_cache.get_with_source(cache_key)
        if cached is not None:
            data, mime, cached_etag = cached
            headers["ETag"] = cached_etag
            headers["X-Thumb-Cache"] = cache_source
            return Response(content=data, media_type=mime, headers=headers)
        try:
            data, mime = make_thumbnail_bytes(target, max_side=max_side)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=tr(f"Failed to generate thumbnail: {exc}", f"生成缩略图失败: {exc}"),
            ) from exc
        state.size_cache.get_or_read(target)
        state.thumb_cache.put(cache_key, data, mime, etag)
        headers["X-Thumb-Cache"] = "MISS"
        return Response(
            content=data,
            media_type=mime,
            headers=headers,
        )

    @app.post("/api/caption/save")
    def api_save_caption(body: SaveCaptionBody) -> Dict[str, Any]:
        root = state.require_folder()
        try:
            target = resolve_safe_path(root, body.rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists():
            raise HTTPException(status_code=404, detail=tr("Image not found.", "对应图片不存在。"))
        write_caption_atomic(target, body.caption)
        folder_key = _norm_override_key(root)
        ignored_map = _load_caption_overrides(state.caption_overrides_path).get(folder_key, {})
        trans_map, trans_fallback = _load_translation_lookup(state.caption_translations_path, folder_key)
        return _build_item_payload(root, target, body.trigger_word or state.trigger_word, ignored_map, state.size_cache, trans_map, trans_fallback)

    @app.post("/api/caption/ignore-issues")
    def api_caption_ignore_issues(body: CaptionIgnoreIssuesBody) -> Dict[str, Any]:
        root = state.require_folder()
        try:
            target = resolve_safe_path(root, body.rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists():
            raise HTTPException(status_code=404, detail=tr("Image not found.", "对应图片不存在。"))
        rel = target.relative_to(root).as_posix()
        rel_key = rel.lower()
        folder_key = _norm_override_key(root)
        with state.lock:
            all_overrides = _load_caption_overrides(state.caption_overrides_path)
            folder_map = dict(all_overrides.get(folder_key, {}))
            if body.ignore:
                text = read_caption(target)
                if not text:
                    raise HTTPException(
                        status_code=400,
                        detail=tr("Cannot mark an uncaptioned image as OK.", "未标注图片不能标记为正常。"),
                    )
                folder_map[rel_key] = _caption_hash(text)
            else:
                folder_map.pop(rel_key, None)
            if folder_map:
                all_overrides[folder_key] = folder_map
            else:
                all_overrides.pop(folder_key, None)
            _save_caption_overrides(state.caption_overrides_path, all_overrides)
        trans_map, trans_fallback = _load_translation_lookup(state.caption_translations_path, folder_key)
        return {
            "ok": True,
            "item": _build_item_payload(root, target, body.trigger_word or state.trigger_word, folder_map, state.size_cache, trans_map, trans_fallback),
        }

    @app.post("/api/caption/clear-translation")
    def api_clear_translation(body: ClearTranslationBody) -> Dict[str, Any]:
        root = state.require_folder()
        try:
            target = resolve_safe_path(root, body.rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists():
            raise HTTPException(status_code=404, detail=tr("Image not found.", "对应图片不存在。"))
        rel = target.relative_to(root).as_posix()
        folder_key = _norm_override_key(root)
        cur_caption = read_caption(target)
        trans_map, trans_fallback = _update_caption_translation(
            state, root, rel, "", cur_caption, tombstone_if_fallback=True
        )
        ignored_map = _load_caption_overrides(state.caption_overrides_path).get(folder_key, {})
        return {
            "ok": True,
            "item": _build_item_payload(root, target, body.trigger_word or state.trigger_word, ignored_map, state.size_cache, trans_map, trans_fallback),
        }

    @app.post("/api/image/delete")
    def api_delete_image(body: DeleteImageBody) -> Dict[str, Any]:
        root = state.require_folder()
        with state.lock:
            if (state.job and state.job.status == "running") or (
                state.curation_job and state.curation_job.status == "running"
            ):
                raise HTTPException(
                    status_code=409,
                    detail=tr(
                        "A batch job is currently running. Stop it before deleting images.",
                        "当前有正在运行的批处理任务，请先停止后再删除图片。",
                    ),
                )
        try:
            target = resolve_safe_path(root, body.rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=tr("Image not found.", "图片不存在。"))
        if target.suffix.lower() not in IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=tr("Only supported image files can be deleted.", "只能删除受支持的图片文件。"),
            )

        rel = target.relative_to(root).as_posix()
        rel_key = rel.replace("\\", "/").strip().lower()
        base_key = target.name.strip().lower()
        is_top_level = target.parent.resolve() == root.resolve()

        deleted_sidecar = False
        try:
            orig_st = target.stat()
            target.unlink()
            state.size_cache.invalidate_path(target)
            state.thumb_cache.invalidate_path(target, size=orig_st.st_size, mtime_ns=orig_st.st_mtime_ns)
            if body.delete_sidecar:
                sidecar = caption_path_for(target)
                if sidecar.exists() and sidecar.is_file():
                    sidecar.unlink()
                    deleted_sidecar = True
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=tr(f"Failed to delete file: {exc}", f"删除文件失败: {exc}"),
            ) from exc

        _update_caption_translation(state, root, rel, "", "")

        csv_cleaned = False
        decision_cleaned = False
        csv_p, sel_p = state.ensure_curation_paths(root)
        if csv_p.exists():
            csv_rows = load_curation_csv(csv_p)
            removed = csv_rows.pop(rel_key, None) is not None
            if is_top_level and base_key != rel_key:
                removed = (csv_rows.pop(base_key, None) is not None) or removed
            if removed:
                save_curation_csv_atomic(csv_p, list(csv_rows.values()))
                csv_cleaned = True
        if sel_p.exists():
            decisions = load_decisions(sel_p)
            removed = decisions.pop(rel_key, None) is not None
            if is_top_level and base_key != rel_key:
                removed = (decisions.pop(base_key, None) is not None) or removed
            if removed:
                save_decisions_atomic(sel_p, decisions)
                decision_cleaned = True

        return {
            "ok": True,
            "rel_path": rel,
            "deleted_sidecar": deleted_sidecar,
            "csv_cleaned": csv_cleaned,
            "decision_cleaned": decision_cleaned,
        }

    def _prepare_recaption(body: RecaptionOneBody) -> Tuple[Path, Path, CaptionOptions, AppConfig, str, str]:
        root = state.require_folder()
        try:
            target = resolve_safe_path(root, body.rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists():
            raise HTTPException(status_code=404, detail=tr("Image not found.", "对应图片不存在。"))
        reasoning_budget = (
            None
            if body.reasoning_budget_tokens is None
            else max(0, min(65536, int(body.reasoning_budget_tokens)))
        )
        opts = CaptionOptions(
            folder=str(root),
            preset_id=body.preset_id,
            trigger_word=body.trigger_word,
            trigger_mode=body.trigger_mode,
            trigger_separator=body.trigger_separator,
            system_prompt=body.system_prompt,
            user_prompt=body.user_prompt,
            extra_instructions=body.extra_instructions,
            overwrite=True,
            skip_existing=False,
            disable_reasoning=bool(body.disable_reasoning),
            reasoning_budget_tokens=reasoning_budget,
            include_zh_translation=bool(body.include_zh_translation),
            revision_feedback=(body.revision_feedback or "").strip(),
            current_caption=body.current_caption or "",
        )
        try:
            sys_p, usr_p = resolve_prompts(opts, presets_path=state.presets_path)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        cfg_dict = state.cfg.to_dict()
        if body.max_image_side is not None:
            cfg_dict["max_image_side"] = max(0, int(body.max_image_side))
        if body.temperature is not None:
            cfg_dict["temperature"] = max(0.0, min(2.0, float(body.temperature)))
        if body.max_tokens is not None:
            cfg_dict["max_tokens"] = max(64, min(16384, int(body.max_tokens)))
        cfg_snapshot = AppConfig.from_dict(cfg_dict)
        return root, target, opts, cfg_snapshot, sys_p, usr_p

    def _run_recaption_core(
        root: Path,
        target: Path,
        opts: CaptionOptions,
        cfg_snapshot: AppConfig,
        sys_p: str,
        usr_p: str,
        trigger_word: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[Optional[Dict[str, Any]], str, str]:
        res = caption_single_image(root, target, cfg_snapshot, opts, sys_p, usr_p, cancel_event=cancel_event)
        if res.status == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
            return None, "cancelled", ""
        if res.status == "error":
            with state.lock:
                if state.job and Path(state.job.folder).resolve() == root:
                    state.job.item_statuses[res.rel_path] = "error"
            return None, "error", res.error
        trans_map, trans_fallback = _update_caption_translation(
            state, root, res.rel_path, res.zh_translation, res.caption, tombstone_if_fallback=True
        )
        with state.lock:
            if state.job and Path(state.job.folder).resolve() == root:
                state.job.item_statuses[res.rel_path] = "done"
                if state.job.status == "running":
                    state.job.manually_recaptioned.add(res.rel_path)
        ignored_map = _load_caption_overrides(state.caption_overrides_path).get(_norm_override_key(root), {})
        payload = {
            "result": res.to_dict(),
            "item": _build_item_payload(root, target, trigger_word, ignored_map, state.size_cache, trans_map, trans_fallback),
        }
        return payload, "done", ""

    def _serialize_recaption_task_locked(task: RecaptionTask, now: float) -> Dict[str, Any]:
        queue_list = list(state.recaption_queue)
        queue_position = 0
        ahead_count = 0
        blocking_item = ""
        waiting_for_batch = False
        if task.status == "queued":
            try:
                idx = queue_list.index(task)
            except ValueError:
                idx = 0
            queue_position = idx + 1
            if state.recaption_active is not None:
                blocking_item = state.recaption_active.rel_path
            elif state.recaption_batch_active and state.recaption_batch_workers == 1 and state.recaption_batch_current:
                waiting_for_batch = True
                blocking_item = state.recaption_batch_current
            ahead_count = idx + (1 if blocking_item else 0)
        wait_sec = round(max(0.0, (task.started_at or task.finished_at or now) - task.queued_at), 1)
        elapsed_sec = (
            round(max(0.0, (task.finished_at or now) - task.started_at), 1)
            if task.started_at is not None
            else 0.0
        )
        return {
            "task_id": task.task_id,
            "folder": task.folder,
            "rel_path": task.rel_path,
            "feedback": task.feedback,
            "status": task.status,
            "queue_position": queue_position,
            "ahead_count": ahead_count,
            "blocking_item": blocking_item,
            "waiting_for_batch": waiting_for_batch,
            "wait_sec": wait_sec,
            "elapsed_sec": elapsed_sec,
            "error": task.error,
            "result": task.result if task.status == "done" else None,
        }

    def _prune_recaption_history_locked() -> None:
        finished = [
            t
            for t in state.recaption_tasks_by_id.values()
            if t.status in ("done", "error", "cancelled")
        ]
        if len(finished) <= 80:
            return
        finished.sort(key=lambda t: t.finished_at or t.queued_at)
        for old in finished[: len(finished) - 80]:
            state.recaption_tasks_by_id.pop(old.task_id, None)

    def _execute_recaption_task(task: RecaptionTask) -> None:
        try:
            assert task.runner is not None
            payload, final_status, err_msg = task.runner(task.cancel_event)
        except Exception as exc:
            payload, final_status, err_msg = None, "error", str(exc)
        with state.lock:
            task.status = final_status
            task.error = err_msg
            task.result = payload
            task.finished_at = time.time()
            if state.recaption_active is task:
                state.recaption_active = None
            _prune_recaption_history_locked()
            state.recaption_cond.notify_all()

    def _drain_recaption_queue_inline() -> None:
        """Called by single-worker batch loop to preemptively run queued single-image tasks."""
        while True:
            with state.lock:
                while state.recaption_active is not None:
                    state.recaption_cond.wait(timeout=0.2)
                task: Optional[RecaptionTask] = None
                while state.recaption_queue:
                    cand = state.recaption_queue.popleft()
                    if cand.cancel_event.is_set() or cand.status == "cancelled":
                        cand.status = "cancelled"
                        cand.finished_at = cand.finished_at or time.time()
                        continue
                    task = cand
                    task.status = "running"
                    task.started_at = time.time()
                    state.recaption_active = task
                    break
                if task is None:
                    return
            _execute_recaption_task(task)

    def _ensure_recaption_worker() -> None:
        with state.lock:
            if state.recaption_worker_running:
                return
            if state.recaption_batch_active and state.recaption_batch_workers == 1:
                return
            if not state.recaption_queue:
                return
            state.recaption_worker_running = True

        def _standalone_worker() -> None:
            try:
                while True:
                    with state.lock:
                        if state.recaption_batch_active and state.recaption_batch_workers == 1:
                            return
                        task: Optional[RecaptionTask] = None
                        while state.recaption_queue:
                            cand = state.recaption_queue.popleft()
                            if cand.cancel_event.is_set() or cand.status == "cancelled":
                                cand.status = "cancelled"
                                cand.finished_at = cand.finished_at or time.time()
                                continue
                            task = cand
                            task.status = "running"
                            task.started_at = time.time()
                            state.recaption_active = task
                            break
                        if task is None:
                            return
                    _execute_recaption_task(task)
            finally:
                with state.lock:
                    state.recaption_worker_running = False
                    state.recaption_cond.notify_all()

        threading.Thread(target=_standalone_worker, daemon=True).start()

    @app.post("/api/caption/one")
    def api_caption_one(body: RecaptionOneBody) -> Dict[str, Any]:
        root, target, opts, cfg_snapshot, sys_p, usr_p = _prepare_recaption(body)
        payload, status, err_msg = _run_recaption_core(
            root, target, opts, cfg_snapshot, sys_p, usr_p, body.trigger_word
        )
        if status == "error":
            raise HTTPException(status_code=502, detail=err_msg)
        assert payload is not None
        return payload

    @app.post("/api/caption/one/enqueue")
    def api_caption_one_enqueue(body: RecaptionOneBody) -> Dict[str, Any]:
        root, target, opts, cfg_snapshot, sys_p, usr_p = _prepare_recaption(body)
        rel_path = target.relative_to(root).as_posix()
        root_str = str(root)
        with state.lock:
            now = time.time()
            # Return existing queued/running task for the same image so double clicks don't duplicate work.
            if state.recaption_active and state.recaption_active.folder == root_str and state.recaption_active.rel_path == rel_path:
                return {
                    "already_queued": True,
                    "task": _serialize_recaption_task_locked(state.recaption_active, now),
                }
            for existing in state.recaption_queue:
                if existing.folder == root_str and existing.rel_path == rel_path:
                    return {
                        "already_queued": True,
                        "task": _serialize_recaption_task_locked(existing, now),
                    }

            def _wrapped_runner(ev: threading.Event) -> Tuple[Optional[Dict[str, Any]], str, str]:
                return _run_recaption_core(
                    root, target, opts, cfg_snapshot, sys_p, usr_p, body.trigger_word, cancel_event=ev
                )

            task = RecaptionTask(
                task_id=uuid.uuid4().hex[:12],
                folder=root_str,
                rel_path=rel_path,
                feedback=opts.revision_feedback,
                status="queued",
                runner=_wrapped_runner,
            )
            state.recaption_queue.append(task)
            state.recaption_tasks_by_id[task.task_id] = task
            serialized = _serialize_recaption_task_locked(task, now)

        _ensure_recaption_worker()
        return {"already_queued": False, "task": serialized}

    @app.get("/api/caption/recaption/queue")
    def api_recaption_queue() -> Dict[str, Any]:
        with state.lock:
            now = time.time()
            active_folder = str(state.folder) if state.folder else ""
            tasks = [
                _serialize_recaption_task_locked(t, now)
                for t in state.recaption_tasks_by_id.values()
                if not active_folder or t.folder == active_folder
            ]
            # Sort active/queued first in queue order, then recent finished.
            order = {"running": 0, "queued": 1, "error": 2, "cancelled": 3, "done": 4}
            tasks.sort(key=lambda x: (order.get(x["status"], 9), x["queue_position"]))
            return {
                "tasks": tasks,
                "batch_running": bool(state.recaption_batch_active),
                "batch_workers": int(state.recaption_batch_workers),
                "batch_current": state.recaption_batch_current,
            }

    @app.post("/api/caption/recaption/cancel")
    def api_recaption_cancel(body: CancelRecaptionBody) -> Dict[str, Any]:
        tid = (body.task_id or "").strip()
        with state.lock:
            task = state.recaption_tasks_by_id.get(tid)
            if not task:
                return {"ok": False, "message": tr("Task not found.", "未找到对应重打任务。")}
            if task.status in ("done", "error", "cancelled"):
                return {"ok": False, "message": tr("Task already finished.", "任务已结束。")}
            task.cancel_event.set()
            if task.status == "queued":
                try:
                    state.recaption_queue.remove(task)
                except ValueError:
                    pass
                task.status = "cancelled"
                task.finished_at = time.time()
                _prune_recaption_history_locked()
            state.recaption_cond.notify_all()
            return {"ok": True, "task": _serialize_recaption_task_locked(task, time.time())}

    @app.post("/api/jobs/start")
    def api_start_job(body: StartJobBody) -> Dict[str, Any]:
        with state.lock:
            if state.job and state.job.status == "running":
                raise HTTPException(
                    status_code=409,
                    detail=tr(
                        "A batch captioning job is already running. Wait for it to finish or stop it first.",
                        "当前已有批量打标任务正在运行，请先等待完成或点击停止。",
                    ),
                )

            if body.folder:
                root = Path(body.folder).expanduser().resolve()
                if not root.exists() or not root.is_dir():
                    raise HTTPException(
                        status_code=404,
                        detail=tr(f"Directory does not exist: {root}", f"目录不存在: {root}"),
                    )
                state.folder = root
            else:
                root = state.require_folder()

            recursive = state.recursive if body.recursive is None else body.recursive
            state.recursive = recursive
            state.trigger_word = body.trigger_word or ""

            if not (state.cfg.model or "").strip():
                raise HTTPException(
                    status_code=400,
                    detail=tr(
                        "Please configure a VLM model ID in Settings first.",
                        "请先在设置中配置 VLM 模型名（model）。",
                    ),
                )

            images = scan_images(root, recursive=recursive)
            if body.only_rel_paths is not None:
                wanted = {p.replace("\\", "/").lower() for p in body.only_rel_paths}
                images = [p for p in images if p.relative_to(root).as_posix().lower() in wanted]
            job = JobState(
                job_id=uuid.uuid4().hex[:10],
                folder=str(root),
                total=len(images),
                item_statuses={p.relative_to(root).as_posix(): "pending" for p in images},
            )

            state.job = job

        reasoning_budget = (
            None
            if body.reasoning_budget_tokens is None
            else max(0, min(65536, int(body.reasoning_budget_tokens)))
        )
        opts = CaptionOptions(
            folder=str(root),
            preset_id=body.preset_id,
            trigger_word=body.trigger_word,
            trigger_mode=body.trigger_mode,
            trigger_separator=body.trigger_separator,
            system_prompt=body.system_prompt,
            user_prompt=body.user_prompt,
            extra_instructions=body.extra_instructions,
            recursive=recursive,
            skip_existing=not body.overwrite,
            overwrite=body.overwrite,
            concurrency=body.concurrency or state.cfg.concurrency,
            disable_reasoning=bool(body.disable_reasoning),
            reasoning_budget_tokens=reasoning_budget,
            include_zh_translation=bool(body.include_zh_translation),
        )
        cfg_dict = state.cfg.to_dict()
        if body.max_image_side is not None:
            cfg_dict["max_image_side"] = max(0, int(body.max_image_side))
        if body.temperature is not None:
            cfg_dict["temperature"] = max(0.0, min(2.0, float(body.temperature)))
        if body.max_tokens is not None:
            cfg_dict["max_tokens"] = max(64, min(16384, int(body.max_tokens)))
        cfg_snapshot = AppConfig.from_dict(cfg_dict)

        workers = max(1, min(16, int(opts.concurrency or cfg_snapshot.concurrency or 1)))
        with state.lock:
            state.recaption_batch_active = True
            state.recaption_batch_workers = workers
            state.recaption_batch_current = ""

        def _worker() -> None:
            def _before_item(img_path: Path) -> bool:
                rel_path = img_path.relative_to(root).as_posix()
                if workers == 1:
                    with state.lock:
                        state.recaption_batch_current = ""
                    _drain_recaption_queue_inline()
                with state.lock:
                    if rel_path in job.manually_recaptioned:
                        return False
                    if workers == 1:
                        state.recaption_batch_current = rel_path
                return True

            def _progress(res: ItemResult, done_n: int, total_n: int) -> None:
                if res.status == "done":
                    _update_caption_translation(state, root, res.rel_path, res.zh_translation, res.caption)
                with state.lock:
                    if workers == 1 and state.recaption_batch_current == res.rel_path:
                        state.recaption_batch_current = ""
                    job.completed = max(job.completed, done_n)
                    job.total = total_n
                    if res.status != "cancelled":
                        job.current = res.rel_path
                    if res.status == "done":
                        job.done += 1
                    elif res.status == "skipped":
                        job.skipped += 1
                    elif res.status == "error":
                        job.failed += 1
                        job.last_error = f"{res.rel_path}: {res.error}"
                    elif res.status == "cancelled":
                        job.cancelled += 1
                    if res.status == "skipped" and res.rel_path in job.manually_recaptioned:
                        job.item_statuses[res.rel_path] = "done"
                    else:
                        job.item_statuses[res.rel_path] = res.status
                    job.recent_updates.append(
                        {
                            "rel_path": res.rel_path,
                            "status": res.status,
                            "caption": res.caption,
                            "error": res.error,
                        }
                    )

            try:
                run_batch(
                    cfg_snapshot,
                    opts,
                    progress_cb=_progress,
                    cancel_event=job.cancel_event,
                    images=images,
                    presets_path=state.presets_path,
                    before_item_cb=_before_item,
                )
                with state.lock:
                    job.status = "cancelled" if job.cancel_event.is_set() else "done"
                    job.finished_at = time.time()
            except Exception as exc:
                with state.lock:
                    job.status = "error"
                    job.last_error = str(exc)
                    job.finished_at = time.time()
            finally:
                with state.lock:
                    state.recaption_batch_active = False
                    state.recaption_batch_current = ""
                    state.recaption_cond.notify_all()
                _ensure_recaption_worker()

        threading.Thread(target=_worker, daemon=True).start()
        return job.to_dict()

    @app.get("/api/jobs/current")
    def api_current_job() -> Dict[str, Any]:
        with state.lock:
            return {
                "job": state.job.to_dict() if state.job else None,
                "recaption_queue_len": len(state.recaption_queue),
                "recaption_batch_current": state.recaption_batch_current,
            }

    @app.post("/api/jobs/cancel")
    def api_cancel_job() -> Dict[str, Any]:
        with state.lock:
            if not state.job or state.job.status != "running":
                return {"ok": False, "message": tr("No job is currently running.", "当前没有运行中的任务。")}
            state.job.cancel_event.set()
            return {"ok": True}

    @app.get("/api/qc")
    def api_qc(
        trigger_word: str = Query(default=""),
        min_chars: int = Query(default=20, ge=1),
        max_chars: int = Query(default=1200, ge=0),
    ) -> Dict[str, Any]:
        root = state.require_folder()
        images = scan_images(root, recursive=state.recursive)
        report = run_qc(
            root=root,
            images=images,
            trigger_word=trigger_word or state.trigger_word,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        return report.to_dict()

    @app.post("/api/bulk-edit")
    def api_bulk_edit(body: BulkEditBody) -> Dict[str, Any]:
        root = state.require_folder()
        images = scan_images(root, recursive=state.recursive)
        try:
            result = bulk_edit_captions(
                root=root,
                images=images,
                find=body.find,
                replace=body.replace,
                use_regex=body.use_regex,
                prepend_trigger=body.prepend_trigger,
                separator=body.separator,
                remove_phrases=body.remove_phrases,
                dry_run=body.dry_run,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=tr(f"Bulk edit failed: {exc}", f"批量编辑失败: {exc}"),
            ) from exc
        return result

    # ---------------- Preprocessing / Dedupe Workbench API ----------------

    def _prep_snapshot_response(root: Path) -> Dict[str, Any]:
        with state.lock:
            same = (
                state.prep_folder is not None
                and state.prep_folder == root
                and state.prep_recursive == state.recursive
            )
            items = list(state.prep_items) if same else []
            scan_opts = state.prep_scan_options
            sample_opts = state.prep_sample_options
            ref_paths = list(state.prep_face_ref_paths) if same else []
            job_dict = state.prep_job.to_dict() if state.prep_job else None
            face_job_dict = state.prep_face_job.to_dict() if state.prep_face_job else None
            face_install_dict = state.prep_face_install_job.to_dict() if state.prep_face_install_job else None
            export_job_dict = state.prep_export_job.to_dict() if state.prep_export_job else None
            export_res_dict = dict(state.prep_export_result) if same and state.prep_export_result else None
            move_job_dict = state.prep_move_job.to_dict() if state.prep_move_job else None
            move_res_dict = dict(state.prep_move_result) if same and state.prep_move_result else None
        snap = build_prep_snapshot(
            root=root,
            items=items,
            recursive=state.recursive,
            scan_options=scan_opts,
            sample_options=sample_opts,
            face_ref_paths=ref_paths,
            include_face_backend=False,
        )
        snap["default_export_dir"] = str(PROJECT_ROOT / "datasets" / "raw" / f"{root.name}_prep")
        snap["default_dupes_dir"] = str(root.parent / f"{root.name}_dupes")
        snap["job"] = job_dict
        snap["face_job"] = face_job_dict
        snap["face_install_job"] = face_install_dict
        snap["export_job"] = export_job_dict
        snap["export_result"] = export_res_dict
        snap["move_job"] = move_job_dict
        snap["move_result"] = move_res_dict
        return snap

    @app.get("/api/prep/state")
    def api_prep_state() -> Dict[str, Any]:
        root = state.require_folder()
        return _prep_snapshot_response(root)

    @app.post("/api/prep/scan")
    def api_prep_scan(body: PrepScanBody) -> Dict[str, Any]:
        with state.lock:
            if state.prep_job and state.prep_job.status == "running":
                raise HTTPException(
                    status_code=409,
                    detail=tr(
                        "A preprocessing scan is already running. Wait for it to finish or stop it first.",
                        "当前已有预处理去重扫描正在运行，请先等待完成或停止。",
                    ),
                )
            if body.folder:
                root = Path(body.folder).expanduser().resolve()
                if not root.exists() or not root.is_dir():
                    raise HTTPException(
                        status_code=404,
                        detail=tr(f"Directory does not exist: {root}", f"目录不存在: {root}"),
                    )
                state.folder = root
            else:
                root = state.require_folder()

            recursive = state.recursive if body.recursive is None else bool(body.recursive)
            state.recursive = recursive
            images = scan_images(root, recursive=recursive)
            if not images:
                raise HTTPException(
                    status_code=400,
                    detail=tr(
                        "No supported images found in this folder (enable Subfolders if images are nested).",
                        "当前目录未找到支持的图片（若图片在子目录中，请勾选「子目录」）。",
                    ),
                )

            scan_opts = PrepScanOptions(
                dhash_threshold=max(0, min(20, int(body.dhash_threshold))),
                exact_only=bool(body.exact_only),
            )
            sample_opts = (
                state.prep_sample_options
                if state.prep_folder == root and state.prep_recursive == recursive
                else PrepSampleOptions()
            )
            state.prep_scan_options = scan_opts
            state.prep_sample_options = sample_opts

            job = JobState(
                job_id=uuid.uuid4().hex[:12],
                folder=str(root),
                total=len(images),
            )
            state.prep_job = job

        def _worker() -> None:
            def _progress(done_n: int, total_n: int, rel_path: str, status: str) -> None:
                with state.lock:
                    job.completed = max(job.completed, done_n)
                    job.total = total_n
                    job.current = rel_path
                    if status == "done":
                        job.done += 1
                    elif status == "failed":
                        job.failed += 1
                        job.last_error = rel_path
                    elif status == "skipped":
                        job.skipped += 1

            try:
                analyzed, cancelled = analyze_images(
                    root=root,
                    image_paths=images,
                    options=scan_opts,
                    cancel_event=job.cancel_event,
                    progress_cb=_progress,
                )
                with state.lock:
                    if cancelled or job.cancel_event.is_set():
                        job.status = "cancelled"
                    else:
                        apply_sampling_rules(analyzed, sample_opts)
                        state.prep_folder = root
                        state.prep_recursive = recursive
                        state.prep_items = analyzed
                        job.status = "done"
                    job.finished_at = time.time()
            except Exception as exc:
                with state.lock:
                    job.status = "error"
                    job.last_error = str(exc)
                    job.finished_at = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return job.to_dict()

    @app.get("/api/prep/job")
    def api_prep_job() -> Dict[str, Any]:
        with state.lock:
            return {"job": state.prep_job.to_dict() if state.prep_job else None}

    @app.post("/api/prep/cancel")
    def api_prep_cancel() -> Dict[str, Any]:
        with state.lock:
            if not state.prep_job or state.prep_job.status != "running":
                return {
                    "ok": False,
                    "message": tr("No preprocessing scan is currently running.", "当前没有运行中的预处理扫描。"),
                }
            state.prep_job.cancel_event.set()
            return {"ok": True}

    @app.post("/api/prep/sample")
    def api_prep_sample(body: PrepSampleBody) -> Dict[str, Any]:
        root = state.require_folder()
        need_init = False
        recursive = state.recursive
        with state.lock:
            if not state.prep_items or state.prep_folder != root or state.prep_recursive != recursive:
                need_init = True
        if need_init:
            images = scan_images(root, recursive=recursive)
            if not images:
                raise HTTPException(
                    status_code=400,
                    detail=tr(
                        "No supported images found in this folder (enable Subfolders if images are nested).",
                        "当前目录未找到支持的图片（若图片在子目录中，请勾选「子目录」）。",
                    ),
                )
            base_items = build_base_prep_items(root, images, with_metrics=True)
            with state.lock:
                state.prep_items = base_items
                state.prep_folder = root
                state.prep_recursive = recursive
        with state.lock:
            if any(not it.error and it.dhash_int is None for it in state.prep_items):
                ensure_prep_metrics(root, state.prep_items)
            sample_opts = PrepSampleOptions(
                target_total=max(0, int(body.target_total or 0)),
                default_dir_cap=max(0, int(body.default_dir_cap or 0)),
                landscape_ratio_pct=max(0.0, min(100.0, float(body.landscape_ratio_pct or 0.0))),
                drop_blur_pct=max(0.0, min(80.0, float(body.drop_blur_pct or 0.0))),
                strategy="sharpness" if body.strategy == "sharpness" else "fps",
                excluded_dirs=[str(x) for x in (body.excluded_dirs or [])],
                dir_quotas={str(k): max(0, int(v)) for k, v in (body.dir_quotas or {}).items()},
                drop_no_face=bool(body.drop_no_face),
                drop_multi_face=bool(body.drop_multi_face),
                min_face_sim=max(0.0, min(1.0, float(body.min_face_sim or 0.0))),
                min_face_area_pct=max(0.0, min(100.0, float(body.min_face_area_pct or 0.0))),
                max_abs_yaw=max(0.0, min(180.0, float(body.max_abs_yaw or 0.0))),
            )
            state.prep_sample_options = sample_opts
            apply_sampling_rules(state.prep_items, sample_opts)
        return _prep_snapshot_response(root)

    @app.post("/api/prep/decision")
    def api_prep_decision(body: PrepDecisionBody) -> Dict[str, Any]:
        root = state.require_folder()
        action = (body.action or "").strip().lower()
        if action not in ("keep", "skip", "clear", "promote"):
            raise HTTPException(
                status_code=400,
                detail=tr(f"Invalid action: {action}", f"非法操作: {action}"),
            )
        with state.lock:
            if not state.prep_items or state.prep_folder != root:
                raise HTTPException(
                    status_code=400,
                    detail=tr("Please run a dedupe scan first.", "请先执行一次去重扫描。"),
                )
            by_rel = {it.rel_path: it for it in state.prep_items}
            if action == "promote":
                if not body.rel_paths:
                    raise HTTPException(status_code=400, detail=tr("No image specified.", "未指定图片。"))
                target = by_rel.get(body.rel_paths[0].replace("\\", "/"))
                if not target:
                    raise HTTPException(status_code=404, detail=tr("Image not found in scan results.", "扫描结果中未找到该图片。"))
                if target.cluster_id:
                    cid = target.cluster_id
                    for it in state.prep_items:
                        if it.cluster_id != cid:
                            continue
                        if it.rel_path == target.rel_path:
                            it.is_cluster_primary = True
                            it.dup_kind = "unique"
                            it.hamming_to_keep = 0
                            it.manual_override = "keep"
                        else:
                            it.is_cluster_primary = False
                            it.dup_kind = "exact" if it.sha256 == target.sha256 else "near"
                            if it.manual_override == "keep":
                                it.manual_override = ""
                else:
                    target.manual_override = "keep"
            else:
                for rel in body.rel_paths:
                    it = by_rel.get(rel.replace("\\", "/"))
                    if not it:
                        continue
                    it.manual_override = "" if action == "clear" else action
            apply_sampling_rules(state.prep_items, state.prep_sample_options)
        return _prep_snapshot_response(root)

    def _get_or_init_prep_export_items(root: Path) -> List[PrepItem]:
        recursive = state.recursive
        with state.lock:
            if state.prep_items and state.prep_folder == root and state.prep_recursive == recursive:
                return list(state.prep_items)
        images = scan_images(root, recursive=recursive)
        if not images:
            raise HTTPException(
                status_code=400,
                detail=tr(
                    "No supported images found in this folder (enable Subfolders if images are nested).",
                    "当前目录未找到支持的图片（若图片在子目录中，请勾选「子目录」）。",
                ),
            )
        return build_base_prep_items(root, images, size_getter=state.size_cache.get_or_read, with_metrics=False)

    @app.post("/api/prep/export")
    def api_prep_export(body: PrepExportBody) -> Dict[str, Any]:
        root = state.require_folder()
        items_snapshot = _get_or_init_prep_export_items(root)
        out_dir = (body.output_dir or "").strip() or str(
            PROJECT_ROOT / "datasets" / "raw" / f"{root.name}_prep"
        )
        opts = PrepExportOptions(
            output_dir=out_dir,
            mode=body.mode,
            max_side=body.max_side,
            jpeg_quality=body.jpeg_quality,
            naming=body.naming,
            write_manifest=body.write_manifest,
            overwrite=body.overwrite,
            append=body.append,
        )
        try:
            return export_prep_selection(root, items_snapshot, opts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/prep/export/start")
    def api_prep_export_start(body: PrepExportBody) -> Dict[str, Any]:
        root = state.require_folder()
        with state.lock:
            if state.prep_export_job and state.prep_export_job.status == "running":
                raise HTTPException(
                    status_code=409,
                    detail=tr(
                        "An export job is already running. Wait for it to finish or stop it first.",
                        "当前已有导出任务正在运行，请先等待完成或停止。",
                    ),
                )
            if state.prep_move_job and state.prep_move_job.status == "running":
                raise HTTPException(
                    status_code=409,
                    detail=tr(
                        "Cannot export while moving duplicates. Wait for the move job to finish first.",
                        "当前正在移动重复图，请等待完成后再导出。",
                    ),
                )
        items_snapshot = _get_or_init_prep_export_items(root)

        out_dir = (body.output_dir or "").strip() or str(
            PROJECT_ROOT / "datasets" / "raw" / f"{root.name}_prep"
        )
        opts = PrepExportOptions(
            output_dir=out_dir,
            mode=body.mode,
            max_side=body.max_side,
            jpeg_quality=body.jpeg_quality,
            naming=body.naming,
            write_manifest=body.write_manifest,
            overwrite=body.overwrite,
            append=body.append,
        )
        try:
            _, kept_items, conflict = check_prep_export_target(root, items_snapshot, opts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if conflict is not None:
            return conflict

        with state.lock:
            job = JobState(
                job_id=uuid.uuid4().hex[:12],
                folder=str(root),
                total=len(kept_items),
            )
            state.prep_export_job = job
            state.prep_export_result = None

        def _worker() -> None:
            def _progress(done_n: int, total_n: int, rel_path: str, status: str) -> None:
                with state.lock:
                    job.completed = max(job.completed, done_n)
                    job.total = total_n
                    job.current = rel_path
                    if status == "done":
                        job.done += 1
                    elif status == "failed":
                        job.failed += 1
                        job.last_error = rel_path
                    elif status == "skipped":
                        job.skipped += 1

            try:
                res = export_prep_selection(
                    root,
                    items_snapshot,
                    opts,
                    cancel_event=job.cancel_event,
                    progress_cb=_progress,
                )
                with state.lock:
                    state.prep_export_result = res
                    job.status = "cancelled" if (res.get("cancelled") or job.cancel_event.is_set()) else "done"
                    job.finished_at = time.time()
            except Exception as exc:
                with state.lock:
                    job.status = "error"
                    job.last_error = str(exc)
                    job.finished_at = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return job.to_dict()

    @app.get("/api/prep/export/job")
    def api_prep_export_job() -> Dict[str, Any]:
        with state.lock:
            return {
                "job": state.prep_export_job.to_dict() if state.prep_export_job else None,
                "result": dict(state.prep_export_result) if state.prep_export_result else None,
            }

    @app.post("/api/prep/export/cancel")
    def api_prep_export_cancel() -> Dict[str, Any]:
        with state.lock:
            if not state.prep_export_job or state.prep_export_job.status != "running":
                return {
                    "ok": False,
                    "message": tr("No export job is currently running.", "当前没有运行中的导出任务。"),
                }
            state.prep_export_job.cancel_event.set()
            return {"ok": True}

    @app.post("/api/prep/move-dupes")
    def api_prep_move_dupes(body: PrepMoveDupesBody) -> Dict[str, Any]:
        root = state.require_folder()
        with state.lock:
            if not state.prep_items or state.prep_folder != root:
                raise HTTPException(
                    status_code=400,
                    detail=tr("Please run the dedupe scan first.", "请先执行一次去重扫描。"),
                )
            items_snapshot = list(state.prep_items)
        dest = (body.move_to or "").strip() or str(root.parent / f"{root.name}_dupes")
        opts = PrepMoveDupesOptions(
            move_to=dest,
            exact_only=bool(body.exact_only),
            include_sidecar=bool(body.include_sidecar),
            write_report=bool(body.write_report),
        )
        try:
            result = move_prep_duplicates(root, items_snapshot, opts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        with state.lock:
            if state.prep_folder == root and result.get("moved_rel_paths"):
                state.prep_items = prune_moved_items(state.prep_items, result["moved_rel_paths"])
                apply_sampling_rules(state.prep_items, state.prep_sample_options)
        snap = _prep_snapshot_response(root)
        return {**result, "snapshot": snap}

    @app.post("/api/prep/move-dupes/start")
    def api_prep_move_dupes_start(body: PrepMoveDupesBody) -> Dict[str, Any]:
        root = state.require_folder()
        with state.lock:
            if state.prep_move_job and state.prep_move_job.status == "running":
                raise HTTPException(
                    status_code=409,
                    detail=tr(
                        "A move-duplicates job is already running. Wait for it to finish or stop it first.",
                        "当前已有移动重复图任务正在运行，请先等待完成或停止。",
                    ),
                )
            if state.prep_export_job and state.prep_export_job.status == "running":
                raise HTTPException(
                    status_code=409,
                    detail=tr(
                        "Cannot move duplicates while exporting. Wait for the export job to finish first.",
                        "当前正在导出副本，请等待完成后再移动重复图。",
                    ),
                )
            if not state.prep_items or state.prep_folder != root:
                raise HTTPException(
                    status_code=400,
                    detail=tr("Please run the dedupe scan first.", "请先执行一次去重扫描。"),
                )
            items_snapshot = list(state.prep_items)

        dest = (body.move_to or "").strip() or str(root.parent / f"{root.name}_dupes")
        opts = PrepMoveDupesOptions(
            move_to=dest,
            exact_only=bool(body.exact_only),
            include_sidecar=bool(body.include_sidecar),
            write_report=bool(body.write_report),
        )
        try:
            _, dupes = check_prep_move_target(root, items_snapshot, opts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        with state.lock:
            job = JobState(
                job_id=uuid.uuid4().hex[:12],
                folder=str(root),
                total=len(dupes),
            )
            state.prep_move_job = job
            state.prep_move_result = None

        def _worker() -> None:
            def _progress(done_n: int, total_n: int, rel_path: str, status: str) -> None:
                with state.lock:
                    job.completed = max(job.completed, done_n)
                    job.total = total_n
                    job.current = rel_path
                    if status == "done":
                        job.done += 1
                    elif status == "failed":
                        job.failed += 1
                        job.last_error = rel_path
                    elif status == "skipped":
                        job.skipped += 1

            try:
                result = move_prep_duplicates(
                    root,
                    items_snapshot,
                    opts,
                    cancel_event=job.cancel_event,
                    progress_cb=_progress,
                )
                with state.lock:
                    if state.prep_folder == root and result.get("moved_rel_paths"):
                        state.prep_items = prune_moved_items(state.prep_items, result["moved_rel_paths"])
                        apply_sampling_rules(state.prep_items, state.prep_sample_options)
                    state.prep_move_result = result
                    job.status = "cancelled" if (result.get("cancelled") or job.cancel_event.is_set()) else "done"
                    job.finished_at = time.time()
            except Exception as exc:
                with state.lock:
                    job.status = "error"
                    job.last_error = str(exc)
                    job.finished_at = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return job.to_dict()

    @app.get("/api/prep/move-dupes/job")
    def api_prep_move_dupes_job() -> Dict[str, Any]:
        with state.lock:
            return {
                "job": state.prep_move_job.to_dict() if state.prep_move_job else None,
                "result": dict(state.prep_move_result) if state.prep_move_result else None,
            }

    @app.post("/api/prep/move-dupes/cancel")
    def api_prep_move_dupes_cancel() -> Dict[str, Any]:
        with state.lock:
            if not state.prep_move_job or state.prep_move_job.status != "running":
                return {
                    "ok": False,
                    "message": tr("No move-duplicates job is currently running.", "当前没有运行中的移动重复图任务。"),
                }
            state.prep_move_job.cancel_event.set()
            return {"ok": True}

    @app.get("/api/prep/face/status")
    def api_prep_face_status(model_name: str = Query(default=DEFAULT_FACE_MODEL)) -> Dict[str, Any]:
        return probe_face_backend(model_name)

    @app.post("/api/prep/face/install")
    def api_prep_face_install() -> Dict[str, Any]:
        backend = probe_face_backend()
        if backend["available"]:
            return {"status": "done", "already_installed": True, "face_backend": backend}
        with state.lock:
            if state.prep_face_install_job and state.prep_face_install_job.status == "running":
                return state.prep_face_install_job.to_dict()
            job = JobState(
                job_id=uuid.uuid4().hex[:12],
                folder="",
                total=max(1, len(backend.get("missing") or [])),
            )
            state.prep_face_install_job = job

        missing_snapshot = list(backend.get("missing") or [])

        def _worker() -> None:
            def _on_log(line: str) -> None:
                with state.lock:
                    job.current = line[:200]
                    job.recent_updates.append({"line": line[:240]})

            ok, output_tail, refreshed = install_missing_face_packages(
                missing=missing_snapshot,
                log_cb=_on_log,
            )
            with state.lock:
                job.completed = job.total if ok else job.completed
                job.done = job.total if ok else 0
                job.failed = 0 if ok else 1
                job.status = "done" if ok else "error"
                if not ok:
                    job.last_error = output_tail[-500:] if output_tail else "install failed"
                else:
                    job.current = tr("Face plugin installed and reloaded.", "扫脸插件安装完成并已重新加载。")
                job.finished_at = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return job.to_dict()

    @app.get("/api/prep/face/install-job")
    def api_prep_face_install_job() -> Dict[str, Any]:
        with state.lock:
            job_dict = state.prep_face_install_job.to_dict() if state.prep_face_install_job else None
        return {"job": job_dict, "face_backend": probe_face_backend()}

    @app.post("/api/prep/face/scan")
    def api_prep_face_scan(body: PrepFaceScanBody) -> Dict[str, Any]:
        root = state.require_folder()
        backend = probe_face_backend(body.model_name or DEFAULT_FACE_MODEL)
        if not backend["available"]:
            raise HTTPException(status_code=400, detail=backend["message"])

        with state.lock:
            if state.prep_face_job and state.prep_face_job.status == "running":
                raise HTTPException(
                    status_code=409,
                    detail=tr(
                        "A face screening scan is already running.",
                        "当前已有扫脸筛选任务正在运行。",
                    ),
                )
            need_init = not state.prep_items or state.prep_folder != root or state.prep_recursive != state.recursive
            recursive = state.recursive
        if need_init:
            images = scan_images(root, recursive=recursive)
            if not images:
                raise HTTPException(
                    status_code=400,
                    detail=tr(
                        "No supported images found in this folder (enable Subfolders if images are nested).",
                        "当前目录未找到支持的图片（若图片在子目录中，请勾选「子目录」）。",
                    ),
                )
            base_items = build_base_prep_items(root, images, size_getter=state.size_cache.get_or_read, with_metrics=False)
            with state.lock:
                state.prep_items = base_items
                state.prep_folder = root
                state.prep_recursive = recursive
        with state.lock:
            # Scan non-error items (skip non-primary duplicates to save time unless already unique)
            targets = [
                it.rel_path
                for it in state.prep_items
                if not it.error
                and (it.dup_kind == "unique" or it.is_cluster_primary)
                and (not body.only_unscanned or not it.face_scanned)
            ]
            if not targets:
                raise HTTPException(
                    status_code=400,
                    detail=tr(
                        "No images need face screening (uncheck 'Only unscanned' to rescan).",
                        "没有需要扫脸的图片（可取消勾选「仅未扫描」后重跑）。",
                    ),
                )
            state.prep_sample_options.drop_no_face = bool(body.drop_no_face)
            state.prep_sample_options.drop_multi_face = bool(body.drop_multi_face)
            state.prep_sample_options.min_face_sim = max(0.0, min(1.0, float(body.min_face_sim or 0.0)))
            state.prep_sample_options.min_face_area_pct = max(0.0, min(100.0, float(body.min_face_area_pct or 0.0)))
            state.prep_sample_options.max_abs_yaw = max(0.0, min(180.0, float(body.max_abs_yaw or 0.0)))

            job = JobState(
                job_id=uuid.uuid4().hex[:12],
                folder=str(root),
                total=len(targets),
            )
            state.prep_face_job = job

        min_det = max(0.1, min(0.99, float(body.min_det_score or 0.5)))
        model_name = body.model_name or DEFAULT_FACE_MODEL

        def _worker() -> None:
            def _progress(done_n: int, total_n: int, rel_path: str, status: str) -> None:
                with state.lock:
                    job.completed = max(job.completed, done_n)
                    job.total = total_n
                    job.current = rel_path
                    if status == "done":
                        job.done += 1
                    elif status == "failed":
                        job.failed += 1
                        job.last_error = rel_path

            try:
                results, cancelled = run_face_scan(
                    root=root,
                    rel_paths=targets,
                    min_det_score=min_det,
                    model_name=model_name,
                    cancel_event=job.cancel_event,
                    progress_cb=_progress,
                )
                with state.lock:
                    by_rel = {it.rel_path: it for it in state.prep_items}
                    for rel, fres in results.items():
                        it = by_rel.get(rel)
                        if not it:
                            continue
                        it.face_scanned = True
                        it.face_count = fres.face_count
                        it.significant_face_count = fres.significant_face_count
                        it.face_area_ratio = fres.face_area_ratio
                        it.face_det_score = fres.det_score
                        it.face_yaw = fres.yaw
                        it.face_pitch = fres.pitch
                        it.face_est_framing = fres.est_framing
                        it.face_est_angle = fres.est_angle
                        it.face_embedding = fres.embedding
                        it.face_error = fres.error
                    if state.prep_folder == root:
                        state.prep_face_ref_paths = recompute_face_similarities(
                            state.prep_items, state.prep_face_ref_paths
                        )
                        apply_sampling_rules(state.prep_items, state.prep_sample_options)
                    job.status = "cancelled" if (cancelled or job.cancel_event.is_set()) else "done"
                    job.finished_at = time.time()
            except Exception as exc:
                with state.lock:
                    job.status = "error"
                    job.last_error = str(exc)
                    job.finished_at = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return job.to_dict()

    @app.get("/api/prep/face/job")
    def api_prep_face_job() -> Dict[str, Any]:
        with state.lock:
            return {"job": state.prep_face_job.to_dict() if state.prep_face_job else None}

    @app.post("/api/prep/face/cancel")
    def api_prep_face_cancel() -> Dict[str, Any]:
        with state.lock:
            if not state.prep_face_job or state.prep_face_job.status != "running":
                return {
                    "ok": False,
                    "message": tr("No face scan is currently running.", "当前没有运行中的扫脸任务。"),
                }
            state.prep_face_job.cancel_event.set()
            return {"ok": True}

    @app.post("/api/prep/face/reference")
    def api_prep_face_reference(body: PrepFaceRefBody) -> Dict[str, Any]:
        root = state.require_folder()
        mode = (body.mode or "set").strip().lower()
        if mode not in ("set", "add", "remove", "clear"):
            raise HTTPException(status_code=400, detail=tr(f"Invalid mode: {mode}", f"非法模式: {mode}"))
        with state.lock:
            if not state.prep_items or state.prep_folder != root:
                raise HTTPException(
                    status_code=400,
                    detail=tr("Please run the dedupe scan first.", "请先执行一次去重扫描。"),
                )
            norm = [p.replace("\\", "/") for p in (body.rel_paths or []) if p]
            cur = list(state.prep_face_ref_paths)
            if mode == "clear":
                cur = []
            elif mode == "set":
                cur = norm
            elif mode == "add":
                for p in norm:
                    if p not in cur:
                        cur.append(p)
            elif mode == "remove":
                rm = set(norm)
                cur = [p for p in cur if p not in rm]
            state.prep_face_ref_paths = recompute_face_similarities(state.prep_items, cur)
            apply_sampling_rules(state.prep_items, state.prep_sample_options)
        return _prep_snapshot_response(root)

    # ---------------- Curation Workbench API ----------------

    @app.get("/api/curation/state")
    def api_curation_state(
        sharp_threshold: Optional[float] = Query(default=None, ge=0.0),
    ) -> Dict[str, Any]:
        root = state.require_folder()
        if sharp_threshold is not None:
            state.curation_sharp_threshold = float(sharp_threshold)
        csv_p, sel_p = state.ensure_curation_paths(root)
        images = scan_images(root, recursive=state.recursive)
        csv_rows = load_curation_csv(csv_p)
        decisions = load_decisions(sel_p)
        snap = build_curation_snapshot(
            root=root,
            images=images,
            csv_rows=csv_rows,
            decisions=decisions,
            sharp_threshold=state.curation_sharp_threshold,
        )
        snap["folder"] = str(root)
        snap["recursive"] = state.recursive
        snap["csv_path"] = str(csv_p)
        snap["next_csv_path"] = str(next_curation_csv_path(root))
        snap["selection_path"] = str(sel_p)
        snap["meta"] = load_curation_meta(csv_p)
        snap["default_export_dir"] = str(FINAL_DIR / root.name)
        snap["default_review_dir"] = str(REVIEW_DIR / root.name)
        with state.lock:
            snap["job"] = state.curation_job.to_dict() if state.curation_job else None
        return snap

    @app.post("/api/curation/load-csv")
    def api_curation_load_csv(body: CurationLoadCsvBody) -> Dict[str, Any]:
        root = state.require_folder()
        raw = (body.csv_path or "").strip().strip('"')
        if not raw:
            state.curation_csv_path, state.curation_selection_path = default_curation_paths(root)
        else:
            p = Path(raw).expanduser().resolve()
            if not p.exists() or not p.is_file():
                raise HTTPException(
                    status_code=404,
                    detail=tr(f"CSV file not found: {p}", f"找不到 CSV 文件: {p}"),
                )
            state.curation_csv_path = p
            state.curation_selection_path = selection_path_for_csv(p, legacy_folder=root)
        if body.sharp_threshold is not None:
            state.curation_sharp_threshold = max(0.0, float(body.sharp_threshold))
        state.cfg.curation_last_csv = str(state.curation_csv_path)
        save_config(state.cfg, state.config_path)
        csv_p, sel_p = state.ensure_curation_paths(root)
        images = scan_images(root, recursive=state.recursive)
        snap = build_curation_snapshot(
            root=root,
            images=images,
            csv_rows=load_curation_csv(csv_p),
            decisions=load_decisions(sel_p),
            sharp_threshold=state.curation_sharp_threshold,
        )
        snap["folder"] = str(root)
        snap["recursive"] = state.recursive
        snap["csv_path"] = str(csv_p)
        snap["next_csv_path"] = str(next_curation_csv_path(root))
        snap["selection_path"] = str(sel_p)
        snap["meta"] = load_curation_meta(csv_p)
        snap["default_export_dir"] = str(FINAL_DIR / root.name)
        snap["default_review_dir"] = str(REVIEW_DIR / root.name)
        with state.lock:
            snap["job"] = state.curation_job.to_dict() if state.curation_job else None
        return snap

    @app.post("/api/curation/start")
    def api_curation_start(body: CurationStartBody) -> Dict[str, Any]:
        with state.lock:
            if state.curation_job and state.curation_job.status == "running":
                raise HTTPException(
                    status_code=409,
                    detail=tr(
                        "A curation QC job is already running. Wait for it to finish or stop it first.",
                        "当前已有筛选质检任务正在运行，请先等待完成或停止。",
                    ),
                )
            if body.folder:
                root = Path(body.folder).expanduser().resolve()
                if not root.exists() or not root.is_dir():
                    raise HTTPException(
                        status_code=404,
                        detail=tr(f"Directory does not exist: {root}", f"目录不存在: {root}"),
                    )
                same_folder = state.folder is not None and state.folder == root
                state.folder = root
                if not same_folder:
                    state.curation_csv_path, state.curation_selection_path = default_curation_paths(root)
            else:
                root = state.require_folder()

            recursive = state.recursive if body.recursive is None else body.recursive
            state.recursive = recursive
            state.curation_sharp_threshold = max(0.0, float(body.sharp_threshold))

            if not (state.cfg.model or "").strip():
                raise HTTPException(
                    status_code=400,
                    detail=tr(
                        "Please configure a VLM model ID in Settings first.",
                        "请先在设置中配置 VLM 模型名（model）。",
                    ),
                )

            if (body.csv_path or "").strip():
                csv_p = Path(body.csv_path.strip().strip('"')).expanduser().resolve()
                state.curation_csv_path = csv_p
                state.curation_selection_path = selection_path_for_csv(csv_p, legacy_folder=root)
            else:
                csv_p, sel_p = state.ensure_curation_paths(root)
                state.curation_csv_path = csv_p
                state.curation_selection_path = selection_path_for_csv(csv_p, legacy_folder=root)

            # Persist curation preferences so extra prompt & thresholds survive reloads/restarts
            state.cfg.curation_preset = body.preset_id or "action_pose"
            state.cfg.curation_extra_prompt = body.extra_prompt or ""
            state.cfg.curation_min_side = max(0, int(body.min_side))
            state.cfg.curation_sharp_threshold = state.curation_sharp_threshold
            state.cfg.curation_disable_reasoning = bool(body.disable_reasoning)
            state.cfg.curation_last_csv = str(csv_p)
            save_config(state.cfg, state.config_path)

            # Bind run criteria to this CSV so reloading/rechecking stays consistent
            save_curation_meta_atomic(
                csv_p,
                {
                    "preset_id": state.cfg.curation_preset,
                    "extra_prompt": state.cfg.curation_extra_prompt,
                    "min_side": state.cfg.curation_min_side,
                    "sharp_threshold": state.curation_sharp_threshold,
                    "disable_reasoning": state.cfg.curation_disable_reasoning,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                },
            )

            images = scan_images(root, recursive=recursive)
            effective_only_rel_paths = body.only_rel_paths
            effective_overwrite = bool(body.overwrite)
            if body.only_rel_paths is not None:
                wanted = {p.replace("\\", "/").lower() for p in body.only_rel_paths}
                images = [p for p in images if p.relative_to(root).as_posix().lower() in wanted]
            elif body.only_non_candidates:
                csv_rows = load_curation_csv(csv_p)
                non_cand: List[Path] = []
                for p in images:
                    rel = p.relative_to(root).as_posix()
                    row = _lookup_by_rel_or_name(csv_rows, rel, p.name)
                    bucket = classify_row(row, sharp_threshold=state.curation_sharp_threshold) if row else "unchecked"
                    if bucket != "train_candidates":
                        non_cand.append(p)
                if not non_cand:
                    raise HTTPException(
                        status_code=400,
                        detail=tr(
                            "No non-candidate images left to check.",
                            "当前没有非候选图片需要处理。",
                        ),
                    )
                images = non_cand
                effective_only_rel_paths = [p.relative_to(root).as_posix() for p in non_cand]
                # Re-check non-candidates without wiping existing train_candidates rows.
                effective_overwrite = True
            job_total = len(images)

            job = JobState(job_id=uuid.uuid4().hex[:10], folder=str(root), total=job_total)
            if body.overwrite and effective_only_rel_paths is None:
                save_curation_csv_atomic(csv_p, [])
            state.curation_job = job

        raw_max_side = int(body.max_side)
        opts = CurationOptions(
            folder=str(root),
            csv_path=str(csv_p),
            recursive=recursive,
            min_side=max(0, int(body.min_side)),
            max_side=0 if raw_max_side <= 0 else max(64, raw_max_side),
            sharp_threshold=state.curation_sharp_threshold,
            disable_reasoning=body.disable_reasoning,
            overwrite=effective_overwrite,
            concurrency=body.concurrency or state.cfg.concurrency,
            max_tokens=max(256, int(body.max_tokens)),
            preset_id=body.preset_id or "action_pose",
            extra_prompt=body.extra_prompt or "",
            base_csv_path=body.base_csv_path or "",
            only_rel_paths=effective_only_rel_paths,
        )
        cfg_snapshot = AppConfig.from_dict(state.cfg.to_dict())

        def _worker() -> None:
            def _progress(res: CurationItemResult, done_n: int, total_n: int) -> None:
                with state.lock:
                    job.completed = max(job.completed, done_n)
                    job.total = total_n
                    if res.status != "cancelled":
                        job.current = res.rel_path
                    if res.status == "done":
                        job.done += 1
                    elif res.status in ("skipped_existing", "low_res"):
                        job.skipped += 1
                    elif res.status == "error":
                        job.failed += 1
                        job.last_error = f"{res.rel_path}: {res.error}"
                    elif res.status == "cancelled":
                        job.cancelled += 1
                    job.item_statuses[res.rel_path] = res.status
                    job.recent_updates.append(
                        {
                            "rel_path": res.rel_path,
                            "status": res.status,
                            "error": res.error,
                        }
                    )

            try:
                run_curation_batch(
                    cfg_snapshot,
                    opts,
                    progress_cb=_progress,
                    cancel_event=job.cancel_event,
                    images=images,
                )
                with state.lock:
                    job.status = "cancelled" if job.cancel_event.is_set() else "done"
                    job.finished_at = time.time()
            except Exception as exc:
                with state.lock:
                    job.status = "error"
                    job.last_error = str(exc)
                    job.finished_at = time.time()
            finally:
                with state.lock:
                    state.curation_recheck_cond.notify_all()

        threading.Thread(target=_worker, daemon=True).start()
        return job.to_dict()

    def _serialize_curation_recheck_task_locked(task: RecaptionTask, now: float) -> Dict[str, Any]:
        queue_list = list(state.curation_recheck_queue)
        queue_position = 0
        ahead_count = 0
        blocking_item = ""
        waiting_for_batch = False
        if task.status == "queued":
            try:
                idx = queue_list.index(task)
            except ValueError:
                idx = 0
            queue_position = idx + 1
            if state.curation_recheck_active is not None:
                blocking_item = state.curation_recheck_active.rel_path
            elif state.curation_job is not None and state.curation_job.status == "running":
                waiting_for_batch = True
                blocking_item = state.curation_job.current or ""
            ahead_count = idx + (1 if (state.curation_recheck_active is not None or waiting_for_batch) else 0)
        wait_sec = round(max(0.0, (task.started_at or task.finished_at or now) - task.queued_at), 1)
        elapsed_sec = (
            round(max(0.0, (task.finished_at or now) - task.started_at), 1)
            if task.started_at is not None
            else 0.0
        )
        return {
            "task_id": task.task_id,
            "folder": task.folder,
            "rel_path": task.rel_path,
            "status": task.status,
            "queue_position": queue_position,
            "ahead_count": ahead_count,
            "blocking_item": blocking_item,
            "waiting_for_batch": waiting_for_batch,
            "wait_sec": wait_sec,
            "elapsed_sec": elapsed_sec,
            "error": task.error,
            "result": task.result if task.status == "done" else None,
        }

    def _prune_curation_recheck_history_locked() -> None:
        finished = [
            t
            for t in state.curation_recheck_tasks_by_id.values()
            if t.status in ("done", "error", "cancelled")
        ]
        if len(finished) <= 80:
            return
        finished.sort(key=lambda t: t.finished_at or t.queued_at)
        for old in finished[: len(finished) - 80]:
            state.curation_recheck_tasks_by_id.pop(old.task_id, None)

    def _ensure_curation_recheck_worker() -> None:
        with state.lock:
            if state.curation_recheck_worker_running:
                return
            if not state.curation_recheck_queue:
                return
            state.curation_recheck_worker_running = True

        def _recheck_worker() -> None:
            try:
                while True:
                    with state.lock:
                        while state.curation_job is not None and state.curation_job.status == "running":
                            if not state.curation_recheck_queue:
                                return
                            state.curation_recheck_cond.wait(timeout=0.3)
                        task: Optional[RecaptionTask] = None
                        while state.curation_recheck_queue:
                            cand = state.curation_recheck_queue.popleft()
                            if cand.cancel_event.is_set() or cand.status == "cancelled":
                                cand.status = "cancelled"
                                cand.finished_at = cand.finished_at or time.time()
                                continue
                            task = cand
                            task.status = "running"
                            task.started_at = time.time()
                            state.curation_recheck_active = task
                            break
                        if task is None:
                            return
                    try:
                        assert task.runner is not None
                        payload, final_status, err_msg = task.runner(task.cancel_event)
                    except Exception as exc:
                        payload, final_status, err_msg = None, "error", str(exc)
                    with state.lock:
                        task.status = final_status
                        task.error = err_msg
                        task.result = payload
                        task.finished_at = time.time()
                        if state.curation_recheck_active is task:
                            state.curation_recheck_active = None
                        _prune_curation_recheck_history_locked()
                        state.curation_recheck_cond.notify_all()
            finally:
                with state.lock:
                    state.curation_recheck_worker_running = False
                    state.curation_recheck_cond.notify_all()

        threading.Thread(target=_recheck_worker, daemon=True).start()

    @app.post("/api/curation/one/enqueue")
    def api_curation_one_enqueue(body: CurationRecheckOneBody) -> Dict[str, Any]:
        with state.lock:
            root = state.require_folder()
            try:
                target = resolve_safe_path(root, body.rel_path)
            except ValueError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            if not target.exists() or not target.is_file():
                raise HTTPException(status_code=404, detail=tr("Image not found.", "图片不存在。"))
            if not (state.cfg.model or "").strip():
                raise HTTPException(
                    status_code=400,
                    detail=tr(
                        "Please configure a VLM model ID in Settings first.",
                        "请先在设置中配置 VLM 模型名（model）。",
                    ),
                )
            rel_path = target.relative_to(root).as_posix()
            root_str = str(root)
            if (body.csv_path or "").strip():
                csv_p = Path(body.csv_path.strip().strip('"')).expanduser().resolve()
                state.curation_csv_path = csv_p
                state.curation_selection_path = selection_path_for_csv(csv_p, legacy_folder=root)
            else:
                csv_p, sel_p = state.ensure_curation_paths(root)
                state.curation_csv_path = csv_p
                state.curation_selection_path = selection_path_for_csv(csv_p, legacy_folder=root)

            sharp_threshold = max(0.0, float(body.sharp_threshold))
            state.curation_sharp_threshold = sharp_threshold
            raw_max_side = int(body.max_side)
            opts = CurationOptions(
                folder=root_str,
                csv_path=str(csv_p),
                recursive=state.recursive if body.recursive is None else body.recursive,
                min_side=max(0, int(body.min_side)),
                max_side=0 if raw_max_side <= 0 else max(64, raw_max_side),
                sharp_threshold=sharp_threshold,
                disable_reasoning=bool(body.disable_reasoning),
                overwrite=True,
                concurrency=1,
                max_tokens=max(256, int(body.max_tokens)),
                preset_id=body.preset_id or "action_pose",
                extra_prompt=body.extra_prompt or "",
                base_csv_path=body.base_csv_path or "",
                only_rel_paths=[rel_path],
            )
            cfg_snapshot = AppConfig.from_dict(state.cfg.to_dict())

            now = time.time()
            if (
                state.curation_recheck_active
                and state.curation_recheck_active.folder == root_str
                and state.curation_recheck_active.rel_path == rel_path
            ):
                return {
                    "already_queued": True,
                    "task": _serialize_curation_recheck_task_locked(state.curation_recheck_active, now),
                }
            for existing in state.curation_recheck_queue:
                if existing.folder == root_str and existing.rel_path == rel_path:
                    return {
                        "already_queued": True,
                        "task": _serialize_curation_recheck_task_locked(existing, now),
                    }

            def _runner(ev: threading.Event) -> Tuple[Optional[Dict[str, Any]], str, str]:
                outcomes: List[CurationItemResult] = []
                t0 = time.time()

                def _cb(res: CurationItemResult, _done_n: int, _total_n: int) -> None:
                    outcomes.append(res)

                run_curation_batch(
                    cfg_snapshot,
                    opts,
                    progress_cb=_cb,
                    cancel_event=ev,
                    images=[target],
                )
                elapsed = round(max(0.0, time.time() - t0), 1)
                if ev.is_set():
                    return None, "cancelled", ""
                if outcomes and outcomes[-1].status == "error":
                    return None, "error", outcomes[-1].error or "QC failed"
                return {"rel_path": rel_path, "elapsed_sec": elapsed}, "done", ""

            task = RecaptionTask(
                task_id=uuid.uuid4().hex[:12],
                folder=root_str,
                rel_path=rel_path,
                status="queued",
                runner=_runner,
            )
            state.curation_recheck_queue.append(task)
            state.curation_recheck_tasks_by_id[task.task_id] = task
            serialized = _serialize_curation_recheck_task_locked(task, now)

        _ensure_curation_recheck_worker()
        return {"already_queued": False, "task": serialized}

    @app.get("/api/curation/recheck/queue")
    def api_curation_recheck_queue() -> Dict[str, Any]:
        with state.lock:
            now = time.time()
            active_folder = str(state.folder) if state.folder else ""
            tasks = [
                _serialize_curation_recheck_task_locked(t, now)
                for t in state.curation_recheck_tasks_by_id.values()
                if not active_folder or t.folder == active_folder
            ]
            order = {"running": 0, "queued": 1, "error": 2, "cancelled": 3, "done": 4}
            tasks.sort(key=lambda x: (order.get(x["status"], 9), x["queue_position"]))
            return {
                "tasks": tasks,
                "batch_running": bool(state.curation_job and state.curation_job.status == "running"),
            }

    @app.post("/api/curation/recheck/cancel")
    def api_curation_recheck_cancel(body: CancelRecaptionBody) -> Dict[str, Any]:
        tid = (body.task_id or "").strip()
        with state.lock:
            task = state.curation_recheck_tasks_by_id.get(tid)
            if not task:
                return {"ok": False, "message": tr("Task not found.", "未找到对应重检任务。")}
            if task.status in ("done", "error", "cancelled"):
                return {"ok": False, "message": tr("Task already finished.", "任务已结束。")}
            task.cancel_event.set()
            if task.status == "queued":
                try:
                    state.curation_recheck_queue.remove(task)
                except ValueError:
                    pass
                task.status = "cancelled"
                task.finished_at = time.time()
                _prune_curation_recheck_history_locked()
            state.curation_recheck_cond.notify_all()
            return {"ok": True, "task": _serialize_curation_recheck_task_locked(task, time.time())}

    @app.get("/api/curation/job")
    def api_curation_job() -> Dict[str, Any]:
        with state.lock:
            return {"job": state.curation_job.to_dict() if state.curation_job else None}

    @app.post("/api/curation/cancel")
    def api_curation_cancel() -> Dict[str, Any]:
        with state.lock:
            if not state.curation_job or state.curation_job.status != "running":
                return {
                    "ok": False,
                    "message": tr("No curation job is currently running.", "当前没有运行中的筛选任务。"),
                }
            state.curation_job.cancel_event.set()
            return {"ok": True}

    @app.post("/api/curation/decision")
    def api_curation_decision(body: CurationDecisionBody) -> Dict[str, Any]:
        root = state.require_folder()
        decision = (body.decision or "").strip().lower()
        if decision not in ("train", "val", "skip", ""):
            raise HTTPException(
                status_code=400,
                detail=tr(f"Invalid decision value: {decision}", f"非法标记值: {decision}"),
            )
        _, sel_p = state.ensure_curation_paths(root)
        decisions = load_decisions(sel_p)
        for rel in body.rel_paths:
            key = rel.replace("\\", "/").strip().lower()
            if not key:
                continue
            if decision:
                decisions[key] = decision
            else:
                decisions.pop(key, None)
        save_decisions_atomic(sel_p, decisions)
        counts: Dict[str, int] = {"train": 0, "val": 0, "skip": 0}
        for v in decisions.values():
            if v in counts:
                counts[v] += 1
        return {"ok": True, "selection_path": str(sel_p), "decision_counts": counts}

    @app.post("/api/curation/bucket")
    def api_curation_bucket(body: CurationBucketBody) -> Dict[str, Any]:
        root = state.require_folder()
        bucket = (body.bucket or "").strip().lower()
        if bucket and bucket not in VALID_BUCKET_OVERRIDES:
            raise HTTPException(
                status_code=400,
                detail=tr(f"Invalid bucket value: {bucket}", f"非法分组值: {bucket}"),
            )
        csv_p, sel_p = state.ensure_curation_paths(root)
        csv_rows = load_curation_csv(csv_p)
        updated = 0
        for rel in body.rel_paths:
            norm_rel = rel.replace("\\", "/").strip().lower()
            if not norm_rel:
                continue
            target_key = norm_rel if norm_rel in csv_rows else Path(norm_rel).name.lower()
            if target_key not in csv_rows:
                continue
            csv_rows[target_key]["bucket_override"] = bucket
            updated += 1
        if updated == 0:
            raise HTTPException(
                status_code=400,
                detail=tr(
                    "Selected image has not been checked yet. Run QC before overriding its bucket.",
                    "该图片尚未质检，请先运行质检后再修改分组。",
                ),
            )
        save_curation_csv_atomic(csv_p, list(csv_rows.values()))
        images = scan_images(root, recursive=state.recursive)
        snap = build_curation_snapshot(
            root=root,
            images=images,
            csv_rows=csv_rows,
            decisions=load_decisions(sel_p),
            sharp_threshold=state.curation_sharp_threshold,
        )
        snap["folder"] = str(root)
        snap["recursive"] = state.recursive
        snap["csv_path"] = str(csv_p)
        snap["next_csv_path"] = str(next_curation_csv_path(root))
        snap["selection_path"] = str(sel_p)
        snap["meta"] = load_curation_meta(csv_p)
        snap["default_export_dir"] = str(FINAL_DIR / root.name)
        snap["default_review_dir"] = str(REVIEW_DIR / root.name)
        snap["updated_count"] = updated
        snap["bucket"] = bucket
        with state.lock:
            snap["job"] = state.curation_job.to_dict() if state.curation_job else None
        return snap

    @app.post("/api/curation/export")
    def api_curation_export(body: CurationExportBody) -> Dict[str, Any]:
        root = state.require_folder()
        csv_p, sel_p = state.ensure_curation_paths(root)
        raw_out = (body.dataset_out or "").strip().strip('"')
        out_dir = Path(raw_out) if raw_out else (FINAL_DIR / root.name)
        protected = (FINAL_DIR, REVIEW_DIR, FINAL_DIR.parent, PROJECT_ROOT)
        conflicts = [] if body.append else inspect_selection_export_conflicts(out_dir)
        if conflicts:
            try:
                validate_overwrite_target(out_dir, source_root=root, protected_dirs=protected)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not body.overwrite:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "export_exists",
                        "scope": "split",
                        "message": tr(
                            "Non-empty train/ or val/ folders already exist in the target directory. Confirm overwrite?",
                            "目标目录已存在 train/ 或 val/ 非空文件夹，请确认是否覆盖。",
                        ),
                        "conflicts": conflicts,
                    },
                )
        images = scan_images(root, recursive=state.recursive)
        try:
            result = export_selection(
                root=root,
                images=images,
                csv_rows=load_curation_csv(csv_p),
                decisions=load_decisions(sel_p),
                dataset_out=out_dir,
                copy_mode=body.copy_mode,
                write_captions=body.write_captions,
                overwrite=body.overwrite,
                append=body.append,
                protected_dirs=protected,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _propagate_translations_on_export(state, root, out_dir.expanduser().resolve())
        return result

    @app.post("/api/curation/export-buckets")
    def api_curation_export_buckets(body: CurationExportBucketsBody) -> Dict[str, Any]:
        root = state.require_folder()
        csv_p, _ = state.ensure_curation_paths(root)
        raw_out = (body.out_dir or "").strip().strip('"')
        out_dir = Path(raw_out) if raw_out else (REVIEW_DIR / root.name)
        protected = (FINAL_DIR, REVIEW_DIR, FINAL_DIR.parent, PROJECT_ROOT)
        conflicts = [] if body.append else inspect_buckets_export_conflicts(
            out_dir,
            only_buckets=body.only_buckets,
            clean_all=body.clean_all,
        )
        if conflicts:
            try:
                validate_overwrite_target(out_dir, source_root=root, protected_dirs=protected)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not body.overwrite:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "export_exists",
                        "scope": "all" if body.clean_all else "buckets",
                        "message": tr(
                            "Non-empty bucket folders already exist in the target directory. Confirm overwrite?",
                            "目标分桶目录已存在非空文件夹，请确认是否覆盖。",
                        ),
                        "conflicts": conflicts,
                    },
                )
        images = scan_images(root, recursive=state.recursive)
        try:
            return export_buckets(
                root=root,
                images=images,
                csv_rows=load_curation_csv(csv_p),
                out_dir=out_dir,
                sharp_threshold=state.curation_sharp_threshold,
                copy_mode=body.copy_mode,
                only_buckets=body.only_buckets,
                overwrite=body.overwrite,
                clean_all=body.clean_all,
                append=body.append,
                protected_dirs=protected,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------------- LoRA Metadata Workbench API ----------------

    def _summarize_lora_file(st_path: Path) -> Dict[str, Any]:
        info = lora_meta.inspect_safetensors(st_path)
        meta = info["existing_meta"]
        size_mb = round(st_path.stat().st_size / (1024 * 1024), 2)
        embedded_keys = _find_embedded_config_keys(meta)
        return {
            "path": str(st_path),
            "name": st_path.name,
            "size_mb": size_mb,
            "architecture": meta.get("modelspec.architecture", ""),
            "rank": info["detected_ranks"][0] if len(info["detected_ranks"]) == 1 else None,
            "title": meta.get("modelspec.title", ""),
            "trigger_word": meta.get("trigger_word", ""),
            "has_trigger": bool((meta.get("trigger_word") or "").strip()),
            "has_description": bool((meta.get("modelspec.description") or "").strip()),
            "embedded_config_keys": embedded_keys,
            "has_embedded_config": bool(embedded_keys),
            "tensor_count": info["tensor_count"],
            "has_text_encoder_weights": info["has_text_encoder_weights"],
        }

    def _require_safetensors(raw_path: str) -> Path:
        raw = (raw_path or "").strip().strip('"')
        if not raw:
            raise HTTPException(
                status_code=400,
                detail=tr("Please enter a .safetensors file path.", "请输入 .safetensors 文件路径。"),
            )
        p = Path(raw).expanduser().resolve()
        if not p.exists() or not p.is_file():
            raise HTTPException(
                status_code=404,
                detail=tr(f"File not found: {p}", f"文件不存在: {p}"),
            )
        if p.suffix.lower() != ".safetensors":
            raise HTTPException(
                status_code=400,
                detail=tr("Only .safetensors files are supported.", "仅支持 .safetensors 文件。"),
            )
        return p

    @app.post("/api/lora/scan")
    def api_lora_scan(body: LoraScanBody) -> Dict[str, Any]:
        raw = (body.path or "").strip().strip('"')
        if not raw:
            raise HTTPException(
                status_code=400,
                detail=tr(
                    "Please enter a .safetensors file or LoRA directory path.",
                    "请输入 .safetensors 文件或 LoRA 目录路径。",
                ),
            )
        target = Path(raw).expanduser().resolve()
        if not target.exists():
            raise HTTPException(
                status_code=404,
                detail=tr(f"Path not found: {target}", f"路径不存在: {target}"),
            )
        if target.is_file():
            if target.suffix.lower() != ".safetensors":
                raise HTTPException(
                    status_code=400,
                    detail=tr("Only .safetensors files are supported.", "仅支持 .safetensors 文件。"),
                )
            files = [target]
            root = target.parent
        else:
            iterator = target.rglob("*.safetensors") if body.recursive else target.glob("*.safetensors")
            files = sorted(p for p in iterator if p.is_file())
            root = target

        items: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        for f in files:
            try:
                items.append(_summarize_lora_file(f))
            except Exception as exc:
                errors.append({"path": str(f), "error": str(exc)})
        return {"root": str(root), "total": len(items), "items": items, "errors": errors}

    @app.post("/api/lora/refresh")
    def api_lora_refresh(body: LoraRefreshBody) -> Dict[str, Any]:
        def _norm_key(p: Path | str) -> str:
            return str(p).replace("\\", "/").lower()

        items: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        removed_paths: List[str] = []
        added_paths: List[str] = []
        seen: set[str] = set()

        for raw in body.paths or []:
            s = (raw or "").strip().strip('"')
            if not s:
                continue
            try:
                p = Path(s).expanduser().resolve()
            except Exception:
                removed_paths.append(s)
                continue
            key = _norm_key(p)
            if key in seen:
                continue
            if not p.is_file() or p.suffix.lower() != ".safetensors":
                removed_paths.append(str(p))
                continue
            seen.add(key)
            try:
                items.append(_summarize_lora_file(p))
            except Exception as exc:
                errors.append({"path": str(p), "error": str(exc)})

        scan_seen: set[str] = set()
        for raw in body.scan_paths or []:
            s = (raw or "").strip().strip('"')
            if not s:
                continue
            try:
                target = Path(s).expanduser().resolve()
            except Exception:
                continue
            skey = _norm_key(target)
            if skey in scan_seen or not target.exists():
                continue
            scan_seen.add(skey)
            if target.is_file():
                candidates = [target] if target.suffix.lower() == ".safetensors" else []
            else:
                iterator = target.rglob("*.safetensors") if body.recursive else target.glob("*.safetensors")
                candidates = sorted(p for p in iterator if p.is_file())
            for f in candidates:
                key = _norm_key(f)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    items.append(_summarize_lora_file(f))
                    added_paths.append(str(f))
                except Exception as exc:
                    errors.append({"path": str(f), "error": str(exc)})

        return {
            "total": len(items),
            "items": items,
            "added_count": len(added_paths),
            "removed_count": len(removed_paths),
            "added_paths": added_paths,
            "removed_paths": removed_paths,
            "errors": errors,
        }

    @app.post("/api/lora/inspect")
    def api_lora_inspect(body: LoraInspectBody) -> Dict[str, Any]:
        st_path = _require_safetensors(body.path)
        try:
            info = lora_meta.inspect_safetensors(st_path)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=tr(f"Failed to read safetensors: {exc}", f"读取 safetensors 失败: {exc}"),
            ) from exc
        meta = info["existing_meta"]
        embedded_keys = _find_embedded_config_keys(meta)
        return {
            "path": str(st_path),
            "name": st_path.name,
            "size_mb": round(st_path.stat().st_size / (1024 * 1024), 2),
            "tensor_count": info["tensor_count"],
            "detected_ranks": info["detected_ranks"],
            "dtypes": info["dtypes"],
            "has_text_encoder_weights": info["has_text_encoder_weights"],
            "embedded_config_keys": embedded_keys,
            "has_embedded_config": bool(embedded_keys),
            "existing_meta": meta,
        }

    @app.post("/api/lora/generate-meta")
    def api_lora_generate_meta(body: LoraGenerateMetaBody) -> Dict[str, Any]:
        st_path = _require_safetensors(body.lora_path)
        st_info = lora_meta.inspect_safetensors(st_path)
        existing = st_info["existing_meta"]

        ws_raw = (body.workspace or "").strip().strip('"')
        workspace = Path(ws_raw).expanduser().resolve() if ws_raw else None
        if workspace is not None and not workspace.is_dir():
            raise HTTPException(
                status_code=404,
                detail=tr(f"Workspace directory not found: {workspace}", f"工作目录不存在: {workspace}"),
            )

        cfg_path = lora_meta.find_config_json(workspace, None)
        cfg: Dict[str, Any] = {}
        if cfg_path is not None:
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                cfg = {}

        name_step, name_epoch = lora_meta.infer_step_epoch_from_name(st_path)
        prog = lora_meta.load_backup_progress(workspace, hint_step=name_step)
        if name_step is not None:
            global_step = name_step
            epoch = name_epoch if name_epoch is not None else (
                prog.get("epoch") if prog.get("global_step") == name_step else (int(cfg["epochs"]) if cfg.get("epochs") else None)
            )
        else:
            global_step = prog.get("global_step")
            epoch = prog.get("epoch") or (int(cfg["epochs"]) if cfg.get("epochs") else None)

        cfg_train_dirs, cfg_val_dirs, stat_train, stat_val = lora_meta.collect_concepts_from_config(cfg, cfg_path)
        ds_raw = (body.dataset or "").strip().strip('"')
        val_raw = (body.val_dataset or "").strip().strip('"')
        train_dirs = [Path(ds_raw).expanduser().resolve()] if ds_raw else cfg_train_dirs
        val_dirs = [Path(val_raw).expanduser().resolve()] if val_raw else cfg_val_dirs

        max_caps = int(body.max_captions)
        cap_max_chars = max(0, int(body.caption_max_chars))
        trig_thresh = max(0.0, min(1.0, float(body.trigger_threshold)))
        train_stats = lora_meta.analyze_dataset_dirs(
            train_dirs,
            max_captions=max_caps,
            collect_captions=True,
            caption_max_chars=cap_max_chars,
            trigger_threshold=trig_thresh,
        )
        val_stats = lora_meta.analyze_dataset_dirs(
            val_dirs,
            max_captions=max_caps,
            collect_captions=bool(body.include_val_captions),
            caption_max_chars=cap_max_chars,
            trigger_threshold=trig_thresh,
        )

        train_images = train_stats["image_count"] or stat_train or None
        val_images = val_stats["image_count"] or stat_val or None
        tw_override = (body.trigger_word or "").strip()
        trigger_word = tw_override or train_stats["trigger_word"] or existing.get("trigger_word", "")

        lora_rank = (
            st_info["detected_ranks"][0]
            if len(st_info["detected_ranks"]) == 1
            else (int(cfg["lora_rank"]) if cfg.get("lora_rank") is not None else None)
        )
        lora_alpha_raw = cfg.get("lora_alpha")
        lora_alpha: Any = None
        if lora_alpha_raw is not None:
            f = float(lora_alpha_raw)
            lora_alpha = int(f) if f.is_integer() else f

        if st_info["has_text_encoder_weights"]:
            train_te: Optional[bool] = True
        elif isinstance(cfg.get("text_encoder"), dict) and "train" in cfg["text_encoder"]:
            train_te = bool(cfg["text_encoder"]["train"])
        else:
            train_te = None

        opt_cfg = cfg.get("optimizer") if isinstance(cfg.get("optimizer"), dict) else {}
        res_str = lora_meta.format_resolution(cfg.get("resolution"))
        arch = existing.get("modelspec.architecture") or str(cfg.get("model_type") or "")
        trainer_label = (body.trainer or "").strip() or ("OneTrainer" if (cfg_path is not None or workspace is not None) else None)

        facts: Dict[str, Any] = {
            "architecture": arch,
            "trainer": trainer_label,
            "model_type": str(cfg.get("model_type") or "") or None,
            "run_name": str(cfg.get("run_name") or (workspace.name if workspace else "")) or None,
            "base_model": str(cfg.get("base_model_name") or "") or None,
            "trigger_word": trigger_word or None,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "output_dtype": str(cfg.get("output_dtype") or "") or None,
            "resolution": res_str or None,
            "aspect_ratio_bucketing": cfg.get("aspect_ratio_bucketing"),
            "epochs": epoch,
            "global_step": global_step,
            "batch_size": cfg.get("batch_size"),
            "gradient_accumulation_steps": cfg.get("gradient_accumulation_steps"),
            "train_images": train_images,
            "val_images": val_images,
            "learning_rate": cfg.get("learning_rate"),
            "lr_scheduler": str(cfg.get("learning_rate_scheduler") or "") or None,
            "optimizer": str(opt_cfg.get("optimizer") or "") or None,
            "train_text_encoder": train_te,
            "masked_training": cfg.get("masked_training"),
            "tensor_count": st_info["tensor_count"],
        }
        facts = {k: v for k, v in facts.items() if v is not None and v != ""}
        summary = lora_meta.build_default_summary(facts)

        samp_raw = (body.samples_dir or "").strip().strip('"')
        samples_dir = Path(samp_raw).expanduser().resolve() if samp_raw else ((workspace / "samples") if workspace else None)
        sample_images = lora_meta.pick_sample_images(samples_dir, max_samples=max(0, int(body.max_samples)))
        val_ref_images: List[Path] = []
        if body.include_val_images and val_dirs:
            seen_imgs = {str(p).replace("\\", "/").lower() for p in sample_images}
            for vd in val_dirs:
                for p in lora_meta.pick_sample_images(vd, max_samples=max(0, int(body.max_samples))):
                    k = str(p).replace("\\", "/").lower()
                    if k not in seen_imgs:
                        seen_imgs.add(k)
                        val_ref_images.append(p)
        vlm_images = sample_images + val_ref_images

        used_vlm = False
        if body.use_vlm:
            if not (state.cfg.model or "").strip():
                raise HTTPException(
                    status_code=400,
                    detail=tr(
                        "Please configure a VLM model ID in Settings first.",
                        "请先在设置中配置 VLM 模型名（model）。",
                    ),
                )
            try:
                vlm_out = lora_meta.call_vlm_summary(
                    api_url=state.cfg.api_url,
                    api_key=state.cfg.api_key or "EMPTY",
                    model=state.cfg.model,
                    facts=facts,
                    sample_captions=train_stats["sample_captions"],
                    sample_images=vlm_images,
                    timeout_sec=state.cfg.timeout_sec,
                    disable_reasoning=body.disable_reasoning,
                    extra_instructions=body.extra_instructions,
                    temperature=body.temperature,
                    max_tokens=body.max_tokens,
                    sample_max_side=body.sample_max_side,
                    output_language=body.output_language,
                    title_max_chars=body.title_max_chars,
                    description_sentences=body.description_sentences,
                    usage_hint_sentences=body.usage_hint_sentences,
                    custom_prompt_rules=body.custom_prompt_rules,
                    val_captions=val_stats["sample_captions"] if body.include_val_captions else (),
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail=tr(f"VLM call failed: {exc}", f"VLM 调用失败: {exc}"),
                ) from exc
            for k in ("title", "description", "usage_hint"):
                if vlm_out.get(k):
                    summary[k] = vlm_out[k]
            used_vlm = True

        kv_fields = [
            "base_model",
            "lora_rank",
            "lora_alpha",
            "epochs",
            "global_step",
            "batch_size",
            "gradient_accumulation_steps",
            "train_images",
            "val_images",
            "learning_rate",
            "lr_scheduler",
            "optimizer",
            "train_text_encoder",
            "aspect_ratio_bucketing",
            "masked_training",
            "output_dtype",
        ]
        extra_kv: Dict[str, str] = {}
        for k in kv_fields:
            if k not in facts:
                continue
            v = facts[k]
            extra_kv[k] = ("true" if v else "false") if isinstance(v, bool) else str(v)
        def_author = (body.default_author or "").strip()
        if def_author and not existing.get("modelspec.author"):
            extra_kv["modelspec.author"] = def_author
        def_license = (body.default_license or "").strip()
        if def_license and not existing.get("modelspec.license"):
            extra_kv["modelspec.license"] = def_license
        def_weight = (body.default_recommended_weight or "").strip()

        return {
            "title": summary["title"],
            "description": summary["description"],
            "usage_hint": summary["usage_hint"],
            "trigger_word": trigger_word,
            "resolution": res_str,
            "recommended_weight": def_weight if (def_weight and not existing.get("recommended_weight")) else "",
            "extra_kv": extra_kv,
            "used_vlm": used_vlm,
            "sample_count": len(vlm_images),
            "caption_count": len(train_stats["sample_captions"]),
            "val_caption_count": len(val_stats["sample_captions"]) if body.include_val_captions else 0,
            "train_images": train_images or 0,
            "val_images": val_images or 0,
            "config_found": cfg_path is not None,
        }

    @app.post("/api/lora/save-meta")
    def api_lora_save_meta(body: LoraSaveMetaBody) -> Dict[str, Any]:
        st_path = _require_safetensors(body.lora_path)
        clean_updates: Dict[str, str] = {}
        for k, v in (body.updates or {}).items():
            key = str(k).strip()
            if not key or key in PROTECTED_SAFETENSORS_META_KEYS:
                continue
            clean_updates[key] = str(v)
        clean_deletes = [
            str(k).strip()
            for k in (body.delete_keys or [])
            if str(k).strip() and str(k).strip() not in PROTECTED_SAFETENSORS_META_KEYS
        ]
        if not clean_updates and not clean_deletes:
            raise HTTPException(
                status_code=400,
                detail=tr("No metadata fields to update or delete.", "没有需要写入或删除的元数据字段。"),
            )
        try:
            updated_meta = lora_meta.write_safetensors_metadata_builtin(
                st_path,
                clean_updates,
                dry_run=False,
                delete_keys=clean_deletes,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=tr(f"Failed to write metadata: {exc}", f"写入 metadata 失败: {exc}"),
            ) from exc
        return {
            "ok": True,
            "path": str(st_path),
            "metadata": updated_meta,
            "summary": _summarize_lora_file(st_path),
        }

    @app.post("/api/lora/auto-match")
    def api_lora_auto_match(body: LoraAutoMatchBody) -> Dict[str, Any]:
        raw_lora = (body.lora_path or "").strip().strip('"')
        if not raw_lora:
            raise HTTPException(
                status_code=400,
                detail=tr("Please select a LoRA file first.", "请先选择一个 LoRA 文件。"),
            )
        st_path = Path(raw_lora).expanduser().resolve()
        query_tokens = _match_tokens(st_path.stem)
        if st_path.is_file() and st_path.suffix.lower() == ".safetensors":
            try:
                info = lora_meta.inspect_safetensors(st_path)
                tw = (info["existing_meta"].get("trigger_word") or "").strip()
                query_tokens |= _match_tokens(tw)
            except Exception:
                pass

        matched_ws = ""
        matched_samples = ""
        matched_ds = ""
        matched_val = ""

        ws_root_raw = (body.workspace_root or "").strip().strip('"')
        if ws_root_raw:
            ws_root = Path(ws_root_raw).expanduser().resolve()
            hit = _best_subdir_match(ws_root, query_tokens, prefer_workspace=True, raw_query=st_path.stem)
            if hit is not None:
                matched_ws = str(hit)
                if (hit / "samples").is_dir():
                    matched_samples = str(hit / "samples")

        ds_root_raw = (body.datasets_root or "").strip().strip('"')
        if ds_root_raw:
            ds_root = Path(ds_root_raw).expanduser().resolve()
            hit = _best_subdir_match(ds_root, query_tokens, prefer_workspace=False, raw_query=st_path.stem)
            if hit is not None:
                if (hit / "train").is_dir():
                    matched_ds = str(hit / "train")
                    if (hit / "val").is_dir():
                        matched_val = str(hit / "val")
                else:
                    matched_ds = str(hit)

        return {
            "workspace": matched_ws,
            "dataset": matched_ds,
            "val_dataset": matched_val,
            "samples_dir": matched_samples,
            "tokens": sorted(query_tokens),
        }

    @app.post("/api/lora/check-paths")
    def api_lora_check_paths(body: LoraCheckPathsBody) -> Dict[str, Any]:
        def _resolve_dir(raw: str) -> tuple[str, Optional[Path]]:
            s = (raw or "").strip().strip('"')
            if not s:
                return "", None
            try:
                p = Path(s).expanduser().resolve()
            except Exception:
                return s, None
            return str(p), p if p.is_dir() else None

        def _check_workspace(raw: str) -> Dict[str, Any]:
            if not (raw or "").strip().strip('"'):
                return {"state": "empty", "exists": False, "path": ""}
            path_str, p = _resolve_dir(raw)
            if p is None:
                return {"state": "missing", "exists": False, "path": path_str}
            cfg_path = lora_meta.find_config_json(p, None)
            has_config = cfg_path is not None
            has_samples = (p / "samples").is_dir()
            has_backup = (p / "backup").is_dir()
            return {
                "state": "ok" if has_config else "warn",
                "exists": True,
                "path": path_str,
                "has_config": has_config,
                "config_name": cfg_path.name if cfg_path is not None else "",
                "has_samples": has_samples,
                "has_backup": has_backup,
            }

        def _check_dataset(raw: str) -> Dict[str, Any]:
            if not (raw or "").strip().strip('"'):
                return {"state": "empty", "exists": False, "path": ""}
            path_str, p = _resolve_dir(raw)
            if p is None:
                return {"state": "missing", "exists": False, "path": path_str}
            img_cnt = 0
            cap_cnt = 0
            try:
                for entry in p.iterdir():
                    if not entry.is_file():
                        continue
                    ext = entry.suffix.lower()
                    if ext in lora_meta.IMAGE_EXTS:
                        img_cnt += 1
                    elif ext == ".txt":
                        cap_cnt += 1
            except OSError:
                return {"state": "missing", "exists": False, "path": path_str}
            return {
                "state": "ok" if (img_cnt > 0 or cap_cnt > 0) else "warn",
                "exists": True,
                "path": path_str,
                "image_count": img_cnt,
                "caption_count": cap_cnt,
            }

        def _check_samples(raw: str) -> Dict[str, Any]:
            if not (raw or "").strip().strip('"'):
                return {"state": "empty", "exists": False, "path": ""}
            path_str, p = _resolve_dir(raw)
            if p is None:
                return {"state": "missing", "exists": False, "path": path_str}
            sample_cnt = 0
            try:
                subdirs = [d for d in p.iterdir() if d.is_dir()]
                if subdirs:
                    for d in subdirs:
                        try:
                            sample_cnt += sum(
                                1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in lora_meta.IMAGE_EXTS
                            )
                        except OSError:
                            continue
                else:
                    sample_cnt = sum(
                        1 for f in p.iterdir() if f.is_file() and f.suffix.lower() in lora_meta.IMAGE_EXTS
                    )
            except OSError:
                return {"state": "missing", "exists": False, "path": path_str}
            return {
                "state": "ok" if sample_cnt > 0 else "warn",
                "exists": True,
                "path": path_str,
                "sample_count": sample_cnt,
            }

        def _check_root(raw: str) -> Dict[str, Any]:
            if not (raw or "").strip().strip('"'):
                return {"state": "empty", "exists": False, "path": ""}
            path_str, p = _resolve_dir(raw)
            if p is None:
                return {"state": "missing", "exists": False, "path": path_str}
            try:
                subdir_cnt = sum(1 for d in p.iterdir() if d.is_dir())
            except OSError:
                return {"state": "missing", "exists": False, "path": path_str}
            return {
                "state": "ok" if subdir_cnt > 0 else "warn",
                "exists": True,
                "path": path_str,
                "subdir_count": subdir_cnt,
            }

        return {
            "workspace": _check_workspace(body.workspace),
            "dataset": _check_dataset(body.dataset),
            "val_dataset": _check_dataset(body.val_dataset),
            "samples_dir": _check_samples(body.samples_dir),
            "workspace_root": _check_root(body.workspace_root),
            "datasets_root": _check_root(body.datasets_root),
        }

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
