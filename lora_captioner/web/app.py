"""FastAPI backend for the local LoRA Captioner Web Gallery."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..config import (
    AppConfig,
    DEFAULT_CONFIG_PATH,
    load_config,
    save_config,
)
from ..engine import CaptionOptions, ItemResult, caption_single_image, resolve_prompts, run_batch
from ..image_utils import (
    caption_path_for,
    get_image_size,
    make_thumbnail_bytes,
    resolve_safe_path,
    scan_images,
)
from ..presets import list_presets
from ..text_utils import (
    ISSUE_LABELS,
    bulk_edit_captions,
    check_caption_issues,
    read_caption,
    run_qc,
    write_caption_atomic,
)
from ..vlm_client import list_models

STATIC_DIR = Path(__file__).resolve().parent / "static"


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
        }


class WorkspaceState:
    def __init__(self, config_path: Optional[Path] = None, initial_folder: str = "") -> None:
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.cfg: AppConfig = load_config(self.config_path)
        self.folder: Optional[Path] = None
        self.recursive: bool = False
        self.trigger_word: str = ""
        self.lock = threading.Lock()
        self.job: Optional[JobState] = None
        if initial_folder:
            p = Path(initial_folder).expanduser().resolve()
            if p.exists() and p.is_dir():
                self.folder = p
                self.cfg.add_recent_folder(str(p))

    def require_folder(self) -> Path:
        if not self.folder or not self.folder.exists():
            raise HTTPException(status_code=400, detail="请先打开一个有效的图片文件夹。")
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
    only_rel_paths: Optional[List[str]] = None


class RecaptionOneBody(BaseModel):
    rel_path: str
    preset_id: str = "krea2_character"
    trigger_word: str = ""
    trigger_mode: str = "prefix"
    trigger_separator: str = ", "
    system_prompt: Optional[str] = None
    user_prompt: Optional[str] = None
    extra_instructions: str = ""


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


def _build_item_payload(root: Path, img_path: Path, trigger_word: str = "") -> Dict[str, Any]:
    rel = img_path.relative_to(root).as_posix()
    txt_path = caption_path_for(img_path)
    exists = txt_path.exists()
    text = read_caption(img_path) if exists else ""
    issues = check_caption_issues(text, exists=exists, trigger_word=trigger_word)
    try:
        w, h = get_image_size(img_path)
    except Exception:
        w, h = 0, 0
    return {
        "rel_path": rel,
        "name": img_path.name,
        "width": w,
        "height": h,
        "has_txt": exists,
        "caption": text,
        "char_count": len(text),
        "issues": issues,
        "issue_labels": [ISSUE_LABELS.get(c, c) for c in issues],
        "status": "missing" if not text else ("issue" if issues else "ok"),
    }


def create_app(
    config_path: Optional[Path] = None,
    initial_folder: str = "",
) -> FastAPI:
    state = WorkspaceState(config_path=config_path, initial_folder=initial_folder)
    app = FastAPI(title="LoRA Captioner", version=__version__)

    @app.get("/api/bootstrap")
    def api_bootstrap() -> Dict[str, Any]:
        return {
            "version": __version__,
            "config": state.cfg.to_public_dict(),
            "presets": [p.to_dict() for p in list_presets()],
            "folder": str(state.folder) if state.folder else "",
            "recursive": state.recursive,
            "job": state.job.to_dict() if state.job else None,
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
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askdirectory(title="选择图片数据集文件夹")
            root.destroy()
            return {"folder": selected or ""}
        except Exception as exc:
            raise HTTPException(status_code=501, detail=f"系统弹窗不可用，请直接粘贴路径: {exc}") from exc

    @app.post("/api/folder/open")
    def api_open_folder(body: OpenFolderBody) -> Dict[str, Any]:
        raw = (body.folder or "").strip().strip('"')
        if not raw:
            raise HTTPException(status_code=400, detail="请输入文件夹路径。")
        root = Path(raw).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise HTTPException(status_code=404, detail=f"目录不存在: {root}")
        images = scan_images(root, recursive=body.recursive)
        state.folder = root
        state.recursive = body.recursive
        state.trigger_word = body.trigger_word or ""
        state.cfg.add_recent_folder(str(root))
        save_config(state.cfg, state.config_path)
        items = [_build_item_payload(root, p, state.trigger_word) for p in images]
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
        items = [_build_item_payload(root, p, tw) for p in images]
        return {"folder": str(root), "total": len(items), "items": items}

    @app.get("/api/image")
    def api_image(path: str = Query(...)) -> Response:
        root = state.require_folder()
        try:
            target = resolve_safe_path(root, path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在。")
        return FileResponse(target)

    @app.get("/api/thumb")
    def api_thumb(path: str = Query(...)) -> Response:
        root = state.require_folder()
        try:
            target = resolve_safe_path(root, path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在。")
        try:
            data, mime = make_thumbnail_bytes(target, max_side=420)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"生成缩略图失败: {exc}") from exc
        return Response(
            content=data,
            media_type=mime,
            headers={"Cache-Control": "public, max-age=300"},
        )

    @app.post("/api/caption/save")
    def api_save_caption(body: SaveCaptionBody) -> Dict[str, Any]:
        root = state.require_folder()
        try:
            target = resolve_safe_path(root, body.rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists():
            raise HTTPException(status_code=404, detail="对应图片不存在。")
        write_caption_atomic(target, body.caption)
        return _build_item_payload(root, target, body.trigger_word or state.trigger_word)

    @app.post("/api/caption/one")
    def api_caption_one(body: RecaptionOneBody) -> Dict[str, Any]:
        root = state.require_folder()
        try:
            target = resolve_safe_path(root, body.rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.exists():
            raise HTTPException(status_code=404, detail="对应图片不存在。")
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
        )
        try:
            sys_p, usr_p = resolve_prompts(opts)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        res = caption_single_image(root, target, state.cfg, opts, sys_p, usr_p)
        if res.status == "error":
            raise HTTPException(status_code=502, detail=res.error)
        return {
            "result": res.to_dict(),
            "item": _build_item_payload(root, target, body.trigger_word),
        }

    @app.post("/api/jobs/start")
    def api_start_job(body: StartJobBody) -> Dict[str, Any]:
        with state.lock:
            if state.job and state.job.status == "running":
                raise HTTPException(status_code=409, detail="当前已有批量打标任务正在运行，请先等待完成或点击停止。")

            if body.folder:
                root = Path(body.folder).expanduser().resolve()
                if not root.exists() or not root.is_dir():
                    raise HTTPException(status_code=404, detail=f"目录不存在: {root}")
                state.folder = root
            else:
                root = state.require_folder()

            recursive = state.recursive if body.recursive is None else body.recursive
            state.recursive = recursive
            state.trigger_word = body.trigger_word or ""

            if not (state.cfg.model or "").strip():
                raise HTTPException(status_code=400, detail="请先在设置中配置 VLM 模型名（model）。")

            images = scan_images(root, recursive=recursive)
            job = JobState(job_id=uuid.uuid4().hex[:10], folder=str(root), total=len(images))
            if body.only_rel_paths is not None:
                wanted = {p.replace("\\", "/").lower() for p in body.only_rel_paths}
                images = [p for p in images if p.relative_to(root).as_posix().lower() in wanted]
                job.total = len(images)

            state.job = job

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
        )
        cfg_snapshot = AppConfig.from_dict(state.cfg.to_dict())

        def _worker() -> None:
            def _progress(res: ItemResult, done_n: int, total_n: int) -> None:
                with state.lock:
                    job.completed = done_n
                    job.total = total_n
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
                )
                with state.lock:
                    job.status = "cancelled" if job.cancel_event.is_set() else "done"
                    job.finished_at = time.time()
            except Exception as exc:
                with state.lock:
                    job.status = "error"
                    job.last_error = str(exc)
                    job.finished_at = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return job.to_dict()

    @app.get("/api/jobs/current")
    def api_current_job() -> Dict[str, Any]:
        with state.lock:
            return {"job": state.job.to_dict() if state.job else None}

    @app.post("/api/jobs/cancel")
    def api_cancel_job() -> Dict[str, Any]:
        with state.lock:
            if not state.job or state.job.status != "running":
                return {"ok": False, "message": "当前没有运行中的任务。"}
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
            raise HTTPException(status_code=400, detail=f"批量编辑失败: {exc}") from exc
        return result

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
