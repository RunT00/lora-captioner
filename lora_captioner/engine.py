"""Stateless batch captioning engine (reusable from CLI, Web UI, or future Open WebUI Tool)."""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from .config import AppConfig
from .i18n import tr
from .image_utils import caption_path_for, encode_image_for_vlm, scan_images
from .presets import get_preset
from .text_utils import (
    apply_trigger_word,
    clean_caption,
    is_valid_zh_translation,
    parse_bilingual_caption,
    read_caption,
    write_caption_atomic,
)
from .vlm_client import call_text_completion, call_vision_caption


@dataclass
class CaptionOptions:
    folder: str
    preset_id: str = "krea2_character"
    trigger_word: str = ""
    trigger_mode: str = "prefix"  # prefix | placeholder | none
    trigger_separator: str = ", "
    system_prompt: Optional[str] = None
    user_prompt: Optional[str] = None
    extra_instructions: str = ""
    recursive: bool = False
    skip_existing: bool = True
    overwrite: bool = False
    dry_run: bool = False
    concurrency: int = 1
    model_override: Optional[str] = None
    only_rel_paths: Optional[List[str]] = None
    disable_reasoning: bool = False
    reasoning_budget_tokens: Optional[int] = None
    include_zh_translation: bool = False
    revision_feedback: str = ""
    current_caption: str = ""


@dataclass
class ItemResult:
    rel_path: str
    status: str  # done | skipped | error | cancelled
    caption: str = ""
    zh_translation: str = ""
    error: str = ""
    elapsed_sec: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class BatchSummary:
    total: int = 0
    done: int = 0
    skipped: int = 0
    failed: int = 0
    cancelled: int = 0
    elapsed_sec: float = 0.0
    results: List[ItemResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "total": self.total,
            "done": self.done,
            "skipped": self.skipped,
            "failed": self.failed,
            "cancelled": self.cancelled,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "results": [r.to_dict() for r in self.results],
        }


ProgressCallback = Callable[[ItemResult, int, int], None]


_CONFLICTING_ENGLISH_ONLY_RE = re.compile(
    r"^\s*-?\s*Output\s+ONLY\s+the\s+final\s+(?:English\s+)?caption\s+text[^\n]*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
_CONFLICTING_NO_LABELS_RE = re.compile(
    r"^\s*-?\s*Do\s+NOT\s+include\s+preambles,\s*labels\s*\(like\s*'Caption:'\)[^\n]*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
_BILINGUAL_SYSTEM_OVERRIDE = (
    "IMPORTANT OUTPUT OVERRIDE (Bilingual Reference Mode):\n"
    "- Override any rule above that says to output ONLY English or forbids wrapper tags.\n"
    "- Return ONLY these two XML blocks with no extra text before or after:\n"
    "  <caption_en>...</caption_en> — the final English training caption following all captioning rules above.\n"
    "  <caption_zh>...</caption_zh> — a faithful, complete Simplified Chinese (简体中文) translation of <caption_en>. "
    "Translate EVERY descriptive word and sentence into natural Simplified Chinese; do NOT copy English sentences or leave ordinary English words untranslated (keep only short quoted text verbatim if present)."
)
_BILINGUAL_FORMAT_INSTRUCTION = (
    "Output format requirement:\n"
    "First write the English training caption in <caption_en>, then write a faithful, complete "
    "Simplified Chinese (简体中文) translation strictly matching <caption_en> in <caption_zh> "
    "(do not add, omit, or reinterpret any details; translate every descriptive word into Chinese and keep only short quoted text verbatim if present).\n"
    "Return ONLY the following two XML blocks with no extra text before or after:\n"
    "<caption_en>\n"
    "(the English training caption only)\n"
    "</caption_en>\n"
    "<caption_zh>\n"
    "(faithful Simplified Chinese translation of <caption_en> — MUST be written in Simplified Chinese, NOT English)\n"
    "</caption_zh>"
)
_ZH_TRANSLATE_SYSTEM_PROMPT = (
    "You are a faithful, literal English-to-Simplified-Chinese translator. "
    "Translate the given English image caption into natural Simplified Chinese (简体中文). "
    "Translate every descriptive word accurately; do not add, omit, or reinterpret details, "
    "and keep only short quoted text verbatim if present. "
    "Output ONLY the Simplified Chinese translation with no preamble, labels, quotes, or English copy."
)


def _rewrite_system_for_bilingual(system_prompt: str) -> str:
    cleaned = _CONFLICTING_ENGLISH_ONLY_RE.sub("", system_prompt or "")
    cleaned = _CONFLICTING_NO_LABELS_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if cleaned:
        return f"{cleaned}\n\n{_BILINGUAL_SYSTEM_OVERRIDE}"
    return _BILINGUAL_SYSTEM_OVERRIDE


def _strip_leading_trigger(caption: str, trigger_word: str) -> str:
    text = (caption or "").strip()
    trigger = (trigger_word or "").strip()
    if not text or not trigger:
        return text
    pattern = re.compile(
        rf"^\s*{re.escape(trigger)}(?:\s*,\s*|\s+)",
        flags=re.IGNORECASE,
    )
    return pattern.sub("", text, count=1).strip()


def resolve_prompts(options: CaptionOptions, presets_path: Optional[Path] = None) -> tuple[str, str]:
    preset = get_preset(options.preset_id, extra_path=presets_path)
    system_prompt = (options.system_prompt or preset.system_prompt).strip()
    user_prompt = (options.user_prompt or preset.user_prompt).strip()
    extra = (options.extra_instructions or "").strip()
    if extra:
        user_prompt = f"{user_prompt}\n\nAdditional dataset instructions:\n{extra}"
    feedback = (options.revision_feedback or "").strip()
    if feedback:
        current = _strip_leading_trigger(options.current_caption, options.trigger_word)
        if current:
            user_prompt = (
                f"{user_prompt}\n\n"
                "Revision task:\n"
                "Re-examine the image carefully and revise the current caption strictly according to the user's feedback below.\n"
                "- Apply every correction, addition, or removal requested by the user accurately, grounded in what is visible in the image.\n"
                "- Keep accurate details from the current caption unchanged unless contradicted by the user's feedback or the image itself.\n"
                "- Follow all captioning style, tone, and length rules from the system instructions. Do NOT output trigger words or commentary.\n\n"
                f"Current caption to revise:\n\"\"\"\n{current}\n\"\"\"\n\n"
                f"User feedback (may be in Chinese or English; final English caption must remain English):\n{feedback}"
            )
        else:
            user_prompt = (
                f"{user_prompt}\n\n"
                f"User guidance (may be in Chinese or English; final English caption must remain English):\n{feedback}"
            )
    if options.include_zh_translation:
        system_prompt = _rewrite_system_for_bilingual(system_prompt)
        user_prompt = f"{user_prompt}\n\n{_BILINGUAL_FORMAT_INSTRUCTION}"
    return system_prompt, user_prompt


def caption_single_image(
    root: Path,
    image_path: Path,
    cfg: AppConfig,
    options: CaptionOptions,
    system_prompt: str,
    user_prompt: str,
    cancel_event: Optional[threading.Event] = None,
) -> ItemResult:
    rel = image_path.relative_to(root).as_posix()
    t0 = time.monotonic()

    if cancel_event and cancel_event.is_set():
        return ItemResult(rel_path=rel, status="cancelled")

    skip_existing = options.skip_existing and not options.overwrite
    if skip_existing:
        existing = read_caption(image_path)
        if existing:
            return ItemResult(
                rel_path=rel,
                status="skipped",
                caption=existing,
                elapsed_sec=round(time.monotonic() - t0, 2),
            )

    try:
        data_url = encode_image_for_vlm(
            image_path,
            max_image_side=cfg.max_image_side,
            image_format=cfg.image_format,
            jpeg_quality=cfg.jpeg_quality,
        )
        if cancel_event and cancel_event.is_set():
            return ItemResult(rel_path=rel, status="cancelled")

        extra_overrides = {}
        if options.disable_reasoning:
            extra_overrides["reasoning_effort"] = "none"
            extra_overrides["reasoning_budget_tokens"] = 0
        elif options.reasoning_budget_tokens is not None:
            budget = max(0, int(options.reasoning_budget_tokens))
            extra_overrides["reasoning_budget_tokens"] = budget
            if budget == 0:
                extra_overrides["reasoning_effort"] = "none"

        raw_text = call_vision_caption(
            cfg=cfg,
            data_url=data_url,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model_override=options.model_override,
            extra_body_overrides=extra_overrides or None,
        )
        zh_translation = ""
        if options.include_zh_translation:
            cleaned, zh_translation = parse_bilingual_caption(raw_text)
        else:
            cleaned = clean_caption(raw_text)
        if not cleaned:
            raise ValueError(tr("VLM returned empty text.", "VLM 返回了空文本。"))

        if options.include_zh_translation and not is_valid_zh_translation(cleaned, zh_translation):
            zh_translation = ""
            if not (cancel_event and cancel_event.is_set()):
                try:
                    fallback_raw = call_text_completion(
                        cfg=cfg,
                        system_prompt=_ZH_TRANSLATE_SYSTEM_PROMPT,
                        user_prompt=cleaned,
                        model_override=options.model_override,
                        temperature_override=0.1,
                        extra_body_overrides=extra_overrides or None,
                    )
                    fallback_zh = clean_caption(fallback_raw)
                    if is_valid_zh_translation(cleaned, fallback_zh):
                        zh_translation = fallback_zh
                except Exception:
                    zh_translation = ""

        final_caption = apply_trigger_word(
            cleaned,
            trigger_word=options.trigger_word,
            mode=options.trigger_mode,
            separator=options.trigger_separator,
        )
        if not options.dry_run:
            write_caption_atomic(image_path, final_caption)

        return ItemResult(
            rel_path=rel,
            status="done",
            caption=final_caption,
            zh_translation=zh_translation,
            elapsed_sec=round(time.monotonic() - t0, 2),
        )
    except Exception as exc:
        return ItemResult(
            rel_path=rel,
            status="error",
            error=str(exc),
            elapsed_sec=round(time.monotonic() - t0, 2),
        )


def run_batch(
    cfg: AppConfig,
    options: CaptionOptions,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    images: Optional[Sequence[Path]] = None,
    presets_path: Optional[Path] = None,
    before_item_cb: Optional[Callable[[Path], bool]] = None,
) -> BatchSummary:
    """Run stateless per-image captioning over a folder (with optional concurrency and cancel)."""
    t_start = time.monotonic()
    root = Path(options.folder).expanduser().resolve()
    system_prompt, user_prompt = resolve_prompts(options, presets_path=presets_path)

    target_images = list(images) if images is not None else scan_images(root, recursive=options.recursive)
    if options.only_rel_paths is not None:
        wanted = {p.replace("\\", "/").lower() for p in options.only_rel_paths}
        target_images = [
            p for p in target_images if p.relative_to(root).as_posix().lower() in wanted
        ]

    summary = BatchSummary(total=len(target_images))
    if not target_images:
        summary.elapsed_sec = round(time.monotonic() - t_start, 2)
        return summary

    workers = max(1, min(16, int(options.concurrency or cfg.concurrency or 1)))
    completed = 0
    lock = threading.Lock()

    def _record(res: ItemResult) -> None:
        nonlocal completed
        with lock:
            if res.status != "cancelled":
                completed += 1
            summary.results.append(res)
            if res.status == "done":
                summary.done += 1
            elif res.status == "skipped":
                summary.skipped += 1
            elif res.status == "error":
                summary.failed += 1
            elif res.status == "cancelled":
                summary.cancelled += 1
            cur = completed
        if progress_cb:
            progress_cb(res, cur, summary.total)

    if workers == 1:
        for img_path in target_images:
            if cancel_event and cancel_event.is_set():
                rel = img_path.relative_to(root).as_posix()
                _record(ItemResult(rel_path=rel, status="cancelled"))
                continue
            if before_item_cb is not None and not before_item_cb(img_path):
                rel = img_path.relative_to(root).as_posix()
                _record(ItemResult(rel_path=rel, status="skipped", elapsed_sec=0.0))
                continue
            res = caption_single_image(
                root, img_path, cfg, options, system_prompt, user_prompt, cancel_event
            )
            _record(res)
    else:
        def _run_one(img_path: Path) -> ItemResult:
            if cancel_event and cancel_event.is_set():
                return ItemResult(rel_path=img_path.relative_to(root).as_posix(), status="cancelled")
            if before_item_cb is not None and not before_item_cb(img_path):
                return ItemResult(rel_path=img_path.relative_to(root).as_posix(), status="skipped", elapsed_sec=0.0)
            return caption_single_image(
                root, img_path, cfg, options, system_prompt, user_prompt, cancel_event
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {pool.submit(_run_one, img_path): img_path for img_path in target_images}
            for fut in as_completed(future_map):
                _record(fut.result())

    summary.elapsed_sec = round(time.monotonic() - t_start, 2)
    return summary
