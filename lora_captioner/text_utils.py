"""Caption cleanup, trigger word enforcement, atomic I/O, QC, and bulk edit."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .image_utils import caption_path_for

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:text|markdown|md|caption|json)?\s*|\s*```$", flags=re.IGNORECASE)
_LEAD_IN_RE = re.compile(
    r"^(?:here(?:'s| is)\s+(?:the\s+)?(?:image\s+)?(?:training\s+)?caption(?:\s+for\s+this\s+image)?|"
    r"(?:final\s+)?caption|description|output)\s*:\s*",
    flags=re.IGNORECASE,
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_QUOTED_SHORT_RE = re.compile(
    r'"[^"\n]{1,40}"'
    r"|“[^”\n]{1,40}”"
    r"|‘[^’\n]{1,40}’"
    r"|(?<![A-Za-z0-9])'[^'\n]{1,40}'(?![A-Za-z0-9])"
)
_SPACE_RE = re.compile(r"[ \t]+")
_CAPTION_EN_TAG_RE = re.compile(r"<caption_en>(.*?)</caption_en>", flags=re.DOTALL | re.IGNORECASE)
_CAPTION_ZH_TAG_RE = re.compile(r"<caption_zh>(.*?)</caption_zh>", flags=re.DOTALL | re.IGNORECASE)
_STRAY_CAPTION_TAG_RE = re.compile(r"</?caption_(?:en|zh)>", flags=re.IGNORECASE)
_MARKER_ZH_SPLIT_RE = re.compile(
    r"(?:^|\n)\s*(?:caption_zh|chinese(?:\s+translation)?|translation_zh|中文(?:对照|翻译)?)\s*[:：]\s*",
    flags=re.IGNORECASE,
)
_MARKER_EN_PREFIX_RE = re.compile(
    r"^\s*(?:caption_en|english(?:\s+caption)?|英文(?:标注)?)\s*[:：]\s*",
    flags=re.IGNORECASE,
)


def _unquoted_han_count(text: str) -> int:
    return len(_HAN_RE.findall(_QUOTED_SHORT_RE.sub("", text or "")))


def _is_predominantly_zh(text: str) -> bool:
    unquoted = _QUOTED_SHORT_RE.sub("", text or "").strip()
    if not unquoted:
        return False
    han = len(_HAN_RE.findall(unquoted))
    non_space = len(re.sub(r"\s+", "", unquoted))
    return han >= 8 and non_space > 0 and (han / non_space) >= 0.25


def _split_unlabeled_bilingual(text: str) -> tuple[str, str]:
    """Split an unlabeled English caption followed by a Chinese translation paragraph."""
    cleaned_raw = _STRAY_CAPTION_TAG_RE.sub("", text or "").strip()
    if not cleaned_raw:
        return "", ""
    if _unquoted_han_count(cleaned_raw) < 8:
        return clean_caption(cleaned_raw), ""

    # 1) Multi-line split: English line(s) followed by predominantly Chinese trailing line(s)
    lines = [ln.strip() for ln in cleaned_raw.splitlines() if ln.strip()]
    if len(lines) >= 2:
        for i in range(1, len(lines)):
            head = " ".join(lines[:i])
            tail = " ".join(lines[i:])
            if _unquoted_han_count(head) < 4 and _LATIN_WORD_RE.search(head) and _is_predominantly_zh(tail):
                return clean_caption(head), clean_caption(tail)

    # 2) Same-line sentence-boundary split: "...depth of field. 一张..."
    collapsed = clean_caption(cleaned_raw)
    for m in re.finditer(r"([.!?])\s+(?=[\u4e00-\u9fff])", collapsed):
        head = collapsed[: m.end(1)].strip()
        tail = collapsed[m.end() :].strip()
        if _unquoted_han_count(head) < 4 and _LATIN_WORD_RE.search(head) and _is_predominantly_zh(tail):
            return clean_caption(head), clean_caption(tail)

    return collapsed, ""


def parse_bilingual_caption(raw_text: str) -> tuple[str, str]:
    """Extract (english_caption, chinese_translation) from a bilingual VLM response.

    Prefers <caption_en>...</caption_en> and <caption_zh>...</caption_zh> blocks,
    with safe fallbacks for JSON, labeled sections, or unlabeled EN+ZH paragraphs.
    Never leaves XML tags in output.
    """
    if not raw_text:
        return "", ""
    text = _THINK_RE.sub("", raw_text).strip()
    text = _FENCE_RE.sub("", text).strip()

    en_match = _CAPTION_EN_TAG_RE.search(text)
    zh_match = _CAPTION_ZH_TAG_RE.search(text)
    if en_match or zh_match:
        if en_match:
            en_raw = en_match.group(1)
        else:
            en_raw = _MARKER_EN_PREFIX_RE.sub("", text[: zh_match.start()])  # type: ignore[union-attr]
        if zh_match:
            zh_raw = zh_match.group(1)
        else:
            zh_raw = _MARKER_ZH_SPLIT_RE.sub("", text[en_match.end() :])  # type: ignore[union-attr]
        en_clean = clean_caption(_STRAY_CAPTION_TAG_RE.sub("", en_raw))
        zh_clean = clean_caption(_STRAY_CAPTION_TAG_RE.sub("", zh_raw))
        if not zh_match and not is_valid_zh_translation(en_clean, zh_clean):
            zh_clean = ""
        return en_clean, zh_clean

    # JSON fallback (in case a model ignores XML tags and returns JSON)
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                en_val = obj.get("caption_en") or obj.get("en") or obj.get("caption") or ""
                zh_val = (
                    obj.get("caption_zh")
                    or obj.get("translation_zh")
                    or obj.get("zh")
                    or ""
                )
                if isinstance(en_val, str) and en_val.strip():
                    return clean_caption(en_val), clean_caption(str(zh_val or ""))
        except json.JSONDecodeError:
            pass

    # Labeled section fallback (e.g. "CAPTION_EN: ... \n CAPTION_ZH: ...")
    zh_split = _MARKER_ZH_SPLIT_RE.split(text, maxsplit=1)
    if len(zh_split) == 2:
        en_part = _MARKER_EN_PREFIX_RE.sub("", zh_split[0])
        en_clean = clean_caption(_STRAY_CAPTION_TAG_RE.sub("", en_part))
        zh_clean = clean_caption(_STRAY_CAPTION_TAG_RE.sub("", zh_split[1]))
        if en_clean:
            return en_clean, zh_clean

    # Unlabeled EN paragraph followed by ZH translation fallback
    return _split_unlabeled_bilingual(text)


def is_valid_zh_translation(en_text: str, zh_text: str) -> bool:
    """Return True if zh_text looks like an actual Chinese translation of en_text."""
    zh = (zh_text or "").strip()
    en = (en_text or "").strip()
    if not zh:
        return False
    if en and zh.lower() == en.lower():
        return False
    if _LATIN_WORD_RE.search(en) and not _HAN_RE.search(zh):
        return False
    return True


def clean_caption(raw_text: str) -> str:
    """Strip reasoning blocks, markdown fences, conversational preambles, and outer quotes."""
    if not raw_text:
        return ""
    text = _THINK_RE.sub("", raw_text).strip()
    # Handle stray unclosed <think> if model truncated mid-thought
    if "<think>" in text.lower() and "</think>" in text.lower():
        text = _THINK_RE.sub("", text).strip()
    text = _FENCE_RE.sub("", text).strip()
    text = _LEAD_IN_RE.sub("", text).strip()
    # Strip surrounding matching quotes if the entire output is quoted
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    # Collapse multi-line paragraphs cleanly into a single natural-language paragraph
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    text = " ".join(lines)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def has_trigger_word(text: str, trigger_word: str) -> bool:
    """Case-insensitive boundary-aware check for trigger_word in text."""
    trigger = (trigger_word or "").strip()
    if not trigger:
        return True
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(trigger)}(?![A-Za-z0-9_])",
        flags=re.IGNORECASE,
    )
    return bool(pattern.search(text or ""))


def apply_trigger_word(
    caption: str,
    trigger_word: str,
    mode: str = "prefix",
    separator: str = ", ",
) -> str:
    """Programmatically enforce trigger word without trusting VLM memory.

    Modes:
    - prefix: prepend `trigger_word + separator` unless already present.
    - placeholder: replace `{trigger}` if present, otherwise fall back to prefix.
    - none: leave caption untouched.
    """
    text = (caption or "").strip()
    trigger = (trigger_word or "").strip()
    if not trigger or mode == "none":
        return text
    if not text:
        return trigger

    if mode == "placeholder":
        if "{trigger}" in text:
            return text.replace("{trigger}", trigger).strip()
        if has_trigger_word(text, trigger):
            return text
        return f"{trigger}{separator}{text}".strip()

    # Default: prefix mode
    if has_trigger_word(text, trigger):
        return text
    return f"{trigger}{separator}{text}".strip()


def read_caption(image_path: Path) -> str:
    txt_path = caption_path_for(image_path)
    if not txt_path.exists():
        return ""
    return txt_path.read_text(encoding="utf-8", errors="replace").strip()


def write_caption_atomic(image_path: Path, caption: str) -> Path:
    """Write sidecar .txt atomically via temporary file + os.replace."""
    txt_path = caption_path_for(image_path)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = txt_path.with_name(f".{txt_path.name}.{os.getpid()}.tmp")
    content = (caption or "").strip()
    if content:
        content += "\n"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, txt_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return txt_path


def check_caption_issues(
    caption: str,
    exists: bool,
    trigger_word: str = "",
    min_chars: int = 20,
    max_chars: int = 1200,
) -> List[str]:
    """Return human-readable issue codes for a single caption."""
    issues: List[str] = []
    if not exists:
        return ["missing_txt"]
    text = (caption or "").strip()
    if not text:
        return ["empty"]
    unquoted_text = _QUOTED_SHORT_RE.sub("", text)
    if _CJK_RE.search(unquoted_text):
        issues.append("contains_cjk")
    if trigger_word and not has_trigger_word(text, trigger_word):
        issues.append("missing_trigger")
    if "<think>" in text.lower() or "```" in text:
        issues.append("raw_markup")
    if len(text) < max(1, min_chars):
        issues.append("too_short")
    if max_chars > 0 and len(text) > max_chars:
        issues.append("too_long")
    return issues


ISSUE_LABELS: Dict[str, str] = {
    "missing_txt": "missing .txt",
    "empty": "empty",
    "contains_cjk": "contains CJK",
    "missing_trigger": "missing trigger",
    "raw_markup": "raw markup",
    "too_short": "too short",
    "too_long": "too long",
}


@dataclass
class QCReport:
    total_images: int
    captioned: int
    issue_count: int
    summary: Dict[str, int] = field(default_factory=dict)
    items: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def run_qc(
    root: Path,
    images: Sequence[Path],
    trigger_word: str = "",
    min_chars: int = 20,
    max_chars: int = 1200,
) -> QCReport:
    """Inspect captions for all given images and summarize issues."""
    summary: Dict[str, int] = {}
    items: List[Dict[str, object]] = []
    captioned = 0
    for img_path in images:
        txt_path = caption_path_for(img_path)
        exists = txt_path.exists()
        text = read_caption(img_path) if exists else ""
        if text:
            captioned += 1
        issues = check_caption_issues(
            text,
            exists=exists,
            trigger_word=trigger_word,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if issues:
            for code in issues:
                summary[code] = summary.get(code, 0) + 1
            items.append(
                {
                    "rel_path": img_path.relative_to(root).as_posix(),
                    "issues": issues,
                    "issue_labels": [ISSUE_LABELS.get(c, c) for c in issues],
                    "char_count": len(text),
                    "preview": text[:160],
                }
            )
    return QCReport(
        total_images=len(images),
        captioned=captioned,
        issue_count=len(items),
        summary=summary,
        items=items,
    )


def apply_bulk_edit_to_text(
    text: str,
    find: str = "",
    replace: str = "",
    use_regex: bool = False,
    prepend_trigger: str = "",
    separator: str = ", ",
    remove_phrases: Optional[List[str]] = None,
) -> str:
    """Apply deterministic text edits to a single caption string."""
    out = (text or "").strip()

    if find:
        if use_regex:
            out = re.sub(find, replace, out)
        else:
            out = out.replace(find, replace)

    if remove_phrases:
        for phrase in remove_phrases:
            p = (phrase or "").strip()
            if not p:
                continue
            out = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(p)}(?![A-Za-z0-9_])",
                "",
                out,
                flags=re.IGNORECASE,
            )

    # Clean punctuation gaps left by removals
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r",\s*,+", ", ", out)
    out = _SPACE_RE.sub(" ", out).strip(" ,")

    if prepend_trigger:
        out = apply_trigger_word(out, prepend_trigger, mode="prefix", separator=separator)

    return out.strip()


def bulk_edit_captions(
    root: Path,
    images: Sequence[Path],
    find: str = "",
    replace: str = "",
    use_regex: bool = False,
    prepend_trigger: str = "",
    separator: str = ", ",
    remove_phrases: Optional[List[str]] = None,
    dry_run: bool = True,
) -> Dict[str, object]:
    """Batch-edit existing captions across images with optional dry-run preview."""
    changed: List[Dict[str, str]] = []
    skipped = 0
    for img_path in images:
        txt_path = caption_path_for(img_path)
        if not txt_path.exists():
            skipped += 1
            continue
        before = read_caption(img_path)
        if not before:
            skipped += 1
            continue
        after = apply_bulk_edit_to_text(
            before,
            find=find,
            replace=replace,
            use_regex=use_regex,
            prepend_trigger=prepend_trigger,
            separator=separator,
            remove_phrases=remove_phrases,
        )
        if after != before:
            if not dry_run:
                write_caption_atomic(img_path, after)
            changed.append(
                {
                    "rel_path": img_path.relative_to(root).as_posix(),
                    "before": before,
                    "after": after,
                }
            )
    return {
        "dry_run": dry_run,
        "scanned": len(images),
        "skipped": skipped,
        "changed_count": len(changed),
        "changes": changed,
    }
