#!/usr/bin/env python3
"""Automatically collect LoRA training facts (+ optional local VLM summary)
and write them into a .safetensors header (trainer-agnostic).

Works standalone with any trainer (kohya_ss / sd-scripts, ai-toolkit, OneTrainer, etc.)
using only Python stdlib (+ optional Pillow for sample image resizing). If OneTrainer's
set_lora_metadata.py is found (or passed via --set-meta-script), it is reused; otherwise
the built-in atomic safetensors writer is used.

Dry-run by default: pass --apply to actually modify the .safetensors metadata.

Examples:
    # Generic usage (any trainer): LoRA + dataset captions (+ optional sample images / VLM)
    python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --dataset ./datasets/final/my_run/train --val-dataset ./datasets/final/my_run/val
    python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --dataset ./datasets/final/my_run/train --samples /path/to/samples --use-vlm --disable-reasoning --apply

    # Optional: auto-extract config, steps/epochs, and samples from a OneTrainer workspace
    python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --workspace /path/to/trainer/workspace/my_run --dataset ./datasets/final/my_run/train --val-dataset ./datasets/final/my_run/val --apply
"""

from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_VLM_CONFIG = PROJECT_ROOT / "config.local.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_TE_KEY_RE = re.compile(r"(?:^|[._])(text_encoder|te[1-4]?|clip|t5|qwen)(?:[._]|$)", re.IGNORECASE)
_STEP_EPOCH_RE = re.compile(r"(?:save|backup)-(\d+)-(\d+)-", re.IGNORECASE)
_TRAILING_STEP_RE = re.compile(r"_(\d{2,7})$")

VLM_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "description": {"type": "string"},
        "usage_hint": {"type": "string"},
    },
    "required": ["title", "description", "usage_hint"],
    "additionalProperties": False,
}


def read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Invalid safetensors header (truncated): {path}")
    return json.loads(header_bytes.decode("utf-8")), 8 + header_len


def _build_header_bytes(header: Dict[str, Any]) -> bytes:
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad = (-len(encoded)) % 8
    if pad:
        encoded += b" " * pad
    return struct.pack("<Q", len(encoded)) + encoded


def write_safetensors_metadata_builtin(
    lora_path: Path,
    updates: Dict[str, str],
    dry_run: bool = True,
    delete_keys: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Atomic built-in safetensors __metadata__ updater (preserves tensor payload bytes)."""
    header, data_offset = read_safetensors_header(lora_path)
    raw_meta = header.get("__metadata__")
    metadata: Dict[str, str] = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
    if delete_keys:
        for k in delete_keys:
            metadata.pop(str(k), None)
    metadata.update({k: str(v) for k, v in updates.items()})
    header["__metadata__"] = metadata

    if dry_run:
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return metadata

    new_header_bytes = _build_header_bytes(header)
    expected_payload_size = lora_path.stat().st_size - data_offset
    chunk_size = 8 * 1024 * 1024
    fd, tmp_name = tempfile.mkstemp(dir=lora_path.parent, prefix=".tmp_meta_", suffix=".safetensors")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, lora_path.open("rb") as src:
            dst.write(new_header_bytes)
            src.seek(data_offset)
            copied = 0
            while True:
                buf = src.read(chunk_size)
                if not buf:
                    break
                dst.write(buf)
                copied += len(buf)
        if copied != expected_payload_size:
            raise IOError(f"Payload size mismatch: copied {copied}, expected {expected_payload_size}")
        verify_header, verify_offset = read_safetensors_header(tmp_path)
        if verify_header.get("__metadata__") != metadata:
            raise IOError("Verification failed: written metadata does not match expected metadata")
        if tmp_path.stat().st_size - verify_offset != expected_payload_size:
            raise IOError("Verification failed: payload length changed")
        os.replace(tmp_path, lora_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    print(f"Updated metadata in: {lora_path}")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return metadata


def find_set_meta_script(explicit: Optional[Path], workspace: Optional[Path]) -> Optional[Path]:
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(explicit.expanduser().resolve())
    env_p = os.environ.get("SET_LORA_METADATA_SCRIPT", "").strip()
    if env_p:
        candidates.append(Path(env_p).expanduser().resolve())
    if workspace is not None:
        # Typical layout: <OneTrainer>/workspace/<run_name>
        candidates.append(workspace.parent.parent / "scripts" / "set_lora_metadata.py")
    for c in candidates:
        if c.is_file():
            return c
    return None


def normalize_chat_url(raw_url: str) -> str:
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    if "/v1/" in url:
        return url
    return f"{url}/v1/chat/completions"


def inspect_safetensors(lora_path: Path) -> Dict[str, Any]:
    header, _ = read_safetensors_header(lora_path)
    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    tensor_keys = [k for k in header.keys() if k != "__metadata__"]

    ranks: set[int] = set()
    dtypes: collections.Counter[str] = collections.Counter()
    has_te = False
    for k in tensor_keys:
        info = header.get(k)
        if not isinstance(info, dict):
            continue
        dt = str(info.get("dtype") or "")
        if dt:
            dtypes[dt] += 1
        shape = info.get("shape") or []
        if ("lora_A" in k or "lora_down" in k) and len(shape) >= 2:
            # PyTorch Linear/Conv lora_A / lora_down shapes are always [rank, in_features, ...];
            # in_features can be smaller than rank (e.g. [64, 12] on projector layers).
            ranks.add(int(shape[0]))
        if _TE_KEY_RE.search(k):
            has_te = True

    return {
        "existing_meta": {str(k): str(v) for k, v in meta.items()},
        "tensor_count": len(tensor_keys),
        "detected_ranks": sorted(ranks),
        "dtypes": dict(dtypes),
        "has_text_encoder_weights": has_te,
    }


def find_config_json(workspace: Optional[Path], explicit_cfg: Optional[Path]) -> Optional[Path]:
    if explicit_cfg is not None:
        return explicit_cfg.expanduser().resolve() if explicit_cfg.exists() else None
    if workspace is None or not workspace.exists():
        return None
    cfg_dir = workspace / "config"
    if not cfg_dir.is_dir():
        return None
    candidates = sorted(cfg_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def load_backup_progress(workspace: Optional[Path], hint_step: Optional[int] = None) -> Dict[str, int]:
    if workspace is None:
        return {}
    backup_dir = workspace / "backup"
    if not backup_dir.is_dir():
        return {}

    records: List[Dict[str, int]] = []
    for meta_p in backup_dir.glob("*/meta.json"):
        try:
            raw = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        tp = raw.get("train_progress")
        if not isinstance(tp, dict):
            continue
        step = int(tp.get("global_step") or 0)
        epoch = int(tp.get("epoch") or 0)
        if step > 0 or epoch > 0:
            records.append({"global_step": step, "epoch": epoch})

    if not records:
        return {}
    if hint_step is not None:
        exact = [r for r in records if r["global_step"] == hint_step]
        if exact:
            return exact[0]
    records.sort(key=lambda r: (r["global_step"], r["epoch"]), reverse=True)
    return records[0]


def infer_step_epoch_from_name(lora_path: Path) -> Tuple[Optional[int], Optional[int]]:
    m = _STEP_EPOCH_RE.search(lora_path.stem)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = _TRAILING_STEP_RE.search(lora_path.stem)
    if m2:
        return int(m2.group(1)), None
    return None, None


def collect_concepts_from_config(cfg: Dict[str, Any], cfg_path: Optional[Path]) -> Tuple[List[Path], List[Path], int, int]:
    concepts = cfg.get("concepts")
    if not isinstance(concepts, list) or not concepts:
        cfn = str(cfg.get("concept_file_name") or "").strip()
        if cfn and cfg_path is not None:
            for base in (cfg_path.parent, cfg_path.parent.parent, cfg_path.parent.parent.parent, Path.cwd()):
                cand = (base / cfn).resolve()
                if cand.exists() and cand.is_file():
                    try:
                        loaded = json.loads(cand.read_text(encoding="utf-8"))
                        if isinstance(loaded, list):
                            concepts = loaded
                            break
                    except Exception:
                        pass

    train_dirs: List[Path] = []
    val_dirs: List[Path] = []
    stat_train = 0
    stat_val = 0
    if isinstance(concepts, list):
        for c in concepts:
            if not isinstance(c, dict) or not c.get("enabled", True):
                continue
            ctype = str(c.get("type") or "STANDARD").upper()
            p_raw = str(c.get("path") or "").strip()
            p = Path(p_raw) if p_raw else None
            cnt = int((c.get("concept_stats") or {}).get("image_count") or 0)
            if ctype == "VALIDATION":
                if p and p.is_dir():
                    val_dirs.append(p)
                stat_val += cnt
            else:
                if p and p.is_dir():
                    train_dirs.append(p)
                stat_train += cnt
    return train_dirs, val_dirs, stat_train, stat_val


def analyze_dataset_dirs(
    dirs: Sequence[Path],
    max_captions: int = 30,
    collect_captions: bool = True,
    caption_max_chars: int = 400,
    trigger_threshold: float = 0.7,
) -> Dict[str, Any]:
    image_count = 0
    caption_count = 0
    first_tokens: collections.Counter[str] = collections.Counter()
    sample_captions: List[str] = []

    for d in dirs:
        if not d.exists() or not d.is_dir():
            continue
        imgs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        image_count += len(imgs)
        txts = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
        for tp in txts:
            try:
                text = tp.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                continue
            if not text:
                continue
            caption_count += 1
            if "," in text:
                tok = text.split(",", 1)[0].strip()
                if tok and len(tok) <= 64 and not any(ch in tok for ch in (".", "!", "?", "\n")):
                    first_tokens[tok] += 1
            sample_captions.append(text[:caption_max_chars] if caption_max_chars > 0 else text)

    trigger_word = ""
    threshold = max(0.0, min(1.0, float(trigger_threshold)))
    if caption_count > 0 and first_tokens:
        top_tok, top_cnt = first_tokens.most_common(1)[0]
        if top_cnt / caption_count >= threshold:
            trigger_word = top_tok

    picked: List[str] = []
    if collect_captions and sample_captions:
        if max_captions <= 0 or len(sample_captions) <= max_captions:
            picked = sample_captions
        else:
            step = len(sample_captions) / max_captions
            picked = [sample_captions[int(i * step)] for i in range(max_captions)]

    return {
        "image_count": image_count,
        "caption_count": caption_count,
        "trigger_word": trigger_word,
        "sample_captions": picked,
    }


def pick_sample_images(samples_dir: Optional[Path], max_samples: int = 3) -> List[Path]:
    """Select sample images from samples_dir. max_samples <= 0 selects all images."""
    if samples_dir is None or not samples_dir.is_dir():
        return []
    subdirs = sorted(d for d in samples_dir.iterdir() if d.is_dir())
    picked: List[Path] = []
    if subdirs:
        for d in subdirs:
            imgs = sorted(
                (p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                key=lambda p: (p.stat().st_mtime, p.name),
                reverse=True,
            )
            if max_samples <= 0:
                picked.extend(imgs)
            elif imgs:
                picked.append(imgs[0])
                if len(picked) >= max_samples:
                    break
    else:
        imgs = sorted(
            (p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=lambda p: (p.stat().st_mtime, p.name),
            reverse=True,
        )
        picked = imgs if max_samples <= 0 else imgs[:max_samples]
    return picked


def encode_image_data_url(image_path: Path, max_side: int = 768) -> str:
    try:
        from PIL import Image, ImageOps

        with Image.open(image_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if max_side > 0 and max(w, h) > max_side:
                scale = max_side / max(w, h)
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except ImportError:
        raw = image_path.read_bytes()
        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{b64}"


def _parse_json_object(text: str) -> Dict[str, Any]:
    s = (text or "").strip()
    if "<think>" in s.lower() and "</think>" in s.lower():
        s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            parsed = json.loads(s[start : end + 1])
        else:
            raise
    if not isinstance(parsed, dict):
        raise ValueError("VLM response JSON is not an object.")
    return parsed


def build_default_vlm_rules(
    output_language: str = "en",
    title_max_chars: int = 60,
    description_sentences: str = "2-3",
    usage_hint_sentences: str = "1-2",
) -> str:
    lang_norm = (output_language or "en").strip().lower()
    if lang_norm in ("zh", "zh-cn", "chinese"):
        lang_desc = "Simplified Chinese"
    elif lang_norm == "auto":
        lang_desc = "appropriate (match the extra instructions language if specified, otherwise English)"
    else:
        lang_desc = "English"
    desc_range = (description_sentences or "2-3").strip() or "2-3"
    usage_range = (usage_hint_sentences or "1-2").strip() or "1-2"
    title_limit = f"<= {title_max_chars} chars" if int(title_max_chars or 0) > 0 else "concise"
    return "\n".join(
        [
            "Rules:",
            "- Focus strictly on WHAT the LoRA generates and how to use it — do NOT repeat training hyperparameters",
            "  (do NOT mention epochs, steps, rank, alpha, learning rate, scheduler, optimizer, batch size, base model path, or text encoder status;",
            "  those are already stored in separate structured metadata keys).",
            "- Be literal, factual, and matter-of-fact: NEVER censor, soften, omit, or euphemize visible adult/NSFW elements",
            "  (describe actual garment conditions, exposed anatomy, poses, and actions directly if present in captions/samples).",
            "- Do NOT invent unverified strength numbers, author claims, or quality buzzwords (no 'masterpiece', '8k', 'ultra detailed').",
            "- Do NOT include any local filesystem paths.",
            f"- 'title': concise ({title_limit}), naming the model family and core concept/trigger.",
            f"- 'description': {desc_range} clear {lang_desc} sentences covering what this LoRA excels at generating: core subject/concept,",
            "  garments/materials/states, pose/action range, framing/camera angles, and lighting/photographic look seen in the captions and samples.",
            f"- 'usage_hint': {usage_range} actionable {lang_desc} sentences telling users to include the exact trigger word (if present) and which",
            "  concrete prompt details (e.g., framing/angle, garment type and state, pose/hand action, setting, lighting) to specify for best control.",
        ]
    )


DEFAULT_VLM_RULES = build_default_vlm_rules()


def call_vlm_summary(
    api_url: str,
    api_key: str,
    model: str,
    facts: Dict[str, Any],
    sample_captions: Sequence[str],
    sample_images: Sequence[Path],
    timeout_sec: int = 120,
    disable_reasoning: bool = False,
    extra_instructions: str = "",
    temperature: float = 0.2,
    max_tokens: int = 1024,
    sample_max_side: int = 768,
    output_language: str = "en",
    title_max_chars: int = 60,
    description_sentences: str = "2-3",
    usage_hint_sentences: str = "1-2",
    custom_prompt_rules: str = "",
    val_captions: Sequence[str] = (),
) -> Dict[str, str]:
    endpoint = normalize_chat_url(api_url)
    if not endpoint or not model.strip():
        raise ValueError("Both --api-url and --model are required when --use-vlm is enabled.")

    # Keep VLM context focused on semantics so description explains capability, not hyperparameters.
    vlm_context = {
        k: facts[k]
        for k in ("architecture", "trigger_word", "run_name", "train_images", "val_images")
        if k in facts
    }

    rules_block = (custom_prompt_rules or "").strip() or build_default_vlm_rules(
        output_language=output_language,
        title_max_chars=title_max_chars,
        description_sentences=description_sentences,
        usage_hint_sentences=usage_hint_sentences,
    )

    prompt_lines = [
        "You are writing concise, objective safetensors metadata describing what a locally trained LoRA does.",
        "Return strict JSON matching the schema with keys: title, description, usage_hint.",
        rules_block,
        "",
        f"Basic context:\n{json.dumps(vlm_context, ensure_ascii=False, indent=2)}",
    ]
    extra = (extra_instructions or "").strip()
    if extra:
        prompt_lines.append(
            "\nAdditional user focus instructions (prioritize emphasizing these aspects while staying factual and obeying the JSON schema and rules above):"
            f"\n{extra}"
        )
    if sample_captions:
        joined_caps = "\n".join(f"- {c}" for c in sample_captions)
        prompt_lines.append(f"\nRepresentative training captions:\n{joined_caps}")
    if val_captions:
        joined_val = "\n".join(f"- {c}" for c in val_captions)
        prompt_lines.append(f"\nRepresentative validation captions:\n{joined_val}")
    if sample_images:
        prompt_lines.append(f"\nAttached are {len(sample_images)} sample/reference image(s).")

    content: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(prompt_lines)}]
    for img_p in sample_images:
        content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(img_p, max_side=sample_max_side)}})

    payload: Dict[str, Any] = {
        "model": model.strip(),
        "temperature": max(0.0, min(2.0, float(temperature))),
        "max_tokens": max(64, int(max_tokens)),
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "lora_metadata_summary", "strict": True, "schema": VLM_SCHEMA},
        },
        "messages": [{"role": "user", "content": content}],
    }
    if disable_reasoning:
        payload["reasoning_effort"] = "none"
        payload["reasoning_budget_tokens"] = 0

    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = data["choices"][0]["message"].get("content") or ""
    parsed = _parse_json_object(raw)
    return {
        "title": str(parsed.get("title") or "").strip(),
        "description": str(parsed.get("description") or "").strip(),
        "usage_hint": str(parsed.get("usage_hint") or "").strip(),
    }


def load_vlm_config(vlm_cfg_path: Optional[Path]) -> Dict[str, str]:
    target = vlm_cfg_path.expanduser().resolve() if vlm_cfg_path else DEFAULT_LOCAL_VLM_CONFIG
    if not target.exists():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        "api_url": str(raw.get("api_url") or ""),
        "api_key": str(raw.get("api_key") or ""),
        "model": str(raw.get("model") or ""),
    }


def format_resolution(raw_res: Any) -> str:
    s = str(raw_res or "").strip()
    if not s:
        return ""
    if "x" in s.lower():
        return s.lower()
    if s.isdigit():
        return f"{s}x{s}"
    return s


def build_default_summary(facts: Dict[str, Any]) -> Dict[str, str]:
    arch = facts.get("architecture") or facts.get("model_type") or "LoRA"
    tw = facts.get("trigger_word") or ""
    run_name = facts.get("run_name") or ""
    title = f"{arch} - {tw}" if tw else (f"{arch} - {run_name}" if run_name else f"{arch} LoRA")

    parts: List[str] = []
    if facts.get("base_model"):
        parts.append(f"base={facts['base_model']}")
    if facts.get("train_images"):
        ds = f"{facts['train_images']} train"
        if facts.get("val_images"):
            ds += f" / {facts['val_images']} val"
        parts.append(ds)
    if facts.get("epochs") and facts.get("global_step"):
        parts.append(f"{facts['epochs']} epochs / {facts['global_step']} steps")
    elif facts.get("global_step"):
        parts.append(f"{facts['global_step']} steps")
    if facts.get("lora_rank"):
        ra = f"rank {facts['lora_rank']}"
        if facts.get("lora_alpha"):
            ra += f" / alpha {facts['lora_alpha']}"
        parts.append(ra)
    if facts.get("learning_rate"):
        lr_s = f"lr={facts['learning_rate']}"
        if facts.get("lr_scheduler"):
            lr_s += f" {facts['lr_scheduler']}"
        parts.append(lr_s)
    if facts.get("optimizer"):
        parts.append(str(facts["optimizer"]))
    if facts.get("train_text_encoder") is False:
        parts.append("text encoder frozen")
    elif facts.get("train_text_encoder") is True:
        parts.append("text encoder trained")

    trainer = facts.get("trainer") or ""
    desc = f"{arch} LoRA trained locally with {trainer}" if trainer else f"{arch} LoRA trained locally"
    if parts:
        desc += f" ({', '.join(parts)})"
    desc += "."

    if tw:
        usage = (
            f"Include trigger word '{tw}' at the start of your prompt, followed by a clear "
            "natural-language description of framing, angle, posture, clothing, setting, and lighting."
        )
    else:
        usage = "Describe framing, subject, pose, clothing, setting, and lighting clearly in natural language."

    return {"title": title, "description": desc, "usage_hint": usage}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Auto-extract LoRA training facts (+ optional local VLM summary) and write safetensors __metadata__."
    )
    p.add_argument("lora", type=Path, help="Path to the .safetensors LoRA file.")
    p.add_argument("--workspace", type=Path, default=None, help="Optional OneTrainer workspace run folder (e.g. /path/to/workspace/my_run).")
    p.add_argument("--config", type=Path, default=None, help="Optional explicit OneTrainer config JSON path.")
    p.add_argument("--trainer", default=None, help="Optional trainer label for metadata description (e.g. kohya_ss, ai-toolkit, OneTrainer).")
    p.add_argument("--dataset", type=Path, action="append", default=[], help="Train dataset folder (repeatable; overrides config concepts).")
    p.add_argument("--val-dataset", type=Path, action="append", default=[], help="Validation dataset folder (repeatable).")
    p.add_argument("--samples", type=Path, default=None, help="Optional sample images directory (defaults to <workspace>/samples when set).")
    p.add_argument(
        "--set-meta-script",
        type=Path,
        default=None,
        help="Optional path to OneTrainer's set_lora_metadata.py (auto-detected if present; otherwise uses built-in writer).",
    )
    p.add_argument("--title", default=None, help="Override modelspec.title.")
    p.add_argument("--trigger-word", default=None, help="Override trigger_word.")
    p.add_argument("--recommended-weight", default=None, help="Optional recommended_weight.")
    p.add_argument("--author", default=None, help="Optional modelspec.author.")
    p.add_argument("--license", default=None, help="Optional modelspec.license.")
    p.add_argument("--embed-config", action="store_true", help="Also embed full OneTrainer config JSON under ot_config.")
    # Optional local VLM options
    p.add_argument("--use-vlm", action="store_true", help="Call a local OpenAI-compatible VLM to enrich title/description/usage_hint.")
    p.add_argument("--vlm-config", type=Path, default=None, help="Optional JSON file containing api_url/api_key/model (defaults to ./config.local.json).")
    p.add_argument("--api-url", default=os.environ.get("VLM_API_URL", ""), help="OpenAI-compatible Vision API base URL.")
    p.add_argument("--api-key", default=os.environ.get("VLM_API_KEY", ""), help="API key (default: env VLM_API_KEY or config.local.json).")
    p.add_argument("--model", default=os.environ.get("VLM_MODEL", ""), help="Vision model ID (default: env VLM_MODEL or config.local.json).")
    p.add_argument("--max-samples", type=int, default=3, help="Max sample images sent to VLM (default: 3; 0 = all images).")
    p.add_argument("--max-captions", type=int, default=30, help="Max dataset captions sent to VLM (default: 30; 0 = all captions).")
    p.add_argument("--timeout", type=int, default=120, help="VLM request timeout seconds (default: 120).")
    p.add_argument("--disable-reasoning", action="store_true", help="Send reasoning_effort=none & reasoning_budget_tokens=0.")
    p.add_argument(
        "--extra-instructions",
        default="",
        help="Optional extra instructions telling the VLM what to emphasize in the summary.",
    )
    # Safety
    p.add_argument("--apply", action="store_true", help="Write metadata into the .safetensors file (default is dry-run).")
    return p


def main() -> int:
    args = build_parser().parse_args()
    lora_path: Path = args.lora.expanduser().resolve()
    if not lora_path.is_file():
        print(f"[ERR] LoRA file not found: {lora_path}", file=sys.stderr)
        return 1

    workspace = args.workspace.expanduser().resolve() if args.workspace else None
    set_meta_script = find_set_meta_script(args.set_meta_script, workspace)

    st_info = inspect_safetensors(lora_path)
    existing = st_info["existing_meta"]

    cfg_path = find_config_json(workspace, args.config)
    cfg: Dict[str, Any] = {}
    if cfg_path is not None:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    name_step, name_epoch = infer_step_epoch_from_name(lora_path)
    prog = load_backup_progress(workspace, hint_step=name_step)
    if name_step is not None:
        global_step = name_step
        epoch = name_epoch if name_epoch is not None else (
            prog.get("epoch") if prog.get("global_step") == name_step else (int(cfg["epochs"]) if cfg.get("epochs") else None)
        )
    else:
        global_step = prog.get("global_step")
        epoch = prog.get("epoch") or (int(cfg["epochs"]) if cfg.get("epochs") else None)

    cfg_train_dirs, cfg_val_dirs, stat_train, stat_val = collect_concepts_from_config(cfg, cfg_path)
    train_dirs = [p.expanduser().resolve() for p in args.dataset] if args.dataset else cfg_train_dirs
    val_dirs = [p.expanduser().resolve() for p in args.val_dataset] if args.val_dataset else cfg_val_dirs

    train_stats = analyze_dataset_dirs(train_dirs, max_captions=args.max_captions, collect_captions=True)
    val_stats = analyze_dataset_dirs(val_dirs, max_captions=0, collect_captions=False)

    train_images = train_stats["image_count"] or stat_train or None
    val_images = val_stats["image_count"] or stat_val or None
    trigger_word = args.trigger_word if args.trigger_word is not None else train_stats["trigger_word"]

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

    train_te: Optional[bool]
    if st_info["has_text_encoder_weights"]:
        train_te = True
    elif isinstance(cfg.get("text_encoder"), dict) and "train" in cfg["text_encoder"]:
        train_te = bool(cfg["text_encoder"]["train"])
    else:
        train_te = None

    opt_cfg = cfg.get("optimizer") if isinstance(cfg.get("optimizer"), dict) else {}
    res_str = format_resolution(cfg.get("resolution"))
    arch = existing.get("modelspec.architecture") or str(cfg.get("model_type") or "")

    trainer_label = args.trainer or ("OneTrainer" if (cfg_path is not None or workspace is not None) else None)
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

    summary = build_default_summary(facts)
    samples_dir = args.samples.expanduser().resolve() if args.samples else ((workspace / "samples") if workspace else None)
    sample_images = pick_sample_images(samples_dir, max_samples=args.max_samples)

    if args.use_vlm:
        file_vlm = load_vlm_config(args.vlm_config)
        api_url = args.api_url or file_vlm.get("api_url") or "http://127.0.0.1:11434/v1"
        api_key = args.api_key or file_vlm.get("api_key") or "EMPTY"
        model = args.model or file_vlm.get("model") or ""
        print(f"[INFO] Calling VLM ({model or 'missing'}) with {len(sample_images)} sample image(s) and {len(train_stats['sample_captions'])} caption(s)...")
        vlm_out = call_vlm_summary(
            api_url=api_url,
            api_key=api_key,
            model=model,
            facts=facts,
            sample_captions=train_stats["sample_captions"],
            sample_images=sample_images,
            timeout_sec=args.timeout,
            disable_reasoning=args.disable_reasoning,
            extra_instructions=args.extra_instructions,
        )
        for k in ("title", "description", "usage_hint"):
            if vlm_out.get(k):
                summary[k] = vlm_out[k]

    if args.title is not None:
        summary["title"] = args.title

    cmd: List[str] = [sys.executable, str(set_meta_script), str(lora_path)]
    if not args.apply:
        cmd.append("--dry-run")
    cmd += ["--title", summary["title"]]
    cmd += ["--description", summary["description"]]
    cmd += ["--usage-hint", summary["usage_hint"]]
    if res_str:
        cmd += ["--resolution", res_str]
    if trigger_word:
        cmd += ["--trigger-word", trigger_word]
    if args.recommended_weight is not None:
        cmd += ["--recommended-weight", args.recommended_weight]
    if args.author is not None:
        cmd += ["--author", args.author]
    if args.license is not None:
        cmd += ["--license", args.license]
    if args.embed_config and cfg_path is not None:
        cmd += ["--config", str(cfg_path)]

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
    for key in kv_fields:
        if key not in facts:
            continue
        val = facts[key]
        val_str = ("true" if val else "false") if isinstance(val, bool) else str(val)
        cmd += ["--set", f"{key}={val_str}"]

    mode = "APPLY" if args.apply else "DRY-RUN"
    writer_label = str(set_meta_script) if set_meta_script is not None else "built-in atomic writer"
    print(f"[INFO] Mode: {mode}")
    print(f"[INFO] Writer: {writer_label}")
    print(f"[INFO] Config: {cfg_path if cfg_path else '(none)'}")
    print(f"[INFO] Train dirs: {len(train_dirs)} | Val dirs: {len(val_dirs)} | Samples found: {len(sample_images)}")
    if set_meta_script is not None:
        res = subprocess.run(cmd, check=False)
        rc = res.returncode
    else:
        updates: Dict[str, str] = {
            "modelspec.title": summary["title"],
            "modelspec.description": summary["description"],
            "modelspec.usage_hint": summary["usage_hint"],
        }
        if res_str:
            updates["modelspec.resolution"] = res_str
        if trigger_word:
            updates["trigger_word"] = trigger_word
        if args.recommended_weight is not None:
            updates["recommended_weight"] = str(args.recommended_weight)
        if args.author is not None:
            updates["modelspec.author"] = str(args.author)
        if args.license is not None:
            updates["modelspec.license"] = str(args.license)
        if args.embed_config and cfg_path is not None:
            updates["ot_config"] = json.dumps(cfg, ensure_ascii=False, separators=(",", ":"))
        for key in kv_fields:
            if key not in facts:
                continue
            val = facts[key]
            updates[key] = ("true" if val else "false") if isinstance(val, bool) else str(val)
        write_safetensors_metadata_builtin(lora_path, updates, dry_run=not args.apply)
        rc = 0
    if not args.apply and rc == 0:
        print("\n[INFO] Dry-run only. Re-run with --apply to write metadata into the .safetensors file.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
