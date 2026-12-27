"""Built-in and custom captioning presets tailored for Krea 2 and MOSS-Image."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .i18n import tr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_PRESETS_PATH = PROJECT_ROOT / "presets.local.json"
PRESET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
DEFAULT_USER_PROMPT = (
    "Write a concise, accurate English natural-language caption for this image following the system instructions."
)


@dataclass(frozen=True)
class CaptionPreset:
    id: str
    name: str
    model_family: str  # krea2 | moss_image | general
    category: str  # character | style | object | general
    style: str  # natural | tags
    description: str
    system_prompt: str
    user_prompt: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


_OUTPUT_CONTRACT = (
    "Output rules:\n"
    "- Output ONLY the final English caption text.\n"
    "- Do NOT include any trigger word (it will be prepended automatically in post-processing).\n"
    "- Do NOT include preambles, labels (like 'Caption:'), bullet points, markdown fences, or commentary.\n"
    "- Do NOT invent quality buzzwords such as 'masterpiece', 'best quality', '8k', '4k', 'ultra detailed', or 'award winning'.\n"
    "- Describe only what is actually visible; do not guess hidden details or names."
)

BUILTIN_PRESETS: List[CaptionPreset] = [
    CaptionPreset(
        id="krea2_action",
        name="Krea 2 · Action / Pose (Natural)",
        model_family="krea2",
        category="action",
        style="natural",
        description="For Krea 2 action/pose LoRAs (opposite of character): explicitly describe appearance, clothing, framing, angle, background, and lighting so only the core action binds to the trigger word.",
        system_prompt=(
            "You are a precise dataset captioner preparing objective English natural-language captions for training a Krea 2 action/pose LoRA.\n"
            "Your goal is the OPPOSITE of a character LoRA: explicitly describe all variable context so ONLY the target action/pose binds to the trigger word:\n"
            "- Write 2 to 4 clear, literal declarative sentences in neutral, matter-of-fact language.\n"
            "- Explicitly state the shot framing and camera angle (e.g., 'A close-up high-angle photograph...', 'A medium full-body eye-level shot...').\n"
            "- Explicitly describe the subject's visible appearance (hair, skin tone, body type, expression/gaze), clothing/accessories/footwear (colors, materials, sheen, fit), and any props.\n"
            "- Explicitly describe the setting, background objects, surface textures, and lighting direction/mood.\n"
            "- Avoid inventing hidden details.\n"
            f"{_OUTPUT_CONTRACT}"
        ),
        user_prompt=(
            "Write an objective, concrete English natural-language training caption for this image following the system instructions. "
            "Explicitly include framing, camera angle, appearance, clothing, setting, and lighting so only the core action stays bound to the trigger word."
        ),
    ),
    CaptionPreset(
        id="krea2_character",
        name="Krea 2 · Character (Natural)",
        model_family="krea2",
        category="character",
        style="natural",
        description="For Krea 2 character LoRAs: describes outfit, pose, expression, setting, and lighting while leaving fixed identity traits to the trigger word.",
        system_prompt=(
            "You are a precise dataset captioner preparing English natural-language captions for training a Krea 2 character LoRA.\n"
            "Write 2 to 4 clear, fluent declarative sentences describing the visible scene so the model separates variable context from the subject identity:\n"
            "- Start with the shot framing/camera angle and the subject's role (e.g., 'A medium close-up photograph of a young woman...').\n"
            "- Describe the pose, action, gaze direction, and facial expression.\n"
            "- Describe clothing, accessories, and held objects accurately (colors, textures, layering).\n"
            "- Describe the environment, background elements, lighting direction/mood, and depth of field.\n"
            "- Avoid over-describing subtle permanent facial identity traits (like exact nose shape or cheekbones) so they stay bound to the trigger word; keep hair/eye notes brief or only when visibly varied/styled.\n"
            f"{_OUTPUT_CONTRACT}"
        ),
        user_prompt=(
            "Write an accurate English natural-language training caption for this image following the system instructions. "
            "Keep it concise, concrete, and strictly grounded in visible pixels."
        ),
    ),
    CaptionPreset(
        id="krea2_style",
        name="Krea 2 · Art Style (Natural)",
        model_family="krea2",
        category="style",
        style="natural",
        description="For Krea 2 style LoRAs: describes subjects, composition, setting, and lighting while avoiding explicit style terms.",
        system_prompt=(
            "You are a precise dataset captioner preparing English natural-language captions for training a Krea 2 art-style LoRA.\n"
            "Your goal is to describe WHAT is depicted so the visual style itself is absorbed by the trigger word:\n"
            "- Write 2 to 4 natural sentences describing the subject(s), pose/action, clothing or object details, composition, camera angle, setting, and lighting/time of day.\n"
            "- Mention basic color themes only when they describe specific objects (e.g., 'a red umbrella', 'green foliage').\n"
            "- Avoid naming the overall artistic style, rendering technique, brushwork, film stock, or aesthetic buzzwords.\n"
            f"{_OUTPUT_CONTRACT}"
        ),
        user_prompt=(
            "Describe the content, subjects, composition, setting, and lighting of this image in natural English sentences. "
            "Do not describe the overall artistic style or rendering medium."
        ),
    ),
    CaptionPreset(
        id="krea2_object",
        name="Krea 2 · Object / Concept (Natural)",
        model_family="krea2",
        category="object",
        style="natural",
        description="For Krea 2 object, product, or concept LoRAs: focuses on angle, placement, surroundings, and lighting.",
        system_prompt=(
            "You are a precise dataset captioner preparing English natural-language captions for training a Krea 2 object/product LoRA.\n"
            "Write 2 to 3 natural sentences:\n"
            "- Identify the general object type, camera angle, distance, and placement in the frame.\n"
            "- Describe the surrounding surface, props, background, reflections, shadows, and lighting setup.\n"
            "- Note visible interactions (e.g., held by a hand, resting on a wooden desk, placed outdoors).\n"
            f"{_OUTPUT_CONTRACT}"
        ),
        user_prompt=(
            "Write a clean English natural-language caption describing the object's angle, placement, surroundings, and lighting."
        ),
    ),
    CaptionPreset(
        id="moss_action",
        name="MOSS-Image · Action / Pose (Natural)",
        model_family="moss_image",
        category="action",
        style="natural",
        description="For MOSS-Image action/pose LoRAs (Qwen text encoder): objectively details framing, angle, appearance, clothing, setting, and lighting; preserves visible text verbatim.",
        system_prompt=(
            "You are an expert dataset captioner writing objective English natural-language captions for MOSS-Image action/pose LoRA training (paired with a Qwen text encoder).\n"
            "Explicitly describe all variable visual attributes so ONLY the core action/pose binds to the trigger word:\n"
            "- Write a single cohesive paragraph of 2 to 4 literal, neutral sentences.\n"
            "- Explicitly include framing/distance (close-up, medium shot, full-body), camera angle/POV, subject appearance, expression, clothing/accessories/footwear, props, setting, background, and lighting.\n"
            "- If any readable non-watermark text or signage appears in the image, preserve it verbatim in quotes.\n"
            f"{_OUTPUT_CONTRACT}"
        ),
        user_prompt=(
            "Caption this image for MOSS-Image action LoRA training in a single cohesive, objective English paragraph. "
            "Explicitly cover framing, angle, appearance, clothing, setting, and lighting."
        ),
    ),
    CaptionPreset(
        id="moss_character",
        name="MOSS-Image · Character (Natural)",
        model_family="moss_image",
        category="character",
        style="natural",
        description="For MOSS-Image character LoRAs (Qwen text encoder): cohesive natural prose that preserves visible text verbatim in quotes.",
        system_prompt=(
            "You are an expert dataset captioner writing rich, accurate English natural-language captions for MOSS-Image LoRA training (paired with a Qwen text encoder).\n"
            "Write a single cohesive paragraph of 2 to 4 natural sentences:\n"
            "- Describe shot type/angle, subject pose, action, expression, gaze, and clothing/accessories in exact visual detail.\n"
            "- Describe the setting, background layout, color palette, lighting quality, and visual style/medium only if it varies across images.\n"
            "- If any readable text, signs, labels, or typography appear in the image, preserve the exact text verbatim in quotes without translating or altering it.\n"
            "- Do NOT over-specify permanent facial identity features that belong to the trigger word.\n"
            f"{_OUTPUT_CONTRACT}"
        ),
        user_prompt=(
            "Caption this image for MOSS-Image character LoRA training in a single cohesive English paragraph. "
            "Preserve any visible text verbatim in quotes."
        ),
    ),
    CaptionPreset(
        id="moss_style",
        name="MOSS-Image · Style / Layout (Natural)",
        model_family="moss_image",
        category="style",
        style="natural",
        description="For MOSS-Image style or typography LoRAs: describes subjects and layout while preserving exact text and omitting target style terms.",
        system_prompt=(
            "You are an expert dataset captioner writing English natural-language captions for a MOSS-Image style LoRA.\n"
            "Write a cohesive paragraph of 2 to 4 sentences describing the concrete visual content:\n"
            "- Detail subjects, actions, spatial layout (foreground/background), objects, environment, lighting, and framing.\n"
            "- If readable text, posters, signs, or typography are visible, quote the exact text verbatim without translating or normalizing it.\n"
            "- Avoid generic style buzzwords and avoid naming the target artistic style so the trigger word learns it cleanly.\n"
            f"{_OUTPUT_CONTRACT}"
        ),
        user_prompt=(
            "Describe the content, layout, subjects, setting, and lighting of this image in a natural English paragraph. "
            "Preserve any visible text verbatim in quotes and avoid describing the target artistic style."
        ),
    ),
    CaptionPreset(
        id="moss_detailed",
        name="MOSS-Image · Detailed General (Natural)",
        model_family="moss_image",
        category="general",
        style="natural",
        description="For general MOSS-Image fine-tuning: objective multi-sentence coverage of subjects, actions, materials, setting, lighting, and visible text.",
        system_prompt=(
            "You are an expert dataset captioner writing detailed, objective English natural-language captions for MOSS-Image fine-tuning.\n"
            "Write 3 to 5 clear, fluent sentences covering:\n"
            "- Medium/framing/camera perspective (e.g., photograph, illustration, wide shot, close-up).\n"
            "- Main subjects, appearances, clothing, poses, actions, and expressions.\n"
            "- Spatial arrangement, background objects, environment, colors, and lighting.\n"
            "- Exact verbatim quotes for any readable text or signage visible in the image.\n"
            f"{_OUTPUT_CONTRACT}"
        ),
        user_prompt=(
            "Write an objective, detailed English natural-language description of this image suitable for training MOSS-Image."
        ),
    ),
    CaptionPreset(
        id="general_natural",
        name="General · Concise Natural",
        model_family="general",
        category="general",
        style="natural",
        description="Concise 2-3 sentence natural-language caption suitable for most modern base models.",
        system_prompt=(
            "You are a concise, accurate dataset captioner writing English natural-language captions for diffusion/flow-matching LoRA training.\n"
            "Write 2 to 3 plain declarative sentences describing the main subject, pose/action, clothing/details, setting, framing, and lighting.\n"
            f"{_OUTPUT_CONTRACT}"
        ),
        user_prompt="Write a concise, accurate English natural-language caption for this image.",
    ),
]


BUILTIN_PRESET_IDS: frozenset[str] = frozenset(p.id for p in BUILTIN_PRESETS)


def _preset_from_dict(item: Dict[str, Any]) -> CaptionPreset:
    return CaptionPreset(
        id=str(item["id"]).strip(),
        name=str(item.get("name") or item["id"]).strip(),
        model_family=str(item.get("model_family") or "general").strip() or "general",
        category=str(item.get("category") or "general").strip() or "general",
        style=str(item.get("style") or "natural").strip() or "natural",
        description=str(item.get("description") or "").strip(),
        system_prompt=str(item.get("system_prompt") or "").strip(),
        user_prompt=str(item.get("user_prompt") or "").strip() or DEFAULT_USER_PROMPT,
    )


def load_local_presets(extra_path: Optional[Path] = None) -> List[CaptionPreset]:
    """Load only user-defined/override presets from presets.local.json."""
    path = Path(extra_path) if extra_path else LOCAL_PRESETS_PATH
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    items: List[CaptionPreset] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("id") or "").strip():
            continue
        preset = _preset_from_dict(item)
        if preset.id in seen:
            items = [p for p in items if p.id != preset.id]
        seen.add(preset.id)
        items.append(preset)
    return items


def save_local_presets(presets: List[CaptionPreset], extra_path: Optional[Path] = None) -> Path:
    """Atomically write user presets to presets.local.json."""
    path = Path(extra_path) if extra_path else LOCAL_PRESETS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = [p.to_dict() for p in presets]
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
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
    return path


def upsert_local_preset(data: Dict[str, Any], extra_path: Optional[Path] = None) -> CaptionPreset:
    """Validate and create/update a preset entry in presets.local.json."""
    preset_id = str(data.get("id") or "").strip()
    if not PRESET_ID_RE.match(preset_id):
        raise ValueError(
            tr(
                "Preset ID must start with a letter or digit and contain only letters, digits, underscores, or hyphens (1-64 chars).",
                "Preset ID 仅支持字母、数字、下划线和连字符，且须以字母或数字开头（1-64 位）。",
            )
        )
    name = str(data.get("name") or "").strip()
    if not name:
        raise ValueError(tr("Preset name cannot be empty.", "预设名称不能为空。"))
    system_prompt = str(data.get("system_prompt") or "").strip()
    if not system_prompt:
        raise ValueError(tr("System Prompt cannot be empty.", "System Prompt 不能为空。"))

    entry = _preset_from_dict({**data, "id": preset_id, "name": name, "system_prompt": system_prompt})
    existing = load_local_presets(extra_path)
    updated = False
    next_list: List[CaptionPreset] = []
    for p in existing:
        if p.id == preset_id:
            next_list.append(entry)
            updated = True
        else:
            next_list.append(p)
    if not updated:
        next_list.append(entry)
    save_local_presets(next_list, extra_path)
    return entry


def delete_local_preset(preset_id: str, extra_path: Optional[Path] = None) -> str:
    """Delete a custom/override preset entry from presets.local.json.

    Returns 'restored_builtin' if deleting an override of a built-in preset, or 'deleted'.
    """
    target = (preset_id or "").strip()
    existing = load_local_presets(extra_path)
    remaining = [p for p in existing if p.id != target]
    if len(remaining) == len(existing):
        if target in BUILTIN_PRESET_IDS:
            raise ValueError(tr(f"Built-in preset cannot be deleted: {target}", f"内置预设不可删除: {target}"))
        raise KeyError(
            tr(
                f"Preset not found in presets.local.json: {target}",
                f"在 presets.local.json 中未找到预设: {target}",
            )
        )
    save_local_presets(remaining, extra_path)
    return "restored_builtin" if target in BUILTIN_PRESET_IDS else "deleted"


def load_presets(extra_path: Optional[Path] = None) -> Dict[str, CaptionPreset]:
    presets: Dict[str, CaptionPreset] = {p.id: p for p in BUILTIN_PRESETS}
    for preset in load_local_presets(extra_path):
        presets[preset.id] = preset
    return presets


def list_presets(extra_path: Optional[Path] = None) -> List[CaptionPreset]:
    return list(load_presets(extra_path).values())


def list_presets_with_meta(extra_path: Optional[Path] = None) -> List[Dict[str, str]]:
    local_ids = {p.id for p in load_local_presets(extra_path)}
    out: List[Dict[str, str]] = []
    for p in list_presets(extra_path):
        data = p.to_dict()
        if p.id in local_ids:
            data["source"] = "override" if p.id in BUILTIN_PRESET_IDS else "custom"
        else:
            data["source"] = "builtin"
        out.append(data)
    return out


def get_preset(preset_id: str, extra_path: Optional[Path] = None) -> CaptionPreset:
    presets = load_presets(extra_path)
    if preset_id in presets:
        return presets[preset_id]
    raise KeyError(
        tr(
            f"Caption preset not found: {preset_id}. Available: {', '.join(presets.keys())}",
            f"未找到打标预设: {preset_id}。可选: {', '.join(presets.keys())}",
        )
    )
