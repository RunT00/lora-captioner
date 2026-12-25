"""Built-in and custom captioning presets tailored for Krea 2 and MOSS-Image."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_PRESETS_PATH = PROJECT_ROOT / "presets.local.json"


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
        name="Krea 2 · 动作 / 姿势（自然语言）",
        model_family="krea2",
        category="action",
        style="natural",
        description="适用于 Krea 2 动作/姿势/互动 LoRA（与角色 LoRA 相反）：明确描述人物外貌、服装、景别、机位、背景和光影，只把核心动作留给 trigger word。",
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
        name="Krea 2 · 人物 / 角色（自然语言）",
        model_family="krea2",
        category="character",
        style="natural",
        description="适用于 Krea 2 人物/角色 LoRA：写清服装、姿势、表情、场景与光影，不强行描述应绑进 trigger word 的固定外貌特征。",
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
        name="Krea 2 · 画风 / 风格（自然语言）",
        model_family="krea2",
        category="style",
        style="natural",
        description="适用于 Krea 2 画风 LoRA：精确描述主体、构图、环境与光线，避免把核心画风词写死（留给 trigger word 吸收）。",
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
        name="Krea 2 · 物体 / 概念（自然语言）",
        model_family="krea2",
        category="object",
        style="natural",
        description="适用于 Krea 2 产品、道具或特定概念 LoRA：突出位置、角度、材质环境与打光，避免把物体本身的特征描述混淆。",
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
        name="MOSS-Image · 动作 / 姿势（自然语言）",
        model_family="moss_image",
        category="action",
        style="natural",
        description="适用于 MOSS-Image 动作/姿势 LoRA（Qwen 文本编码器）：详尽客观写清景别、机位、外貌、穿搭、环境与光影，保留可见文字原文。",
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
        name="MOSS-Image · 人物 / 角色（自然语言）",
        model_family="moss_image",
        category="character",
        style="natural",
        description="适用于 MOSS-Image 人物 LoRA（Qwen 文本编码器）：语句自然连贯、细节明确；若画面含文字则按原文保留。",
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
        name="MOSS-Image · 画风 / 排版（自然语言）",
        model_family="moss_image",
        category="style",
        style="natural",
        description="适用于 MOSS-Image 画风或图文设计 LoRA：准确描述主体与构图，保留画面原文文字，不滥写泛画风词。",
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
        name="MOSS-Image · 通用详尽描述（自然语言）",
        model_family="moss_image",
        category="general",
        style="natural",
        description="适用于 MOSS-Image 通用数据集或概念微调：完整客观地覆盖主体、动作、材质、背景、光影和文字。",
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
        name="通用 · 简洁自然语言",
        model_family="general",
        category="general",
        style="natural",
        description="适用于各类自然语言系底模的简洁 2-3 句描述。",
        system_prompt=(
            "You are a concise, accurate dataset captioner writing English natural-language captions for diffusion/flow-matching LoRA training.\n"
            "Write 2 to 3 plain declarative sentences describing the main subject, pose/action, clothing/details, setting, framing, and lighting.\n"
            f"{_OUTPUT_CONTRACT}"
        ),
        user_prompt="Write a concise, accurate English natural-language caption for this image.",
    ),
]


def load_presets(extra_path: Optional[Path] = None) -> Dict[str, CaptionPreset]:
    presets: Dict[str, CaptionPreset] = {p.id: p for p in BUILTIN_PRESETS}
    path = Path(extra_path) if extra_path else LOCAL_PRESETS_PATH
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, dict) or not item.get("id"):
                        continue
                    preset = CaptionPreset(
                        id=str(item["id"]).strip(),
                        name=str(item.get("name") or item["id"]).strip(),
                        model_family=str(item.get("model_family") or "general").strip(),
                        category=str(item.get("category") or "general").strip(),
                        style=str(item.get("style") or "natural").strip(),
                        description=str(item.get("description") or "").strip(),
                        system_prompt=str(item.get("system_prompt") or "").strip(),
                        user_prompt=str(item.get("user_prompt") or "").strip(),
                    )
                    presets[preset.id] = preset
        except Exception:
            pass
    return presets


def list_presets(extra_path: Optional[Path] = None) -> List[CaptionPreset]:
    return list(load_presets(extra_path).values())


def get_preset(preset_id: str, extra_path: Optional[Path] = None) -> CaptionPreset:
    presets = load_presets(extra_path)
    if preset_id in presets:
        return presets[preset_id]
    raise KeyError(f"未找到打标预设: {preset_id}。可选: {', '.join(presets.keys())}")
