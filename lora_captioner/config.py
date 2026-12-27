"""Configuration management and URL normalization."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.local.json"
DEFAULT_EXAMPLE_PATH = PROJECT_ROOT / "config.example.json"


def normalize_chat_completions_url(raw_url: str) -> str:
    """Normalize base URL or endpoint URL to OpenAI-compatible /chat/completions."""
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


def normalize_models_url(raw_url: str) -> str:
    """Normalize base URL or endpoint URL to OpenAI-compatible /models."""
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/chat/completions"):
        return f"{url[: -len('/chat/completions')]}/models"
    if url.endswith("/models"):
        return url
    if url.endswith("/v1"):
        return f"{url}/models"
    return f"{url}/v1/models"


@dataclass
class AppConfig:
    api_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = "EMPTY"
    model: str = ""
    timeout_sec: int = 120
    max_image_side: int = 1024
    image_format: str = "JPEG"  # JPEG or PNG
    jpeg_quality: int = 90
    temperature: float = 0.2
    max_tokens: int = 2048
    concurrency: int = 1
    retries: int = 2
    default_preset: str = "krea2_character"
    trigger_mode: str = "prefix"  # prefix | placeholder | none
    trigger_separator: str = ", "
    extra_body: Dict[str, Any] = field(default_factory=dict)
    recent_folders: List[str] = field(default_factory=list)
    # Persisted Curation Workbench preferences
    curation_preset: str = "action_pose"
    curation_extra_prompt: str = ""
    curation_min_side: int = 512
    curation_sharp_threshold: float = 25.0
    curation_disable_reasoning: bool = False
    curation_last_csv: str = ""
    curation_saved_prompts: List[Dict[str, str]] = field(default_factory=list)
    # Persisted Batch Caption saved extra instructions
    batch_saved_extra_instructions: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_public_dict(self) -> Dict[str, Any]:
        """Serialize config for the local Web UI (mask api_key unless EMPTY/blank)."""
        data = self.to_dict()
        key = (data.get("api_key") or "").strip()
        has_key = bool(key and key != "EMPTY")
        data["has_api_key"] = has_key
        data["api_key"] = "****" if has_key else key
        return data

    def add_recent_folder(self, folder: str, limit: int = 10) -> None:
        normalized = str(Path(folder).expanduser().resolve())
        items = [normalized] + [
            x for x in self.recent_folders if os.path.normcase(x) != os.path.normcase(normalized)
        ]
        self.recent_folders = items[:limit]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        cfg = cls(**filtered)
        cfg.timeout_sec = max(5, int(cfg.timeout_sec or 120))
        cfg.max_image_side = max(0, int(cfg.max_image_side or 0))
        fmt = str(cfg.image_format or "JPEG").upper()
        cfg.image_format = "PNG" if fmt == "PNG" else "JPEG"
        cfg.jpeg_quality = min(100, max(30, int(cfg.jpeg_quality or 90)))
        cfg.temperature = float(cfg.temperature if cfg.temperature is not None else 0.2)
        cfg.max_tokens = max(32, int(cfg.max_tokens or 2048))
        cfg.concurrency = max(1, min(16, int(cfg.concurrency or 1)))
        cfg.retries = max(0, min(5, int(cfg.retries or 0)))
        if cfg.trigger_mode not in ("prefix", "placeholder", "none"):
            cfg.trigger_mode = "prefix"
        if not isinstance(cfg.extra_body, dict):
            cfg.extra_body = {}
        if not isinstance(cfg.recent_folders, list):
            cfg.recent_folders = []
        cfg.curation_preset = str(cfg.curation_preset or "action_pose").strip()
        cfg.curation_extra_prompt = str(cfg.curation_extra_prompt or "")
        cfg.curation_min_side = max(0, int(cfg.curation_min_side if cfg.curation_min_side is not None else 512))
        cfg.curation_sharp_threshold = max(0.0, float(cfg.curation_sharp_threshold if cfg.curation_sharp_threshold is not None else 25.0))
        cfg.curation_disable_reasoning = bool(cfg.curation_disable_reasoning)
        cfg.curation_last_csv = str(cfg.curation_last_csv or "")
        cfg.curation_saved_prompts = normalize_saved_prompts(cfg.curation_saved_prompts)
        cfg.batch_saved_extra_instructions = normalize_saved_extra_instructions(
            cfg.batch_saved_extra_instructions
        )
        return cfg


def normalize_saved_prompts(raw: Any) -> List[Dict[str, str]]:
    """Sanitize saved curation prompt templates stored in config.local.json."""
    if not isinstance(raw, list):
        return []
    result: List[Dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        extra_prompt = str(item.get("extra_prompt") or "").strip()
        preset_id = str(item.get("preset_id") or "action_pose").strip() or "action_pose"
        if not extra_prompt:
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            name = extra_prompt.replace("\n", " ")[:16]
        item_id = str(item.get("id") or f"tpl_{idx + 1}").strip() or f"tpl_{idx + 1}"
        if item_id in seen_ids:
            suffix = 2
            while f"{item_id}_{suffix}" in seen_ids:
                suffix += 1
            item_id = f"{item_id}_{suffix}"
        seen_ids.add(item_id)
        result.append(
            {
                "id": item_id,
                "name": name[:60],
                "preset_id": preset_id,
                "extra_prompt": extra_prompt,
            }
        )
    return result


def normalize_saved_extra_instructions(raw: Any) -> List[Dict[str, str]]:
    """Sanitize saved batch extra instruction templates stored in config.local.json."""
    if not isinstance(raw, list):
        return []
    result: List[Dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        extra_instructions = str(item.get("extra_instructions") or "").strip()
        if not extra_instructions:
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            name = extra_instructions.replace("\n", " ")[:16]
        item_id = str(item.get("id") or f"extra_{idx + 1}").strip() or f"extra_{idx + 1}"
        if item_id in seen_ids:
            suffix = 2
            while f"{item_id}_{suffix}" in seen_ids:
                suffix += 1
            item_id = f"{item_id}_{suffix}"
        seen_ids.add(item_id)
        result.append(
            {
                "id": item_id,
                "name": name[:60],
                "extra_instructions": extra_instructions,
            }
        )
    return result


def load_config(config_path: Optional[Path] = None) -> AppConfig:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            return AppConfig.from_dict(raw)
    if DEFAULT_EXAMPLE_PATH.exists():
        with open(DEFAULT_EXAMPLE_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            return AppConfig.from_dict(raw)
    return AppConfig()


def save_config(cfg: AppConfig, config_path: Optional[Path] = None) -> Path:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)
    return path
