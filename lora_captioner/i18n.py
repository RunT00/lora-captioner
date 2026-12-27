"""Lightweight request-scoped bilingual message helper (en / zh-CN)."""

from __future__ import annotations

from contextvars import ContextVar, Token

_LANG: ContextVar[str] = ContextVar("lora_captioner_lang", default="en")


def parse_lang(raw: str | None) -> str:
    """Normalize an X-Lang or Accept-Language value to 'zh-CN' or 'en'."""
    val = (raw or "").strip().lower()
    if val.startswith("zh"):
        return "zh-CN"
    return "en"


def get_lang() -> str:
    return _LANG.get()


def set_lang(lang: str) -> Token[str]:
    return _LANG.set(parse_lang(lang))


def reset_lang(token: Token[str]) -> None:
    _LANG.reset(token)


def tr(en: str, zh: str) -> str:
    """Return Chinese text when active request language is zh-CN, otherwise English."""
    return zh if _LANG.get() == "zh-CN" else en
