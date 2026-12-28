"""Zero-dependency OpenAI-compatible Vision API client (urllib.request)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .config import AppConfig, normalize_chat_completions_url, normalize_models_url
from .i18n import tr


class VLMError(RuntimeError):
    """Raised when an OpenAI-compatible VLM request fails."""


def _build_headers(api_key: str) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    key = (api_key or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def extract_message_content(resp_json: Dict[str, Any]) -> str:
    """Extract text content from OpenAI-compatible chat completion JSON."""
    choices = resp_json.get("choices") or []
    if not choices:
        snippet = json.dumps(resp_json, ensure_ascii=False)[:300]
        raise VLMError(
            tr(
                f"VLM response is missing 'choices': {snippet}",
                f"VLM 响应缺少 choices 字段: {snippet}",
            )
        )
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content or "").strip()


def extract_finish_reason(resp_json: Dict[str, Any]) -> str:
    choices = resp_json.get("choices") or []
    if not choices:
        return ""
    return str(choices[0].get("finish_reason") or "")


def list_models(
    api_url: str,
    api_key: str = "EMPTY",
    timeout_sec: int = 15,
) -> List[str]:
    """Query /v1/models and return sorted model IDs."""
    url = normalize_models_url(api_url)
    if not url:
        raise VLMError(tr("API URL is not configured.", "未配置 API URL。"))
    req = urllib.request.Request(url, headers=_build_headers(api_key), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise VLMError(
            tr(
                f"Failed to fetch models (HTTP {exc.code}): {detail}",
                f"获取模型列表失败 (HTTP {exc.code}): {detail}",
            )
        ) from exc
    except Exception as exc:
        raise VLMError(
            tr(
                f"Failed to connect to VLM endpoint ({url}): {exc}",
                f"连接 VLM 接口失败 ({url}): {exc}",
            )
        ) from exc

    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise VLMError(
            tr(
                f"Models response is not valid JSON: {body[:200]}",
                f"模型列表响应不是合法 JSON: {body[:200]}",
            )
        ) from exc

    models: List[str] = []
    items = data.get("data") if isinstance(data, dict) else data
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("id"):
                models.append(str(item["id"]))
            elif isinstance(item, str):
                models.append(item)
    return sorted(set(models))


def call_vision_raw(
    cfg: AppConfig,
    data_url: Optional[str],
    user_prompt: str,
    system_prompt: str = "",
    model_override: Optional[str] = None,
    temperature_override: Optional[float] = None,
    max_tokens_override: Optional[int] = None,
    response_format: Optional[Dict[str, Any]] = None,
    extra_body_overrides: Optional[Dict[str, Any]] = None,
    retries_override: Optional[int] = None,
) -> Tuple[str, str]:
    """Send a single stateless chat-completion request (vision or text-only); return (content, finish_reason)."""
    url = normalize_chat_completions_url(cfg.api_url)
    model = (model_override or cfg.model or "").strip()
    if not url:
        raise VLMError(tr("API URL is not configured.", "未配置 API URL。"))
    if not model:
        raise VLMError(tr("VLM model ID is not configured.", "未配置 VLM 模型名（model）。"))

    messages: List[Dict[str, Any]] = []
    if (system_prompt or "").strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    if data_url:
        user_content: Any = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
    else:
        user_content = user_prompt
    messages.append({"role": "user", "content": user_content})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": cfg.temperature if temperature_override is None else temperature_override,
        "max_tokens": cfg.max_tokens if max_tokens_override is None else max_tokens_override,
        "stream": False,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    if cfg.extra_body:
        payload.update(cfg.extra_body)
    if extra_body_overrides:
        payload.update(extra_body_overrides)

    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = _build_headers(cfg.api_key)
    retries = cfg.retries if retries_override is None else retries_override
    attempts = max(1, int(retries) + 1)
    last_error: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_sec) as resp:
                raw_resp = resp.read().decode("utf-8", errors="replace")
            resp_json = json.loads(raw_resp)
            return extract_message_content(resp_json), extract_finish_reason(resp_json)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            last_error = VLMError(f"HTTP {exc.code}: {detail}")
            if 400 <= exc.code < 500 and exc.code not in (408, 429):
                raise last_error from exc
        except Exception as exc:
            last_error = VLMError(str(exc))

        if attempt < attempts:
            time.sleep(min(4.0, 0.8 * attempt))

    raise VLMError(
        tr(
            f"VLM request failed after {attempts} attempt(s): {last_error}",
            f"VLM 请求重试 {attempts} 次后仍失败: {last_error}",
        )
    )


def call_vision_caption(
    cfg: AppConfig,
    data_url: str,
    system_prompt: str,
    user_prompt: str,
    model_override: Optional[str] = None,
    extra_body_overrides: Optional[Dict[str, Any]] = None,
) -> str:
    """Send a single stateless vision chat-completion request with retries."""
    content, _finish_reason = call_vision_raw(
        cfg=cfg,
        data_url=data_url,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model_override=model_override,
        extra_body_overrides=extra_body_overrides,
    )
    return content


def call_text_completion(
    cfg: AppConfig,
    system_prompt: str,
    user_prompt: str,
    model_override: Optional[str] = None,
    temperature_override: Optional[float] = None,
    max_tokens_override: Optional[int] = None,
    extra_body_overrides: Optional[Dict[str, Any]] = None,
) -> str:
    """Send a single stateless text-only chat-completion request with retries."""
    content, _finish_reason = call_vision_raw(
        cfg=cfg,
        data_url=None,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model_override=model_override,
        temperature_override=temperature_override,
        max_tokens_override=max_tokens_override,
        extra_body_overrides=extra_body_overrides,
    )
    return content
