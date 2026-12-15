"""Gemini native ``generateContent`` adapter for the official text LLM provider."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from modules.official.provider_text_llm.exceptions import (
    LLMAuthError,
    LLMConnectionError,
    LLMRateLimitError,
)


@dataclass
class _UsageDetails:
    reasoning_tokens: int = 0
    cached_tokens: int | None = None

    def model_dump(self) -> dict[str, Any]:
        out: dict[str, Any] = {"reasoning_tokens": self.reasoning_tokens}
        if self.cached_tokens is not None:
            out["cached_tokens"] = self.cached_tokens
        return out


@dataclass
class _Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    completion_tokens_details: _UsageDetails = field(default_factory=_UsageDetails)
    prompt_tokens_details: _UsageDetails | None = None

    def model_dump(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "completion_tokens_details": {"reasoning_tokens": self.completion_tokens_details.reasoning_tokens},
        }
        if self.prompt_tokens_details is not None and self.prompt_tokens_details.cached_tokens is not None:
            out["prompt_tokens_details"] = {"cached_tokens": self.prompt_tokens_details.cached_tokens}
        return out


@dataclass
class _Message:
    role: str
    content: str | None


@dataclass
class _Choice:
    index: int
    finish_reason: str
    message: _Message


@dataclass
class GeminiChatCompletion:
    id: str
    object: str
    created: int
    model: str
    choices: list[_Choice]
    usage: _Usage

GEMINI_SCHEME_PREFIX = "gemini+"
_NATIVE_TOP_LEVEL_FIELDS = {
    "generationConfig",
    "safetySettings",
    "systemInstruction",
    "tools",
    "toolConfig",
    "cachedContent",
    "labels",
}
DISABLED_THINKING_LEVEL = "low"
THINKING_LEVELS = ("low", "medium", "high", "xhigh")
AUDIO_MIME_SUBTYPES = {"mp3": "mpeg", "m4a": "mp4"}
DEFAULT_OFFICIAL_SAFETY_SETTINGS = (
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
)

_EXPLICIT_CACHE_LOCK = threading.Lock()
_EXPLICIT_CACHE_NAMES: dict[tuple[str, str, str], tuple[str, float]] = {}


class SmoothPacer:
    """Thread-safe minimum-interval request pacer to smooth concurrent bursts."""

    def __init__(self, min_interval_s: float = 0.15) -> None:
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._lock = threading.Lock()
        self._next_ready = 0.0

    def wait_turn(self) -> None:
        if self.min_interval_s <= 0:
            return
        with self._lock:
            now = time.monotonic()
            delay = self._next_ready - now
            if delay > 0:
                self._next_ready = self._next_ready + self.min_interval_s
            else:
                self._next_ready = now + self.min_interval_s
                delay = 0.0
        if delay > 0:
            time.sleep(delay)


def _schema_error_text(exc: Exception) -> bool:
    text = str(exc).lower()
    if "400" not in text and "invalid" not in text:
        return False
    return any(
        token in text
        for token in (
            "responseschema",
            "response_schema",
            "invalid json payload",
            "unknown name",
            "schema",
        )
    )


def ensure_cached_content(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_text: str,
    ttl_s: int = 900,
    timeout: float = 15.0,
    transport: httpx.BaseTransport | None = None,
) -> str | None:
    """Opt-in explicit Context Caching via Gemini `/cachedContents` (falls back silently)."""
    if os.environ.get("KOEAXIS_GEMINI_EXPLICIT_CACHE") != "1":
        return None
    if not system_text or len(system_text) < 8000:
        return None
    import hashlib

    root = native_api_root(base_url)
    digest = hashlib.sha256(system_text.encode("utf-8")).hexdigest()
    key = (root, model, digest)
    now = time.monotonic()
    with _EXPLICIT_CACHE_LOCK:
        cached = _EXPLICIT_CACHE_NAMES.get(key)
        if cached and cached[1] > now + 30.0:
            return cached[0]
    url = f"{root}/cachedContents"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    body = {
        "model": f"models/{model}",
        "systemInstruction": {"parts": [{"text": system_text}]},
        "ttl": f"{int(max(60, ttl_s))}s",
    }
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            resp = client.post(url, headers=headers, json=body)
        if resp.status_code >= 400:
            return None
        name = str((resp.json() or {}).get("name") or "").strip()
        if not name:
            return None
        with _EXPLICIT_CACHE_LOCK:
            _EXPLICIT_CACHE_NAMES[key] = (name, now + ttl_s)
        return name
    except Exception:
        return None


def is_gemini_native_url(base_url: str | None) -> bool:
    url = (base_url or "").strip().lower()
    if not url:
        return False
    if url.startswith(GEMINI_SCHEME_PREFIX):
        return True
    parsed = urlparse(url)
    if parsed.netloc.endswith("generativelanguage.googleapis.com"):
        return True
    return "/v1beta" in parsed.path or "/v1alpha" in parsed.path


def is_google_ai_studio_url(base_url: str | None) -> bool:
    url = (base_url or "").strip().lower()
    if not url:
        return False
    if url.startswith(GEMINI_SCHEME_PREFIX):
        url = url[len(GEMINI_SCHEME_PREFIX):]
    host = (urlparse(url).hostname or "").lower()
    return host.endswith("generativelanguage.googleapis.com")


def native_api_root(base_url: str) -> str:
    """Return ``scheme://host/<version>`` without a trailing slash."""
    url = base_url.strip()
    if url.lower().startswith(GEMINI_SCHEME_PREFIX):
        url = url[len(GEMINI_SCHEME_PREFIX):]
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    for marker in ("/models", "/openai"):
        index = path.find(marker)
        if index != -1:
            path = path[:index]
    if not path:
        path = "/v1beta"
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return "" if content is None else str(content)


def _message_parts(content: Any) -> list[dict[str, Any]]:
    """Native parts of one message: text items joined as before, OpenAI ``input_audio`` as ``inlineData``."""
    if not isinstance(content, list):
        return [{"text": _message_text(content)}]
    parts: list[dict[str, Any]] = []
    texts: list[str] = []
    for item in content:
        audio = item.get("input_audio") if isinstance(item, dict) and item.get("type") == "input_audio" else None
        if not isinstance(audio, dict):
            texts.append(_message_text([item]))
            continue
        if texts:
            parts.append({"text": "\n".join(texts)})
            texts = []
        audio_format = str(audio.get("format") or "wav").lower().lstrip(".")
        parts.append({
            "inlineData": {
                "mimeType": f"audio/{AUDIO_MIME_SUBTYPES.get(audio_format, audio_format)}",
                "data": str(audio.get("data", "")),
            }
        })
    if texts or not parts:
        parts.append({"text": "\n".join(texts)})
    return parts


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def build_payload(
    messages: list[dict[str, Any]],
    *,
    temperature: float,
    require_json: bool,
    disable_thinking: bool,
    extra_body: dict[str, Any] | None,
    max_tokens: int | None,
    response_schema: dict[str, Any] | None = None,
    cached_content: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role in {"system", "developer"}:
            text = _message_text(message.get("content"))
            if text:
                system_parts.append({"text": text})
            continue
        gemini_role = "model" if role == "assistant" else "user"
        parts = _message_parts(message.get("content"))
        if contents and contents[-1]["role"] == gemini_role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": gemini_role, "parts": parts})

    generation_config: dict[str, Any] = {"temperature": temperature}
    if require_json:
        generation_config["responseMimeType"] = "application/json"
        if response_schema:
            generation_config["responseSchema"] = response_schema
    if max_tokens is not None:
        generation_config["maxOutputTokens"] = int(max_tokens)

    extra = dict(extra_body or {})
    thinking = extra.pop("thinking", None)
    if disable_thinking or (isinstance(thinking, dict) and thinking.get("type") == "disabled"):
        generation_config["thinkingConfig"] = {"thinkingLevel": DISABLED_THINKING_LEVEL}
    effort = str(extra.pop("reasoning_effort", "") or "").strip().lower()
    if effort in THINKING_LEVELS:
        generation_config["thinkingConfig"] = {"thinkingLevel": effort}

    payload: dict[str, Any] = {"contents": contents, "generationConfig": generation_config}
    if cached_content:
        payload["cachedContent"] = cached_content
    elif system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    passthrough = {key: value for key, value in extra.items() if key in _NATIVE_TOP_LEVEL_FIELDS}
    if is_google_ai_studio_url(base_url) and "safetySettings" not in passthrough:
        payload["safetySettings"] = [dict(item) for item in DEFAULT_OFFICIAL_SAFETY_SETTINGS]
    return _deep_merge(payload, passthrough)


def _to_chat_completion(data: dict[str, Any], model: str) -> GeminiChatCompletion:
    candidates = data.get("candidates") or []
    text = ""
    finish_reason = "stop"
    if candidates:
        candidate = candidates[0] or {}
        parts = ((candidate.get("content") or {}).get("parts")) or []
        text = "".join(
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict) and not part.get("thought")
        )
        reason = str(candidate.get("finishReason") or "STOP").upper()
        finish_reason = "length" if reason == "MAX_TOKENS" else (
            "content_filter" if reason in {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"} else "stop"
        )
    usage_meta = data.get("usageMetadata") or {}
    prompt_tokens = int(usage_meta.get("promptTokenCount") or 0)
    output_tokens = int(usage_meta.get("candidatesTokenCount") or 0)
    reasoning_tokens = int(usage_meta.get("thoughtsTokenCount") or 0)
    cached_tokens = usage_meta.get("cachedContentTokenCount")
    usage = _Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=output_tokens + reasoning_tokens,
        total_tokens=int(usage_meta.get("totalTokenCount") or (prompt_tokens + output_tokens + reasoning_tokens)),
        completion_tokens_details=_UsageDetails(reasoning_tokens=reasoning_tokens),
        prompt_tokens_details=_UsageDetails(cached_tokens=int(cached_tokens)) if cached_tokens is not None else None,
    )
    return GeminiChatCompletion(
        id=str(data.get("responseId") or "gemini-native"),
        object="chat.completion",
        created=int(time.time()),
        model=str(data.get("modelVersion") or model),
        choices=[_Choice(index=0, finish_reason=finish_reason, message=_Message(role="assistant", content=text or None))],
        usage=usage,
    )


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error.get("status") or error)
    return json.dumps(body, ensure_ascii=False)[:500]


def generate_content(
    *,
    base_url: str,
    api_key: str,
    model: str,
    payload: dict[str, Any],
    timeout: float,
    transport: httpx.BaseTransport | None = None,
) -> GeminiChatCompletion:
    url = f"{native_api_root(base_url)}/models/{model}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            response = client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException as e:
        raise LLMConnectionError(detail=f"请求超时: {e}") from e
    except httpx.HTTPError as e:
        raise LLMConnectionError(detail=str(e)) from e

    status = response.status_code
    if status >= 400:
        message = _error_message(response)
        lowered = message.lower()
        if status in {401, 403}:
            raise LLMAuthError(detail=f"HTTP {status}: {message}")
        if status == 429 or status >= 500 or "upstream" in lowered or "try again later" in lowered:
            raise LLMRateLimitError(detail=f"上游暂时性错误 (HTTP {status}): {message}")
        raise LLMConnectionError(detail=f"HTTP {status}: {message}")
    try:
        data = response.json()
    except ValueError as e:
        raise LLMConnectionError(detail=f"Gemini 响应不是 JSON: {response.text[:200]}") from e
    return _to_chat_completion(data, model)
