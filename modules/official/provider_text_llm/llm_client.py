"""Gemini native LLM client for the official text LLM provider."""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any
from urllib.parse import urlparse, urlunparse

from modules.official.common.performance import (
    record_network_request,
    usage_cached_tokens,
    usage_tokens,
)
from modules.official.provider_text_llm.exceptions import (
    LLMConnectionError,
    LLMError,
    LLMResponseError,
)
from modules.official.provider_text_llm.gemini_native import (
    GeminiChatCompletion,
    _schema_error_text,
    build_payload as build_gemini_payload,
    ensure_cached_content,
    generate_content as gemini_generate_content,
    native_api_root,
)

logger = logging.getLogger("koeaxis.llm_client")

DEFAULT_TIMEOUT = 120.0
_SCHEMA_UNSUPPORTED_LOCK = threading.Lock()
_SCHEMA_UNSUPPORTED_ENDPOINTS: set[tuple[str, str]] = set()


def _normalize_gemini_base_url(base_url: str) -> str:
    url = base_url.strip()
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    if not path or path.endswith("/v1"):
        base = path[: -len("/v1")] if path.endswith("/v1") else path
        path = base + "/v1beta"
    return native_api_root(urlunparse((parsed.scheme, parsed.netloc, path, "", "", "")))


def _clean_response_content(response: GeminiChatCompletion | Any) -> None:
    if (
        not response
        or not response.choices
        or not response.choices[0].message
        or not response.choices[0].message.content
    ):
        return

    content = response.choices[0].message.content
    content = re.sub(r"<think>[\s\S]*?</think>", "", content, flags=re.IGNORECASE)
    content = re.sub(r"<think>[\s\S]*$", "", content, flags=re.IGNORECASE)

    md_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?\s*```", content)
    if md_match:
        content = md_match.group(1)

    content_stripped = content.strip()
    if not content_stripped.startswith("{"):
        first_brace = content_stripped.find("{")
        last_brace = content_stripped.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidate = content_stripped[first_brace : last_brace + 1]
            if '"' in candidate and ":" in candidate:
                content = candidate

    response.choices[0].message.content = content.strip()


def call_llm(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    base_url: str,
    api_key: str,
    disable_thinking: bool = False,
    require_json: bool = False,
    llm_extra_body: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    response_schema: dict[str, Any] | None = None,
    slot_pool: Any = None,
    **kwargs: Any,
) -> GeminiChatCompletion:
    """Call Gemini native generateContent with standardized telemetry and cleanup."""
    if slot_pool is not None and callable(getattr(slot_pool, "execute", None)):
        def _invoke_slot(slot: dict[str, Any]) -> GeminiChatCompletion:
            slot_base = _normalize_gemini_base_url(str(slot.get("base") or base_url))
            slot_key = str(slot.get("key") or api_key)
            slot_model = str(slot.get("model") or model)
            return _call_gemini_native(
                messages=messages,
                model=slot_model,
                temperature=temperature,
                base_url=slot_base,
                api_key=slot_key,
                disable_thinking=disable_thinking,
                require_json=require_json,
                llm_extra_body=llm_extra_body,
                timeout=timeout,
                max_tokens=kwargs.get("max_tokens"),
                response_schema=response_schema,
            )

        return slot_pool.execute(_invoke_slot)

    normalized_url = _normalize_gemini_base_url(base_url)
    return _call_gemini_native(
        messages=messages,
        model=model,
        temperature=temperature,
        base_url=normalized_url,
        api_key=api_key,
        disable_thinking=disable_thinking,
        require_json=require_json,
        llm_extra_body=llm_extra_body,
        timeout=timeout,
        max_tokens=kwargs.get("max_tokens"),
        response_schema=response_schema,
    )


def _call_gemini_native(
    *,
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    base_url: str,
    api_key: str,
    disable_thinking: bool,
    require_json: bool,
    llm_extra_body: dict[str, Any] | None,
    timeout: float,
    max_tokens: int | None,
    response_schema: dict[str, Any] | None = None,
) -> GeminiChatCompletion:
    endpoint_key = (base_url, model)
    with _SCHEMA_UNSUPPORTED_LOCK:
        schema_blocked = endpoint_key in _SCHEMA_UNSUPPORTED_ENDPOINTS
    effective_schema = None if schema_blocked else response_schema
    system_text = "\n".join(
        str(m.get("content") or "")
        for m in messages
        if m.get("role") in {"system", "developer"} and isinstance(m.get("content"), str)
    )
    cached_name = (
        ensure_cached_content(base_url=base_url, api_key=api_key, model=model, system_text=system_text)
        if system_text
        else None
    )
    payload = build_gemini_payload(
        messages,
        temperature=temperature,
        require_json=require_json,
        disable_thinking=disable_thinking,
        extra_body=llm_extra_body,
        max_tokens=max_tokens,
        response_schema=effective_schema,
        cached_content=cached_name,
        base_url=base_url,
    )
    request_started = time.perf_counter()
    attempts = 1
    try:
        response = gemini_generate_content(
            base_url=base_url, api_key=api_key, model=model, payload=payload, timeout=timeout,
        )
    except LLMConnectionError as e:
        if effective_schema is not None and _schema_error_text(e):
            with _SCHEMA_UNSUPPORTED_LOCK:
                _SCHEMA_UNSUPPORTED_ENDPOINTS.add(endpoint_key)
            logger.info("Endpoint rejected responseSchema for %s; falling back to JSON mime type", model)
            fallback_payload = build_gemini_payload(
                messages,
                temperature=temperature,
                require_json=require_json,
                disable_thinking=disable_thinking,
                extra_body=llm_extra_body,
                max_tokens=max_tokens,
                response_schema=None,
                cached_content=cached_name,
                base_url=base_url,
            )
            attempts = 2
            try:
                response = gemini_generate_content(
                    base_url=base_url, api_key=api_key, model=model, payload=fallback_payload, timeout=timeout,
                )
            except Exception as fallback_exc:
                _record_llm_request(
                    base_url=base_url, model=model, duration_s=time.perf_counter() - request_started,
                    success=False, attempts=attempts, timeout=_is_timeout_error(fallback_exc), usage=None,
                    disable_thinking=disable_thinking, extra_body_sent=bool(llm_extra_body), error=fallback_exc,
                )
                raise
        else:
            _record_llm_request(
                base_url=base_url, model=model, duration_s=time.perf_counter() - request_started,
                success=False, attempts=attempts, timeout=_is_timeout_error(e), usage=None,
                disable_thinking=disable_thinking, extra_body_sent=bool(llm_extra_body), error=e,
            )
            raise
    except Exception as e:
        _record_llm_request(
            base_url=base_url, model=model, duration_s=time.perf_counter() - request_started,
            success=False, attempts=attempts, timeout=_is_timeout_error(e), usage=None,
            disable_thinking=disable_thinking, extra_body_sent=bool(llm_extra_body), error=e,
        )
        raise
    _clean_response_content(response)
    if not response.choices or not response.choices[0].message or not response.choices[0].message.content:
        error = LLMResponseError(detail="Gemini response has no text content")
        _record_llm_request(
            base_url=base_url, model=model, duration_s=time.perf_counter() - request_started,
            success=False, attempts=attempts, timeout=False, usage=response.usage,
            disable_thinking=disable_thinking, extra_body_sent=bool(llm_extra_body), error=error,
        )
        raise error
    _record_llm_request(
        base_url=base_url, model=model, duration_s=time.perf_counter() - request_started,
        success=True, attempts=attempts, timeout=False, usage=response.usage,
        disable_thinking=disable_thinking, extra_body_sent=bool(llm_extra_body), error=None,
    )
    return response


def _record_llm_request(
    *,
    base_url: str,
    model: str,
    duration_s: float,
    success: bool,
    attempts: int,
    timeout: bool,
    usage: Any,
    disable_thinking: bool,
    extra_body_sent: bool,
    error: Exception | None,
) -> None:
    input_tokens, output_tokens, reasoning_tokens = usage_tokens(usage)
    record_network_request(
        provider=urlparse(base_url).netloc or "gemini-native",
        model=model,
        duration_s=duration_s,
        success=success,
        attempts=attempts,
        timeout=timeout,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        thinking_disabled=disable_thinking,
        no_think_sent=disable_thinking,
        extra_body_sent=extra_body_sent,
        error_type=type(error).__name__ if error is not None else None,
        cached_tokens=usage_cached_tokens(usage),
    )


def _is_timeout_error(error: Exception) -> bool:
    message = str(error).lower()
    return "timeout" in message or "timed out" in message or "超时" in str(error)


def check_llm_connection(
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    start = time.monotonic()
    try:
        call_llm(
            messages=[{"role": "user", "content": "hi"}],
            model=model,
            temperature=0,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_tokens=5,
        )
    except LLMError as e:
        return {"success": False, "error": e.message}
    elapsed_ms = int((time.monotonic() - start) * 1000)
    return {"success": True, "latency_ms": elapsed_ms}
