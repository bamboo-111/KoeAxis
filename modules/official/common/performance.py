"""Lightweight telemetry hooks shared by official LLM providers without qwen_asr imports."""
from __future__ import annotations

import contextlib
import contextvars
import threading
import time
from typing import Any

_ACTIVE_STAGE: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "koeaxis_active_performance_stage",
    default=None,
)
_ACTIVE_STAGE_SHARED: Any = None
_ACTIVE_STAGE_LOCK = threading.Lock()


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _current_stage() -> Any:
    span = _ACTIVE_STAGE.get()
    if span is not None:
        return span
    with _ACTIVE_STAGE_LOCK:
        return _ACTIVE_STAGE_SHARED


@contextlib.contextmanager
def measure_operation(kind: str, **metadata: Any):
    """Lightweight operation timing hook; zero-overhead no-op without an active stage recorder."""
    span = _current_stage()
    started = time.perf_counter()
    status = "completed"
    error_type: str | None = None
    try:
        yield
    except Exception as exc:
        status = "failed"
        error_type = type(exc).__name__
        raise
    finally:
        recorder = getattr(span, "record_operation", None) if span is not None else None
        if callable(recorder):
            recorder(
                kind=kind,
                duration_s=time.perf_counter() - started,
                status=status,
                error_type=error_type,
                metadata=metadata,
            )


def record_network_request(
    *,
    provider: str,
    model: str,
    duration_s: float,
    success: bool,
    attempts: int,
    timeout: bool,
    input_tokens: int | None,
    output_tokens: int | None,
    reasoning_tokens: int | None,
    thinking_disabled: bool,
    no_think_sent: bool,
    extra_body_sent: bool,
    error_type: str | None = None,
    cached_tokens: int | None = None,
) -> None:
    span = _current_stage()
    if span is None:
        return
    span.record_network_request(
        {
            "provider": provider,
            "model": model,
            "duration_s": round(float(duration_s), 6),
            "success": success,
            "attempts": max(1, int(attempts)),
            "retry_count": max(0, int(attempts) - 1),
            "timeout": timeout,
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "thinking_disabled": thinking_disabled,
            "no_think_sent": no_think_sent,
            "extra_body_sent": extra_body_sent,
            "error_type": error_type,
        }
    )


def usage_tokens(usage: Any) -> tuple[int | None, int | None, int | None]:
    if usage is None:
        return None, None, None
    input_tokens = _optional_int(getattr(usage, "prompt_tokens", None))
    output_tokens = _optional_int(getattr(usage, "completion_tokens", None))
    details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = _optional_int(getattr(details, "reasoning_tokens", None)) if details is not None else None
    return input_tokens, output_tokens, reasoning_tokens


def usage_cached_tokens(usage: Any) -> int | None:
    """Prompt-cache hits (``prompt_tokens_details.cached_tokens``); None when not reported."""
    details = getattr(usage, "prompt_tokens_details", None) if usage is not None else None
    return _optional_int(getattr(details, "cached_tokens", None)) if details is not None else None
