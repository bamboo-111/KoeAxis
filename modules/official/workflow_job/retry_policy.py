"""Fail-closed retry classification policy for official `control.retry`."""
from __future__ import annotations

import json
import math

_NONRETRYABLE_SUBSTRINGS = (
    "unsafe",
    "secret",
    "invalid",
    "artifact_exists",
    "credential",
    "api_key",
    "config",
    "validation",
    "permission",
    "no_speech",
    "nospeech",
)
_NONRETRYABLE_EXACT = frozenset({"valueerror", "typeerror", "keyerror", "securityerror"})


def _last_report(result):
    reports = []
    for stream in (getattr(result, "stdout", None), getattr(result, "stderr", None)):
        for line in (stream or "").splitlines():
            try:
                obj = json.loads(line)
            except (ValueError, TypeError):
                continue
            if (
                isinstance(obj, dict)
                and obj.get("mode") == "execute"
                and obj.get("status") in ("completed", "failed")
            ):
                reports.append(obj)
    return reports[-1] if reports else {}


def _nonretryable(result, report):
    return classify_failure(getattr(result, "returncode", -1), report)["reason"] == "non_retryable"


def classify_failure(returncode: int, report: dict | None) -> dict:
    """Classify a launch exit code and sanitized report as retryable or non_retryable."""
    report = report if isinstance(report, dict) else {}
    if returncode != 1 or report.get("status") != "failed":
        return {"retryable": False, "reason": "non_retryable"}
    for field in ("category", "reason", "error_type"):
        value = report.get(field)
        if not isinstance(value, str):
            continue
        lowered = value.lower()
        if (
            any(token in lowered for token in _NONRETRYABLE_SUBSTRINGS)
            or ("key" in lowered and "missing" in lowered)
            or lowered in _NONRETRYABLE_EXACT
        ):
            return {"retryable": False, "reason": "non_retryable"}
    return {"retryable": True, "reason": "retryable"}


def next_delay(attempt_index: int, base_delay: float) -> float:
    if type(attempt_index) is not int or attempt_index < 0:
        raise ValueError("attempt_index must be a non-negative integer")
    if (
        isinstance(base_delay, bool)
        or not isinstance(base_delay, (int, float))
        or not math.isfinite(base_delay)
        or base_delay < 0
    ):
        raise ValueError("base_delay must be finite and non-negative")
    return float(base_delay) * (attempt_index + 1)
