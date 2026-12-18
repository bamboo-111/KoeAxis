"""Host entry for official provider.audio_llm/check_policy."""
from __future__ import annotations

from typing import Any

from host.contracts import ModuleError
from modules.official.provider_audio_llm.telemetry import (
    endpoint_view,
    resolve_audio_backend,
)


class Implementation:
    def __init__(self, settings: dict[str, Any] | None) -> None:
        self.settings = settings or {}

    def invoke(self, operation: str, arguments: dict[str, Any], api: Any) -> tuple[dict[str, Any], list[Any]]:
        del arguments
        if operation != "check_policy":
            raise ModuleError("UnknownOperation", str(operation))
        backend = resolve_audio_backend(api)
        return {
            "policy": {
                "provider": "gemini",
                "online_granted": bool(backend["granted"]),
                "key_present": bool(backend["key"]),
                "endpoint": endpoint_view(backend["base_url"]),
                "model": backend["model_sent"],
                "model_before": backend["model_before"],
                "model_ok": bool(backend["model_ok"]),
                "reasoning_effort": backend.get("reasoning_effort") or "medium",
            }
        }, []
