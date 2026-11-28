"""Host entry for official provider.text_llm/check_policy."""
from __future__ import annotations

from typing import Any

from host.contracts import ModuleError
from modules.official.provider_text_llm.telemetry import (
    load_llm_spec,
    online_granted,
    read_gemini_slots,
    redact_slots_policy,
)


class Implementation:
    def __init__(self, settings: dict[str, Any] | None) -> None:
        self.settings = settings or {}

    def invoke(self, operation: str, arguments: dict[str, Any], api: Any) -> tuple[dict[str, Any], list[Any]]:
        del arguments
        if operation != "check_policy":
            raise ModuleError("UnknownOperation", str(operation))
        flag = str(api.environment("REAL_LLM_STAGES_ONLINE", "") or "")
        granted = online_granted(load_llm_spec(), flag)
        slots, before = read_gemini_slots(api)
        return {"policy": redact_slots_policy(granted, slots, before)}, []
