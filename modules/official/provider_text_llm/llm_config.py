"""Configuration dataclass for official text LLM requests."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_TIMEOUT = 120.0


@dataclass(frozen=True, slots=True)
class LLMConfig:
    model: str
    base_url: str
    api_key: str
    disable_thinking: bool = True
    llm_extra_body: dict[str, Any] | None = None
    timeout: float = DEFAULT_TIMEOUT
