"""Versioned prompt templates for subtitle translation."""
from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from string import Template
from typing import Any

HERE = Path(__file__).resolve().parent

TRANSLATE_PROMPTS: dict[str, str] = {
    "v1": "translate/standard",
    "v2": "translate/standard_v2",
}

_PROMPT_FILES: dict[str, Path] = {
    "translate/standard": HERE / "translate_standard_v1.md",
    "translate/standard_v2": HERE / "translate_standard_v2.md",
}


@functools.lru_cache(maxsize=32)
def _load_prompt_file(prompt_path: str) -> str:
    file_path = _PROMPT_FILES.get(prompt_path)
    if file_path is None or not file_path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    return file_path.read_text(encoding="utf-8")


def get_prompt(prompt_path: str, **kwargs: str | int) -> str:
    """Load a versioned prompt template and substitute ``${variable}`` placeholders."""
    raw_prompt = _load_prompt_file(prompt_path)
    if not kwargs:
        return raw_prompt
    template = Template(raw_prompt)
    return template.safe_substitute(**{k: str(v) for k, v in kwargs.items()})


def resolve_translate_prompt(
    version: str = "v2",
    target_language: str | None = None,
    custom_prompt: str | None = None,
) -> dict[str, Any]:
    """Resolve versioned translate prompt text and metadata."""
    ver = str(version or "v2").strip() or "v2"
    if ver not in TRANSLATE_PROMPTS:
        raise ValueError(f"unknown translate prompt version: {ver}")
    prompt_path = TRANSLATE_PROMPTS[ver]
    if target_language is None and custom_prompt is None:
        text = get_prompt(prompt_path)
    else:
        text = get_prompt(
            prompt_path,
            target_language="" if target_language is None else str(target_language),
            custom_prompt="" if custom_prompt is None else str(custom_prompt),
        )
    return {
        "version": ver,
        "prompt_path": prompt_path,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text": text,
    }


def list_prompts() -> list[str]:
    return sorted(_PROMPT_FILES)


def reload_cache() -> None:
    _load_prompt_file.cache_clear()


__all__ = [
    "TRANSLATE_PROMPTS",
    "get_prompt",
    "list_prompts",
    "reload_cache",
    "resolve_translate_prompt",
]
