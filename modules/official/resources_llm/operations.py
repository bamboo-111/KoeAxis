"""Host entry for official versioned LLM resources (prompt.translate, glossary, context.program)."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from host.contracts import ModuleError
from modules.official.common.config_helpers import config_entry
from modules.official.resources_llm.glossary import (
    build_glossary_prompt,
    read_glossary,
    resolve_glossary_path,
)
from modules.official.resources_llm.program_context import (
    resolve_content_context,
    resolve_content_glossary,
)
from modules.official.resources_llm.prompts import resolve_translate_prompt

_MISSING = object()


class Implementation:
    def __init__(self, settings: dict[str, Any] | None) -> None:
        self.settings = settings or {}

    def invoke(self, operation: str, arguments: dict[str, Any], api: Any) -> tuple[dict[str, Any], list[Any]]:
        role = self.settings.get("role")
        if operation != "resolve":
            raise ModuleError("UnknownOperation", str(operation))
        args = arguments if isinstance(arguments, dict) else {}

        if role == "prompt_translate":
            version = args.get("version", "v2")
            if version is None or str(version).strip() == "":
                version = config_entry(api, "prompt_version", "v2") or "v2"
            kwargs: dict[str, Any] = {"version": str(version)}
            if "target_language" in args and args["target_language"] is not None:
                kwargs["target_language"] = str(args["target_language"])
            if "custom_prompt" in args and args["custom_prompt"] is not None:
                kwargs["custom_prompt"] = str(args["custom_prompt"])
            try:
                return {"prompt": resolve_translate_prompt(**kwargs)}, []
            except ValueError as exc:
                raise ModuleError("InvalidConfig", str(exc)) from None

        if role == "glossary":
            override = args.get("override", None)
            entries_map = (getattr(api, "config_view", None) or {}).get("entries") if api is not None else None
            path = resolve_glossary_path(override=override, config_entries=entries_map)
            exists = path.is_file()
            entries = read_glossary(path) if exists else []
            prompt_text = build_glossary_prompt(path) if exists else ""
            return {
                "glossary": {
                    "path": str(path),
                    "exists": exists,
                    "entries": [asdict(item) for item in entries],
                    "prompt_text": prompt_text,
                    "count": len(entries),
                }
            }, []

        if role == "context_program":
            selected = args.get("selected", _MISSING)
            if selected is _MISSING:
                from_view = config_entry(api, "content_context", _MISSING) if api is not None else _MISSING
                if from_view is not _MISSING:
                    selected = from_view
                elif api is not None and hasattr(api, "environment"):
                    declared = (getattr(api, "declaration", None) or {}).get("environment", [])
                    selected = api.environment("OPT54_CONTENT_CONTEXT", "") if "OPT54_CONTENT_CONTEXT" in declared else ""
                else:
                    selected = ""
            selected_str = str(selected or "").strip()
            try:
                context, terms_sha = resolve_content_context(selected_str)
                glossary_entries, _ = resolve_content_glossary(selected_str)
            except ValueError as exc:
                raise ModuleError("InvalidConfig", str(exc)) from None
            return {
                "program": {
                    "selected": selected_str,
                    "context": context,
                    "glossary": glossary_entries,
                    "terms_sha256": terms_sha,
                }
            }, []

        raise ModuleError("UnknownRole", str(role))
