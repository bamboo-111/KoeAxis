"""Program background prompts and versioned program-context registry helpers."""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from modules.official.common.models import WorkPaths
from modules.official.common.storage import read_json

LOGGER = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
PROGRAM_CONTENT_REGISTRY = HERE / "program_content_v1.json"

MAX_CONTEXT_CHARS = 8000
EPISODE_TITLE_AUTO = "auto"
EPISODE_TITLE_OFF = {"", "off", "none", "no"}


def read_context_files(paths: Iterable[str | Path] | None) -> list[str]:
    texts: list[str] = []
    for raw in paths or []:
        if not str(raw).strip():
            continue
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"program context file not found: {path}")
        text = path.read_text(encoding="utf-8-sig").strip()
        if text:
            texts.append(text)
    return texts


def episode_title_from_workdir(work_paths: WorkPaths) -> str:
    payload = read_json(work_paths.project_metadata, default={})
    if not isinstance(payload, dict):
        return ""
    name = str(payload.get("source_name") or "").strip()
    if not name and payload.get("original_media_path"):
        name = Path(str(payload["original_media_path"])).stem
    return name


def resolve_episode_title(option: str | None, work_paths: WorkPaths | None) -> str:
    value = EPISODE_TITLE_AUTO if option is None else str(option).strip()
    if value.lower() in EPISODE_TITLE_OFF:
        return ""
    if value.lower() == EPISODE_TITLE_AUTO:
        return episode_title_from_workdir(work_paths) if work_paths is not None else ""
    return value


def build_program_context(files: Iterable[str | Path] | None = None, episode_title: str = "") -> str:
    parts = read_context_files(files)
    if episode_title:
        parts.append(f"本期标题（媒体文件名，可作话题参考）：{episode_title}")
    text = "\n\n".join(parts).strip()
    if len(text) > MAX_CONTEXT_CHARS:
        LOGGER.warning("program context is %d chars; only the first %d are used", len(text), MAX_CONTEXT_CHARS)
        text = text[:MAX_CONTEXT_CHARS]
    return text


def program_context_from_args(args: Any, work_paths: WorkPaths | None) -> str:
    files = getattr(args, "program_context", None) or []
    if isinstance(files, (str, Path)):
        files = [files]
    option = getattr(args, "episode_title", EPISODE_TITLE_AUTO)
    if not files and str(option or "").strip().lower() == EPISODE_TITLE_AUTO:
        return ""
    return build_program_context(files, resolve_episode_title(option, work_paths))


def program_context_block(context: str) -> str:
    """The block inserted into a main prompt; empty when there is no context."""
    context = (context or "").strip()
    if not context:
        return ""
    return (
        "<program_context>\n"
        "Background of the program (for understanding names, topics and likely ASR mishearings; "
        "do not copy it into the output):\n"
        f"{context}\n"
        "</program_context>\n"
    )


def load_program_registry(registry_path: Path | None = None) -> dict[str, Any]:
    path = registry_path or PROGRAM_CONTENT_REGISTRY
    payload = json.loads(path.read_text(encoding="utf-8"))
    programs = payload.get("programs") if isinstance(payload, dict) else None
    return dict(programs) if isinstance(programs, dict) else {}


def _resolve_terms_path(raw_terms: str) -> Path:
    candidate = Path(raw_terms)
    if candidate.is_absolute():
        return candidate
    local = HERE / candidate
    if local.is_file():
        return local
    return PROJECT_ROOT / candidate


def _load_binding_and_terms(selected: str) -> tuple[dict[str, Any], dict[str, Any], str]:
    programs = load_program_registry()
    if selected not in programs:
        raise ValueError("unknown OPT54_CONTENT_CONTEXT")
    binding = programs[selected]
    raw = _resolve_terms_path(str(binding["terms"])).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    digest = hashlib.sha256(raw).hexdigest()
    return binding, data, digest


def resolve_content_context(selected: str | None) -> tuple[str, str]:
    """Resolve text LLM program-context string and terms SHA-256."""
    name = str(selected or "").strip()
    if not name:
        return "", ""
    binding, data, digest = _load_binding_and_terms(name)
    terms = [e["term"] for e in data["entries"] if not e["ambiguous"] and not e["force_replace"]]
    context = (
        binding["context_prefix"]
        + binding["context_separator"].join(terms)
        + binding["context_digest_prefix"]
        + digest
        + binding["context_digest_suffix"]
    )
    hints = binding.get("proofreading_hints", [])
    if not isinstance(hints, list) or not all(isinstance(hint, str) for hint in hints):
        raise ValueError("program proofreading_hints must be a list of strings")
    if hints:
        context += "\n" + "\n".join(hints)
    return context, digest


def resolve_content_glossary(selected: str | None) -> tuple[list[dict[str, str]], str]:
    """Resolve audio review non-ambiguous term glossary entries and terms SHA-256."""
    name = str(selected or "").strip()
    if not name:
        return [], ""
    binding, data, digest = _load_binding_and_terms(name)
    note = binding["glossary_note_prefix"] + digest[:16]
    entries = [
        {
            "group": binding["glossary_group"],
            "source": e["term"],
            "target": binding["glossary_target"],
            "note": note,
        }
        for e in data["entries"]
        if not e["ambiguous"] and not e["force_replace"]
    ]
    return entries, digest
