"""Configuration and path safety helpers for official Host modules."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

DEFAULT_LEGACY_ROOT: Path | None = None
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def config_entry(api: Any, key: str, default: Any = None) -> Any:
    """Read an entry from api.config_view['entries'] when present."""
    view = getattr(api, "config_view", None)
    if isinstance(view, dict):
        entries = view.get("entries")
        if isinstance(entries, dict) and key in entries:
            return entries[key]
    return default


def resolve_legacy_root(api: Any = None) -> Path | None:
    """Resolve an optional read-only exclusion root path when configured."""
    value = config_entry(api, "legacy_root", None) if api is not None else None
    if value is None:
        value = os.environ.get("KOEAXIS_LEGACY_ROOT")
    if isinstance(value, str):
        value = value.strip()
    if value:
        candidate = Path(str(value))
        if not candidate.is_absolute():
            raise ValueError("legacy_root_requires_absolute_path")
        return candidate
    return DEFAULT_LEGACY_ROOT


def is_under_root(path: Path, root: Path) -> bool:
    """Return True if path resolves inside root."""
    resolved = path.resolve()
    resolved_root = root.resolve()
    return resolved == resolved_root or resolved_root in resolved.parents


def ensure_work_inside_project(work: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve workdir and verify it sits inside the KoeAxis project tree."""
    resolved = Path(work).resolve()
    project_resolved = project_root.resolve()
    if project_resolved not in resolved.parents:
        raise ValueError("work directory must be outside old repository and inside project")
    return resolved
