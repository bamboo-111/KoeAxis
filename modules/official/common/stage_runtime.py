"""Shared runtime isolation, CLI option validation, and Host stage helpers for official modules."""
from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

from host.contracts import ModuleError

_PROTECTED_LEGACY_ROOTS: set[Path] = set()


def config_entry(api, key, default=None):
    """Read a non-secret resolved setting from api.config_view, or fall back cleanly."""
    if api is None:
        return default
    view = getattr(api, "config_view", None)
    if not isinstance(view, dict):
        return default
    entries = view.get("entries")
    if not isinstance(entries, dict) or key not in entries:
        return default
    return entries[key]


def protect_legacy(root: str | Path) -> None:
    """Register a process audit hook blocking write operations inside `root`, deduplicated by path."""
    resolved_root = Path(root).resolve()
    if resolved_root in _PROTECTED_LEGACY_ROOTS:
        return
    _PROTECTED_LEGACY_ROOTS.add(resolved_root)

    def inside(value: object) -> bool:
        if not isinstance(value, (str, bytes, os.PathLike)):
            return False
        try:
            return Path(os.fsdecode(value)).resolve().is_relative_to(resolved_root)
        except (OSError, ValueError):
            return False

    def hook(event: str, args: tuple) -> None:
        paths = []
        if event == "open" and args:
            mode = args[1] if len(args) > 1 else ""
            flags = args[2] if len(args) > 2 else 0
            if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int)
                and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            ):
                paths = [args[0]]
        elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime", "os.truncate"} and args:
            paths = [args[0]]
        elif event in {"os.rename", "os.link", "os.replace"} and len(args) >= 2:
            paths = list(args[:2])
        elif event == "os.symlink" and len(args) >= 2:
            paths = [args[1]]
        if any(inside(p) for p in paths):
            raise PermissionError("legacy write forbidden: " + event)

    sys.addaudithook(hook)


def default_legacy_root() -> Path | None:
    raw = os.environ.get("KOEAXIS_LEGACY_ROOT", "").strip()
    return Path(raw) if raw else None


@contextlib.contextmanager
def isolated_work(work: str | Path, legacy_root: str | Path | None = None):
    """Isolate cache/temp env vars and cwd inside `work` without mutating `sys.path`."""
    if legacy_root is None:
        effective = default_legacy_root()
    else:
        raw_legacy = str(legacy_root).strip()
        effective = Path(raw_legacy) if raw_legacy else None
    resolved_work = Path(work).resolve()
    if effective is not None:
        resolved_legacy = effective.resolve()
        if resolved_work == resolved_legacy or resolved_legacy in resolved_work.parents:
            raise ValueError("work directory must not be in legacy repository")
    resolved_work.mkdir(parents=True, exist_ok=True)
    names = {
        "HOME": "home",
        "USERPROFILE": "home",
        "TEMP": "tmp",
        "TMP": "tmp",
        "APPDATA": "appdata",
        "LOCALAPPDATA": "localappdata",
        "HF_HOME": "hf-home",
        "HF_HUB_CACHE": "hf-cache",
        "HUGGINGFACE_HUB_CACHE": "hf-cache",
        "NUMBA_CACHE_DIR": "numba-cache",
        "MPLCONFIGDIR": "mpl-cache",
        "TORCH_HOME": "torch-home",
        "XDG_CACHE_HOME": "xdg-cache",
        "XDG_CONFIG_HOME": "xdg-config",
        "XDG_DATA_HOME": "xdg-data",
    }
    updates = {key: str(resolved_work / subdir) for key, subdir in names.items()}
    updates.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    for subdir in names.values():
        (resolved_work / subdir).mkdir(parents=True, exist_ok=True)
    before = {key: os.environ.get(key) for key in updates}
    cwd = Path.cwd()

    def restore_bindings() -> None:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    with contextlib.ExitStack() as scope:
        scope.callback(restore_bindings)
        scope.callback(os.chdir, cwd)
        os.environ.update(updates)
        os.chdir(resolved_work)
        yield resolved_work


def existing_path(value: str | Path, name: str, directory: bool = False) -> Path:
    """Validate an input file or directory exists cleanly."""
    path = Path(value).resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"{name} missing")
    return path


def read_nonempty_segments(path: str | Path) -> list[dict]:
    """Read a segment/transcript manifest list and validate unique non-empty segment_ids."""
    rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"empty or invalid manifest: {path}")
    ids = [row.get("segment_id") for row in rows if isinstance(row, dict)]
    if (
        len(ids) != len(rows)
        or not all(isinstance(item, str) and item for item in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("invalid or duplicate segment IDs")
    return rows


def parse_stage_options(values: object, allowed: dict[str, bool]) -> list[str]:
    """Validate CLI option tokens against an explicit allowlist of flags and value options."""
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError("options must be a list of strings")
    index = 0
    while index < len(values):
        key = values[index]
        if key not in allowed:
            raise ValueError("unsupported stage option: " + key)
        index += 1
        if allowed[key]:
            if index == len(values) or values[index].startswith("--"):
                raise ValueError("missing option value: " + key)
            index += 1
    return list(values)


def host_output_root(api, project_root: Path) -> Path | None:
    """Resolve the active Host output root when available."""
    out = None
    decl = getattr(api, "declaration", None)
    caps = decl.get("host_capabilities", []) if isinstance(decl, dict) else []
    if "snapshot" in caps:
        out = api.snapshot().get("environment", {}).get("output")
    elif hasattr(api, "_host"):
        out = api._host.environment.get("output")
    if isinstance(out, str) and out:
        return (project_root / out).resolve()
    return None


def validate_work_in_output(arguments: object, api, project_root: Path) -> tuple[dict, Path]:
    """Extract config and verify config['work'] stays strictly inside this Host output."""
    try:
        config = arguments["config"]
        work = Path(config["work"]).resolve()
    except (KeyError, TypeError, ValueError) as exc:
        raise ModuleError("InvalidConfig", "explicit work directory required") from exc
    output = host_output_root(api, project_root)
    if output is not None and (work == output or output not in work.parents):
        raise ModuleError("InvalidWorkDirectory", "work must be inside this Host output")
    return config, work


def has_declared_call(api, module_op: str) -> bool:
    """Return True if the active binding declares `module_op` in its allowed calls."""
    decl = getattr(api, "declaration", None)
    if not isinstance(decl, dict):
        return False
    return any(str(item).split("@", 1)[0] == module_op for item in decl.get("calls", []))


def should_isolate_cpu_stage(api) -> bool:
    """Determine whether CPU stage worker isolation is active from ConfigView or env."""
    cfg_val = config_entry(api, "stage_isolation", None)
    if cfg_val is not None:
        return bool(cfg_val)
    raw = os.environ.get("KOEAXIS_STAGE_ISOLATION", "1")
    if raw not in ("0", "1"):
        raise ValueError("KOEAXIS_STAGE_ISOLATION must be 0 or 1")
    return raw == "1"
