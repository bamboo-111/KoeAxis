"""Shared stateless telemetry helpers used by official text and audio LLM providers."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any


def utc_stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_pretty(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def resolve_output_dir(output: str, root: Path) -> Path:
    if not output or ".." in str(output).split("/"):
        raise RuntimeError("refusing output path")
    path = (root / str(output)).resolve()
    resolved_root = root.resolve()
    if path != resolved_root and resolved_root not in path.parents:
        raise RuntimeError("refusing output outside the project")
    return path


def ensure_inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    base = root.resolve()
    if resolved != base and base not in resolved.parents:
        raise RuntimeError("refusing to write outside the run directory")
    return resolved


def load_bound_json(source: Path, name: str) -> Any:
    file = source / name
    if not file.is_file():
        raise FileNotFoundError("missing upstream file: " + name)
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("parse failed: %s: %s" % (name, exc.msg)) from exc


def extract_response_text(response: Any) -> str:
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        return ""
    return "" if content is None else str(content)


def extract_http_status(text: str, status: Any = None) -> int | None:
    if status is not None:
        try:
            return int(status)
        except (TypeError, ValueError):
            return None
    raw = text or ""
    match = re.search(r"HTTP(?:/1\.[01])?\s+(\d{3})", raw)
    if match is None:
        match = re.search(r"(?i)error code:\s*(\d{3})", raw)
    return int(match.group(1)) if match else None
