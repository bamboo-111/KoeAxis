"""Atomic JSON/JSONL storage, progress writing, and manifest loading utilities."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, TypeVar

from modules.official.common.models import (
    AlignedSegment,
    AlignedToken,
    AudioSegment,
    StageStatus,
    TranscriptSegment,
    WorkPaths,
    dataclass_to_dict,
)

LOGGER = logging.getLogger(__name__)

try:
    import orjson  # type: ignore
except ImportError:  # pragma: no cover
    orjson = None

T = TypeVar("T")


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _serialize(value: Any) -> Any:
    if is_dataclass(value):
        return dataclass_to_dict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_serialize(item) for item in value]
    if isinstance(value, dict):
        return {key: _serialize(item) for key, item in value.items()}
    return value


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON atomically using orjson when available, preserving UTF-8 encoding."""
    ensure_directory(path.parent)
    serialized = _serialize(payload)
    fd, temp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            if orjson is not None:
                handle.write(orjson.dumps(serialized, option=orjson.OPT_INDENT_2))
            else:
                handle.write(json.dumps(serialized, ensure_ascii=False, indent=2).encode("utf-8"))
        try:
            temp_path.replace(path)
        except PermissionError:
            LOGGER.warning("Atomic replace failed for %s, falling back to direct write.", path)
            if orjson is not None:
                path.write_bytes(orjson.dumps(serialized, option=orjson.OPT_INDENT_2))
            else:
                path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
        except PermissionError:
            LOGGER.warning("Could not remove temporary file: %s", temp_path)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    text = path.read_bytes()
    if text.startswith(b"\xef\xbb\xbf"):
        text = text[3:]
    if orjson is not None:
        return orjson.loads(text)
    return json.loads(text.decode("utf-8-sig"))


def append_jsonl(path: Path, payload: Any) -> None:
    ensure_directory(path.parent)
    serialized = _serialize(payload)
    if orjson is not None:
        line = orjson.dumps(serialized) + b"\n"
        with path.open("ab") as handle:
            handle.write(line)
        return
    line_str = json.dumps(serialized, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line_str)


def load_jsonl(path: Path) -> list[Any]:
    if not path.exists():
        return []
    rows: list[Any] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_checkpoint_json(path: Path, payload: Any) -> None:
    write_json_atomic(path, payload)


def append_logical_warning(message: str) -> None:
    LOGGER.warning(message)


def serialize_manifest(items: Iterable[Any]) -> list[Any]:
    return [_serialize(item) for item in items]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def write_progress(
    work_paths: WorkPaths,
    *,
    stage: str,
    status: str | StageStatus,
    done: int | None = None,
    total: int | None = None,
    current: str = "",
    summary: str = "",
) -> dict[str, Any]:
    payload = {
        "stage": stage,
        "status": str(status),
        "done": done,
        "total": total,
        "current": current,
        "updated_at": utc_now_iso(),
        "summary": summary,
    }
    write_json_atomic(work_paths.progress_path, payload)
    return payload


def read_progress(work_paths: WorkPaths) -> dict[str, Any] | None:
    payload = read_json(work_paths.progress_path, default=None)
    return payload if isinstance(payload, dict) else None


def progress_path_for(workdir: Path) -> Path:
    return WorkPaths.from_workdir(workdir).progress_path


def _recover_manifest_from_checkpoint_and_events(checkpoint_path: Path, events_path: Path) -> list[dict]:
    payload = read_json(checkpoint_path, default=[])
    items = payload if isinstance(payload, list) else []
    indexed = {str(item.get("segment_id")): item for item in items if isinstance(item, dict)}
    for event in load_jsonl(events_path):
        if not isinstance(event, dict):
            continue
        segment_id = str(event.get("segment_id", "")).strip()
        row = event.get("payload")
        if segment_id and isinstance(row, dict):
            indexed[segment_id] = row
    return list(indexed.values())


def load_segments(path: Path) -> list[AudioSegment]:
    data = read_json(path, default=[])
    return [AudioSegment(**item) for item in data]


def load_transcripts(
    path: Path,
    checkpoint_path: Path | None = None,
    events_path: Path | None = None,
) -> list[TranscriptSegment]:
    data = read_json(path, default=[])
    if not data and checkpoint_path is not None and events_path is not None:
        data = _recover_manifest_from_checkpoint_and_events(checkpoint_path, events_path)
        if data:
            write_json_atomic(path, data)
    return [TranscriptSegment(**item) for item in data]


def load_aligned_segments(
    path: Path,
    checkpoint_path: Path | None = None,
    events_path: Path | None = None,
) -> list[AlignedSegment]:
    data = read_json(path, default=[])
    if not data and checkpoint_path is not None and events_path is not None:
        data = _recover_manifest_from_checkpoint_and_events(checkpoint_path, events_path)
        if data:
            write_json_atomic(path, data)
    segments: list[AlignedSegment] = []
    for item in data:
        tokens = [AlignedToken(**token) for token in item.get("tokens", [])]
        clone = dict(item)
        clone["tokens"] = tokens
        segments.append(AlignedSegment(**clone))
    return segments


def _dedupe_boundary_text(previous_text: str, current_text: str) -> str:
    previous_tokens = previous_text.split()
    current_tokens = current_text.split()
    max_overlap = min(len(previous_tokens), len(current_tokens), 20)
    for overlap in range(max_overlap, 0, -1):
        if previous_tokens[-overlap:] == current_tokens[:overlap]:
            return " ".join(current_tokens[overlap:]).strip()

    if previous_text and current_text.startswith(previous_text):
        return current_text[len(previous_text) :].strip()

    max_chars = min(len(previous_text), len(current_text), 30)
    for overlap in range(max_chars, 0, -1):
        if previous_text[-overlap:] == current_text[:overlap]:
            return current_text[overlap:].strip()

    return current_text


def write_transcript_text(path: Path, transcripts: list[TranscriptSegment]) -> None:
    ensure_directory(path.parent)
    merged_lines: list[str] = []
    previous = ""
    for item in transcripts:
        if item.status != "completed" or not item.text.strip():
            continue
        current = item.text.strip()
        if previous:
            current = _dedupe_boundary_text(previous, current)
        if current:
            merged_lines.append(current)
            previous = current
    path.write_text("\n".join(merged_lines).strip() + ("\n" if merged_lines else ""), encoding="utf-8")


def read_json_dict_count(path: Path) -> int:
    if not path.exists():
        return 0
    payload = read_json(path, default={})
    return len(payload) if isinstance(payload, dict) else 0


def program_memory_report_path(work_paths: WorkPaths) -> Path:
    return work_paths.workdir / "reports" / "program_memory.json"


def read_program_memory_source_reverts(work_paths: WorkPaths) -> dict[str, dict[str, str]]:
    """Normalized cue id -> {"before", "after"} Japanese text changed by program memory."""
    path = program_memory_report_path(work_paths)
    if not path.exists():
        return {}
    report = read_json(path, default={})
    reverts = report.get("source_reverts") if isinstance(report, dict) else None
    if not isinstance(reverts, dict):
        return {}
    return {
        str(key): {"before": str(value["before"]), "after": str(value["after"])}
        for key, value in reverts.items()
        if isinstance(value, dict) and "before" in value and "after" in value
    }


def append_manifest_event(
    path: Path,
    *,
    manifest_type: str,
    item: TranscriptSegment | AlignedSegment,
) -> None:
    """Append an incremental segment checkpoint event line to JSONL."""
    append_jsonl(
        path,
        {
            "type": manifest_type,
            "segment_id": item.segment_id,
            "payload": serialize_manifest([item])[0],
        },
    )


def write_manifest_checkpoint(
    path: Path,
    manifest: list[TranscriptSegment] | list[AlignedSegment],
) -> None:
    """Write the current serialized manifest checkpoint atomically."""
    write_checkpoint_json(path, serialize_manifest(manifest))


