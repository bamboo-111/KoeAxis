"""Normalize/export content equivalence checks for final quality gate."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from modules.official.common.asr_data import detect_srt_original_line_index
from modules.official.common.models import WorkPaths
from modules.official.common.storage import read_json, read_program_memory_source_reverts
from modules.official.quality.content_quality import normalize_japanese
from modules.official.quality.final_quality_common import fail, passed, skip, warn


def normalize_export_content_check(work_paths: WorkPaths) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    normalized = normalized_stage_text(work_paths.normalized_manifest)
    if normalized is not None:
        source_name, source_text = best_pre_normalize_stage_text(work_paths)
        if source_text is None:
            checks.append(warn("normalize_content", "存在 normalized 产物，但找不到可比较的上游字幕源"))
        elif source_text != normalized_text_before_program_memory(work_paths):
            checks.append(
                fail(
                    "normalize_content",
                    "normalize 改变了规范化日文内容",
                    source_stage=source_name,
                    source_chars=len(source_text),
                    normalized_chars=len(normalized),
                )
            )
        else:
            checks.append(
                passed(
                    "normalize_content",
                    "normalize 未改变规范化日文内容",
                    source_stage=source_name,
                    chars=len(normalized),
                )
            )
    else:
        checks.append(skip("normalize_content", "未生成 normalized 产物，跳过 normalize 内容检查"))

    export_text = srt_stage_text(work_paths.subtitles_srt) if work_paths.subtitles_srt.exists() else None
    if export_text is not None:
        if normalized is not None:
            source_name = "normalized"
            source_text = normalized
        else:
            source_name, source_text = best_pre_normalize_stage_text(work_paths)
        if source_text is None:
            checks.append(warn("export_content", "存在 export SRT，但找不到可比较的上游字幕源"))
        elif source_text != export_text:
            checks.append(
                fail(
                    "export_content",
                    "export 改变了规范化日文内容",
                    source_stage=source_name,
                    source_chars=len(source_text),
                    export_chars=len(export_text),
                )
            )
        else:
            checks.append(
                passed(
                    "export_content",
                    "export 未改变规范化日文内容",
                    source_stage=source_name,
                    chars=len(export_text),
                )
            )
    else:
        checks.append(skip("export_content", "未生成 export SRT，跳过 export 内容检查"))

    failed = [item for item in checks if item["status"] == "FAIL"]
    warned = [item for item in checks if item["status"] == "WARN"]
    status = "FAIL" if failed else "WARN" if warned else "PASS"
    return {
        "name": "normalize_export_content",
        "status": status,
        "message": (f"normalize/export 内容检查 {status}：{len(failed)} 个失败，{len(warned)} 个警告"),
        "checks": checks,
    }


def best_pre_normalize_stage_text(work_paths: WorkPaths) -> tuple[str, str | None]:
    for name, path in (
        ("proofread-realigned", work_paths.mimo_proofread_manifest),
        ("translated", work_paths.translated_manifest),
        ("split", work_paths.split_manifest),
        ("transcript", work_paths.transcript_manifest),
    ):
        text = normalized_stage_text(path)
        if text is not None:
            return name, text
    return "", None


def normalized_text_before_program_memory(work_paths: WorkPaths) -> str | None:
    """Normalized text with program-memory cue fixes undone."""
    path = work_paths.normalized_manifest
    reverts = read_program_memory_source_reverts(work_paths)
    if not reverts or not path.exists():
        return normalized_stage_text(path)
    payload = read_json(path, default={})
    if not isinstance(payload, dict):
        return normalized_stage_text(path)
    parts = []
    for key, item in payload.items():
        if not isinstance(item, dict):
            continue
        text = manifest_item_text("subtitle", item)
        revert = reverts.get(str(key))
        if revert is not None and text == revert["after"]:
            text = revert["before"]
        parts.append(normalize_content_equivalence(text))
    return "".join(parts)


def normalized_stage_text(path: Path) -> str | None:
    if not path.exists():
        return None
    payload = read_json(path, default={})
    if isinstance(payload, list):
        parts = [manifest_item_text("transcript", item) for item in payload if isinstance(item, dict)]
    elif isinstance(payload, dict):
        parts = [manifest_item_text("subtitle", item) for item in payload.values() if isinstance(item, dict)]
    else:
        return None
    return "".join(normalize_content_equivalence(part) for part in parts)


def normalize_content_equivalence(text: str) -> str:
    email_normalized = re.sub(
        r"\s+at\s+(?=[A-Za-z0-9.-]+\.[A-Za-z]{2,})",
        "@",
        str(text or ""),
        flags=re.IGNORECASE,
    )
    return normalize_japanese(email_normalized)


def manifest_item_text(kind: str, item: dict[str, Any]) -> str:
    if kind == "transcript":
        return str(item.get("text", item.get("original_subtitle", "")))
    return str(item.get("original_subtitle", item.get("text", "")))


def srt_stage_text(path: Path) -> str | None:
    if not path.exists():
        return None
    blocks = [
        block.strip() for block in re.split(r"\r?\n\s*\r?\n", path.read_text(encoding="utf-8-sig")) if block.strip()
    ]
    parsed_lines = [[line.strip() for line in block.splitlines() if line.strip()] for block in blocks]
    orig_idx = detect_srt_original_line_index(parsed_lines)
    parts: list[str] = []
    for lines in parsed_lines:
        if len(lines) >= 3 and "-->" in lines[1]:
            line_pos = orig_idx if len(lines) >= 4 else 2
            parts.append(lines[line_pos])
    return "".join(normalize_content_equivalence(part) for part in parts)
