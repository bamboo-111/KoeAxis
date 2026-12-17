"""Aggregated final quality gate evaluator and command helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from modules.official.common.models import WorkPaths
from modules.official.common.storage import read_json, write_json_atomic, write_progress
from modules.official.quality import final_quality_alignment as _alignment
from modules.official.quality import final_quality_ass as _ass
from modules.official.quality import final_quality_common as _common
from modules.official.quality import final_quality_content as _content
from modules.official.quality import final_quality_mimo as _mimo
from modules.official.quality import final_quality_postproofread as _postproofread
from modules.official.quality import final_quality_readability as _readability
from modules.official.quality import final_quality_realign as _realign
from modules.official.quality import final_quality_srt as _srt
from modules.official.quality import final_quality_stage as _stage
from modules.official.quality import final_quality_translation as _translation
from modules.official.quality.content_quality import evaluate_content_conservation

SRT_TIMESTAMP_RE = _srt.SRT_TIMESTAMP_RE
validate_srt = _srt.validate_srt
POST_PROOFREAD_MIN_RETENTION = _postproofread.POST_PROOFREAD_MIN_RETENTION
SHORT_RESPONSE_GUARD_TEXTS = _postproofread.SHORT_RESPONSE_GUARD_TEXTS
MIN_ORDINARY_SUBTITLE_DURATION_MS = _readability.MIN_ORDINARY_SUBTITLE_DURATION_MS
MIN_PROTECTED_SHORT_SUBTITLE_DURATION_MS = _readability.MIN_PROTECTED_SHORT_SUBTITLE_DURATION_MS
PROTECTED_SHORT_SUBTITLE_NORMALIZED = _readability.PROTECTED_SHORT_SUBTITLE_NORMALIZED


def _manifest_key_sort(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def _rollup_status(checks: list[dict[str, Any]]) -> str:
    if any(item["status"] == "FAIL" for item in checks):
        return "FAIL"
    if any(item["status"] == "WARN" for item in checks):
        return "WARN"
    return "PASS"


def _content_quality_check(work_paths: WorkPaths, *, include_export: bool) -> dict[str, Any]:
    report = evaluate_content_conservation(work_paths, include_export=include_export)
    return {
        "name": "content_quality",
        "status": report["status"],
        "message": (
            f"内容守恒 {report['status']}："
            f"{report['summary']['fail_count']} 个失败，{report['summary']['warn_count']} 个警告"
        ),
        "report": str(work_paths.content_quality_report),
    }


def evaluate_final_quality(
    work_paths: WorkPaths,
    *,
    include_export: bool = False,
    require_srt: bool = False,
) -> dict[str, Any]:
    """Run all frozen final quality gate checks and atomically persist final_quality.json."""
    checks: list[dict[str, Any]] = []
    checks.append(_content_quality_check(work_paths, include_export=include_export))
    checks.append(_alignment.alignment_health_check(work_paths))
    checks.append(_content.normalize_export_content_check(work_paths))
    checks.append(_readability.subtitle_readability_check(work_paths, manifest_key_sort=_manifest_key_sort))
    checks.extend(_ass.ass_quality_checks(work_paths))
    checks.append(_translation.translation_completeness_check(work_paths, manifest_key_sort=_manifest_key_sort))
    checks.append(_translation.translation_structure_check(work_paths))
    checks.append(_mimo.mimo_checkpoint_check(work_paths))
    checks.append(_postproofread.post_proofread_guard_check(work_paths))
    checks.append(_realign.proofread_realign_check(work_paths))
    checks.append(_stage.stage_checkpoint_check(work_paths))
    if include_export or require_srt or work_paths.subtitles_srt.exists():
        checks.append(_srt.srt_legality_check(work_paths, require_srt=require_srt))

    status = _rollup_status(checks)
    report = {
        "status": status,
        "include_export": include_export,
        "require_srt": require_srt,
        "checks": checks,
        "summary": {
            "fail_count": sum(item["status"] == "FAIL" for item in checks),
            "warn_count": sum(item["status"] == "WARN" for item in checks),
            "pass_count": sum(item["status"] == "PASS" for item in checks),
        },
    }
    write_json_atomic(work_paths.final_quality_report, report)
    if not include_export and not require_srt:
        _write_pre_export_gate_signature(work_paths, status=status)
    return report


def _pre_export_gate_signature(work_paths: WorkPaths) -> list[list[Any]]:
    watched = (
        work_paths.transcript_manifest,
        work_paths.aligned_manifest,
        work_paths.split_manifest,
        work_paths.translated_manifest,
        work_paths.mimo_proofread_manifest,
        work_paths.normalized_manifest,
        work_paths.subtitles_srt,
        work_paths.workdir / "reports" / "proofread_realign.json",
        work_paths.workdir / "experiments" / "mimo-proofread" / "mimo_stage2_nearby_audio_report.json",
        work_paths.workdir / "experiments" / "mimo-proofread" / "mimo_proofread_report.json",
        work_paths.workdir / "reports" / "ass_quality.json",
        work_paths.workdir / "reports" / "stage_checkpoints.json",
    )
    sig: list[list[Any]] = []
    for path in watched:
        try:
            st = path.stat()
            sig.append([path.name, True, int(st.st_size), int(st.st_mtime_ns)])
        except OSError:
            sig.append([path.name, False, 0, 0])
    return sig


def _pre_export_gate_sig_path(work_paths: WorkPaths) -> Path:
    return work_paths.final_quality_report.with_name(".final_quality_gate.sig.json")


def _write_pre_export_gate_signature(work_paths: WorkPaths, *, status: str) -> None:
    try:
        write_json_atomic(
            _pre_export_gate_sig_path(work_paths),
            {"status": status, "inputs": _pre_export_gate_signature(work_paths)},
        )
    except OSError:
        pass


def run_quality_gate(
    work_paths: WorkPaths,
    *,
    include_export: bool = False,
    require_srt: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Evaluate final quality, update progress.json, and return (returncode, report)."""
    report = evaluate_final_quality(
        work_paths,
        include_export=include_export,
        require_srt=require_srt,
    )
    status = str(report.get("status", "WARN") or "WARN")
    summary = report.get("summary", {}) if isinstance(report.get("summary"), dict) else {}
    write_progress(
        work_paths,
        stage="quality-gate",
        status="completed" if status != "FAIL" else "failed",
        done=int(summary.get("pass_count", 0) or 0),
        total=(
            int(summary.get("pass_count", 0) or 0)
            + int(summary.get("warn_count", 0) or 0)
            + int(summary.get("fail_count", 0) or 0)
        ),
        summary=(
            f"聚合质量门 {status}："
            f"{summary.get('fail_count', 0)} FAIL，{summary.get('warn_count', 0)} WARN"
        ),
    )
    return (0 if status != "FAIL" else 1), report


def require_quality_gate_before_formal_output(work_paths: WorkPaths) -> int:
    if work_paths.final_quality_report.is_file():
        cached = read_json(_pre_export_gate_sig_path(work_paths), default={})
        if (
            isinstance(cached, dict)
            and cached.get("status") in ("PASS", "WARN", "FAIL")
            and cached.get("inputs") == _pre_export_gate_signature(work_paths)
        ):
            return 0 if cached["status"] != "FAIL" else 1
    code, _report = run_quality_gate(work_paths, include_export=False, require_srt=False)
    return code
