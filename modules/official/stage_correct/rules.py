"""Deterministic rules-only ASR correction matching legacy run_correction_stage(mode='rules')."""
from __future__ import annotations

import shutil
from dataclasses import asdict

from modules.official.common.models import CorrectionReportItem, TranscriptSegment, WorkPaths
from modules.official.common.storage import serialize_manifest, write_json_atomic
from modules.official.common.text_utils import clean_asr_correction_text


def run_rules_correction(
    work_paths: WorkPaths,
    transcripts: list[TranscriptSegment],
) -> tuple[list[TranscriptSegment], list[CorrectionReportItem]]:
    """Apply deterministic text cleanup and fixed radio term rules without any LLM calls."""
    if not work_paths.raw_transcript_manifest.exists():
        shutil.copy2(work_paths.transcript_manifest, work_paths.raw_transcript_manifest)

    original_text = {item.segment_id: item.text for item in transcripts}
    corrected: list[TranscriptSegment] = []
    report: list[CorrectionReportItem] = []
    for item in transcripts:
        clone = TranscriptSegment(**asdict(item))
        if clone.status == "completed" and clone.text.strip():
            cleaned = clean_asr_correction_text(clone.text).strip() or clone.text
            cleanup_changed = cleaned != clone.text
            clone.text = cleaned
            before = original_text.get(clone.segment_id, item.text)
            reasons = ["deterministic text cleanup"] if cleanup_changed else []
            report.append(
                CorrectionReportItem(
                    segment_id=clone.segment_id,
                    original_text=before,
                    corrected_text=cleaned,
                    changed=cleaned != before,
                    reason="; ".join(reasons) or "kept; no deterministic cleanup needed",
                    status="completed",
                    error=None,
                )
            )
        corrected.append(clone)

    write_json_atomic(work_paths.transcript_manifest, serialize_manifest(corrected))
    write_json_atomic(work_paths.corrected_manifest, [asdict(item) for item in report])
    return corrected, report
