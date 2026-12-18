"""Two-stage nearby audio proofread engine for official stage.audio_review."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from modules.official.common.storage import ensure_directory, write_json_atomic
from modules.official.provider_audio_llm import audio_requests as _audio_requests
from modules.official.stage_audio_review import audio_clips as _audio_clips
from modules.official.stage_audio_review import checkpoints as _checkpoints
from modules.official.stage_audio_review import inputs as _inputs
from modules.official.stage_audio_review import outputs as _outputs
from modules.official.stage_audio_review.application import evaluate_stage2_suggestion
from modules.official.stage_audio_review.candidates import (
    _has_non_rule_reason,
    build_manifest_suspect_report,
    coerce_bool,
    coerce_confidence,
    collect_stage1_suspects,
    suspect_types_need_audio_review,
    translated_duration_ms,
    translated_manifest_has_suspect_metadata,
)
from modules.official.stage_audio_review.guards import (
    apply_branch_updates,
    ass_acceptance_guard,
    ass_fragment_replacement_guard,
    clean_placeholder_value,
    cjk_signal_len,
    contains_cjk,
    contains_japanese,
    extract_glossary_term_signals,
    extract_guard_ass_text,
    is_protected_short_response_signal,
    japanese_signal,
    longest_common_substring_len,
    normalize_qa_item,
    original_content_deletion_guard,
    original_high_risk_replacement_guard,
    original_no_ass_substantial_rewrite_guard,
    original_numeric_rewrite_guard,
    safe_suggestion_value,
    translation_shortening_guard,
)
from modules.official.stage_audio_review.overlap_recovery import (
    OVERLAP_CONFIDENCE_THRESHOLD,
    OVERLAP_DEFAULT_MAX_WINDOWS,
    OVERLAP_MAIN_DEDUP_RECALL,
    OVERLAP_MAX_BATCHES,
    OVERLAP_MIN_KANA_LEN,
    _OVERLAP_KANA_RE,
    _OVERLAP_PURE_BACKCHANNEL_KANA,
    _OVERLAP_STRIP_PUNCT_RE,
    _UNISON_SPEAKER_MARKERS,
    _attach_entry_speakers,
    _dedupe_overlap_candidates,
    _fallback_segment_windows,
    _filter_overlap_candidates,
    _infer_parent_entry,
    _overlap_is_main_duplicate,
    _parse_overlap_json,
    _resolve_complementary_speaker,
    _resolve_overlap_max_batches,
    _submit_with_cache_prewarm,
    run_overlap_recovery_pass,
)

CACHE_PREWARM_DELAY_S = 2.0
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MiMoConfig:
    base_url: str
    api_key: str
    model: str
    timeout: float
    max_tokens: int
    temperature: float
    disable_thinking: bool
    extra_body: dict[str, Any] | None
    compact_output: bool


AudioReviewConfig = MiMoConfig


@dataclass(frozen=True)
class SegmentTask:
    index: int
    total: int
    segment: dict[str, Any]
    subtitle_entries: dict[str, Any]
    glossary_entries: list[dict[str, str]]
    audio_path: Path


@dataclass(frozen=True)
class SegmentResult:
    segment_id: str
    report_item: dict[str, Any]
    updates: dict[str, dict[str, str]]


def load_pipeline_inputs(workdir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return _inputs.load_pipeline_inputs(workdir)


def validate_translated_manifest_complete_for_split(
    translated: dict[str, Any],
    split: dict[str, Any],
) -> None:
    _inputs.validate_translated_manifest_complete_for_split(translated, split)


def manifest_key_sort(value: str) -> tuple[int, int | str]:
    return _inputs.manifest_key_sort(value)


def normalize_base_url(base_url: str) -> str:
    return _inputs.normalize_base_url(base_url)


def parse_extra_body(value: str) -> dict[str, Any] | None:
    return _inputs.parse_extra_body(value)


def run_two_stage_nearby(
    *,
    args: Any,
    client: Any,
    config: MiMoConfig,
    audio_config: MiMoConfig | None = None,
    segments: list[dict[str, Any]],
    translated: dict[str, Any],
    glossary: list[dict[str, str]],
    output_dir: Path,
    manifest_path: Path,
    report_path: Path,
    srt_path: Path,
) -> int:
    stage1_report_path = output_dir / "mimo_stage1_text_suspect_report.json"
    stage2_report_path = output_dir / "mimo_stage2_nearby_audio_report.json"
    clips_dir = output_dir / "nearby-audio-clips"
    ensure_directory(clips_dir)

    branch = _checkpoints.load_existing_branch(manifest_path, translated) if args.resume else copy.deepcopy(translated)
    stage1_report = _checkpoints.load_existing_report(stage1_report_path) if args.resume else []
    stage2_report = _checkpoints.load_existing_report(stage2_report_path) if args.resume else []
    started = time.monotonic()

    segment_limit = args.segment_limit if args.segment_limit and args.segment_limit > 0 else None
    selected_segments = segments[:segment_limit]

    if translated_manifest_has_suspect_metadata(translated):
        stage1_report = build_manifest_suspect_report(
            translated,
            confidence_threshold=args.stage1_confidence_threshold,
            filter_rule_only_entities=bool(getattr(args, "filter_rule_only_entities", False)),
        )
        _outputs.write_two_stage_outputs(
            manifest_path,
            report_path,
            stage1_report_path,
            stage2_report_path,
            srt_path,
            branch,
            stage1_report,
            stage2_report,
            started=started,
            translated=translated,
        )
    else:
        completed_stage1 = _checkpoints.completed_segment_ids(stage1_report)
        stage1_tasks: list[SegmentTask] = []
        for index, segment in enumerate(selected_segments, start=1):
            segment_id = str(segment.get("segment_id", f"segment_{index:06d}"))
            if args.resume and segment_id in completed_stage1:
                continue
            covered = _audio_clips.subtitle_entries_for_segment(translated, segment)
            if not covered:
                stage1_report = _outputs.replace_report_item(
                    stage1_report,
                    segment_id,
                    {
                        "segment_id": segment_id,
                        "status": "skipped",
                        "error": "no translated subtitle entries in segment window",
                    },
                )
                _outputs.write_two_stage_outputs(
                    manifest_path,
                    report_path,
                    stage1_report_path,
                    stage2_report_path,
                    srt_path,
                    branch,
                    stage1_report,
                    stage2_report,
                    started=started,
                    translated=translated,
                )
                continue
            stage1_tasks.append(
                SegmentTask(
                    index=index,
                    total=len(selected_segments),
                    segment=segment,
                    subtitle_entries=covered,
                    glossary_entries=_audio_clips.filter_glossary(glossary, covered, args.max_glossary_entries),
                    audio_path=Path(str(segment.get("audio_path", ""))),
                )
            )

        if stage1_tasks:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
                future_to_task = _submit_with_cache_prewarm(
                    stage1_tasks,
                    lambda task: executor.submit(
                        process_stage1_text_task,
                        task=task,
                        client=client,
                        config=config,
                        max_retries=args.max_retries,
                        base_delay=args.retry_base_delay,
                        max_delay=args.retry_max_delay,
                        keep_raw=args.keep_raw,
                        suspect_confidence_threshold=args.stage1_confidence_threshold,
                        apply_confidence_threshold=args.stage1_apply_threshold,
                    ),
                )
                for future in as_completed(future_to_task):
                    result = future.result()
                    stage1_report = _outputs.replace_report_item(stage1_report, result.segment_id, result.report_item)
                    _outputs.write_two_stage_outputs(
                        manifest_path,
                        report_path,
                        stage1_report_path,
                        stage2_report_path,
                        srt_path,
                        branch,
                        stage1_report,
                        stage2_report,
                        started=started,
                        translated=translated,
                    )

    suspect_ids = collect_stage1_suspects(stage1_report)
    review_ids = (
        sorted(
            (str(key) for key, value in translated.items() if str(key).isdigit() and isinstance(value, dict)),
            key=int,
        )
        if args.audio_review_scope == "all"
        else suspect_ids
    )
    pending_review_ids = _checkpoints.pending_review_ids(review_ids, stage2_report, resume=args.resume)

    if pending_review_ids:
        review_batches = _audio_clips.build_nearby_audio_batches(
            subtitle_ids=pending_review_ids,
            segments=selected_segments,
            translated=translated,
            context_subtitles=max(0, args.nearby_context_subtitles),
            batch_size=max(1, args.nearby_batch_size),
            max_gap_s=max(0.0, args.nearby_batch_max_gap_s),
            max_span_s=max(0.0, float(getattr(args, "nearby_batch_max_span_s", 32.0))),
        )
        with ThreadPoolExecutor(max_workers=max(1, args.nearby_audio_workers)) as executor:
            future_to_batch = _submit_with_cache_prewarm(
                review_batches,
                lambda target_ids: executor.submit(
                    process_stage2_nearby_audio_batch_task,
                    target_ids=target_ids,
                    client=client,
                    config=audio_config or config,
                    segments=selected_segments,
                    translated=translated,
                    glossary=glossary,
                    clips_dir=clips_dir,
                    context_subtitles=max(0, args.nearby_context_subtitles),
                    padding_s=max(0.0, args.nearby_padding_s),
                    max_glossary_entries=args.max_glossary_entries,
                    max_retries=args.max_retries,
                    base_delay=args.retry_base_delay,
                    max_delay=args.retry_max_delay,
                    keep_raw=args.keep_raw,
                    apply_confidence_threshold=args.stage2_apply_threshold,
                    allow_neighbor_asr_fixes=bool(getattr(args, "allow_neighbor_asr_fixes", False)),
                    neighbor_apply_threshold=float(getattr(args, "neighbor_apply_threshold", 0.95)),
                ),
            )
            for future in as_completed(future_to_batch):
                results = future.result()
                for result in results:
                    report_id = str(result.report_item.get("id", result.segment_id))
                    stage2_report = _outputs.replace_report_item(stage2_report, report_id, result.report_item, key="id")
                    if result.report_item.get("status") != "completed":
                        continue
                    apply_branch_updates(branch, result.updates, source="mimo-nearby-audio")
                _outputs.write_two_stage_outputs(
                    manifest_path,
                    report_path,
                    stage1_report_path,
                    stage2_report_path,
                    srt_path,
                    branch,
                    stage1_report,
                    stage2_report,
                    started=started,
                    translated=translated,
                )

    _outputs.write_two_stage_outputs(
        manifest_path,
        report_path,
        stage1_report_path,
        stage2_report_path,
        srt_path,
        branch,
        stage1_report,
        stage2_report,
        started=started,
        translated=translated,
    )
    return 0


def process_stage1_text_task(
    *,
    task: SegmentTask,
    client: Any,
    config: MiMoConfig,
    max_retries: int,
    base_delay: float,
    max_delay: float,
    keep_raw: bool,
    suspect_confidence_threshold: float,
    apply_confidence_threshold: float,
) -> SegmentResult:
    del apply_confidence_threshold
    segment_id = str(task.segment.get("segment_id", f"segment_{task.index:06d}"))
    started = time.monotonic()
    try:
        raw_content, usage, suggestions = _audio_requests.request_suggestions_with_parse_retries(
            lambda: _audio_requests.call_mimo_text_stage1_with_retries(
                client=client,
                config=config,
                segment=task.segment,
                subtitle_entries=task.subtitle_entries,
                glossary_entries=task.glossary_entries,
                max_retries=max_retries,
                base_delay=base_delay,
                max_delay=max_delay,
            ),
            max_retries=max_retries,
            base_delay=base_delay,
            max_delay=max_delay,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        raw_value = locals().get("raw_content", "")
        return SegmentResult(
            segment_id=segment_id,
            report_item={
                "segment_id": segment_id,
                "status": "failed",
                "subtitle_ids": list(task.subtitle_entries.keys()),
                "error": str(exc),
                "raw_content": raw_value if keep_raw else "",
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            },
            updates={},
        )

    suspect_ids: set[str] = set()
    normalized_suggestions: list[dict[str, Any]] = []
    for item in suggestions:
        normalized = normalize_qa_item(item)
        subtitle_id = str(normalized.get("id", "")).strip()
        if not subtitle_id or subtitle_id not in task.subtitle_entries:
            continue
        normalized_suggestions.append(normalized)
        confidence = coerce_confidence(normalized.get("confidence"), default=1.0)
        asr_suspect = coerce_bool(normalized.get("asr_suspect"))
        needs_audio_review = coerce_bool(normalized.get("needs_audio_review"))
        error_type = str(normalized.get("error_type", "")).strip()
        if (
            asr_suspect
            or needs_audio_review
            or error_type == "needs_context"
            or confidence < suspect_confidence_threshold
        ):
            suspect_ids.add(subtitle_id)

    return SegmentResult(
        segment_id=segment_id,
        report_item={
            "segment_id": segment_id,
            "status": "completed",
            "subtitle_ids": list(task.subtitle_entries.keys()),
            "suggestion_count": len(normalized_suggestions),
            "applied_count": 0,
            "stage1_text_updates_disabled": True,
            "suspect_ids": sorted(suspect_ids, key=int),
            "suspect_count": len(suspect_ids),
            "glossary_count": len(task.glossary_entries),
            "usage": _audio_requests.usage_to_dict(usage),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            "suggestions": normalized_suggestions,
            "raw_content": raw_content if keep_raw else "",
        },
        updates={},
    )


_STAGE2_COT_LEAK_RE = re.compile(r"(?:（待确认）|\(待确认\)|？不[，,]|译文原文是[:：]|不，修正为|不对[，,])")


def _needs_stage2_single_retry(
    subtitle_id: str,
    *,
    target_count: int,
    item: dict[str, Any] | None,
    suggestions_for_id: list[dict[str, Any]],
    reasoning_heavy: bool,
) -> bool:
    for s in suggestions_for_id:
        if not s.get("suggested_original"):
            joined_zh = f"{s.get('translation', '')} {s.get('suggested_translation', '')}"
            if _STAGE2_COT_LEAK_RE.search(joined_zh):
                return True
    if target_count > 1 and not suggestions_for_id and reasoning_heavy and isinstance(item, dict):
        if coerce_bool(item.get("asr_suspect")):
            stypes = {str(t).strip() for t in (item.get("suspect_types") or []) if str(t).strip()}
            sreason = str(item.get("suspect_reason") or "").strip()
            if ("semantic" in stypes) or ("asr_dual_mismatch" in stypes) or _has_non_rule_reason(sreason):
                return True
    return False


def process_stage2_nearby_audio_batch_task(
    *,
    target_ids: list[str],
    client: Any,
    config: MiMoConfig,
    segments: list[dict[str, Any]],
    translated: dict[str, Any],
    glossary: list[dict[str, str]],
    clips_dir: Path,
    context_subtitles: int,
    padding_s: float,
    max_glossary_entries: int,
    max_retries: int,
    base_delay: float,
    max_delay: float,
    keep_raw: bool,
    apply_confidence_threshold: float,
    allow_neighbor_asr_fixes: bool = False,
    neighbor_apply_threshold: float = 0.95,
    _retry_omitted_or_cot: bool = True,
) -> list[SegmentResult]:
    started = time.monotonic()
    if not target_ids:
        return []
    try:
        segment = _audio_clips.segment_for_subtitle_id(target_ids[0], segments, translated)
        entries = _audio_clips.nearby_entries_for_subtitle_ids(target_ids, translated, context_subtitles)
        target_entries = {
            subtitle_id: translated[subtitle_id]
            for subtitle_id in target_ids
            if subtitle_id in translated and isinstance(translated[subtitle_id], dict)
        }
        segment_audio_path = Path(str(segment.get("audio_path", "")))
        source_audio_path = Path(str(segment.get("source_audio_path", "")))
        audio_path = source_audio_path if source_audio_path.exists() else segment_audio_path
        if not audio_path.exists():
            raise FileNotFoundError(f"audio not found: {audio_path}")
        clip_path, clip_meta = _audio_clips.write_nearby_audio_clip(
            subtitle_id="-".join(target_ids),
            segment=segment,
            entries=entries,
            audio_path=audio_path,
            clips_dir=clips_dir,
            padding_s=padding_s,
        )
        relevant_glossary = _audio_clips.filter_glossary(glossary, entries, max_glossary_entries)
        raw_content, usage, suggestions = _audio_requests.request_suggestions_with_parse_retries(
            lambda: _audio_requests.call_mimo_nearby_audio_with_retries(
                client=client,
                config=config,
                segment=segment,
                target_ids=target_ids,
                target_entries=target_entries,
                nearby_entries=entries,
                glossary_entries=relevant_glossary,
                clip_path=clip_path,
                clip_meta=clip_meta,
                max_retries=max_retries,
                base_delay=base_delay,
                max_delay=max_delay,
                allow_neighbor_asr_fixes=allow_neighbor_asr_fixes,
            ),
            max_retries=max_retries,
            base_delay=base_delay,
            max_delay=max_delay,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        if len(target_ids) > 1:
            fallback_results: list[SegmentResult] = []
            for subtitle_id in target_ids:
                for result in process_stage2_nearby_audio_batch_task(
                    target_ids=[subtitle_id],
                    client=client,
                    config=config,
                    segments=segments,
                    translated=translated,
                    glossary=glossary,
                    clips_dir=clips_dir,
                    context_subtitles=context_subtitles,
                    padding_s=padding_s,
                    max_glossary_entries=max_glossary_entries,
                    max_retries=max_retries,
                    base_delay=base_delay,
                    max_delay=max_delay,
                    keep_raw=keep_raw,
                    apply_confidence_threshold=apply_confidence_threshold,
                    allow_neighbor_asr_fixes=allow_neighbor_asr_fixes,
                    neighbor_apply_threshold=neighbor_apply_threshold,
                ):
                    result.report_item["fallback_from_batch"] = list(target_ids)
                    result.report_item["batch_error"] = str(exc)
                    fallback_results.append(result)
            return fallback_results
        return [
            SegmentResult(
                segment_id=subtitle_id,
                report_item={
                    "id": subtitle_id,
                    "status": "failed",
                    "target_ids": target_ids,
                    "error": str(exc),
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                },
                updates={},
            )
            for subtitle_id in target_ids
        ]

    target_set = set(target_ids)
    allowed_ids = (set(entries) & set(translated)) if allow_neighbor_asr_fixes else (target_set & set(translated))
    suggestions_by_id: dict[str, list[dict[str, Any]]] = {subtitle_id: [] for subtitle_id in target_ids}
    for item in suggestions:
        normalized = normalize_qa_item(item)
        reviewed_id = str(normalized.get("id", "")).strip()
        if reviewed_id not in allowed_ids:
            continue
        suggestions_by_id.setdefault(reviewed_id, []).append(normalized)

    retry_reports: dict[str, dict[str, Any]] = {}
    if _retry_omitted_or_cot:
        usage_dict = _audio_requests.usage_to_dict(usage)
        comp_tok = int(usage_dict.get("completion_tokens") or 0)
        reas_tok = int((usage_dict.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        reasoning_heavy = (comp_tok > 0 and reas_tok > comp_tok * 0.70) or (
            getattr(config, "max_tokens", 0) > 0 and comp_tok >= int(config.max_tokens * 0.80)
        )
        for sid in target_ids:
            if _needs_stage2_single_retry(
                sid,
                target_count=len(target_ids),
                item=translated.get(sid) if isinstance(translated.get(sid), dict) else None,
                suggestions_for_id=suggestions_by_id.get(sid, []),
                reasoning_heavy=reasoning_heavy,
            ):
                single_res = process_stage2_nearby_audio_batch_task(
                    target_ids=[sid],
                    client=client,
                    config=config,
                    segments=segments,
                    translated=translated,
                    glossary=glossary,
                    clips_dir=clips_dir,
                    context_subtitles=context_subtitles,
                    padding_s=padding_s,
                    max_glossary_entries=max_glossary_entries,
                    max_retries=max_retries,
                    base_delay=base_delay,
                    max_delay=max_delay,
                    keep_raw=keep_raw,
                    apply_confidence_threshold=apply_confidence_threshold,
                    allow_neighbor_asr_fixes=False,
                    neighbor_apply_threshold=neighbor_apply_threshold,
                    _retry_omitted_or_cot=False,
                )
                if single_res and single_res[0].report_item.get("status") == "completed":
                    rep = single_res[0].report_item
                    retry_sugs = rep.get("suggestions") or []
                    if retry_sugs:
                        suggestions_by_id[sid] = [s for s in retry_sugs if isinstance(s, dict)]
                    retry_reports[sid] = rep

    glossary_term_signals = extract_glossary_term_signals(glossary)

    neighbor_updates: dict[str, dict[str, Any]] = {}
    neighbor_evidence: dict[str, dict[str, Any]] = {}
    neighbor_rejections: list[dict[str, Any]] = []
    if allow_neighbor_asr_fixes:
        neighbor_thresh = max(0.95, float(neighbor_apply_threshold))
        neighbor_ids = sorted(
            (sid for sid in suggestions_by_id if sid not in target_set),
            key=lambda v: (0, int(v)) if v.isdigit() else (1, v),
        )
        for neighbor_id in neighbor_ids:
            for normalized in suggestions_by_id.get(neighbor_id, []):
                if not normalized.get("asr_suspect") or normalized.get("needs_audio_review"):
                    continue
                if normalized.get("confidence", 0.0) < neighbor_thresh:
                    neighbor_rejections.append(
                        {"id": neighbor_id, "field": "original_subtitle", "reason": "neighbor-below-confidence-threshold"}
                    )
                    continue
                application = evaluate_stage2_suggestion(
                    subtitle_id=neighbor_id,
                    normalized=normalized,
                    current_item=translated[neighbor_id],
                    apply_confidence_threshold=neighbor_thresh,
                    previous_item=_neighbor_item(translated, neighbor_id, -1, suggestions_by_id),
                    next_item=_neighbor_item(translated, neighbor_id, 1, suggestions_by_id),
                    glossary_terms=glossary_term_signals,
                )
                if application.rejection is not None:
                    neighbor_rejections.append(application.rejection)
                    continue
                if "original_subtitle" in application.updates:
                    neighbor_evidence[neighbor_id] = application.evidence
                    neighbor_updates[neighbor_id] = application.updates
                elif application.updates:
                    neighbor_rejections.append(
                        {"id": neighbor_id, "field": "translated_subtitle", "reason": "neighbor-translation-only-rejected"}
                    )

    results: list[SegmentResult] = []
    for index, subtitle_id in enumerate(target_ids):
        updates: dict[str, dict[str, Any]] = {}
        applied_evidence: dict[str, dict[str, Any]] = {}
        rejections: list[dict[str, Any]] = []
        normalized_suggestions = suggestions_by_id.get(subtitle_id, [])
        for normalized in normalized_suggestions:
            reviewed_id = str(normalized.get("id", "")).strip()
            if reviewed_id != subtitle_id or reviewed_id not in translated:
                continue
            application = evaluate_stage2_suggestion(
                subtitle_id=subtitle_id,
                normalized=normalized,
                current_item=translated[reviewed_id],
                apply_confidence_threshold=apply_confidence_threshold,
                previous_item=_neighbor_item(translated, reviewed_id, -1, suggestions_by_id),
                next_item=_neighbor_item(translated, reviewed_id, 1, suggestions_by_id),
                glossary_terms=glossary_term_signals,
            )
            if application.rejection is not None:
                rejections.append(application.rejection)
                continue
            if application.updates:
                applied_evidence[reviewed_id] = application.evidence
                updates[reviewed_id] = application.updates
        extra_report: dict[str, Any] = {}
        if subtitle_id in retry_reports:
            extra_report["single_retry_recovered"] = True
        if index == 0 and allow_neighbor_asr_fixes and (neighbor_updates or neighbor_rejections):
            updates.update(neighbor_updates)
            applied_evidence.update(neighbor_evidence)
            rejections.extend(neighbor_rejections)
            if neighbor_updates:
                extra_report["neighbor_applied_ids"] = sorted(
                    neighbor_updates, key=lambda v: (0, int(v)) if v.isdigit() else (1, v)
                )
            if neighbor_rejections:
                extra_report["neighbor_rejections"] = neighbor_rejections
        report_item = {
            "id": subtitle_id,
            "status": "completed",
            "target_ids": target_ids,
            "clip_path": str(clip_path),
            "clip_duration_s": clip_meta["duration_s"],
            "segment_id": str(segment.get("segment_id", "")),
            "suggestion_count": len(normalized_suggestions),
            "applied_count": len(updates),
            "rejected_count": len(rejections),
            "glossary_count": len(relevant_glossary),
            "usage": _audio_requests.usage_to_dict(usage),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            "suggestions": normalized_suggestions,
            "rejections": rejections,
            "applied_evidence": applied_evidence,
            "raw_content": raw_content if keep_raw else "",
            **extra_report,
        }
        results.append(SegmentResult(segment_id=subtitle_id, report_item=report_item, updates=updates))
    return results




def _neighbor_item(
    translated: dict[str, Any],
    subtitle_id: str,
    offset: int,
    suggestions_by_id: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any] | None:
    if not subtitle_id.isdigit():
        return None
    neighbor_id = str(int(subtitle_id) + offset)
    item = translated.get(neighbor_id)
    if not isinstance(item, dict):
        return None
    for suggestion in (suggestions_by_id or {}).get(neighbor_id, []):
        rewritten = str(suggestion.get("suggested_original", "") or "").strip()
        if rewritten:
            return {**item, "original_subtitle": rewritten}
    return item



__all__ = [
    "CACHE_PREWARM_DELAY_S",
    "AudioReviewConfig",
    "MiMoConfig",
    "OVERLAP_CONFIDENCE_THRESHOLD",
    "SegmentResult",
    "SegmentTask",
    "load_pipeline_inputs",
    "manifest_key_sort",
    "normalize_base_url",
    "parse_extra_body",
    "process_stage1_text_task",
    "process_stage2_nearby_audio_batch_task",
    "run_overlap_recovery_pass",
    "run_two_stage_nearby",
    "suspect_types_need_audio_review",
    "translated_duration_ms",
    "translated_manifest_has_suspect_metadata",
    "validate_translated_manifest_complete_for_split",
    "ass_acceptance_guard",
    "ass_fragment_replacement_guard",
    "clean_placeholder_value",
    "cjk_signal_len",
    "contains_cjk",
    "contains_japanese",
    "extract_glossary_term_signals",
    "extract_guard_ass_text",
    "is_protected_short_response_signal",
    "japanese_signal",
    "longest_common_substring_len",
    "normalize_qa_item",
    "original_content_deletion_guard",
    "original_high_risk_replacement_guard",
    "original_no_ass_substantial_rewrite_guard",
    "original_numeric_rewrite_guard",
    "replace",
    "safe_suggestion_value",
    "translation_shortening_guard",
]
