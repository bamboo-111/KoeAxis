"""Two-stage nearby audio proofread engine for official stage.audio_review."""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import logging
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from modules.official.common.speaker_assign import OTHERS_SPEAKER
from modules.official.common.storage import ensure_directory, write_json_atomic
from modules.official.common.text_utils import to_kana_reading
from modules.official.provider_audio_llm import mimo_requests as _mimo_requests
from modules.official.stage_audio_review import mimo_audio as _mimo_audio
from modules.official.stage_audio_review import mimo_checkpoints as _mimo_checkpoints
from modules.official.stage_audio_review import mimo_inputs as _mimo_inputs
from modules.official.stage_audio_review import mimo_outputs as _mimo_outputs
from modules.official.stage_audio_review.dual_asr_diff import plan_overlap_rescans
from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
from modules.official.stage_audio_review.mimo_candidates import (
    _has_non_rule_reason,
    build_manifest_suspect_report,
    coerce_bool,
    coerce_confidence,
    collect_stage1_suspects,
    suspect_types_need_audio_review,
    translated_duration_ms,
    translated_manifest_has_suspect_metadata,
)
from modules.official.stage_audio_review.mimo_guards import (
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

CACHE_PREWARM_DELAY_S = 2.0
OVERLAP_CONFIDENCE_THRESHOLD = 0.80
OVERLAP_MIN_KANA_LEN = 3
OVERLAP_MAX_BATCHES = 24
OVERLAP_DEFAULT_MAX_WINDOWS = 96
OVERLAP_MAIN_DEDUP_RECALL = 0.72
_OVERLAP_KANA_RE = re.compile(r"[\u3040-\u30ff\uff66-\uff9d]")
_OVERLAP_STRIP_PUNCT_RE = re.compile(r"[\s、。．，,.!?！？「」『』（）()・…〜~～\-]+")
_UNISON_SPEAKER_MARKERS = frozenset({"全員", "合声", "合唱", "all", "both", "unison", "member"})
_OVERLAP_PURE_BACKCHANNEL_KANA = frozenset(
    to_kana_reading(word)
    for word in (
        "うん",
        "そう",
        "はい",
        "あー",
        "うーん",
        "ええ",
        "ねえ",
        "ふーん",
        "おお",
        "そうそう",
        "そうそうそう",
        "そうそうそうそう",
        "あそうそう",
        "あそうそうそう",
        "あそうそうそうそう",
        "なるほど",
        "なるほどね",
        "なるほどなるほど",
        "うんうん",
        "うんうんうん",
        "はいはい",
        "そうですね",
        "そうですよね",
        "そうだね",
        "だよね",
        "そうなんですね",
        "そうなんだ",
        "たしかに",
        "あたしかに",
        "たしかにね",
        "ほんと",
        "ほんとに",
        "本当",
        "本当に",
        "いいえ",
        "いいね",
        "わかる",
        "わかります",
        "ああああ",
        "へえへえ",
    )
)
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
    return _mimo_inputs.load_pipeline_inputs(workdir)


def validate_translated_manifest_complete_for_split(
    translated: dict[str, Any],
    split: dict[str, Any],
) -> None:
    _mimo_inputs.validate_translated_manifest_complete_for_split(translated, split)


def manifest_key_sort(value: str) -> tuple[int, int | str]:
    return _mimo_inputs.manifest_key_sort(value)


def normalize_base_url(base_url: str) -> str:
    return _mimo_inputs.normalize_base_url(base_url)


def parse_extra_body(value: str) -> dict[str, Any] | None:
    return _mimo_inputs.parse_extra_body(value)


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

    branch = _mimo_checkpoints.load_existing_branch(manifest_path, translated) if args.resume else copy.deepcopy(translated)
    stage1_report = _mimo_checkpoints.load_existing_report(stage1_report_path) if args.resume else []
    stage2_report = _mimo_checkpoints.load_existing_report(stage2_report_path) if args.resume else []
    started = time.monotonic()

    segment_limit = args.segment_limit if args.segment_limit and args.segment_limit > 0 else None
    selected_segments = segments[:segment_limit]

    if translated_manifest_has_suspect_metadata(translated):
        stage1_report = build_manifest_suspect_report(
            translated,
            confidence_threshold=args.stage1_confidence_threshold,
            filter_rule_only_entities=bool(getattr(args, "filter_rule_only_entities", False)),
        )
        _mimo_outputs.write_two_stage_outputs(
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
        completed_stage1 = _mimo_checkpoints.completed_segment_ids(stage1_report)
        stage1_tasks: list[SegmentTask] = []
        for index, segment in enumerate(selected_segments, start=1):
            segment_id = str(segment.get("segment_id", f"segment_{index:06d}"))
            if args.resume and segment_id in completed_stage1:
                continue
            covered = _mimo_audio.subtitle_entries_for_segment(translated, segment)
            if not covered:
                stage1_report = _mimo_outputs.replace_report_item(
                    stage1_report,
                    segment_id,
                    {
                        "segment_id": segment_id,
                        "status": "skipped",
                        "error": "no translated subtitle entries in segment window",
                    },
                )
                _mimo_outputs.write_two_stage_outputs(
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
                    glossary_entries=_mimo_audio.filter_glossary(glossary, covered, args.max_glossary_entries),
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
                    stage1_report = _mimo_outputs.replace_report_item(stage1_report, result.segment_id, result.report_item)
                    _mimo_outputs.write_two_stage_outputs(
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
    pending_review_ids = _mimo_checkpoints.pending_review_ids(review_ids, stage2_report, resume=args.resume)

    if pending_review_ids:
        review_batches = _mimo_audio.build_nearby_audio_batches(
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
                    stage2_report = _mimo_outputs.replace_report_item(stage2_report, report_id, result.report_item, key="id")
                    if result.report_item.get("status") != "completed":
                        continue
                    apply_branch_updates(branch, result.updates, source="mimo-nearby-audio")
                _mimo_outputs.write_two_stage_outputs(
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

    _mimo_outputs.write_two_stage_outputs(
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
        raw_content, usage, suggestions = _mimo_requests.request_suggestions_with_parse_retries(
            lambda: _mimo_requests.call_mimo_text_stage1_with_retries(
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
            "usage": _mimo_requests.usage_to_dict(usage),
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
        segment = _mimo_audio.segment_for_subtitle_id(target_ids[0], segments, translated)
        entries = _mimo_audio.nearby_entries_for_subtitle_ids(target_ids, translated, context_subtitles)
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
        clip_path, clip_meta = _mimo_audio.write_nearby_audio_clip(
            subtitle_id="-".join(target_ids),
            segment=segment,
            entries=entries,
            audio_path=audio_path,
            clips_dir=clips_dir,
            padding_s=padding_s,
        )
        relevant_glossary = _mimo_audio.filter_glossary(glossary, entries, max_glossary_entries)
        raw_content, usage, suggestions = _mimo_requests.request_suggestions_with_parse_retries(
            lambda: _mimo_requests.call_mimo_nearby_audio_with_retries(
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
        usage_dict = _mimo_requests.usage_to_dict(usage)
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
            "usage": _mimo_requests.usage_to_dict(usage),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            "suggestions": normalized_suggestions,
            "rejections": rejections,
            "applied_evidence": applied_evidence,
            "raw_content": raw_content if keep_raw else "",
            **extra_report,
        }
        results.append(SegmentResult(segment_id=subtitle_id, report_item=report_item, updates=updates))
    return results


def _submit_with_cache_prewarm(items: list[Any], submit: Callable[[Any], Future[Any]]) -> dict[Future[Any], Any]:
    from modules.official.provider_text_llm.gemini_native import SmoothPacer

    futures: dict[Future[Any], Any] = {}
    pacer = SmoothPacer(0.15) if len(items) > 1 else None
    for item in items:
        if pacer is not None:
            pacer.wait_turn()
        futures[submit(item)] = item
    return futures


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


def _parse_overlap_json(raw_text: str) -> dict[str, Any]:
    text = str(raw_text or "").strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            parsed = json.loads(text[start : end + 1])
        else:
            raise
    if not isinstance(parsed, dict):
        raise ValueError("Overlap response is not a JSON object")
    return parsed


def _infer_parent_entry(
    abs_start_ms: int,
    abs_end_ms: int,
    parent_id: str,
    parent_speakers: dict[str, str],
    branch: dict[str, Any],
) -> tuple[str, str]:
    clean_pid = str(parent_id or "").strip()
    if clean_pid and clean_pid in branch and isinstance(branch[clean_pid], dict):
        it = branch[clean_pid]
        try:
            ps = int(it.get("start_time", 0))
            pe = int(it.get("end_time", 0))
            if pe >= abs_start_ms - 500 and ps <= abs_end_ms + 500:
                spk = str(parent_speakers.get(clean_pid) or it.get("speaker") or "")
                return clean_pid, spk
        except (TypeError, ValueError):
            pass

    best_pid = ""
    best_overlap = -1
    mid = (abs_start_ms + abs_end_ms) / 2.0
    nearest_pid = ""
    nearest_dist = 10**9
    for key, item in branch.items():
        if not str(key).isdigit() or not isinstance(item, dict):
            continue
        try:
            s_ms = int(item.get("start_time", 0))
            e_ms = int(item.get("end_time", 0))
        except (TypeError, ValueError):
            continue
        ov_ms = min(abs_end_ms, e_ms) - max(abs_start_ms, s_ms)
        if ov_ms > best_overlap:
            best_overlap = ov_ms
            best_pid = str(key)
        dist = abs(((s_ms + e_ms) / 2.0) - mid)
        if dist < nearest_dist:
            nearest_dist = dist
            nearest_pid = str(key)

    chosen = best_pid if best_overlap > 0 else (nearest_pid if nearest_dist <= 1500 else clean_pid)
    if not chosen:
        return "", ""
    chosen_spk = str(parent_speakers.get(chosen) or (branch.get(chosen) or {}).get("speaker") or "")
    return chosen, chosen_spk


def _resolve_complementary_speaker(
    speaker_track: Any,
    abs_start_ms: int,
    abs_end_ms: int,
    parent_speaker: str,
    llm_speaker: str,
) -> str:
    members = [m for m in (getattr(speaker_track, "members", []) or []) if m != OTHERS_SPEAKER]
    clean_llm = str(llm_speaker or "").strip()
    if clean_llm in members and clean_llm != parent_speaker and speaker_track is None:
        return clean_llm
    if speaker_track is not None and members:
        scores = speaker_track.span_scores(abs_start_ms / 1000.0, abs_end_ms / 1000.0, pad=0.05)
        raw_members = list(getattr(speaker_track, "members", []) or [])
        local_info = (getattr(speaker_track, "info", {}) or {}).get("local") or {}
        abs_mid_s = ((abs_start_ms + abs_end_ms) / 2.0) / 1000.0
        in_local = False
        if clean_llm in members and isinstance(local_info, dict):
            for span_s, span_e in local_info.get(clean_llm) or ():
                if float(span_s) - 0.5 <= abs_mid_s <= float(span_e) + 0.5:
                    in_local = True
                    break
        score_by_name = {
            name: float(scores[idx])
            for idx, name in enumerate(raw_members)
            if name != OTHERS_SPEAKER
        }
        ranked = sorted(
            [(sc, name) for name, sc in score_by_name.items()],
            reverse=True,
        )
        if clean_llm in members and clean_llm != parent_speaker:
            llm_sc = score_by_name.get(clean_llm, -1.0)
            if in_local and llm_sc > -0.5:
                return clean_llm
            if ranked and llm_sc <= -0.5 and ranked[0][0] < 0.22:
                return clean_llm
        if ranked:
            if parent_speaker and ranked[0][1] == parent_speaker and len(ranked) >= 2:
                return ranked[1][1]
            return ranked[0][1]
    if clean_llm.lower() not in {"unknown", "?"} and (not members or clean_llm in members):
        return clean_llm
    if clean_llm.lower() in _UNISON_SPEAKER_MARKERS and members:
        return members[0]
    return ""


def _overlap_is_main_duplicate(orig_kana: str, abs_start_ms: int, abs_end_ms: int, branch: dict[str, Any]) -> bool:
    if not orig_kana:
        return True
    strict_chunks: list[str] = []
    for key in sorted((str(k) for k in branch if str(k).isdigit()), key=int):
        item = branch.get(key)
        if not isinstance(item, dict):
            continue
        try:
            s_ms = int(item.get("start_time", 0))
            e_ms = int(item.get("end_time", 0))
        except (TypeError, ValueError):
            continue
        if e_ms < abs_start_ms - 350 or s_ms > abs_end_ms + 350:
            continue
        cue_k = to_kana_reading(str(item.get("original_subtitle") or ""))
        if not cue_k:
            continue
        if orig_kana in cue_k:
            return True
        matched_single = sum(
            blk.size for blk in difflib.SequenceMatcher(None, orig_kana, cue_k, autojunk=False).get_matching_blocks()
        )
        if (matched_single / max(1, len(orig_kana))) >= OVERLAP_MAIN_DEDUP_RECALL:
            return True
        if e_ms > abs_start_ms and s_ms < abs_end_ms:
            strict_chunks.append(cue_k)
    strict_kana = "".join(strict_chunks)
    return len(orig_kana) >= 3 and bool(strict_kana) and (orig_kana in strict_kana)


def _attach_entry_speakers(entries: dict[str, Any], speaker_track: Any) -> dict[str, Any]:
    if speaker_track is None:
        return entries
    raw_members = list(getattr(speaker_track, "members", []) or [])
    non_other = [(idx, name) for idx, name in enumerate(raw_members) if name != OTHERS_SPEAKER]
    if not non_other:
        return entries
    enriched: dict[str, Any] = {}
    for cid, item in entries.items():
        if not isinstance(item, dict):
            enriched[cid] = item
            continue
        copy_item = dict(item)
        if not str(copy_item.get("speaker") or "").strip():
            try:
                s_ms = int(item.get("start_time", 0))
                e_ms = int(item.get("end_time", 0))
                if e_ms > s_ms:
                    sc = speaker_track.span_scores(s_ms / 1000.0, e_ms / 1000.0, pad=0.05)
                    ranked = sorted([(float(sc[idx]), name) for idx, name in non_other], reverse=True)
                    if len(ranked) >= 2 and (ranked[0][0] - ranked[1][0]) >= 0.05:
                        copy_item["speaker"] = ranked[0][1]
                    elif len(ranked) == 1:
                        copy_item["speaker"] = ranked[0][1]
            except (TypeError, ValueError):
                pass
        enriched[cid] = copy_item
    return enriched


def _resolve_overlap_max_batches(segments: list[dict[str, Any]], max_batches: int | None) -> int:
    if max_batches is not None:
        return int(max_batches)
    max_end_s = 0.0
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        try:
            max_end_s = max(max_end_s, float(seg.get("global_end_time", 0.0) or 0.0))
        except (TypeError, ValueError):
            continue
    if max_end_s <= 0.0:
        return OVERLAP_MAX_BATCHES
    return min(64, max(20, int(round(max_end_s / 40.0))))


def _filter_overlap_candidates(
    ordered_report: list[dict[str, Any]],
    branch: dict[str, Any],
    speaker_track: Any,
    confidence_threshold: float,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for b_rep in ordered_report:
        if b_rep.get("status") != "completed":
            continue
        clip_start_ms = int(b_rep.get("clip_start_ms", 0) or 0)
        clip_end_ms = int(b_rep.get("clip_end_ms", 0) or 0)
        parent_speakers = b_rep.get("parent_speakers") if isinstance(b_rep.get("parent_speakers"), dict) else {}
        for ov in b_rep.get("raw_overlaps") or []:
            if not isinstance(ov, dict):
                continue
            conf = coerce_confidence(ov.get("confidence"), default=0.0)
            if conf < confidence_threshold:
                continue
            orig = clean_placeholder_value(str(ov.get("original_subtitle") or ""))
            trans = clean_placeholder_value(str(ov.get("translated_subtitle") or ""))
            if not orig or not trans or bool(_OVERLAP_KANA_RE.search(trans)):
                continue
            orig_kana = to_kana_reading(orig)
            if len(orig_kana) < OVERLAP_MIN_KANA_LEN:
                continue
            if _OVERLAP_STRIP_PUNCT_RE.sub("", orig_kana) in _OVERLAP_PURE_BACKCHANNEL_KANA:
                continue
            try:
                s_off_ms = int(round(float(ov.get("start_offset_s", 0.0) or 0.0) * 1000))
                e_off_ms = int(round(float(ov.get("end_offset_s", 0.0) or 0.0) * 1000))
            except (TypeError, ValueError):
                continue
            abs_s = max(clip_start_ms, clip_start_ms + s_off_ms)
            abs_e = min(clip_end_ms, clip_start_ms + e_off_ms)
            dur = abs_e - abs_s
            if dur < 250 or dur > 8000 or _overlap_is_main_duplicate(orig_kana, abs_s, abs_e, branch):
                continue
            parent_id, parent_spk = _infer_parent_entry(
                abs_s,
                abs_e,
                str(ov.get("parent_id") or ""),
                parent_speakers,
                branch,
            )
            speaker = _resolve_complementary_speaker(
                speaker_track,
                abs_s,
                abs_e,
                parent_spk,
                str(ov.get("speaker") or ""),
            )
            if not speaker:
                continue
            candidates.append({
                "parent_id": parent_id,
                "start_time": abs_s,
                "end_time": abs_e,
                "speaker": speaker,
                "original_subtitle": orig,
                "translated_subtitle": trans,
                "confidence": round(conf, 3),
                "reason": str(ov.get("reason") or "").strip()[:160],
                "_kana": orig_kana,
            })
    return candidates


def _dedupe_overlap_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Supplemental detections may fill gaps, never displace a first-pass line.
    ranked = sorted(candidates, key=lambda c: (bool(c.get("rescan")), -c["confidence"], -len(c["_kana"]), c["start_time"]))
    accepted: list[dict[str, Any]] = []
    for cand in ranked:
        ck = cand["_kana"]
        is_dup = False
        for prev in accepted:
            if prev["end_time"] < cand["start_time"] - 900 or prev["start_time"] > cand["end_time"] + 900:
                continue
            pk = prev["_kana"]
            ratio = difflib.SequenceMatcher(None, ck, pk, autojunk=False).ratio()
            contained = min(len(ck), len(pk)) >= 3 and (ck in pk or pk in ck)
            if ratio >= 0.60 or contained:
                is_dup = True
                break
        if is_dup:
            continue
        accepted.append(cand)
    accepted.sort(key=lambda c: (c["start_time"], c["end_time"]))
    final_items = []
    for idx, item in enumerate(accepted, 1):
        clean_item = {k: v for k, v in item.items() if k != "_kana"}
        clean_item["id"] = f"ov_{idx}"
        final_items.append(clean_item)
    return final_items


def _fallback_segment_windows(
    segments: list[dict[str, Any]],
    branch: dict[str, Any],
    max_windows: int,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        seg_audio = Path(str(seg.get("audio_path", "") or ""))
        if not seg_audio.is_file():
            continue
        seg_s_ms = int(round(float(seg.get("global_start_time", 0.0) or 0.0) * 1000))
        seg_e_ms = int(round(float(seg.get("global_end_time", 0.0) or 0.0) * 1000))
        if seg_e_ms <= seg_s_ms:
            continue
        entry_ids = [
            key for key in sorted((str(k) for k in branch if str(k).isdigit()), key=int)
            if isinstance(branch.get(key), dict)
            and int(branch[key].get("end_time", 0)) > seg_s_ms
            and int(branch[key].get("start_time", 0)) < seg_e_ms
        ]
        if not entry_ids:
            continue
        windows.append({
            "window_id": f"w{len(windows) + 1:03d}_{seg_s_ms}_{seg_e_ms}",
            "start_ms": seg_s_ms,
            "end_ms": seg_e_ms,
            "entry_ids": entry_ids,
            "audio_path": seg_audio,
            "segment_start_ms": seg_s_ms,
        })
    return windows[:max_windows] if max_windows > 0 else windows


def run_overlap_recovery_pass(
    *,
    client: Any,
    config: MiMoConfig,
    segments: list[dict[str, Any]],
    branch: dict[str, Any],
    glossary: list[dict[str, str]],
    output_dir: Path,
    speaker_track: Any,
    secondary_payload: dict[str, Any] | None,
    workers: int = 4,
    max_retries: int = 2,
    base_delay: float = 2.0,
    max_delay: float = 8.0,
    confidence_threshold: float = OVERLAP_CONFIDENCE_THRESHOLD,
    max_batches: int | None = None,
    resume: bool = True,
    rescan_limit: int = 0,
    can_rescan: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run multimodal overlap speech recovery over contiguous windows and persist overlap_subtitles.json."""
    rescan_path = output_dir / "overlap_rescan_report.json"
    if type(rescan_limit) is not int or not 0 <= rescan_limit <= 4:
        raise ValueError("overlap_rescan_limit must be an integer from 0 to 4")
    ensure_directory(output_dir)
    sidecar_path = output_dir / "overlap_subtitles.json"
    report_path = output_dir / "overlap_review_report.json"

    members = [m for m in (getattr(speaker_track, "members", []) or []) if m != OTHERS_SPEAKER]
    if len(members) < 2:
        write_json_atomic(sidecar_path, {"schema": "overlap-subtitles/v1", "items": []})
        write_json_atomic(report_path, [])
        rescan_path.unlink(missing_ok=True)
        return {"hotspots": 0, "batches": 0, "items": 0}

    effective_max_windows = int(max_batches) if max_batches is not None else OVERLAP_DEFAULT_MAX_WINDOWS
    source_audio_path = _mimo_audio.resolve_source_audio_path(segments)
    if source_audio_path is not None:
        windows = _mimo_audio.build_contiguous_overlap_windows(
            segments=segments,
            branch=branch,
            window_s=45.0,
            overlap_s=3.0,
            gap_merge_s=12.0,
            pad_s=1.0,
            max_windows=effective_max_windows,
        )
        for win in windows:
            win["audio_path"] = source_audio_path
            win["segment_start_ms"] = 0
    else:
        windows = _fallback_segment_windows(segments, branch, effective_max_windows)

    if not windows:
        write_json_atomic(sidecar_path, {"schema": "overlap-subtitles/v1", "items": []})
        write_json_atomic(report_path, [])
        rescan_path.unlink(missing_ok=True)
        return {"hotspots": 0, "batches": 0, "items": 0}

    existing_report: list[dict[str, Any]] = []
    if resume and report_path.is_file():
        try:
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing_report = [r for r in loaded if isinstance(r, dict)]
        except (OSError, ValueError):
            existing_report = []

    by_batch_id = {str(item.get("batch_id") or ""): item for item in existing_report if item.get("batch_id")}
    clips_dir = output_dir / "overlap-audio-clips"
    ensure_directory(clips_dir)

    # Validate each completed window: matching timestamps alone do not identify
    # the audio or model inputs. Keep other checkpoints intact until validated.
    previous = dict(by_batch_id)
    completions = getattr(getattr(client, "chat", None), "completions", None)
    settings = (config.model, config.temperature, config.max_tokens, config.extra_body,
                getattr(completions, "reasoning_effort", ""), _mimo_requests.OVERLAP_RESPONSE_SCHEMA)

    def _run_window(win: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        wid = str(win["window_id"])
        entry_ids = [str(cid) for cid in win["entry_ids"]]
        win_entries = {
            cid: branch[cid]
            for cid in entry_ids
            if cid in branch and isinstance(branch[cid], dict)
        }
        win_entries = _attach_entry_speakers(win_entries, speaker_track)
        clip_path, clip_meta = _mimo_audio.write_time_range_audio_clip(
            clip_name=f"ov_{wid}",
            audio_path=Path(win["audio_path"]),
            clips_dir=clips_dir,
            start_ms=int(win["start_ms"]),
            end_ms=int(win["end_ms"]),
            segment_start_ms=int(win.get("segment_start_ms", 0) or 0),
        )
        clip_start_ms = int(round(clip_meta["start_s"] * 1000))
        clip_end_ms = int(round(clip_meta["end_s"] * 1000))

        # Global cue numbers drift after even one upstream split. Only the prompt
        # uses local ids; reports and exported parents always use this run's ids.
        local_ids = {str(i): cid for i, cid in enumerate(win_entries, 1)}
        request = dict(
            clip_start_ms=clip_start_ms,
            clip_duration_s=clip_meta["duration_s"],
            nearby_entries={i: win_entries[cid] for i, cid in local_ids.items()},
            members=members,
            glossary_entries=_mimo_audio.filter_glossary(glossary, win_entries, 60),
        )
        digest = hashlib.sha256(clip_path.read_bytes())
        digest.update(_mimo_requests.prompt_json(settings).encode("utf-8"))
        digest.update(_mimo_requests.overlap_prompt(**request).encode("utf-8"))
        signature = digest.hexdigest()
        prev = previous.get(wid, {})
        old_ids = prev.get("target_ids")
        if (prev.get("status") == "completed" and prev.get("request_sha256") == signature
                and isinstance(old_ids, list) and len(old_ids) == len(local_ids)
                and all(isinstance(cid, str) for cid in old_ids) and len(set(old_ids)) == len(old_ids)
                and isinstance(prev.get("raw_overlaps"), list)):
            remap = dict(zip(old_ids, local_ids.values(), strict=True))
            raw_overlaps = prev["raw_overlaps"]
            usage = prev.get("usage") or {}
            resumed = True
        else:
            if "focus_id" in win:
                raw_content, usage = _mimo_requests.call_mimo_overlap_audio(
                    client=client, config=config, clip_path=clip_path, **request,
                )
            else:
                raw_content, usage = _mimo_requests.call_mimo_overlap_audio_with_retries(
                    client=client, config=config, clip_path=clip_path, hotspot_ids=None,
                    max_retries=max_retries, base_delay=base_delay, max_delay=max_delay, **request,
                )
            parsed = _parse_overlap_json(raw_content)
            raw_overlaps = parsed.get("overlaps") if isinstance(parsed.get("overlaps"), list) else []
            remap = local_ids
            resumed = False
        parent_speakers = {
            str(cid): str((item or {}).get("speaker") or "")
            for cid, item in win_entries.items()
            if isinstance(item, dict)
        }
        return {
            "batch_id": wid,
            "status": "completed",
            "request_sha256": signature,
            "resumed": resumed,
            "target_ids": entry_ids,
            "clip_start_ms": clip_start_ms,
            "clip_end_ms": clip_end_ms,
            "clip_duration_s": clip_meta["duration_s"],
            "parent_speakers": parent_speakers,
            "usage": usage if resumed else _mimo_requests.usage_to_dict(usage),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            "raw_overlaps": [
                {**ov, "parent_id": remap.get(str(ov.get("parent_id") or "").strip(), "")}
                for ov in raw_overlaps if isinstance(ov, dict)
            ],
        }

    window_ids = [str(win["window_id"]) for win in windows]
    if windows:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = _submit_with_cache_prewarm(
                windows,
                lambda w: executor.submit(_run_window, w),
            )
            for future in as_completed(futures):
                win = futures[future]
                wid = str(win["window_id"])
                entry_ids = [str(cid) for cid in win["entry_ids"]]
                try:
                    item_report = future.result()
                except Exception as exc:  # noqa: BLE001 - overlap pass degrades safely without failing audio_review
                    LOGGER.warning("Overlap recovery window %s degraded: %s", wid, exc)
                    item_report = {
                        "batch_id": wid,
                        "status": "failed",
                        "target_ids": entry_ids,
                        "error": str(exc)[:240],
                        "raw_overlaps": [],
                    }
                by_batch_id[wid] = item_report
                ordered_report = [by_batch_id[k] for k in window_ids if k in by_batch_id]
                write_json_atomic(report_path, ordered_report)

    ordered_report = [by_batch_id[k] for k in window_ids if k in by_batch_id]
    write_json_atomic(report_path, ordered_report)

    candidates = _filter_overlap_candidates(ordered_report, branch, speaker_track, confidence_threshold)
    final_items = _dedupe_overlap_candidates(candidates)

    write_json_atomic(sidecar_path, {"schema": "overlap-subtitles/v1", "items": final_items})
    primary_count = len(final_items)
    # Keep the first pass on disk even if optional processing is interrupted.
    budget = rescan_limit
    if effective_max_windows > 0:
        budget = min(budget, max(0, effective_max_windows - len(windows)))
    rescans = []
    if source_audio_path and budget and all(row["status"] == "completed" for row in ordered_report):
        rescans = plan_overlap_rescans(branch, secondary_payload, speaker_track, ordered_report, final_items, budget)
    rescan_reports = []
    if rescans and resume:
        try:
            for old in _mimo_checkpoints.load_existing_report(rescan_path):
                previous[str(old.get("batch_id"))] = old
        except (OSError, ValueError):
            LOGGER.warning("Ignoring unreadable local overlap checkpoint")
    for win in rescans:
        if can_rescan is not None and not can_rescan():
            break
        wid = win["window_id"]
        try:
            row = _run_window(dict(win, audio_path=source_audio_path, segment_start_ms=0))
            extra = _filter_overlap_candidates([row], branch, speaker_track, max(0.90, confidence_threshold))
            eligible = [x for x in extra if x["parent_id"] == win["focus_id"]
                        and min(x["end_time"], win["focus_end_ms"]) - max(x["start_time"], win["focus_start_ms"]) >= 250
                        and not any(o["start_time"] < x["end_time"] and o["end_time"] > x["start_time"] for o in final_items)]
            if eligible:
                best = max(eligible, key=lambda x: (x["confidence"], len(x["_kana"])))
                candidates.append(dict(best, rescan=True))
        except Exception as exc:  # Stop optional work on the first failure.
            LOGGER.warning("Local overlap rescan %s failed: %s", wid, type(exc).__name__)
            row = {"batch_id": wid, "status": "failed", "error_type": type(exc).__name__}
        row.update(focus_id=win["focus_id"], hotspot_score=win["score"])
        rescan_reports.append(row)
        previous[wid] = row
        write_json_atomic(rescan_path, [previous[w["window_id"]] for w in rescans if w["window_id"] in previous])
        if row["status"] != "completed":
            break
    if not rescans:
        rescan_path.unlink(missing_ok=True)
    if rescan_reports:
        final_items = _dedupe_overlap_candidates(candidates)
        write_json_atomic(sidecar_path, {"schema": "overlap-subtitles/v1", "items": final_items})
    return {
        "hotspots": len(windows),
        "batches": len(windows),
        "items": len(final_items),
        "rescan_batches": len(rescan_reports),
        "rescan_reused": sum(bool(row.get("resumed")) for row in rescan_reports),
        "rescan_failed": sum(row["status"] == "failed" for row in rescan_reports),
        "rescan_added": len(final_items) - primary_count,
    }


__all__ = [
    "CACHE_PREWARM_DELAY_S",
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
