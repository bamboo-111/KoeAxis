"""Official translate stage runner using official common/, resources_llm/, and stage_translate/."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from modules.official.common.asr_data import ASRData
from modules.official.common.models import WorkPaths
from modules.official.common.program_rules import GENERIC, ProgramRules
from modules.official.common.storage import read_json, write_json_atomic, write_progress
from modules.official.common.text_utils import collect_dual_asr_hints
from modules.official.resources_llm.glossary import (
    build_glossary_prompt,
    filter_glossary_prompt_for_text,
)
from modules.official.stage_translate.translator import SubtitleTranslator

ALIGNMENT_REPAIRED_SUSPECT_TYPE = "alignment_repaired"


def run_translate_stage(
    work_paths: WorkPaths,
    target_language: str,
    llm_model: str,
    base_url: str,
    api_key: str,
    thread_num: int = 4,
    batch_num: int = 20,
    custom_prompt: str = "",
    glossary_xlsx: Path | str | None = None,
    glossary_prompt: str = "",
    disable_thinking: bool = True,
    llm_extra_body: dict[str, Any] | None = None,
    timeout: float = 120.0,
    prompt_version: str = "v1",
    context_lines: int = 0,
    program_context: str = "",
    slot_pool: Any = None,
    resume_batches: bool = True,
    secondary_asr_path: Path | str | None = None,
    program: ProgramRules = GENERIC,
) -> int:
    if not work_paths.split_manifest.exists():
        raise RuntimeError("split_segments.json is missing. Run split first.")

    split_payload = read_json(work_paths.split_manifest, default={})
    asr_data = ASRData.from_json(split_payload)
    with_speakers = attach_manifest_speakers(split_payload, asr_data.segments)
    if secondary_asr_path:
        sec_path = Path(secondary_asr_path)
        if sec_path.is_file():
            sec_payload = read_json(sec_path, default={})
            attach_dual_asr_hints(split_payload, sec_payload, asr_data.segments)
    prompt_parts = [custom_prompt.strip()] if custom_prompt.strip() else []
    resolved_glossary_prompt = glossary_prompt.strip()
    if not resolved_glossary_prompt and glossary_xlsx:
        resolved_glossary_prompt = build_glossary_prompt(glossary_xlsx).strip()
    if resolved_glossary_prompt:
        corpus_text = "\n".join(str(getattr(seg, "text", "") or "") for seg in asr_data.segments)
        resolved_glossary_prompt = filter_glossary_prompt_for_text(resolved_glossary_prompt, corpus_text)
    if resolved_glossary_prompt:
        prompt_parts.append(resolved_glossary_prompt)

    translator = SubtitleTranslator(
        thread_num=thread_num,
        batch_num=batch_num,
        model=llm_model,
        base_url=base_url,
        api_key=api_key,
        target_language=target_language,
        custom_prompt="\n\n".join(prompt_parts),
        disable_thinking=disable_thinking,
        llm_extra_body=llm_extra_body,
        timeout=timeout,
        prompt_version=prompt_version,
        context_lines=context_lines,
        program_context=program_context,
        slot_pool=slot_pool,
        checkpoint_path=(work_paths.workdir / "translate_batches_checkpoint.json") if resume_batches else None,
        progress_callback=lambda done, total, current: write_progress(
            work_paths,
            stage="translate",
            status="running",
            done=done,
            total=total,
            current=current,
            summary=f"{done}/{total or '?'} translated subtitles",
        ),
    )
    try:
        result = translator.translate(asr_data)
    finally:
        translator.stop()

    translated_payload = result.to_json()
    merge_translation_suspect_metadata(translated_payload, result.segments)
    if with_speakers:
        for index, segment in enumerate(result.segments, 1):
            item = translated_payload.get(str(index))
            if isinstance(item, dict) and hasattr(segment, "speaker"):
                item["speaker"] = segment.speaker
    mark_program_disagreements(translated_payload, program)
    mark_alignment_repaired_suspects(translated_payload, read_json(work_paths.aligned_manifest, default=[]))
    write_json_atomic(work_paths.translated_manifest, translated_payload)
    work_paths.translated_srt.write_text(result.to_srt(), encoding="utf-8", newline="\n")
    return translator.resumed_chunks


def attach_manifest_speakers(payload: Any, segments: list[Any]) -> bool:
    """Copy split_segments.json 'speaker' labels onto the loaded segments (matched by time and text)."""
    if not isinstance(payload, dict):
        return False
    labels: dict[tuple[int, int, str], str] = {}
    for item in payload.values():
        if isinstance(item, dict) and "speaker" in item:
            key = (
                int(item.get("start_time", 0)),
                int(item.get("end_time", 0)),
                str(item.get("original_subtitle", "")),
            )
            labels[key] = str(item.get("speaker") or "")
    if not labels:
        return False
    for segment in segments:
        segment.speaker = labels.get((int(segment.start_time), int(segment.end_time), str(segment.text)), "")
    return True


def attach_dual_asr_hints(payload: Any, secondary_payload: Any, segments: list[Any]) -> int:
    """Attach secondary ASR alternative readings onto split segments where phones diverge."""
    if not isinstance(payload, dict) or not isinstance(secondary_payload, dict):
        return 0
    hints = collect_dual_asr_hints(payload, secondary_payload)
    if not hints:
        return 0
    by_key: dict[tuple[int, int, str], str] = {}
    for cid, alt_text in hints.items():
        item = payload.get(cid)
        if not isinstance(item, dict):
            continue
        k = (int(item.get("start_time", 0)), int(item.get("end_time", 0)), str(item.get("original_subtitle", "")))
        by_key[k] = alt_text
    attached = 0
    for segment in segments:
        k = (int(segment.start_time), int(segment.end_time), str(segment.text))
        alt = by_key.get(k)
        if alt:
            segment.asr_alt_text = alt
            attached += 1
    return attached


def mark_program_disagreements(payload: dict[str, Any], program: ProgramRules) -> None:
    """Ask for audio evidence when the translator chose a different spelling; never edit text."""
    if not program.review_terms:
        return
    for item in payload.values():
        source = str(item.get("original_subtitle") or "")
        translation = str(item.get("translated_subtitle") or "")
        candidates = [f"「{heard}」或为「{reference}」" for heard, reference, target in program.review_terms
                      if heard in source and reference not in source and target in translation]
        if not candidates:
            continue
        note = "译文与原文专名不一致，请据音频和语境核对：" + "、".join(candidates)
        item["suspect_reason"] = "; ".join(filter(None, (note, item.get("suspect_reason"))))
        item["suspect_types"] = list(dict.fromkeys(["entity", *(item.get("suspect_types") or [])]))
        item["needs_audio_review"] = True
        item["asr_suspect"] = True


def mark_alignment_repaired_suspects(payload: dict[str, Any], aligned_payload: Any) -> int:
    """Send subtitles overlapping a locally repaired alignment span to audio review."""
    spans: list[tuple[int, int, str]] = []
    for item in aligned_payload if isinstance(aligned_payload, list) else []:
        recovery = item.get("recovery") if isinstance(item, dict) else None
        if not isinstance(recovery, dict) or recovery.get("method") != "align-local-repair":
            continue
        for span in recovery.get("repaired_spans") or []:
            try:
                start_ms = int(round(float(span["start_time"]) * 1000))
                end_ms = int(round(float(span["end_time"]) * 1000))
            except (KeyError, TypeError, ValueError):
                continue
            spans.append((start_ms, end_ms, str(span.get("collapsed_text", ""))))
    marked = 0
    for item in payload.values():
        if not isinstance(item, dict):
            continue
        try:
            start_ms, end_ms = int(item.get("start_time", 0)), int(item.get("end_time", 0))
        except (TypeError, ValueError):
            continue
        hits = [text for span_start, span_end, text in spans if start_ms < span_end and end_ms > span_start]
        if not hits:
            continue
        types = [str(value) for value in item.get("suspect_types") or [] if str(value).strip()]
        if ALIGNMENT_REPAIRED_SUSPECT_TYPE not in types:
            types.append(ALIGNMENT_REPAIRED_SUSPECT_TYPE)
        item["suspect_types"] = types
        item["needs_audio_review"] = True
        reason = str(item.get("suspect_reason", "")).strip()
        note = "对齐局部塌缩已修补，可能有未说出的文本: " + " / ".join(hits)
        item["suspect_reason"] = f"{reason}; {note}" if reason else note
        marked += 1
    return marked


def merge_translation_suspect_metadata(payload: dict[str, Any], segments: list[Any]) -> None:
    for index, segment in enumerate(segments, 1):
        item = payload.get(str(index))
        if not isinstance(item, dict):
            continue
        asr_suspect = bool(getattr(segment, "asr_suspect", False))
        needs_audio_review = bool(getattr(segment, "needs_audio_review", False))
        suspect_types = getattr(segment, "suspect_types", [])
        if not isinstance(suspect_types, list):
            suspect_types = [str(suspect_types)] if str(suspect_types).strip() else []
        reason = str(getattr(segment, "suspect_reason", "")).strip()
        confidence = getattr(segment, "suspect_confidence", 1.0)
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 1.0
        item["asr_suspect"] = asr_suspect
        item["needs_audio_review"] = needs_audio_review
        item["suspect_types"] = [str(value).strip() for value in suspect_types if str(value).strip()]
        item["suspect_reason"] = reason
        item["suspect_confidence"] = confidence
