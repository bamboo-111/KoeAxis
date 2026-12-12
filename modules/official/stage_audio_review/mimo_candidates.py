"""Suspect candidate extraction and coercion helpers for official audio review."""
from __future__ import annotations

from typing import Any

LOW_YIELD_AUDIO_TYPES = frozenset({"short_response", "fragment", "semantic"})
EXTENDED_LOW_YIELD_TYPES = frozenset({"short_response", "fragment", "semantic", "context_linkage"})
HIGH_RISK_RULE_TYPES = frozenset({"untranslated", "content_conservation", "time", "alignment_repaired", "semantic_contradiction"})
RULE_SUSPECT_TYPES = frozenset({
    "short_response",
    "fragment",
    "untranslated",
    "question",
    "negation",
    "quantity",
    "name",
    "entity",
    "content_conservation",
    "time",
    "context_linkage",
})
RULE_GENERATED_REASONS = frozenset({
    "short response needs audio confirmation",
    "source looks fragmentary",
    "translation appears to contain source-language text",
    "source looks interrogative but translation is not marked as a question",
    "source contains negation that is not obvious in translation",
    "numeric content differs between source and translation",
    "source contains a name-like expression",
    "source contains an entity-like expression",
    "translation may have dropped source content",
    "source is dense for a very short timing span",
    "source depends on adjacent context",
})


def collect_stage1_suspects(stage1_report: list[dict[str, Any]]) -> list[str]:
    suspect_ids: set[str] = set()
    for item in stage1_report:
        if not isinstance(item, dict) or item.get("status") != "completed":
            continue
        for subtitle_id in item.get("suspect_ids", []):
            subtitle_id_text = str(subtitle_id).strip()
            if subtitle_id_text:
                suspect_ids.add(subtitle_id_text)
    return sorted(suspect_ids, key=int)


def translated_manifest_has_suspect_metadata(translated: dict[str, Any]) -> bool:
    for value in translated.values():
        if not isinstance(value, dict):
            continue
        if any(key in value for key in ("asr_suspect", "needs_audio_review", "suspect_types", "suspect_confidence")):
            return True
    return False


def suspect_types_need_audio_review(suspect_types: Any) -> bool:
    if not isinstance(suspect_types, list):
        return False
    clean = {str(value).strip() for value in suspect_types if str(value).strip()}
    if "ass_short_dialogue_timing_shifted" in clean and clean.issubset(
        {"ass_short_dialogue_timing_shifted", "ass_low_score", "ass_fail_score"}
    ):
        return False
    return bool(clean)


def only_low_yield_types(suspect_types: Any) -> bool:
    if not isinstance(suspect_types, list):
        return False
    clean = {str(value).strip() for value in suspect_types if str(value).strip()}
    return bool(clean) and clean <= LOW_YIELD_AUDIO_TYPES


def _is_rule_only_low_signal(
    *,
    asr_suspect: bool,
    suspect_types: Any,
    suspect_reason: str,
    confidence: float,
) -> bool:
    if confidence < 0.65:
        return False
    clean_types = {str(value).strip() for value in (suspect_types or []) if str(value).strip()}
    if clean_types & HIGH_RISK_RULE_TYPES:
        return False
    if not asr_suspect and clean_types and clean_types <= EXTENDED_LOW_YIELD_TYPES:
        return True
    reasons = [part.strip() for part in str(suspect_reason or "").split(";") if part.strip()]
    return bool(reasons) and all(reason in RULE_GENERATED_REASONS for reason in reasons) and clean_types <= RULE_SUSPECT_TYPES


def build_manifest_suspect_report(
    translated: dict[str, Any],
    *,
    confidence_threshold: float,
    filter_rule_only_entities: bool = False,
) -> list[dict[str, Any]]:
    suspect_ids: list[str] = []
    suggestions: list[dict[str, Any]] = []
    filtered_low_signal_count = 0
    for subtitle_id in sorted((str(key) for key in translated if str(key).isdigit()), key=int):
        item = translated.get(subtitle_id)
        if not isinstance(item, dict):
            continue
        confidence = coerce_confidence(item.get("suspect_confidence"), default=1.0)
        asr_suspect = coerce_bool(item.get("asr_suspect"))
        needs_audio_review = coerce_bool(item.get("needs_audio_review"))
        suspect_types = item.get("suspect_types", [])
        reason_text = str(item.get("suspect_reason", "")).strip()
        has_audio_review_types = suspect_types_need_audio_review(suspect_types)
        is_suspect = asr_suspect or needs_audio_review or has_audio_review_types or confidence < confidence_threshold
        base_low_yield = only_low_yield_types(suspect_types)
        filtered_by_rule_only = (
            filter_rule_only_entities
            and not base_low_yield
            and _is_rule_only_low_signal(
                asr_suspect=asr_suspect,
                suspect_types=suspect_types,
                suspect_reason=reason_text,
                confidence=confidence,
            )
        )
        if is_suspect and not base_low_yield:
            if filtered_by_rule_only:
                filtered_low_signal_count += 1
            else:
                suspect_ids.append(subtitle_id)
        suggestions.append(
            {
                "id": subtitle_id,
                "error_type": "asr_suspect" if asr_suspect else ("needs_context" if needs_audio_review else ""),
                "original": str(item.get("original_subtitle", "")).strip(),
                "translation": str(item.get("translated_subtitle", "")).strip(),
                "suggested_translation": "",
                "asr_suspect": asr_suspect,
                "suggested_original": "",
                "needs_audio_review": needs_audio_review,
                "reason": str(item.get("suspect_reason", "")).strip(),
                "confidence": confidence,
                "suspect_types": suspect_types if isinstance(suspect_types, list) else [],
            }
        )
    report_item = {
        "segment_id": "translation-manifest",
        "status": "completed",
        "subtitle_ids": [item["id"] for item in suggestions],
        "suggestion_count": len(suggestions),
        "applied_count": 0,
        "suspect_ids": suspect_ids,
        "suspect_count": len(suspect_ids),
        "glossary_count": 0,
        "usage": {},
        "elapsed_ms": 0,
        "suggestions": suggestions,
        "source": "translation-manifest",
    }
    if filter_rule_only_entities:
        report_item["filtered_low_signal_count"] = filtered_low_signal_count
    return [report_item]


def translated_duration_ms(translated: dict[str, Any]) -> int:
    starts: list[int] = []
    ends: list[int] = []
    for value in translated.values():
        if not isinstance(value, dict):
            continue
        try:
            starts.append(int(value.get("start_time", 0)))
            ends.append(int(value.get("end_time", 0)))
        except (TypeError, ValueError):
            continue
    if not starts or not ends:
        return 0
    return max(0, max(ends) - min(starts))


def coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "yes", "1"}


def coerce_confidence(value: Any, *, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, number))
