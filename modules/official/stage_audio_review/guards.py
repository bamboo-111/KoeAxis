"""Acceptance and safety guards for official stage.audio_review suggestions."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence, Set as AbstractSet
from difflib import SequenceMatcher
from typing import Any, Callable

from modules.official.common.text_utils import semi_global_edit_distance, to_kana_reading
from modules.official.quality.content_quality import normalize_japanese
from modules.official.quality.final_quality_postproofread import post_proofread_content_regressed
from modules.official.stage_audio_review.candidates import coerce_bool, coerce_confidence
from modules.official.stage_audio_review.guard_signals import (
    _DELETABLE_ELONGATION_KANA,
    _PAREN_NOTE_RE,
    _alnum_jp_signal,
    _common_affix_lens,
    _is_high_confidence_local_audio_fix,
    _is_pure_cjk_kanji,
    _is_pure_hiragana,
    _is_pure_katakana,
    _kana_tagger,
    _levenshtein_distance,
    _matches_glossary_diff,
    _supported_prefix_and_term,
    _to_katakana,
    cjk_signal_len,
    contains_cjk,
    contains_japanese,
    extract_glossary_term_signals,
    extract_guard_ass_text,
    is_dual_asr_corroborated_fix,
    is_grounded_no_ass_original_fix,
    japanese_signal,
    kana_reading_signal,
    longest_common_substring_len,
)
from modules.official.stage_export.ass_quality import ass_match_score, normalize_for_match

def apply_branch_updates(
    branch: dict[str, Any],
    updates: dict[str, dict[str, Any]],
    *,
    source: str,
) -> int:
    applied = 0
    for subtitle_id, fields in updates.items():
        item = branch.get(subtitle_id)
        if not isinstance(item, dict):
            continue
        evidence = fields.get("__proofread_evidence")
        if not isinstance(evidence, dict):
            evidence = {}
        changed: dict[str, dict[str, str]] = {}
        for field, suggested in fields.items():
            if field not in {"original_subtitle", "translated_subtitle"}:
                continue
            value = str(suggested).strip()
            before = str(item.get(field, "")).strip()
            if not value or value == before:
                continue
            item[field] = value
            changed[field] = {"before": before, "after": value}
        if not changed:
            continue
        if "original_subtitle" in changed:
            item["needs_realign"] = True
            item["realign_status"] = "pending"
        history = item.setdefault("proofread_history", [])
        if not isinstance(history, list):
            history = []
            item["proofread_history"] = history
        entry: dict[str, Any] = {"source": source, "changes": changed}
        if evidence:
            entry["evidence"] = evidence
        history.append(entry)
        applied += 1
    return applied


def normalize_qa_item(item: dict[str, Any]) -> dict[str, Any]:
    normalized = {
        "id": item.get("id", item.get("i", "")),
        "error_type": item.get("error_type", item.get("t", "")),
        "original": item.get("original", item.get("o", "")),
        "translation": item.get("translation", item.get("tr", "")),
        "suggested_translation": item.get("suggested_translation", item.get("s", "")),
        "asr_suspect": item.get("asr_suspect", item.get("a", False)),
        "suggested_original": item.get(
            "suggested_original",
            item.get("suspected_original", item.get("so", "")),
        ),
        "needs_audio_review": item.get("needs_audio_review", item.get("n", False)),
        "reason": item.get("reason", item.get("r", "")),
        "confidence": item.get("confidence", item.get("c", 0.0)),
    }
    normalized["id"] = str(normalized.get("id", "")).strip()
    error_type = str(normalized.get("error_type", "")).strip()
    allowed = {"translation_error", "term_error", "asr_suspect", "needs_context", "style_only"}
    normalized["error_type"] = error_type if error_type in allowed else ""
    normalized["asr_suspect"] = coerce_bool(normalized.get("asr_suspect"))
    normalized["needs_audio_review"] = coerce_bool(normalized.get("needs_audio_review"))
    normalized["confidence"] = coerce_confidence(normalized.get("confidence"), default=0.0)
    for key in ("original", "translation", "suggested_translation", "suggested_original", "reason"):
        normalized[key] = str(normalized.get(key, "")).strip()
    normalized["suggested_translation"] = clean_placeholder_value(normalized["suggested_translation"])
    normalized["suggested_original"] = clean_placeholder_value(normalized["suggested_original"])
    return normalized


def clean_placeholder_value(value: str) -> str:
    text = str(value or "").strip()
    if text.casefold() in {"none", "null", "nil", "n/a", "na", "なし", "無し", "无", "無"}:
        return ""
    return text


def safe_suggestion_value(value: str, current: str, *, field: str) -> str:
    text = clean_placeholder_value(value)
    if not text or text == current:
        return ""
    if field == "original_subtitle" and contains_japanese(current) and not contains_japanese(text):
        return ""
    if (
        field == "translated_subtitle"
        and contains_cjk(current)
        and not contains_cjk(text)
        and re.search(r"[A-Za-z]{2,}", text)
    ):
        return ""
    return text


def ass_acceptance_guard(
    item: dict[str, Any],
    *,
    current_original: str,
    suggested_original: str,
    min_improvement: float = 0.05,
) -> dict[str, Any]:
    if not suggested_original:
        return {"accepted": True, "reason": "no-original-change"}
    ass_text = extract_guard_ass_text(item)
    if not ass_text:
        return {"accepted": True, "reason": "no-ass-reference"}

    current_score = ass_match_score(ass_text, current_original)
    suggested_score = ass_match_score(ass_text, suggested_original)
    fragment_guard = ass_fragment_replacement_guard(
        ass_text=ass_text,
        current_original=current_original,
        suggested_original=suggested_original,
        current_score=current_score,
        suggested_score=suggested_score,
        normalize=normalize_for_match,
    )
    if not fragment_guard["accepted"]:
        return fragment_guard
    if suggested_score >= 0.95:
        return {
            "accepted": True,
            "reason": "ass-high-score",
            "ass_text": ass_text,
            "current_score": round(current_score, 6),
            "suggested_score": round(suggested_score, 6),
        }
    if current_score >= 0.75 and suggested_score + 1e-9 >= current_score:
        return {
            "accepted": True,
            "reason": "ass-no-regression",
            "ass_text": ass_text,
            "current_score": round(current_score, 6),
            "suggested_score": round(suggested_score, 6),
        }
    if suggested_score + 1e-9 >= current_score + min_improvement:
        return {
            "accepted": True,
            "reason": "ass-improved",
            "ass_text": ass_text,
            "current_score": round(current_score, 6),
            "suggested_score": round(suggested_score, 6),
        }
    return {
        "accepted": False,
        "reason": "ass-score-not-improved",
        "ass_text": ass_text,
        "current_score": round(current_score, 6),
        "suggested_score": round(suggested_score, 6),
    }


def ass_fragment_replacement_guard(
    *,
    ass_text: str,
    current_original: str,
    suggested_original: str,
    current_score: float,
    suggested_score: float,
    normalize: Callable[[str], str],
    min_reference_units: int = 12,
    min_current_units: int = 6,
    max_suggested_reference_ratio: float = 0.75,
    min_current_score: float = 0.20,
    high_suggested_score: float = 0.75,
    min_overlap_ratio: float = 0.50,
) -> dict[str, Any]:
    reference_signal = normalize(ass_text)
    current_signal = normalize(current_original)
    suggested_signal = normalize(suggested_original)
    if (
        len(reference_signal) < min_reference_units
        or len(current_signal) < min_current_units
        or not suggested_signal
        or current_score < min_current_score
        or suggested_score >= high_suggested_score
        or len(suggested_signal) >= len(reference_signal) * max_suggested_reference_ratio
    ):
        return {"accepted": True, "reason": "not-long-reference-fragment"}
    overlap = longest_common_substring_len(current_signal, suggested_signal)
    min_pair_units = min(len(current_signal), len(suggested_signal))
    if min_pair_units and overlap <= min_pair_units * min_overlap_ratio:
        return {
            "accepted": False,
            "reason": "ass-long-reference-fragment-replacement",
            "ass_text": ass_text,
            "current_score": round(current_score, 6),
            "suggested_score": round(suggested_score, 6),
            "reference_units": len(reference_signal),
            "current_units": len(current_signal),
            "suggested_units": len(suggested_signal),
            "overlap": overlap,
        }
    return {"accepted": True, "reason": "fragment-overlap-ok", "overlap": overlap}


def original_content_deletion_guard(
    *,
    current_original: str,
    suggested_original: str,
    ass_guard: dict[str, Any],
    min_current_units: int = 4,
    min_dropped_units: int = 3,
    glossary_terms: AbstractSet[str] | None = None,
    confidence: float | None = None,
    secondary_asr_alt: str = "",
) -> dict[str, Any]:
    if not suggested_original or suggested_original == current_original:
        return {"accepted": True, "reason": "no-original-change"}
    if str(ass_guard.get("reason", "")) not in {"no-ass-reference", "no-original-change"}:
        return {"accepted": True, "reason": "ass-reference-accepted"}

    corroborated, corroborated_reason = is_dual_asr_corroborated_fix(
        current_original,
        suggested_original,
        secondary_asr_alt,
        confidence=confidence,
    )
    if corroborated:
        return {"accepted": True, "reason": corroborated_reason}

    if post_proofread_content_regressed(current_original, suggested_original):
        return {
            "accepted": False,
            "reason": "original-content-dropped-without-ass-reference",
            "current_signal": japanese_signal(current_original),
            "suggested_signal": japanese_signal(suggested_original),
        }
    current_signal = japanese_signal(current_original)
    suggested_signal = japanese_signal(suggested_original)
    if len(current_signal) < min_current_units or not suggested_signal:
        return {"accepted": True, "reason": "short-original"}
    if current_signal in suggested_signal:
        return {"accepted": True, "reason": "content-preserved"}
    prefix, suffix = _common_affix_lens(current_signal, suggested_signal)
    overlap = max(longest_common_substring_len(current_signal, suggested_signal), prefix + suffix)
    dropped_units = len(current_signal) - overlap
    if dropped_units >= min_dropped_units:
        grounded, grounded_reason = is_grounded_no_ass_original_fix(
            current_original,
            suggested_original,
            glossary_terms,
            confidence=confidence,
            secondary_asr_alt=secondary_asr_alt,
        )
        if grounded:
            return {"accepted": True, "reason": grounded_reason, "overlap": overlap}
        return {
            "accepted": False,
            "reason": "original-content-dropped-without-ass-reference",
            "current_signal": current_signal,
            "suggested_signal": suggested_signal,
            "overlap": overlap,
        }
    return {"accepted": True, "reason": "minor-original-edit", "overlap": overlap}


def _is_inplace_phonetic_edit(current: str, suggested: str) -> bool:
    if not current or not suggested or len(suggested) > len(current) + 1:
        return False
    prefix, suffix = _common_affix_lens(current, suggested)
    rem = current[prefix : len(current) - suffix]
    ins = suggested[prefix : len(suggested) - suffix]
    if len(rem) > 3 or len(ins) > 3:
        return False
    if not rem and not (len(ins) == 1 and prefix > 0 and suffix > 0):
        return False
    cur_k = kana_reading_signal(current)
    sug_k = kana_reading_signal(suggested)
    if not cur_k or not sug_k:
        return False
    return _levenshtein_distance(cur_k, sug_k) <= 2 and SequenceMatcher(None, cur_k, sug_k).ratio() >= 0.70


def original_neighbor_duplication_guard(
    *,
    current_original: str,
    suggested_original: str,
    previous_original: str = "",
    next_original: str = "",
    min_units: int = 2,
) -> dict[str, Any]:
    current = normalize_japanese(current_original)
    suggested = normalize_japanese(suggested_original)
    if not suggested or suggested == current:
        return {"accepted": True, "reason": "no-original-change"}
    inplace_phonetic = _is_inplace_phonetic_edit(current, suggested)
    following = normalize_japanese(next_original)
    for size in range(min(len(suggested), len(following)), min_units - 1, -1):
        piece = suggested[-size:]
        if _continues_word(piece[-1], following[size:size + 1]):
            continue
        if following.startswith(piece) and not current.endswith(piece):
            if inplace_phonetic:
                break
            return {
                "accepted": False,
                "reason": "original-appends-next-subtitle-head",
                "duplicated_text": piece,
                "neighbor_original": next_original,
            }
    preceding = normalize_japanese(previous_original)
    for size in range(min(len(suggested), len(preceding)), min_units - 1, -1):
        piece = suggested[:size]
        if _continues_word(piece[0], preceding[-size - 1:-size] if len(preceding) > size else ""):
            continue
        if preceding.endswith(piece) and not current.startswith(piece):
            remainder = suggested[size:]
            if inplace_phonetic or (len(suggested) <= len(current) + 1 and len(remainder) >= 4 and current.endswith(remainder)):
                break
            return {
                "accepted": False,
                "reason": "original-prepends-previous-subtitle-tail",
                "duplicated_text": piece,
                "neighbor_original": previous_original,
            }
    return {"accepted": True, "reason": "no-neighbor-duplication"}


def _word_script(char: str) -> str:
    if not char:
        return ""
    code = ord(char)
    if 0x30A0 <= code <= 0x30FF or 0xFF66 <= code <= 0xFF9D:
        return "katakana"
    if char.isascii() and char.isalnum():
        return "latin"
    return ""


def _continues_word(edge: str, neighbor_char: str) -> bool:
    script = _word_script(edge)
    return bool(script) and _word_script(neighbor_char) == script


_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
_KANJI_DIGIT_VALUES = {
    "〇": 0,
    "零": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_KANJI_UNIT_VALUES = {"十": 10, "百": 100, "千": 1000}
_KANJI_WITH_COUNTER_RE = re.compile(
    r"([〇零一二三四五六七八九十百千]+)(?=(?:月|日|年|時|分|秒|回|人|つ|個|枚|本|曲|期|話|番|歳|才|円|万|億|週|度|倍|%|％))"
)


def _kanji_number_to_int_str(raw: str) -> str:
    if not raw:
        return ""
    if not any(ch in _KANJI_UNIT_VALUES for ch in raw):
        value = 0
        for ch in raw:
            value = value * 10 + _KANJI_DIGIT_VALUES[ch]
        return str(value)
    total = 0
    current = 0
    for ch in raw:
        if ch in _KANJI_DIGIT_VALUES:
            current = _KANJI_DIGIT_VALUES[ch]
        else:
            unit = _KANJI_UNIT_VALUES[ch]
            total += (current if current else 1) * unit
            current = 0
    return str(total + current)


def _extract_comparable_numbers(text: str) -> list[str]:
    normalized = str(text or "").translate(_FULLWIDTH_DIGITS)
    normalized = _KANJI_WITH_COUNTER_RE.sub(lambda m: _kanji_number_to_int_str(m.group(1)), normalized)
    numbers: list[str] = []
    for match in re.findall(r"\d+(?:\.\d+)?", normalized):
        if "." in match:
            whole, frac = match.split(".", 1)
            numbers.append(f"{int(whole)}.{frac}")
        else:
            numbers.append(str(int(match)))
    return numbers


_SINGLE_DIGIT_TO_KANJI = {
    "1": "一",
    "2": "二",
    "3": "三",
    "4": "四",
    "5": "五",
    "6": "六",
    "7": "七",
    "8": "八",
    "9": "九",
}


def original_numeric_rewrite_guard(
    *,
    current_original: str,
    suggested_original: str,
    ass_guard: dict[str, Any],
    secondary_asr_alt: str = "",
    confidence: float | None = None,
) -> dict[str, Any]:
    """Block ungrounded numeric/date rewrites when no human ASS reference supports them."""
    if not suggested_original or suggested_original == current_original:
        return {"accepted": True, "reason": "no-original-change"}
    if str(ass_guard.get("reason", "")) not in {"no-ass-reference", "no-original-change"}:
        return {"accepted": True, "reason": "ass-reference-accepted"}
    current_nums = _extract_comparable_numbers(current_original)
    suggested_nums = _extract_comparable_numbers(suggested_original)
    if (current_nums or suggested_nums) and current_nums != suggested_nums:
        corroborated, _ = is_dual_asr_corroborated_fix(
            current_original,
            suggested_original,
            secondary_asr_alt,
            confidence=confidence,
        )
        if corroborated:
            return {"accepted": True, "reason": "dual-asr-corroborated-numeric-fix"}
        cur_counter = Counter(current_nums)
        sug_counter = Counter(suggested_nums)
        extra_suggested = sug_counter - cur_counter
        dropped = cur_counter - sug_counter
        if confidence is not None and float(confidence) >= 0.90 and secondary_asr_alt:
            alt_counter = Counter(_extract_comparable_numbers(secondary_asr_alt))
            if extra_suggested and all(alt_counter.get(num, 0) >= cnt for num, cnt in extra_suggested.items()):
                return {"accepted": True, "reason": "dual-asr-corroborated-numeric-fix"}
        if (
            not extra_suggested
            and dropped
            and all(digit in _SINGLE_DIGIT_TO_KANJI for digit in dropped)
            and all(
                suggested_original.count(_SINGLE_DIGIT_TO_KANJI[digit])
                - current_original.count(_SINGLE_DIGIT_TO_KANJI[digit])
                >= count
                for digit, count in dropped.items()
            )
        ):
            return {"accepted": True, "reason": "numeric-digit-preserved-as-kanji"}
        return {
            "accepted": False,
            "reason": "original-numeric-value-changed-without-ass-reference",
            "current_numbers": current_nums,
            "suggested_numbers": suggested_nums,
        }
    return {"accepted": True, "reason": "numeric-values-unchanged"}


def original_high_risk_replacement_guard(
    *,
    current_original: str,
    suggested_original: str,
    ass_guard: dict[str, Any],
    max_short_units: int = 3,
    min_expanded_units: int = 12,
    secondary_asr_alt: str = "",
    confidence: float | None = None,
) -> dict[str, Any]:
    if not suggested_original or suggested_original == current_original:
        return {"accepted": True, "reason": "no-original-change"}
    if str(ass_guard.get("reason", "")) not in {"no-ass-reference", "no-original-change"}:
        return {"accepted": True, "reason": "ass-reference-accepted"}
    corroborated, corroborated_reason = is_dual_asr_corroborated_fix(
        current_original,
        suggested_original,
        secondary_asr_alt,
        confidence=confidence,
    )
    if corroborated:
        return {"accepted": True, "reason": corroborated_reason}
    current_signal = japanese_signal(current_original)
    suggested_signal = japanese_signal(suggested_original)
    if not current_signal or not suggested_signal:
        return {"accepted": True, "reason": "empty-signal"}
    if is_protected_short_response_signal(current_signal) and current_signal != suggested_signal:
        return {
            "accepted": False,
            "reason": "protected-short-response-replaced-without-ass-reference",
            "current_signal": current_signal,
            "suggested_signal": suggested_signal,
            "current_units": len(current_signal),
            "suggested_units": len(suggested_signal),
        }
    if len(current_signal) <= max_short_units and len(suggested_signal) >= min_expanded_units:
        return {
            "accepted": False,
            "reason": "short-response-expanded-without-ass-reference",
            "current_signal": current_signal,
            "suggested_signal": suggested_signal,
            "current_units": len(current_signal),
            "suggested_units": len(suggested_signal),
        }
    return {
        "accepted": True,
        "reason": "not-high-risk-original-replacement",
        "current_units": len(current_signal),
        "suggested_units": len(suggested_signal),
    }


def is_protected_short_response_signal(signal: str) -> bool:
    return signal in {
        "\u306f\u3044",
        "\u3048",
        "\u3046\u3093",
        "\u3046\u3046\u3093",
        "\u3044\u3044\u3048",
        "\u99c4\u76ee",
        "\u3060\u3081",
        "\u30c0\u30e1",
        "\u306f\u3042",
        "\u304a",
        "\u304a\u304a",
    }


def original_no_ass_substantial_rewrite_guard(
    *,
    current_original: str,
    suggested_original: str,
    ass_guard: dict[str, Any],
    glossary_terms: AbstractSet[str] | None = None,
    confidence: float | None = None,
    secondary_asr_alt: str = "",
) -> dict[str, Any]:
    if not suggested_original or suggested_original == current_original:
        return {"accepted": True, "reason": "no-original-change"}
    if str(ass_guard.get("reason", "")) != "no-ass-reference":
        return {"accepted": True, "reason": "ass-reference-accepted"}
    current_signal = japanese_signal(current_original)
    suggested_signal = japanese_signal(suggested_original)
    if not current_signal or not suggested_signal:
        return {"accepted": True, "reason": "empty-signal"}
    if current_signal == suggested_signal:
        return {"accepted": True, "reason": "same-original-signal"}
    prefix, suffix = _common_affix_lens(current_signal, suggested_signal)
    overlap = max(longest_common_substring_len(current_signal, suggested_signal), prefix + suffix)
    grounded, grounded_reason = is_grounded_no_ass_original_fix(
        current_original,
        suggested_original,
        glossary_terms,
        confidence=confidence,
        secondary_asr_alt=secondary_asr_alt,
    )
    if grounded:
        return {"accepted": True, "reason": grounded_reason, "overlap": overlap}
    return {
        "accepted": False,
        "reason": "no-ass-reference-original-change",
        "current_signal": current_signal,
        "suggested_signal": suggested_signal,
        "current_units": len(current_signal),
        "suggested_units": len(suggested_signal),
        "overlap": overlap,
    }


def translation_shortening_guard(
    *,
    current_translation: str,
    suggested_translation: str,
    min_current_units: int = 8,
    max_ratio: float = 0.34,
) -> dict[str, Any]:
    if not suggested_translation or suggested_translation == current_translation:
        return {"accepted": True, "reason": "no-translation-change"}
    current_units = cjk_signal_len(current_translation)
    suggested_units = cjk_signal_len(suggested_translation)
    if current_units < min_current_units or suggested_units == 0:
        return {"accepted": True, "reason": "short-translation"}
    if suggested_units < current_units * max_ratio:
        return {
            "accepted": False,
            "reason": "translation-abnormally-shortened",
            "current_units": current_units,
            "suggested_units": suggested_units,
        }
    return {"accepted": True, "reason": "translation-length-ok"}


_TRANSLATION_KANA_RE = re.compile(r"[\u3040-\u30ff]")


def translation_kana_introduction_guard(
    *,
    current_translation: str,
    suggested_translation: str,
) -> dict[str, Any]:
    if not suggested_translation or suggested_translation == current_translation:
        return {"accepted": True, "reason": "no-translation-change"}
    if _TRANSLATION_KANA_RE.search(suggested_translation) and not _TRANSLATION_KANA_RE.search(
        current_translation
    ):
        return {"accepted": False, "reason": "translation-introduces-japanese-kana"}
    return {"accepted": True, "reason": "translation-script-ok"}


