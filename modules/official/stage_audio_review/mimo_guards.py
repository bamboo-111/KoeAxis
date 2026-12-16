"""Acceptance and safety guards for official MiMo audio proofread suggestions."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence, Set as AbstractSet
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Callable

from modules.official.common.text_utils import semi_global_edit_distance, to_kana_reading
from modules.official.quality.content_quality import normalize_japanese
from modules.official.quality.final_quality_postproofread import post_proofread_content_regressed
from modules.official.stage_audio_review.mimo_candidates import coerce_bool, coerce_confidence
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


def _common_affix_lens(left: str, right: str) -> tuple[int, int]:
    limit = min(len(left), len(right))
    prefix = 0
    while prefix < limit and left[prefix] == right[prefix]:
        prefix += 1
    suffix = 0
    while suffix < limit - prefix and left[len(left) - 1 - suffix] == right[len(right) - 1 - suffix]:
        suffix += 1
    return prefix, suffix


def is_dual_asr_corroborated_fix(
    current_original: str,
    suggested_original: str,
    secondary_asr_alt: str,
    *,
    confidence: float | None = None,
) -> tuple[bool, str]:
    """Allow substantial ASR rewrites when multimodal audio output is corroborated by secondary ASR."""
    if confidence is None or float(confidence) < 0.88:
        return False, ""
    alt = str(secondary_asr_alt or "").strip()
    if not alt:
        return False, ""
    cur_k = to_kana_reading(current_original)
    sug_k = to_kana_reading(suggested_original)
    alt_k = to_kana_reading(alt)
    if len(sug_k) < 3 or len(alt_k) < 3 or cur_k == sug_k:
        return False, ""
    if len(sug_k) < max(3, int(len(alt_k) * 0.45)):
        return False, ""
    d_sug = semi_global_edit_distance(sug_k, alt_k)
    d_cur = semi_global_edit_distance(cur_k, alt_k) if cur_k else len(alt_k)
    sim_sug = SequenceMatcher(None, sug_k, alt_k).ratio()
    sim_cur = SequenceMatcher(None, cur_k, alt_k).ratio() if cur_k else 0.0
    corroborated = (d_sug / len(sug_k) <= 0.25) or (sim_sug >= 0.72)
    closer_than_primary = (d_sug + 2 <= d_cur) or (sim_sug >= sim_cur + 0.15)
    if corroborated and closer_than_primary:
        return True, "dual-asr-corroborated-fix"
    return False, ""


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


def _alnum_jp_signal(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    return "".join(
        char.lower() if (char.isascii() and char.isalnum()) else char
        for char in normalized
        if 0x3040 <= ord(char) <= 0x30FF
        or 0x3400 <= ord(char) <= 0x9FFF
        or 0xFF66 <= ord(char) <= 0xFF9D
        or (char.isascii() and char.isalnum())
    )


def japanese_signal(text: str) -> str:
    return "".join(
        char
        for char in str(text or "")
        if 0x3040 <= ord(char) <= 0x30FF
        or 0x3400 <= ord(char) <= 0x9FFF
        or 0xFF66 <= ord(char) <= 0xFF9D
    )


def cjk_signal_len(text: str) -> int:
    return sum(1 for char in str(text or "") if 0x3400 <= ord(char) <= 0x9FFF)


def longest_common_substring_len(left: str, right: str) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    best = 0
    for left_char in left:
        current = [0]
        for index, right_char in enumerate(right, start=1):
            value = previous[index - 1] + 1 if left_char == right_char else 0
            current.append(value)
            if value > best:
                best = value
        previous = current
    return best


def extract_guard_ass_text(item: dict[str, Any]) -> str:
    reasons = [
        str(item.get("suspect_reason", "") or ""),
        str(item.get("reason", "") or ""),
    ]
    matches: list[str] = []
    for reason in reasons:
        matches.extend(re.findall(r"ass_text=([^;]+)", reason))
    return matches[-1].strip() if matches else ""


def contains_japanese(text: str) -> bool:
    return any(
        0x3040 <= ord(char) <= 0x30FF
        or 0x3400 <= ord(char) <= 0x9FFF
        or 0xFF66 <= ord(char) <= 0xFF9D
        for char in str(text or "")
    )


def contains_cjk(text: str) -> bool:
    return any(0x3400 <= ord(char) <= 0x9FFF for char in str(text or ""))


_PAREN_NOTE_RE = re.compile(r"[（(][^）)]*[）)]")


@lru_cache(maxsize=1)
def _kana_tagger() -> Any | None:
    try:
        import fugashi  # type: ignore

        return fugashi.Tagger()
    except Exception:
        return None


def _to_katakana(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    return "".join(
        chr(ord(char) + 0x60) if 0x3041 <= ord(char) <= 0x3096 else char
        for char in normalized
    )


def kana_reading_signal(text: str) -> str:
    """Convert Japanese text into a normalized katakana reading stream for phonetic equivalence checks."""
    js = japanese_signal(unicodedata.normalize("NFKC", str(text or "")))
    if not js:
        return ""
    tagger = _kana_tagger()
    if tagger is None:
        return _to_katakana(js)
    parts: list[str] = []
    for word in tagger(js):
        feature = getattr(word, "feature", None)
        kana = getattr(feature, "kana", None) or getattr(feature, "pron", None) if feature is not None else None
        parts.append(_to_katakana(kana if kana and kana != "*" else word.surface))
    return "".join(parts)


def extract_glossary_term_signals(glossary: Sequence[Mapping[str, Any]] | None) -> set[str]:
    """Extract normalized Japanese and ASCII-branded term signals from glossary entries and member names."""
    terms: set[str] = set()
    for entry in glossary or ():
        src = str(entry.get("source") or "").strip()
        cleaned_src = _PAREN_NOTE_RE.sub("", src)
        src_sig = japanese_signal(cleaned_src)
        if 2 <= len(src_sig) <= 20 and "xxx" not in src_sig.casefold():
            terms.add(src_sig)
            if src_sig.endswith("さま") and len(src_sig) >= 5:
                terms.add(src_sig[:-2])
        alnum_sig = _alnum_jp_signal(cleaned_src)
        if (
            3 <= len(alnum_sig) <= 24
            and "xxx" not in alnum_sig
            and sum(c.isascii() and c.isalpha() for c in alnum_sig) >= 3
        ):
            terms.add(alnum_sig)
        group = str(entry.get("group") or "")
        if "名" in group:
            tgt = str(entry.get("target") or "").strip()
            tgt_sig = japanese_signal(_PAREN_NOTE_RE.sub("", tgt))
            if 2 <= len(tgt_sig) <= 12:
                terms.add(tgt_sig)
    return terms


_DELETABLE_ELONGATION_KANA = frozenset({"ン", "ー", "ウ", "ッ"})


def _levenshtein_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    prev = list(range(len(right) + 1))
    for i, lc in enumerate(left, start=1):
        curr = [i]
        for j, rc in enumerate(right, start=1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (0 if lc == rc else 1)))
        prev = curr
    return prev[-1]


def _matches_glossary_diff(
    cur_sig: str,
    sug_sig: str,
    terms: AbstractSet[str],
    all_glossary_terms: AbstractSet[str],
    *,
    max_residual_units: int,
) -> bool:
    if not terms or not cur_sig or not sug_sig:
        return False
    prefix = 0
    limit = min(len(cur_sig), len(sug_sig))
    while prefix < limit and cur_sig[prefix] == sug_sig[prefix]:
        prefix += 1
    suffix = 0
    while suffix < limit - prefix and cur_sig[len(cur_sig) - 1 - suffix] == sug_sig[len(sug_sig) - 1 - suffix]:
        suffix += 1
    removed = cur_sig[prefix : len(cur_sig) - suffix]
    edit_end = len(sug_sig) - suffix
    inserted = sug_sig[prefix:edit_end]
    if not removed or not inserted:
        return False
    ratio = len(inserted) / len(removed)
    if not (0.4 <= ratio <= 2.5) or removed in all_glossary_terms:
        return False
    for term in terms:
        if len(term) < 2 or term in cur_sig:
            continue
        residual_budget = max(max_residual_units, min(4, len(term) // 2 + 1)) if len(term) >= 5 else max_residual_units
        start = sug_sig.find(term)
        while start != -1:
            end = start + len(term)
            if start < edit_end and end > prefix:
                span = max(edit_end, end) - min(prefix, start)
                if span - len(term) <= residual_budget and len(removed) <= len(term) + residual_budget + 1:
                    return True
            start = sug_sig.find(term, start + 1)
    return False


def _is_pure_cjk_kanji(text: str) -> bool:
    return bool(text) and all(0x3400 <= ord(ch) <= 0x9FFF for ch in text)


def _is_pure_katakana(text: str) -> bool:
    return bool(text) and all(0x30A0 <= ord(ch) <= 0x30FF or 0xFF66 <= ord(ch) <= 0xFF9D for ch in text)


def _is_pure_hiragana(text: str) -> bool:
    return bool(text) and all(0x3040 <= ord(ch) <= 0x309F for ch in text)


_CLAUSE_SPLIT_RE = re.compile(r"[、，,]+")


_SENTENCE_END_PUNCT = frozenset("。！？!?")


def _is_single_clause_high_conf_local_fix(
    current_original: str,
    suggested_original: str,
    confidence: float | None,
) -> bool:
    if confidence is None or float(confidence) < 0.92:
        return False
    if post_proofread_content_regressed(current_original, suggested_original):
        return False
    cur = japanese_signal(current_original)
    sug = japanese_signal(suggested_original)
    if cur and sug and len(cur) > len(sug) and cur.endswith(sug):
        lead = cur[: len(cur) - len(sug)]
        if 4 <= len(lead) <= 10 and sug.startswith(lead) and len(sug) >= len(lead) + 4:
            return True
    raw_pre, raw_suf = _common_affix_lens(current_original, suggested_original)
    raw_rem = current_original[raw_pre : len(current_original) - raw_suf]
    raw_ins = suggested_original[raw_pre : len(suggested_original) - raw_suf]
    if any(p in raw_rem for p in _SENTENCE_END_PUNCT) and not any(p in raw_ins for p in _SENTENCE_END_PUNCT):
        return False
    if any(c.isascii() and c.isalpha() for c in current_original + suggested_original):
        cur_a = _alnum_jp_signal(current_original)
        sug_a = _alnum_jp_signal(suggested_original)
        if cur_a and sug_a and 0.70 <= len(sug_a) / len(cur_a) <= 1.40:
            pre_a, suf_a = _common_affix_lens(cur_a, sug_a)
            rem_a = cur_a[pre_a : len(cur_a) - suf_a]
            ins_a = sug_a[pre_a : len(sug_a) - suf_a]
            if (
                rem_a
                and ins_a
                and len(rem_a) <= max(6, len(cur_a) // 2 + 1)
                and 0.45 <= len(ins_a) / len(rem_a) <= 2.2
                and any(c.isascii() and c.isalpha() for c in ins_a)
                and (abs(len(rem_a) - len(ins_a)) <= 2 or SequenceMatcher(None, rem_a, ins_a).ratio() >= 0.50)
            ):
                return True
    if not cur or not sug:
        return False
    if not (0.70 <= len(sug) / len(cur) <= 1.40):
        return False
    prefix, suffix = _common_affix_lens(cur, sug)
    removed = cur[prefix : len(cur) - suffix]
    inserted = sug[prefix : len(sug) - suffix]
    if (
        removed
        and not inserted
        and float(confidence) >= 0.95
        and len(cur) >= 12
        and prefix >= 4
        and suffix >= 4
        and 1 <= len(removed) <= 4
        and any(ch in "っッ" for ch in removed)
        and any(0x30A0 <= ord(ch) <= 0x30FF for ch in removed)
        and any(0x3040 <= ord(ch) <= 0x309F for ch in removed)
    ):
        return True
    if not removed or not inserted:
        return False
    rem_k = kana_reading_signal(removed)
    ins_k = kana_reading_signal(inserted)
    if any(0x3400 <= ord(ch) <= 0x9FFF for ch in rem_k + ins_k):
        full_cur_k = kana_reading_signal(cur)
        full_sug_k = kana_reading_signal(sug)
        k_pre, k_suf = _common_affix_lens(full_cur_k, full_sug_k)
        rem_k = full_cur_k[k_pre : len(full_cur_k) - k_suf] or rem_k
        ins_k = full_sug_k[k_pre : len(full_sug_k) - k_suf] or ins_k
    ratio_raw_ok = 0.45 <= len(inserted) / len(removed) <= 2.2
    ratio_kana_ok = bool(rem_k and ins_k and 0.45 <= len(ins_k) / len(rem_k) <= 2.2)
    if (
        len(removed) > max(6, len(cur) // 2 + 1)
        or len(inserted) > max(6, len(sug) // 2 + 1)
        or not (ratio_raw_ok or ratio_kana_ok)
    ):
        return False
    k_sim = SequenceMatcher(None, rem_k, ins_k).ratio() if (rem_k and ins_k) else 0.0
    if _is_pure_katakana(removed) and len(removed) >= 3 and _is_pure_hiragana(inserted) and k_sim < 0.70:
        return False
    if _is_pure_cjk_kanji(removed) and _is_pure_cjk_kanji(inserted) and min(len(removed), len(inserted)) >= 2:
        return k_sim >= 0.50
    return k_sim >= 0.25 or abs(len(rem_k) - len(ins_k)) <= 2


def _is_multi_span_local_phonetic_fix(
    current_original: str,
    suggested_original: str,
    confidence: float | None,
) -> bool:
    if confidence is None or float(confidence) < 0.92:
        return False
    if post_proofread_content_regressed(current_original, suggested_original):
        return False
    cur = japanese_signal(current_original)
    sug = japanese_signal(suggested_original)
    if not cur or not sug or not (0.75 <= len(sug) / len(cur) <= 1.35):
        return False
    cur_end_punct = sum(ch in _SENTENCE_END_PUNCT for ch in current_original)
    sug_end_punct = sum(ch in _SENTENCE_END_PUNCT for ch in suggested_original)
    if sug_end_punct < cur_end_punct:
        return False
    opcodes = SequenceMatcher(None, cur, sug, autojunk=False).get_opcodes()
    non_equal = [op for op in opcodes if op[0] != "equal"]
    matched_chars = sum(i2 - i1 for tag, i1, i2, _, _ in opcodes if tag == "equal")
    if len(non_equal) < 2 or matched_chars < 0.50 * len(cur):
        return False
    for tag, i1, i2, j1, j2 in non_equal:
        del_len = i2 - i1
        ins_len = j2 - j1
        if del_len > 3 or ins_len > 3:
            return False
        if not (tag == "replace" or (tag == "insert" and ins_len <= 2) or (tag == "delete" and del_len <= 1)):
            return False
        r_seg = cur[i1:i2]
        i_seg = sug[j1:j2]
        if _is_pure_cjk_kanji(r_seg) and _is_pure_cjk_kanji(i_seg) and min(len(r_seg), len(i_seg)) >= 2:
            if SequenceMatcher(None, kana_reading_signal(r_seg), kana_reading_signal(i_seg)).ratio() < 0.50:
                return False
        if _is_pure_katakana(r_seg) and len(r_seg) >= 3 and _is_pure_hiragana(i_seg):
            if SequenceMatcher(None, kana_reading_signal(r_seg), kana_reading_signal(i_seg)).ratio() < 0.70:
                return False
    cur_k = kana_reading_signal(cur)
    sug_k = kana_reading_signal(sug)
    return bool(cur_k and sug_k and SequenceMatcher(None, cur_k, sug_k).ratio() >= 0.72)


def _is_high_confidence_local_audio_fix(
    current_original: str,
    suggested_original: str,
    confidence: float | None,
) -> bool:
    """Allow high-confidence (>=0.92) local audio replacements without deleting sentences or hallucinating kanji."""
    if _is_single_clause_high_conf_local_fix(current_original, suggested_original, confidence):
        return True
    cur_clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(current_original) if part.strip()]
    sug_clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(suggested_original) if part.strip()]
    if len(cur_clauses) >= 2 and len(cur_clauses) == len(sug_clauses):
        changed_pairs = [(c, s) for c, s in zip(cur_clauses, sug_clauses, strict=True) if c != s]
        if changed_pairs and all(_is_single_clause_high_conf_local_fix(c, s, confidence) for c, s in changed_pairs):
            return True
    return _is_multi_span_local_phonetic_fix(current_original, suggested_original, confidence)


def _supported_prefix_and_term(
    current: str, suggested: str, secondary: str, terms: AbstractSet[str],
) -> bool:
    """The secondary transcript may end before the last term. Verify each edit independently."""
    added = len(suggested) - len(current)
    if not 1 <= added <= 6 or len(current) < 8:
        return False
    body = suggested[added:]
    prefix, suffix = _common_affix_lens(current, body)
    if prefix < 6 or prefix + suffix != len(current) - 1:
        return False
    if not secondary.startswith(suggested[:added + 6]) or current.startswith(suggested[:added]):
        return False
    if not _is_pure_cjk_kanji(current[prefix] + body[prefix]):
        return False
    for term in terms:
        if not 2 <= len(term) <= 6 or term in current:
            continue
        start = body.find(term, max(0, prefix - len(term) + 1))
        if not 0 <= start <= prefix:
            continue
        heard = current[start:start + len(term)]
        # A prolonged vowel in the other transcript is not evidence of the missing tail.
        if secondary.replace("ー", "") != suggested[:added + start].replace("ー", ""):
            continue
        a, b = to_kana_reading(heard), to_kana_reading(term)
        if len(a) == len(b) >= 2 and re.fullmatch(r"[ぁ-ゖ]+", a + b) and _levenshtein_distance(a, b) <= 1:
            return True
    return False


def is_grounded_no_ass_original_fix(
    current_original: str,
    suggested_original: str,
    glossary_terms: AbstractSet[str] | None = None,
    *,
    max_residual_units: int = 2,
    confidence: float | None = None,
    secondary_asr_alt: str = "",
) -> tuple[bool, str]:
    """Allow no-ASS original edits when phonetically identical/adjacent, reduplicated, glossary-anchored, dual-ASR corroborated, or high-conf local audio fixes."""
    corroborated, corroborated_reason = is_dual_asr_corroborated_fix(
        current_original,
        suggested_original,
        secondary_asr_alt,
        confidence=confidence,
    )
    if corroborated:
        return True, corroborated_reason
    cur = japanese_signal(current_original)
    sug = japanese_signal(suggested_original)
    if not cur or not sug:
        return False, ""
    if (glossary_terms and secondary_asr_alt and confidence is not None and confidence >= 0.95
            and re.findall(r"[a-zA-Z0-9]+", current_original) == re.findall(r"[a-zA-Z0-9]+", suggested_original)
            and _supported_prefix_and_term(cur, sug, japanese_signal(secondary_asr_alt), glossary_terms)):
        return True, "secondary-prefix-and-local-glossary-fix"
    cur_kana = kana_reading_signal(current_original)
    sug_kana = kana_reading_signal(suggested_original)
    if cur_kana and cur_kana == sug_kana:
        return True, "kana-reading-equivalent"

    prefix = 0
    limit = min(len(cur), len(sug))
    while prefix < limit and cur[prefix] == sug[prefix]:
        prefix += 1
    suffix = 0
    while suffix < limit - prefix and cur[len(cur) - 1 - suffix] == sug[len(sug) - 1 - suffix]:
        suffix += 1
    removed = cur[prefix : len(cur) - suffix]
    edit_end = len(sug) - suffix
    inserted = sug[prefix:edit_end]

    if removed == "" and 1 <= len(inserted) <= 4 and (
        cur[prefix:].startswith(inserted) or cur[:prefix].endswith(inserted)
    ):
        return True, "reduplication-completed"

    if len(cur_kana) >= 3 and len(sug_kana) >= 3:
        kana_dist = _levenshtein_distance(cur_kana, sug_kana)
        if kana_dist == 1:
            if len(sug_kana) >= len(cur_kana):
                return True, "single-kana-phonetic-fix"
            if len(sug_kana) == len(cur_kana) - 1:
                for del_idx in range(len(cur_kana)):
                    if cur_kana[:del_idx] + cur_kana[del_idx + 1 :] == sug_kana:
                        if del_idx < len(cur_kana) - 1 and cur_kana[del_idx] in _DELETABLE_ELONGATION_KANA:
                            return True, "single-kana-phonetic-fix"
                        break
        if (
            1 <= len(removed) <= 3
            and len(inserted) == len(removed)
            and len(cur) >= (6 if len(removed) == 3 else 3)
            and len(cur_kana) == len(sug_kana) >= (6 if len(removed) == 3 else 4)
            and kana_dist <= 2
            and not (len(removed) == 3 and _is_pure_cjk_kanji(removed) and _is_pure_cjk_kanji(inserted))
        ):
            return True, "single-char-local-phonetic-fix"

    if not glossary_terms:
        if _is_high_confidence_local_audio_fix(current_original, suggested_original, confidence):
            return True, "high-conf-local-audio-fix"
        return False, ""
    jp_terms = {t for t in glossary_terms if not any(c.isascii() and c.isalpha() for c in t)}
    if _matches_glossary_diff(cur, sug, jp_terms, glossary_terms, max_residual_units=max_residual_units):
        return True, "glossary-term-grounded"
    alnum_terms = {t for t in glossary_terms if any(c.isascii() and c.isalpha() for c in t)}
    if alnum_terms and _matches_glossary_diff(
        _alnum_jp_signal(current_original),
        _alnum_jp_signal(suggested_original),
        alnum_terms,
        glossary_terms,
        max_residual_units=max_residual_units,
    ):
        return True, "glossary-term-grounded"
    if _is_high_confidence_local_audio_fix(current_original, suggested_original, confidence):
        return True, "high-conf-local-audio-fix"
    return False, ""
