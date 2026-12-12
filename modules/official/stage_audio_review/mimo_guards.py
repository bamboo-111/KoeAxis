"""Acceptance and safety guards for official MiMo audio proofread suggestions."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence, Set as AbstractSet
from functools import lru_cache
from typing import Any, Callable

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


def original_content_deletion_guard(
    *,
    current_original: str,
    suggested_original: str,
    ass_guard: dict[str, Any],
    min_current_units: int = 4,
    min_dropped_units: int = 3,
    glossary_terms: AbstractSet[str] | None = None,
) -> dict[str, Any]:
    if not suggested_original or suggested_original == current_original:
        return {"accepted": True, "reason": "no-original-change"}
    if str(ass_guard.get("reason", "")) not in {"no-ass-reference", "no-original-change"}:
        return {"accepted": True, "reason": "ass-reference-accepted"}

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
    overlap = longest_common_substring_len(current_signal, suggested_signal)
    dropped_units = len(current_signal) - overlap
    if dropped_units >= min_dropped_units:
        grounded, grounded_reason = is_grounded_no_ass_original_fix(
            current_original,
            suggested_original,
            glossary_terms,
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
    following = normalize_japanese(next_original)
    for size in range(min(len(suggested), len(following)), min_units - 1, -1):
        piece = suggested[-size:]
        if _continues_word(piece[-1], following[size:size + 1]):
            continue
        if following.startswith(piece) and not current.endswith(piece):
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


def original_numeric_rewrite_guard(
    *,
    current_original: str,
    suggested_original: str,
    ass_guard: dict[str, Any],
) -> dict[str, Any]:
    """Block ungrounded numeric/date rewrites when no human ASS reference supports them."""
    if not suggested_original or suggested_original == current_original:
        return {"accepted": True, "reason": "no-original-change"}
    if str(ass_guard.get("reason", "")) not in {"no-ass-reference", "no-original-change"}:
        return {"accepted": True, "reason": "ass-reference-accepted"}
    current_nums = _extract_comparable_numbers(current_original)
    suggested_nums = _extract_comparable_numbers(suggested_original)
    if (current_nums or suggested_nums) and current_nums != suggested_nums:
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
) -> dict[str, Any]:
    if not suggested_original or suggested_original == current_original:
        return {"accepted": True, "reason": "no-original-change"}
    if str(ass_guard.get("reason", "")) not in {"no-ass-reference", "no-original-change"}:
        return {"accepted": True, "reason": "ass-reference-accepted"}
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
    overlap = longest_common_substring_len(current_signal, suggested_signal)
    grounded, grounded_reason = is_grounded_no_ass_original_fix(
        current_original,
        suggested_original,
        glossary_terms,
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
    """Extract normalized Japanese term signals from glossary entries and member-name targets."""
    terms: set[str] = set()
    for entry in glossary or ():
        src = str(entry.get("source") or "").strip()
        src_sig = japanese_signal(_PAREN_NOTE_RE.sub("", src))
        if 2 <= len(src_sig) <= 20 and "xxx" not in src_sig.casefold():
            terms.add(src_sig)
            if src_sig.endswith("さま") and len(src_sig) >= 5:
                terms.add(src_sig[:-2])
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


def is_grounded_no_ass_original_fix(
    current_original: str,
    suggested_original: str,
    glossary_terms: AbstractSet[str] | None = None,
    *,
    max_residual_units: int = 2,
) -> tuple[bool, str]:
    """Allow no-ASS original edits when phonetically identical/adjacent, reduplicated, or glossary-anchored."""
    cur = japanese_signal(current_original)
    sug = japanese_signal(suggested_original)
    if not cur or not sug:
        return False, ""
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
            1 <= len(removed) <= 2
            and len(inserted) == len(removed)
            and len(cur) >= 3
            and len(cur_kana) == len(sug_kana) >= 4
            and kana_dist <= 2
        ):
            return True, "single-char-local-phonetic-fix"

    if not glossary_terms:
        return False, ""
    if not removed or not inserted:
        return False, ""
    ratio = len(inserted) / len(removed)
    if not (0.4 <= ratio <= 2.5) or removed in glossary_terms:
        return False, ""

    best_len = 0
    for term in glossary_terms:
        if len(term) < 2 or term in cur:
            continue
        start = sug.find(term)
        while start != -1:
            end = start + len(term)
            if start < edit_end and end > prefix:
                span = max(edit_end, end) - min(prefix, start)
                if span - len(term) <= max_residual_units and len(removed) <= len(term) + max_residual_units + 1:
                    best_len = max(best_len, len(term))
                    break
            start = sug.find(term, start + 1)
    if best_len:
        return True, "glossary-term-grounded"
    return False, ""
