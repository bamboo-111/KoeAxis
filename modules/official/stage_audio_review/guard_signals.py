"""Phonetic/signal analysis, glossary signal matching, and grounded local-fix detectors for stage.audio_review."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence, Set as AbstractSet
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any

from modules.official.common.text_utils import semi_global_edit_distance, to_kana_reading
from modules.official.quality.content_quality import normalize_japanese
from modules.official.quality.final_quality_postproofread import post_proofread_content_regressed
from modules.official.stage_audio_review.candidates import coerce_confidence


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


_SENTENCE_END_PUNCT = frozenset("。！？!?")


def _is_high_confidence_local_audio_fix(
    current_original: str,
    suggested_original: str,
    confidence: float | None,
) -> bool:
    """Allow high-confidence (>=0.92) localized phonetic audio fixes while blocking truncation and unrelated rewrites."""
    if confidence is None or float(confidence) < 0.92:
        return False
    if post_proofread_content_regressed(current_original, suggested_original):
        return False

    has_ascii = any(ch.isascii() and ch.isalpha() for ch in current_original + suggested_original)
    cur = _alnum_jp_signal(current_original) if has_ascii else japanese_signal(current_original)
    sug = _alnum_jp_signal(suggested_original) if has_ascii else japanese_signal(suggested_original)
    if not cur or not sug:
        return False

    # Allow clean deduplication of an ASR-stuttered leading phrase (e.g. `ABCD。ABCD... -> ABCD...`).
    if len(cur) > len(sug) and cur.endswith(sug):
        lead = cur[: len(cur) - len(sug)]
        if 4 <= len(lead) <= 10 and sug.startswith(lead) and len(sug) >= len(lead) + 4:
            return True

    cur_end_punct = sum(ch in _SENTENCE_END_PUNCT for ch in current_original)
    sug_end_punct = sum(ch in _SENTENCE_END_PUNCT for ch in suggested_original)
    if sug_end_punct < cur_end_punct:
        return False

    if not (0.70 <= len(sug) / len(cur) <= 1.40):
        return False

    cur_k = kana_reading_signal(current_original)
    sug_k = kana_reading_signal(suggested_original)
    kana_sim = SequenceMatcher(None, cur_k, sug_k).ratio() if (cur_k and sug_k) else 0.0

    opcodes = SequenceMatcher(None, cur, sug, autojunk=False).get_opcodes()
    edits = [op for op in opcodes if op[0] != "equal"]
    matched = sum(i2 - i1 for tag, i1, i2, _, _ in opcodes if tag == "equal")
    if not edits or max(matched / len(cur), kana_sim) < 0.50:
        return False

    multi = len(edits) >= 2
    for tag, i1, i2, j1, j2 in edits:
        rem, ins = cur[i1:i2], sug[j1:j2]
        if tag == "delete":
            is_short_kana_glitch = (
                float(confidence) >= 0.95
                and not multi
                and len(cur) >= 12
                and i1 >= 3
                and len(cur) - i2 >= 3
                and len(rem) <= 4
                and not any(0x3400 <= ord(ch) <= 0x9FFF for ch in rem)
            )
            if not is_short_kana_glitch and (len(rem) > 1 or len(cur) < 6):
                return False
            continue
        if tag == "insert":
            if len(ins) > (2 if multi else 3):
                return False
            continue
        if len(rem) > max(6, len(cur) // 2 + 1) or len(ins) > max(6, len(sug) // 2 + 1):
            return False
        rem_k, ins_k = kana_reading_signal(rem), kana_reading_signal(ins)
        if not multi and any(0x3400 <= ord(ch) <= 0x9FFF for ch in rem + ins) and cur_k and sug_k:
            kp, ks = _common_affix_lens(cur_k, sug_k)
            rem_k = cur_k[kp : len(cur_k) - ks] or rem_k
            ins_k = sug_k[kp : len(sug_k) - ks] or ins_k
        local_sim = SequenceMatcher(None, rem_k, ins_k).ratio() if (rem_k and ins_k) else 0.0
        if _is_pure_cjk_kanji(rem) and _is_pure_cjk_kanji(ins) and min(len(rem), len(ins)) >= 2 and local_sim < 0.50:
            return False
        if _is_pure_katakana(rem) and len(rem) >= 3 and _is_pure_hiragana(ins) and local_sim < 0.70:
            return False
        if not (has_ascii and any(ch.isascii() and ch.isalpha() for ch in ins)):
            ratio_ok = (0.45 <= len(ins) / len(rem) <= 2.2) or (
                bool(rem_k and ins_k) and 0.45 <= len(ins_k) / len(rem_k) <= 2.2
            )
            if not ratio_ok or (local_sim < 0.25 and abs(len(rem_k) - len(ins_k)) > 2):
                return False

    if has_ascii and len(edits) == 1:
        _, i1, i2, j1, j2 = edits[0]
        if any(ch.isascii() and ch.isalpha() for ch in sug[j1:j2]):
            return SequenceMatcher(None, cur[i1:i2], sug[j1:j2]).ratio() >= 0.45 or abs((i2 - i1) - (j2 - j1)) <= 2
    return kana_sim >= (0.70 if multi else 0.50)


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
