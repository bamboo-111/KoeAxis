"""Phonetic-level Dual-ASR divergence detector for `stage.audio_review`."""
from __future__ import annotations

from functools import lru_cache
import re
import unicodedata
from typing import Any

DUAL_ASR_SUSPECT_TYPE = "asr_dual_mismatch"

_STRIP_RE = re.compile(r"[\s、。．，,.!?！？「」『』（）()［］\[\]・…〜~～—\-]+")
_ASCII_READINGS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])"), v)
    for k, v in sorted(
        {
            "anniversary": "あにばーさりー",
            "seeyouagain": "しーゆーあげいん",
            "togeradi": "とげらじ",
            "kawasaki": "かわさき",
            "interfm": "いんたーえふえむ",
            "blu-ray": "ぶるーれい",
            "bluray": "ぶるーれい",
            "1st": "ふぁーすと",
            "2nd": "せかんど",
            "3rd": "さーど",
            "live": "らいぶ",
            "dvd": "でぃーぶいでぃー",
            "sns": "えすえぬえす",
            "ok": "おーけー",
            "mc": "えむしー",
            "fm": "えふえむ",
            "jp": "じぇーぴー",
            "com": "こむ",
        }.items(),
        key=lambda item: -len(item[0]),
    )
)


@lru_cache(maxsize=1)
def _get_tagger():
    try:
        import fugashi

        return fugashi.Tagger()
    except Exception:
        return None


def _kata_to_hira(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def to_kana_reading(text: str, *, normalize_filler: bool = True) -> str:
    """Convert Japanese/mixed subtitle text into normalized hiragana reading."""
    raw = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not raw:
        return ""
    lower = raw.lower().replace("@", "あっと").replace("&", "あんど").replace(".", "どっと")
    for pattern, reading in _ASCII_READINGS:
        lower = pattern.sub(reading, lower)
    cleaned = _STRIP_RE.sub("", lower)
    if not cleaned:
        return ""
    tagger = _get_tagger()
    if tagger is not None:
        parts: list[str] = []
        for token in tagger(cleaned):
            pron = getattr(token.feature, "pron", None) or getattr(token.feature, "kana", None)
            if pron and pron != "*":
                parts.append(_kata_to_hira(str(pron)))
            else:
                parts.append(_kata_to_hira(str(token.surface)))
        hira = "".join(parts).lower()
    else:
        hira = _kata_to_hira(cleaned).lower()
    if normalize_filler:
        hira = re.sub(r"[ー〜～っ]+", "", hira)
        hira = hira.replace("を", "お").replace("ぢ", "じ").replace("づ", "ず")
    return hira


def semi_global_edit_distance(pattern: str, text: str) -> int:
    """Minimum Levenshtein distance matching `pattern` against any substring of `text`."""
    m = len(pattern)
    if m == 0:
        return 0
    n = len(text)
    if n == 0:
        return m
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        p_ch = pattern[i - 1]
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if p_ch == text[j - 1] else 1
            cur[j] = min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev = cur
    return min(prev)


def project_secondary_text(words: list[dict[str, Any]], start_ms: int, end_ms: int) -> str:
    """Project secondary ASR word stream onto [start_ms, end_ms) using word midpoint."""
    if not words or end_ms <= start_ms:
        return ""
    chunks: list[str] = []
    for word in words:
        if not isinstance(word, dict):
            continue
        try:
            ws = float(word.get("start_ms", 0))
            we = float(word.get("end_ms", ws))
        except (TypeError, ValueError):
            continue
        mid = (ws + we) / 2.0
        if start_ms <= mid < end_ms:
            chunks.append(str(word.get("text") or "") + str(word.get("punctuation") or ""))
    return "".join(chunks).strip()


def is_phonetic_mismatch(
    primary_text: str,
    secondary_strict: str,
    secondary_padded: str,
    *,
    primary_neighborhood: str = "",
) -> tuple[bool, dict[str, Any]]:
    """Detect substantive phonetic divergence between primary and secondary ASR."""
    r_pri = to_kana_reading(primary_text)
    r_sec_strict = to_kana_reading(secondary_strict)
    r_sec_pad = to_kana_reading(secondary_padded) or r_sec_strict
    r_pri_nb = to_kana_reading(primary_neighborhood) or r_pri

    info: dict[str, Any] = {
        "r_pri": r_pri,
        "r_sec_strict": r_sec_strict,
        "d_sub": 0,
        "cer_sub": 0.0,
        "d_miss": 0,
        "cer_miss": 0.0,
        "kind": "",
    }

    if len(r_pri) >= 3:
        if not r_sec_pad:
            if len(r_pri) >= 5:
                info["d_sub"] = len(r_pri)
                info["cer_sub"] = 1.0
                info["kind"] = "secondary_empty"
                return True, info
        else:
            d_sub = semi_global_edit_distance(r_pri, r_sec_pad)
            cer_sub = d_sub / len(r_pri)
            info["d_sub"] = d_sub
            info["cer_sub"] = round(cer_sub, 4)
            if (d_sub >= 3 and cer_sub >= 0.25) or (d_sub >= 2 and cer_sub >= 0.45):
                info["kind"] = "substitution_or_insertion"
                return True, info

    if len(r_sec_strict) >= max(5, len(r_pri) + 4):
        d_miss = semi_global_edit_distance(r_sec_strict, r_pri_nb)
        cer_miss = d_miss / len(r_sec_strict)
        info["d_miss"] = d_miss
        info["cer_miss"] = round(cer_miss, 4)
        if d_miss >= 4 and cer_miss >= 0.35:
            info["kind"] = "omission"
            return True, info

    return False, info


def annotate_translated_with_dual_asr(
    translated: dict[str, Any],
    secondary_payload: dict[str, Any],
    *,
    pad_ms: int = 500,
) -> dict[str, Any]:
    """Annotate `translated_segments` entries in-place where Dual-ASR reading diverges."""
    if not isinstance(translated, dict) or not isinstance(secondary_payload, dict):
        return {"evaluated_cues": 0, "mismatch_cues": 0, "mismatch_ids": []}
    words = secondary_payload.get("words") or []
    if not isinstance(words, list) or not words:
        return {"evaluated_cues": 0, "mismatch_cues": 0, "mismatch_ids": []}

    ordered_ids = sorted((str(k) for k in translated if str(k).isdigit()), key=int)
    evaluated = 0
    mismatch_ids: list[str] = []
    for idx, cid in enumerate(ordered_ids):
        item = translated.get(cid)
        if not isinstance(item, dict):
            continue
        try:
            start_ms = int(item.get("start_time", 0))
            end_ms = int(item.get("end_time", 0))
        except (TypeError, ValueError):
            continue
        if end_ms <= start_ms:
            continue
        evaluated += 1
        primary_text = str(item.get("original_subtitle") or "").strip()
        prev_text = str(translated[ordered_ids[idx - 1]].get("original_subtitle") or "").strip() if idx > 0 else ""
        next_text = (
            str(translated[ordered_ids[idx + 1]].get("original_subtitle") or "").strip()
            if idx + 1 < len(ordered_ids)
            else ""
        )
        sec_strict = project_secondary_text(words, start_ms, end_ms)
        sec_pad = project_secondary_text(words, max(0, start_ms - pad_ms), end_ms + pad_ms)
        flagged, info = is_phonetic_mismatch(
            primary_text,
            sec_strict,
            sec_pad,
            primary_neighborhood=f"{prev_text}{primary_text}{next_text}",
        )
        if not flagged:
            continue

        mismatch_ids.append(cid)
        alt_text = (sec_strict or sec_pad).strip()[:160]
        raw_types = item.get("suspect_types")
        suspect_types = list(raw_types) if isinstance(raw_types, list) else []
        if DUAL_ASR_SUSPECT_TYPE not in suspect_types:
            suspect_types.append(DUAL_ASR_SUSPECT_TYPE)
        item["suspect_types"] = suspect_types
        item["asr_suspect"] = True
        if alt_text:
            item["asr_alt_text"] = alt_text
            reason = str(item.get("suspect_reason") or "").strip()
            tag = f"dual_asr_mismatch({info['kind']}): alt={alt_text}"
            item["suspect_reason"] = f"{reason}; {tag}" if reason else tag

    return {
        "evaluated_cues": evaluated,
        "mismatch_cues": len(mismatch_ids),
        "mismatch_ids": mismatch_ids,
    }
