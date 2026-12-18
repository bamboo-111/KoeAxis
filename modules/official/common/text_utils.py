"""Program-neutral text formatting, language metrics, and Dual-ASR phonetic diff."""
from __future__ import annotations

from functools import lru_cache
import re
import unicodedata
from typing import Any

_ASCII_LETTER_SPELLING_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z])(?:\s+([A-Za-z])){2,}(?![A-Za-z0-9])"
)
_DATE_COMPACT_RE = re.compile(r"(?<!\d)(\d{1,4})\s*([年月日])")
_SPLIT_NUMBER_BEFORE_UNIT_RE = re.compile(r"(?<!\d)(\d(?:\s+\d)+)\s*([年月日时分秒])")
_SPLIT_NUMBER_AFTER_UNIT_RE = re.compile(r"([年月日时分秒])\s*(\d(?:\s+\d)+)(?=\s*[年月日时分秒]|$)")
# Only compact spacing inside an address, not words before the local part or after the TLD.
_EMAIL_DOMAIN = r"([a-z0-9-]+(?:\s*\.\s*[a-z0-9-]+)*\s*\.\s*(?:[a-z]{2,}|[a-z]\s+[a-z](?![a-z])))"
_EMAIL_SPACING_RE = re.compile(r"(?i)([a-z0-9._+-]+)\s*@\s*" + _EMAIL_DOMAIN)
_AT_EMAIL_SPACING_RE = re.compile(r"(?i)\b([a-z0-9._+-]{3,})\s+at\s+" + _EMAIL_DOMAIN)

_NO_SPACE_LANGUAGES = (
    r"[\u4e00-\u9fff"
    r"\u3040-\u309f"
    r"\u30a0-\u30ff"
    r"\uac00-\ud7af"
    r"\u0e00-\u0eff"
    r"\u1000-\u109f"
    r"\u1780-\u17ff"
    r"\u0900-\u0dff]"
)

_SPACE_SEPARATED_LANGUAGES = (
    r"^[a-zA-Z0-9\'"
    r"\u0400-\u04ff"
    r"\u0370-\u03ff"
    r"\u0600-\u06ff"
    r"\u0590-\u05ff"
    r"\u0e00-\u0e7f"
    r"]+$"
)


def _compact_split_numbers(text: str) -> str:
    def before_unit(match: re.Match[str]) -> str:
        return f"{match.group(1).replace(' ', '')}{match.group(2)}"

    def after_unit(match: re.Match[str]) -> str:
        return f"{match.group(1)}{match.group(2).replace(' ', '')}"

    previous = None
    current = text
    while previous != current:
        previous = current
        current = _SPLIT_NUMBER_BEFORE_UNIT_RE.sub(before_unit, current)
        current = _SPLIT_NUMBER_AFTER_UNIT_RE.sub(after_unit, current)
    return current


def _compact_date_units(text: str) -> str:
    compacted = _DATE_COMPACT_RE.sub(r"\1\2", text)
    compacted = re.sub(r"(?<=\d[年月日])\s+(?=\d)", "", compacted)
    return compacted


def _compact_spelled_ascii(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        letters = re.findall(r"[A-Za-z]", match.group(0))
        return "".join(letters)

    return _ASCII_LETTER_SPELLING_RE.sub(repl, text)


def _compact_email_spacing(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        local = match.group(1)
        domain = re.sub(r"\s+", "", match.group(2))
        return f"{local}@{domain}"

    compacted = _AT_EMAIL_SPACING_RE.sub(repl, text)
    return _EMAIL_SPACING_RE.sub(repl, compacted)


def _cleanup_punctuation_spacing(text: str) -> str:
    text = re.sub(r"\s+([,.;:!?，。！？、；：])", r"\1", text)
    text = re.sub(r"([（「『《【])\s+", r"\1", text)
    text = re.sub(r"\s+([）」』》】])", r"\1", text)
    return text


def clean_subtitle_text(text: str) -> str:
    """Normalize low-risk subtitle text artifacts without changing wording."""
    if not text:
        return ""

    cleaned = text.strip()
    cleaned = re.sub(r"[ \t\u3000]+", " ", cleaned)
    cleaned = _compact_split_numbers(cleaned)
    cleaned = _compact_date_units(cleaned)
    cleaned = _compact_spelled_ascii(cleaned)
    cleaned = _compact_email_spacing(cleaned)
    cleaned = _cleanup_punctuation_spacing(cleaned)
    return cleaned.strip()


def clean_asr_correction_text(text: str) -> str:
    """Keep ASR wording intact; program-specific guesses belong in text review."""
    return clean_subtitle_text(text)


def is_pure_punctuation(text: str) -> bool:
    return not re.search(r"\w", text, re.UNICODE)


def is_mainly_cjk(text: str, threshold: float = 0.5) -> bool:
    if not text:
        return False
    no_space_count = len(re.findall(_NO_SPACE_LANGUAGES, text))
    total_chars = len("".join(text.split()))
    return no_space_count / total_chars > threshold if total_chars > 0 else False


def is_space_separated_language(text: str) -> bool:
    if not text:
        return False
    return bool(re.match(_SPACE_SEPARATED_LANGUAGES, text.strip()))


def count_words(text: str) -> int:
    if not text:
        return 0
    char_count = len(re.findall(_NO_SPACE_LANGUAGES, text))
    word_text = re.sub(_NO_SPACE_LANGUAGES, " ", text)
    words = word_text.strip().split()
    word_count = len(words) if words and words != [""] else 0
    return char_count + word_count


_DUAL_ASR_STRIP_RE = re.compile(r"[\s、。．，,.!?！？「」『』（）()［］\[\]・…〜~～—\-]+")
_DUAL_ASR_TINY_COLLAPSE_MAX_MS = 30
_DUAL_ASR_TRIVIAL_READINGS = frozenset({"うん", "はい", "え", "あ", "お", "ん"})
_DUAL_ASR_ASCII_READINGS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])"), v)
    for k, v in sorted(
        {
            "anniversary": "あにばーさりー",
            "seeyouagain": "しーゆーあげいん",
            "kawasaki": "かわさき",
            "interfm": "いんたーえふえむ",  # Phonetic comparison only; never changes subtitle text.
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
def _get_dual_asr_tagger():
    try:
        import fugashi

        return fugashi.Tagger()
    except Exception:
        return None


def _kata_to_hira(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        out.append(chr(code - 0x60) if 0x30A1 <= code <= 0x30F6 else ch)
    return "".join(out)


def to_kana_reading(text: str, *, normalize_filler: bool = True) -> str:
    """Convert Japanese/mixed subtitle text into normalized hiragana reading."""
    raw = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not raw:
        return ""
    lower = raw.lower().replace("@", "あっと").replace("&", "あんど").replace(".", "どっと")
    for pattern, reading in _DUAL_ASR_ASCII_READINGS:
        lower = pattern.sub(reading, lower)
    cleaned = _DUAL_ASR_STRIP_RE.sub("", lower)
    if not cleaned:
        return ""
    tagger = _get_dual_asr_tagger()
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
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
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
            if (d_sub >= 3 and cer_sub >= 0.22) or (d_sub >= 2 and cer_sub >= 0.40):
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


def evaluate_dual_asr_cues(
    manifest: dict[str, Any],
    secondary_payload: dict[str, Any],
    *,
    pad_ms: int = 500,
    max_alt_chars: int = 160,
) -> tuple[int, list[tuple[str, dict[str, Any], str, dict[str, Any]]]]:
    """Evaluate every numeric cue in `manifest` against secondary ASR word stream."""
    if not isinstance(manifest, dict) or not isinstance(secondary_payload, dict):
        return 0, []
    words = secondary_payload.get("words") or []
    if not isinstance(words, list) or not words:
        return 0, []

    ordered_ids = sorted((str(k) for k in manifest if str(k).isdigit()), key=int)
    evaluated = 0
    hits: list[tuple[str, dict[str, Any], str, dict[str, Any]]] = []
    for idx, cid in enumerate(ordered_ids):
        item = manifest.get(cid)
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
        prev_text = str(manifest[ordered_ids[idx - 1]].get("original_subtitle") or "").strip() if idx > 0 else ""
        next_text = (
            str(manifest[ordered_ids[idx + 1]].get("original_subtitle") or "").strip()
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
        if not flagged and 0 < (end_ms - start_ms) <= _DUAL_ASR_TINY_COLLAPSE_MAX_MS:
            r_pri = str(info.get("r_pri") or to_kana_reading(primary_text))
            r_sec_cmp = to_kana_reading(sec_pad) or str(info.get("r_sec_strict") or "")
            if (
                len(r_pri) >= 2
                and r_pri not in _DUAL_ASR_TRIVIAL_READINGS
                and set(r_pri) - {"う", "ん"}
                and r_sec_cmp != r_pri
            ):
                flagged = True
                info["kind"] = "timing_collapse_mismatch"
        if not flagged:
            continue
        alt_text = (sec_strict or sec_pad).strip()[:max_alt_chars]
        hits.append((cid, item, alt_text, info))
    return evaluated, hits


def collect_dual_asr_hints(
    manifest: dict[str, Any],
    secondary_payload: dict[str, Any],
    *,
    pad_ms: int = 500,
    max_alt_chars: int = 120,
) -> dict[str, str]:
    """Return `{subtitle_id: alt_text}` for cues with substantive Dual-ASR phonetic divergence."""
    _, hits = evaluate_dual_asr_cues(
        manifest,
        secondary_payload,
        pad_ms=pad_ms,
        max_alt_chars=max_alt_chars,
    )
    return {cid: alt_text for cid, _, alt_text, _ in hits if alt_text}


_DISPLAY_LEXICAL_PATTERN = re.compile(
    r"https?://[^\s，。！？、；：））」』]+"
    r"|[A-Za-z0-9._+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    r"|\b[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}\b"
    r"|(?<!\d)\d+(?:[.,]\d+)+(?!\d)"
    r"|\b[A-Za-z]+(?:['’\-][A-Za-z]+)+\b"
)
_DISPLAY_STRIPPED_PUNCT = frozenset("、，,。．｡､.")


def strip_display_punctuation(text: str) -> str:
    """Remove commas and full stops for display, keeping decimals, emails, URLs, and ?!."""
    protected: set[int] = set()
    for match in _DISPLAY_LEXICAL_PATTERN.finditer(text):
        end = match.end()
        if text[match.start():end].startswith(("http://", "https://")):
            while end > match.start() and text[end - 1] in ".!?;":
                end -= 1
        protected.update(range(match.start(), end))
    characters: list[str] = []
    for index, char in enumerate(text):
        if index in protected or char not in _DISPLAY_STRIPPED_PUNCT:
            characters.append(char)
            continue
        before = "".join(characters).rstrip()[-1:]
        after = text[index + 1:].lstrip()[:1]
        if before.isalnum() and after.isalnum():
            characters.append(" ")
    cleaned_out = re.sub(r"\s+", " ", "".join(characters)).strip()
    return _strip_dangling_edge_quotes(cleaned_out)


_QUOTE_PAIRS = (("「", "」"), ("『", "』"), ("《", "》"), ("“", "”"))


def _strip_dangling_edge_quotes(text: str) -> str:
    cur = str(text or "").strip()
    changed = True
    while changed and cur:
        changed = False
        for op, cl in _QUOTE_PAIRS:
            if cur.endswith(op) and cur.count(op) > cur.count(cl):
                cur = cur[:-1].rstrip()
                changed = True
            if cur.startswith(cl) and cur.count(cl) > cur.count(op):
                cur = cur[1:].lstrip()
                changed = True
    return cur


_ASR_REPETITION_LOOP_RE = re.compile(
    r"(?:([ァ-ヴーぁ-ん]{1,3})[\s、。]*(?:\1[\s、。]*){5,}|([A-Za-z]{2,12})(?:[\s,.\-]*\2){4,})",
    re.IGNORECASE,
)


def has_asr_repetition_loop(text: str) -> bool:
    """Return True when a short kana syllable (>=6x) or Latin word (>=5x) repeats mechanically."""
    return bool(_ASR_REPETITION_LOOP_RE.search(str(text or "")))
