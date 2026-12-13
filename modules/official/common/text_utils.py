"""Deterministic text normalization, fixed radio terms, and language metrics."""
from __future__ import annotations

import re

_ASCII_LETTER_SPELLING_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z])(?:\s+([A-Za-z])){2,}(?![A-Za-z0-9])"
)
_DATE_COMPACT_RE = re.compile(r"(?<!\d)(\d{1,4})\s*([年月日])")
_SPLIT_NUMBER_BEFORE_UNIT_RE = re.compile(r"(?<!\d)(\d(?:\s+\d)+)\s*([年月日时分秒])")
_SPLIT_NUMBER_AFTER_UNIT_RE = re.compile(r"([年月日时分秒])\s*(\d(?:\s+\d)+)(?=\s*[年月日时分秒]|$)")
_EMAIL_SPACING_RE = re.compile(
    r"(?i)([a-z0-9](?:[a-z0-9._+-]|\s){1,})\s*@\s*([a-z0-9](?:[a-z0-9.-]|\s){1,}\.\s*[a-z](?:[a-z]|\s){1,})"
)
_AT_EMAIL_SPACING_RE = re.compile(
    r"(?i)\b([a-z0-9._+-]{3,})\s+at\s+([a-z0-9](?:[a-z0-9.-]|\s){1,}\.\s*[a-z](?:[a-z]|\s){1,})"
)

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


def _normalize_export_email_variants(text: str) -> str:
    text = re.sub(
        r"(?i)トゲラジ\s*(?:at|@)\s*interfmjptogerajiinterfmjp",
        "トゲラジ togeraji@interfm.jp",
        text,
    )
    text = re.sub(r"(?i)togeraji\s+interfm\s*j\s*p\b", "togeraji@interfm.jp", text)
    text = re.sub(r"(?i)togeraji\s+interfm\.jp\b", "togeraji@interfm.jp", text)
    text = re.sub(r"(?i)togeraji\s*interfmjp\b", "togeraji@interfm.jp", text)
    text = re.sub(r"(?i)togerajiinterfmjp\b", "togeraji@interfm.jp", text)
    text = re.sub(
        r"(?i)トゲラジ\s*(?:at|@)\s*interfm\s*j\s*p",
        "トゲラジ togeraji@interfm.jp",
        text,
    )
    text = re.sub(
        r"(?i)トゲラジ\s*(?:at|@)\s*interfm\.jp",
        "トゲラジ togeraji@interfm.jp",
        text,
    )
    text = re.sub(
        r"(?i)トゲラジ\s*(?:at|@)\s*interfmjp",
        "トゲラジ togeraji@interfm.jp",
        text,
    )
    text = re.sub(r"(?i)interfm\s*j\s*p", "interfm.jp", text)
    text = re.sub(r"(?i)interfmjp", "interfm.jp", text)
    return text


def _normalize_radio_addresses(text: str) -> str:
    text = re.sub(
        r"(?i)(トゲラジ)\s*(?:at|@)?\s*(?:in-?t|inter|int)?fm\.?j?p?(?:d\s*)?(?:[a-z]\s*){0,16}(?:at|@)?\s*(?:in-?t|inter|int)?fm\.?j?p?",
        r"\1 togeraji@interfm.jp",
        text,
    )
    text = re.sub(
        r"(?i)(?:toge|toga|doge|doga|togare|dogea)\s*ラ?ジ?\s*(?:at|@)\s*(?:in-?t|inter|int)?fm\.?j?p?",
        "togeraji@interfm.jp",
        text,
    )
    text = re.sub(
        r"(?i)(?:t\s*o\s*g\s*e\s*r?\s*a?\s*j?\s*i|d\s*o\s*g\s*e\s*a\s*d\s*i|t\s*o\s*g\s*a\s*r\s*e\s*d\s*i)\s*(?:at|@)\s*(?:in-?t|inter|int)?fm\.?j?p?",
        "togeraji@interfm.jp",
        text,
    )
    text = re.sub(
        r"(?i)(?<=@)(?:in-?ta?fm|intfm|interfm)(?:\s*\.?\s*j\s*p?)?",
        "interfm.jp",
        text,
    )
    text = re.sub(
        r"(?i)(?:in-?ta?fm|intfm|interfm)(?:\s*\.\s*j\s*p|\s+j\s*p|jp)\b",
        "interfm.jp",
        text,
    )
    return text


def _normalize_radio_fixed_terms(text: str) -> str:
    replacements = (
        ("ハシタグ", "ハッシュタグ"),
        ("ハッシュタグトゲラシ", "ハッシュタグトゲラジ"),
        ("棘ラジ", "トゲラジ"),
        ("トゲラシ", "トゲラジ"),
        ("トゲイ", "トゲアリ"),
        ("トゲラジトゲアリ", "トゲナシトゲアリ"),
        ("ゲアリー", "トゲアリ"),
        ("トゲナシトゲアリー", "トゲナシトゲアリ"),
        ("トゲナシとゲアリ", "トゲナシトゲアリ"),
        ("トゲナシトギアリ", "トゲナシトゲアリ"),
        ("トゲなしトゲあり", "トゲナシトゲアリ"),
        ("トゲなしとゲあり", "トゲナシトゲアリ"),
        ("棘なし棘あり", "トゲナシトゲアリ"),
        ("シュリー", "朱李"),
        ("シュリ", "朱李"),
        ("修理さん", "朱李さん"),
        ("秀利さん", "朱李さん"),
        ("手首さん", "朱李さん"),
        ("ビナ", "仁菜"),
        ("薄色ディスプレイ", "薄采ディスプレイ"),
    )
    for source, target in replacements:
        text = text.replace(source, target)
    return text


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
        local = re.sub(r"\s+", "", match.group(1))
        domain = re.sub(r"\s+", "", match.group(2))
        return f"{local}@{domain}"

    compacted = _AT_EMAIL_SPACING_RE.sub(repl, text)
    compacted = _EMAIL_SPACING_RE.sub(repl, compacted)
    return re.sub(r"\s*@\s*", "@", compacted)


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
    cleaned = _normalize_export_email_variants(cleaned)
    cleaned = _normalize_radio_fixed_terms(cleaned)
    cleaned = _cleanup_punctuation_spacing(cleaned)
    return cleaned.strip()


def clean_asr_correction_text(text: str) -> str:
    """Apply deterministic ASR cleanup for recurring radio subtitle artifacts."""
    cleaned = clean_subtitle_text(text)
    cleaned = _normalize_radio_addresses(cleaned)
    cleaned = _normalize_radio_fixed_terms(cleaned)
    return clean_subtitle_text(cleaned)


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
