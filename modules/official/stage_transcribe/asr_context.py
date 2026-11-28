"""Optional Qwen3-ASR context prompt builder and leak/merge guards."""
from __future__ import annotations

import difflib
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

CONTEXT_PREFIX = "用語: "
MIN_LEAK_RUN = 3
_TERM_SPLIT_RE = re.compile(r"[,，、\n\r]+")
_PREFIX_LEAK_RE = re.compile(r"用語\s*[:：]")


def parse_context_terms(raw: str | Iterable[str] | None) -> list[str]:
    """Split a comma/ideographic-comma/newline separated string into unique terms."""
    if raw is None:
        return []
    chunks = [raw] if isinstance(raw, str) else list(raw)
    terms: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        for piece in _TERM_SPLIT_RE.split(str(chunk)):
            term = piece.strip()
            if not term or term.startswith("#"):
                continue
            key = term.casefold()
            if key in seen:
                continue
            seen.add(key)
            terms.append(term)
    return terms


def load_context_terms(terms: str | None = None, terms_file: str | Path | None = None) -> list[str]:
    """Load terms from a UTF-8 file (`#` comments) followed by inline terms."""
    chunks: list[str] = []
    if terms_file:
        path = Path(terms_file)
        if not path.exists():
            raise FileNotFoundError(f"ASR context terms file not found: {path}")
        chunks.extend(
            line for line in path.read_text(encoding="utf-8-sig").splitlines() if not line.strip().startswith("#")
        )
    if terms:
        chunks.append(terms)
    return parse_context_terms(chunks)


def build_context_prompt(terms: Iterable[str]) -> str:
    """Build bare term-list ASR prompt string."""
    terms = list(terms)
    return CONTEXT_PREFIX + ", ".join(terms) if terms else ""


def detect_context_leak(text: str, terms: Iterable[str], *, min_run: int = MIN_LEAK_RUN) -> bool:
    """Return True when the transcript appears to copy the prompt rather than speech."""
    terms = tuple(terms)
    if not text or not terms:
        return False
    if _PREFIX_LEAK_RE.search(text):
        return True
    return _leak_pattern(terms, max(2, int(min_run))).search(text) is not None


def merge_context_edits(base_text: str, context_text: str, terms: Iterable[str]) -> str:
    """Keep the plain transcript and apply only edits landing inside prompt-term spans."""
    terms = tuple(terms)
    if not terms or not context_text or context_text == base_text or detect_context_leak(context_text, terms):
        return base_text
    spans = [
        (match.start(), match.end())
        for match in _term_pattern(terms).finditer(context_text)
    ]
    if not spans:
        return base_text
    pieces: list[str] = []
    matcher = difflib.SequenceMatcher(None, base_text, context_text, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            pieces.append(base_text[i1:i2])
            continue
        if j2 > j1:
            on_term = any(j1 < end and j2 > start for start, end in spans)
        else:
            on_term = any(start < j1 < end for start, end in spans)
        pieces.append(context_text[j1:j2] if on_term else base_text[i1:i2])
    return "".join(pieces)


@lru_cache(maxsize=16)
def _term_pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    alternation = "|".join(re.escape(term) for term in sorted(set(terms), key=len, reverse=True))
    return re.compile(alternation, re.IGNORECASE)


@lru_cache(maxsize=16)
def _leak_pattern(terms: tuple[str, ...], min_run: int) -> re.Pattern[str]:
    alternation = "|".join(re.escape(term) for term in sorted(set(terms), key=len, reverse=True))
    term = f"(?:{alternation})"
    return re.compile(rf"{term}(?:\s*[,，、]\s*{term}){{{min_run - 1},}}", re.IGNORECASE)
