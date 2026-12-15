"""Japanese bunsetsu (文節) boundaries used to restrict where the rule splitter may cut."""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any, Sequence

logger = logging.getLogger("optimizer.splitter")

_FUNCTION_POS = {"助詞", "助動詞", "接尾辞", "補助記号"}
_NOUN_LIKE_POS = {"名詞", "代名詞", "接頭辞"}
_SURU_STARTS = ("し", "さ", "す", "せ", "でき")
_PUNCT_END = re.compile(r"[\u3002\uff01\uff1f!?\u3001\uff0c,\u2026]\s*$")
_JAPANESE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_OPENING_BRACKETS = frozenset("「『（(【《〈“‘[")
_DOMAIN_OR_DECIMAL_CONTINUATION_RE = re.compile(r"^(?:jp|com|net|org|co|io|tv|fm|\d)", re.IGNORECASE)
_SPEAKER_FOLLOW_PARTICLES = frozenset(
    {"ね", "よ", "よね", "か", "な", "わ", "さ", "もん", "もの", "かな", "の", "って", "とか", "など"}
)


@lru_cache(maxsize=1)
def _tagger() -> Any | None:
    try:
        import fugashi  # type: ignore

        return fugashi.Tagger()
    except Exception as exc:
        logger.warning("文節境界不可用（fugashi/unidic-lite 未安装或加载失败），按原规则切分: %s", exc)
        return None


def bunsetsu_available() -> bool:
    return _tagger() is not None


def _starts_bunsetsu(pos1: str, pos2: str, surface: str, previous: tuple[str, str, str] | None) -> bool:
    if surface in _OPENING_BRACKETS:
        return True
    if previous is None:
        return True
    prev_pos1, _prev_pos2, prev_surface = previous
    if prev_surface in _OPENING_BRACKETS or (prev_surface and prev_surface[-1] in _OPENING_BRACKETS):
        return False
    if prev_surface == "." and _DOMAIN_OR_DECIMAL_CONTINUATION_RE.match(surface):
        return False
    if surface.startswith("ござい") and prev_pos1 in {"感動詞", "形容詞", "動詞", "形状詞", "助動詞"}:
        return False
    if prev_pos1 == "補助記号":
        return True
    if pos1 in _FUNCTION_POS:
        return False
    if prev_pos1 == "接頭辞":
        return False
    if pos1 == "名詞" and prev_pos1 in _NOUN_LIKE_POS:
        return False
    if pos1 == "動詞" and prev_pos1 == "名詞" and surface.startswith(_SURU_STARTS):
        return False
    if pos2 == "非自立可能" and pos1 in {"動詞", "形容詞"}:
        if prev_pos1 in {"形容詞", "動詞", "形状詞"}:
            return False
        if prev_pos1 == "助詞" and prev_surface in {"て", "で"}:
            return False
    if pos2 == "助動詞語幹" and surface.startswith("そう") and prev_pos1 in {"動詞", "形容詞", "助動詞"}:
        return False
    return True


def bunsetsu_start_offsets(text: str) -> set[int] | None:
    """Character offsets in ``text`` where a new bunsetsu begins, or None if unavailable."""
    tagger = _tagger()
    if tagger is None:
        return None
    starts: set[int] = set()
    cursor = 0
    previous: tuple[str, str, str] | None = None
    for word in tagger(text):
        surface = word.surface
        index = text.find(surface, cursor)
        if index < 0:
            continue
        feature = word.feature
        pos1 = getattr(feature, "pos1", "") or ""
        pos2 = getattr(feature, "pos2", "") or ""
        if _starts_bunsetsu(pos1, pos2, surface, previous):
            starts.add(index)
        previous = (pos1, pos2, surface)
        cursor = index + len(surface)
    return starts


def speaker_cut_offsets(text: str) -> set[int] | None:
    """Legal character cut offsets for speaker splitting (bunsetsu starts plus post-finite clause boundaries)."""
    tagger = _tagger()
    if tagger is None:
        return None
    starts = bunsetsu_start_offsets(text) or set()
    cursor = 0
    previous: tuple[str, str, str, str] | None = None
    for word in tagger(text):
        surface = word.surface
        index = text.find(surface, cursor)
        if index < 0:
            continue
        feature = word.feature
        pos1 = getattr(feature, "pos1", "") or ""
        pos2 = getattr(feature, "pos2", "") or ""
        cform = getattr(feature, "cForm", "") or ""
        if previous is not None:
            prev_pos1, prev_pos2, prev_surface, prev_cform = previous
            if (
                prev_surface not in _OPENING_BRACKETS
                and not (prev_surface and prev_surface[-1] in _OPENING_BRACKETS)
                and prev_cform.startswith("終止形")
                and prev_pos1 in {"動詞", "形容詞", "助動詞"}
                and pos1 not in {"接尾辞", "補助記号"}
                and not (pos1 == "助詞" and pos2 == "接続助詞")
                and not (pos2 == "非自立可能")
                and not surface.startswith("ござい")
                and surface not in _SPEAKER_FOLLOW_PARTICLES
            ):
                starts.add(index)
        previous = (pos1, pos2, surface, cform)
        cursor = index + len(surface)
    for pos, ch in enumerate(text[:-1]):
        if ch in _OPENING_BRACKETS:
            starts.discard(pos + 1)
    return starts


def allowed_cut_indices(segments: Sequence[Any]) -> set[int] | None:
    """Indices ``j`` such that cutting between ``segments[j]`` and ``segments[j + 1]`` is allowed."""
    if len(segments) < 2:
        return None
    texts = [str(getattr(segment, "text", "")) for segment in segments]
    joined = "".join(texts)
    if not _JAPANESE.search(joined):
        return None
    starts = bunsetsu_start_offsets(joined)
    if starts is None:
        return None
    allowed: set[int] = set()
    offset = 0
    for index, text in enumerate(texts[:-1]):
        offset += len(text)
        stripped = text.rstrip()
        if stripped and stripped[-1] in _OPENING_BRACKETS:
            continue
        if _PUNCT_END.search(text) or offset in starts or not texts[index + 1].strip():
            allowed.add(index)
    return allowed
