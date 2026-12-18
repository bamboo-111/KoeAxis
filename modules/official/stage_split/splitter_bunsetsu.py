"""Compatibility re-export of shared Japanese bunsetsu helpers from `modules.official.common.bunsetsu`."""
from __future__ import annotations

from modules.official.common.bunsetsu import (
    _DOMAIN_OR_DECIMAL_CONTINUATION_RE,
    _FUNCTION_POS,
    _JAPANESE,
    _NOUN_LIKE_POS,
    _OPENING_BRACKETS,
    _PUNCT_END,
    _SPEAKER_FOLLOW_PARTICLES,
    _SURU_STARTS,
    _starts_bunsetsu,
    _tagger,
    allowed_cut_indices,
    bunsetsu_available,
    bunsetsu_start_offsets,
    logger,
    speaker_cut_offsets,
)

__all__ = [
    "allowed_cut_indices",
    "bunsetsu_available",
    "bunsetsu_start_offsets",
    "speaker_cut_offsets",
]
