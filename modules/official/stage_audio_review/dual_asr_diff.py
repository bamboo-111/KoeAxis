"""Phonetic-level Dual-ASR divergence detector for `stage.audio_review`."""
from __future__ import annotations

import difflib
from typing import Any

import numpy as np

from modules.official.common.speaker_assign import OTHERS_SPEAKER
from modules.official.common.text_utils import (
    collect_dual_asr_hints,
    evaluate_dual_asr_cues,
    is_phonetic_mismatch,
    project_secondary_text,
    semi_global_edit_distance,
    to_kana_reading,
)

DUAL_ASR_SUSPECT_TYPE = "asr_dual_mismatch"


def annotate_translated_with_dual_asr(
    translated: dict[str, Any],
    secondary_payload: dict[str, Any],
    *,
    pad_ms: int = 500,
) -> dict[str, Any]:
    """Annotate `translated_segments` entries in-place where Dual-ASR reading diverges."""
    evaluated, hits = evaluate_dual_asr_cues(translated, secondary_payload, pad_ms=pad_ms, max_alt_chars=160)
    mismatch_ids: list[str] = []
    flagged_ids: set[str] = set()
    for cid, item, alt_text, info in hits:
        mismatch_ids.append(cid)
        flagged_ids.add(cid)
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

    # Read-only mount secondary ASR reference for non-flagged cues with non-zero reading diff.
    words = secondary_payload.get("words") if isinstance(secondary_payload, dict) else None
    if isinstance(words, list) and words:
        for cid in sorted((str(k) for k in translated if str(k).isdigit()), key=int):
            if cid in flagged_ids:
                continue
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
            primary_text = str(item.get("original_subtitle") or "").strip()
            sec_strict = project_secondary_text(words, start_ms, end_ms)
            sec_pad = sec_strict or project_secondary_text(words, max(0, start_ms - pad_ms), end_ms + pad_ms)
            alt_text = sec_pad.strip()[:160]
            if not alt_text:
                continue
            if to_kana_reading(primary_text) != to_kana_reading(sec_strict or sec_pad):
                item["asr_alt_text"] = alt_text

    return {
        "evaluated_cues": evaluated,
        "mismatch_cues": len(mismatch_ids),
        "mismatch_ids": mismatch_ids,
    }


def select_overlap_hotspot_ids(
    translated: dict[str, Any],
    secondary_payload: dict[str, Any] | None,
    speaker_track: Any,
    *,
    max_cues: int | None = None,
) -> dict[str, float]:
    """Identify multi-speaker cues most likely to hide unrecorded overlapping speech."""
    if speaker_track is None or not isinstance(translated, dict):
        return {}
    raw_members = list(getattr(speaker_track, "members", []) or [])
    member_indices = [idx for idx, name in enumerate(raw_members) if name != OTHERS_SPEAKER]
    if len(member_indices) < 2:
        return {}
    track_scores = getattr(speaker_track, "scores", None)
    track_step = float(getattr(speaker_track, "step", 0.01) or 0.01)
    if track_scores is None or len(track_scores) == 0:
        return {}

    sec_words = secondary_payload.get("words") if isinstance(secondary_payload, dict) else None
    has_sec = isinstance(sec_words, list) and bool(sec_words)

    cids = sorted(
        (str(k) for k in translated if str(k).isdigit() and isinstance(translated.get(k), dict)),
        key=int,
    )
    kana_by_pos = [to_kana_reading(str(translated[cid].get("original_subtitle") or "")) for cid in cids]

    scored: dict[str, float] = {}
    n_frames = len(track_scores)
    for pos, cid in enumerate(cids):
        item = translated[cid]
        try:
            start_ms = int(item.get("start_time", 0) or 0)
            end_ms = int(item.get("end_time", 0) or 0)
        except (TypeError, ValueError):
            continue
        if end_ms <= start_ms:
            continue

        a = max(0, int((start_ms / 1000.0 - 0.15) / track_step))
        b = min(n_frames, max(a + 1, int((end_ms / 1000.0 + 0.15) / track_step) + 1))
        if b > a:
            sub = track_scores[a:b][:, member_indices]
            sorted_sc = np.sort(sub, axis=1)
            top1 = sorted_sc[:, -1]
            top2 = sorted_sc[:, -2]
            frac_tie_active = float(np.mean(((top1 - top2) < 0.06) & (top1 >= 0.30)))
            strong_mask = top1 >= 0.35
            strong_speakers = (
                len(set(np.argmax(sub, axis=1)[strong_mask].tolist())) if bool(np.any(strong_mask)) else 0
            )
        else:
            frac_tie_active = 0.0
            strong_speakers = 0

        sec_extra = 0
        if has_sec:
            sec_text = project_secondary_text(sec_words, start_ms, end_ms)
            sec_k = to_kana_reading(sec_text)
            if sec_k:
                prev_k = kana_by_pos[pos - 1] if pos > 0 else ""
                next_k = kana_by_pos[pos + 1] if pos + 1 < len(kana_by_pos) else ""
                window_pri_k = prev_k + kana_by_pos[pos] + next_k
                if window_pri_k:
                    matched = sum(
                        blk.size
                        for blk in difflib.SequenceMatcher(None, sec_k, window_pri_k, autojunk=False).get_matching_blocks()
                    )
                else:
                    matched = 0
                sec_extra = max(0, len(sec_k) - matched)

        if sec_extra >= 3 and (strong_speakers >= 2 or frac_tie_active >= 0.15):
            score = 3.0 + min(sec_extra, 10) * 0.2 + frac_tie_active
        elif sec_extra >= 5:
            score = 2.5 + min(sec_extra, 10) * 0.2
        elif strong_speakers >= 2 and frac_tie_active >= 0.15 and (end_ms - start_ms) >= 750:
            score = 2.0 + frac_tie_active * 2.0
        else:
            continue
        scored[cid] = round(score, 4)

    resolved_max = max(80, min(160, len(cids) // 5)) if max_cues is None else int(max_cues)
    if resolved_max > 0 and len(scored) > resolved_max:
        top_pairs = sorted(scored.items(), key=lambda kv: (-kv[1], int(kv[0])))[:resolved_max]
        return dict(sorted(top_pairs, key=lambda kv: int(kv[0])))
    return scored


__all__ = [
    "DUAL_ASR_SUSPECT_TYPE",
    "annotate_translated_with_dual_asr",
    "collect_dual_asr_hints",
    "is_phonetic_mismatch",
    "project_secondary_text",
    "select_overlap_hotspot_ids",
    "semi_global_edit_distance",
    "to_kana_reading",
]
