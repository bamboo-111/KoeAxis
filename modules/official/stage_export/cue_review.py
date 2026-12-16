"""Bounded CPU re-scoring of uncertain, non-overlapping speaker cues."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from modules.official.common.speaker_assign import (
    DEFAULT_OTHERS_THRESHOLD, SpeakerTrack, load_enrollment,
)
from modules.official.stage_export.speaker_export import UNSURE_MARGIN
from modules.official.stage_speaker import voiceprint

SHIFTS_MS = (0, -40, 40)


def active_pair(track: SpeakerTrack, start_ms: int, end_ms: int) -> list[int]:
    """Reject guest boundaries even if the mean score would hide the transition."""
    a = int(start_ms / (track.step * 1000))
    b = int(end_ms / (track.step * 1000)) + 1
    if a < 0 or b > len(track.scores) or a >= b:
        return []
    frames = track.scores[a:b]
    active = frames != voiceprint.BLOCKED_SCORE
    if not np.isfinite(frames).all() or not np.all(active == active[0]):
        return []
    indices = np.flatnonzero(active[0]).tolist()
    return indices if len(indices) == 2 else []


def stable_alternative(scores: np.ndarray, current: int) -> int | None:
    """Scores are for the two active members only. Never round before gating."""
    if scores.shape != (len(SHIFTS_MS), 2) or not np.isfinite(scores).all():
        return None
    other = 1 - current
    if (np.all(scores[:, other] >= DEFAULT_OTHERS_THRESHOLD)
            and np.all(scores[:, other] - scores[:, current] >= UNSURE_MARGIN)):
        return other
    return None


@contextmanager
def limited_threads():
    import torch

    original = torch.get_num_threads()
    try:
        if original > 4:
            torch.set_num_threads(4)
        yield
    finally:
        if original > 4:
            torch.set_num_threads(original)


def review_cues(audio: Path, track: SpeakerTrack, enrollment_path: Path, pending: list[dict],
                overlays: list[tuple[int, int]], weights: str | None = None) -> dict:
    enrollment = load_enrollment(enrollment_path).subset(track.members)
    if enrollment.model != "redimnet_m":
        raise ValueError("This probe only supports ReDimNet-M enrollments")
    samples = voiceprint.read_wav_16k(audio) if pending else np.empty(0)
    samples_per_ms = voiceprint.SAMPLE_RATE // 1000
    model = None
    checked = 0
    candidates = []
    for cue in pending:
        start, end = cue["s_ms"], cue["e_ms"]
        left, right = start + min(SHIFTS_MS), end + max(SHIFTS_MS)
        if not 500 <= end - start <= 3000 or left < 0 or right * samples_per_ms > len(samples):
            continue
        if any(a < right and b > left for a, b in overlays):
            continue
        pair = active_pair(track, left, right)
        current = track.members.index(cue["current"]) if cue["current"] in track.members else None
        if current not in pair:
            continue
        if model is None:
            model = voiceprint.load_redimnet(weights=weights, device="cpu")
        clips = np.concatenate([
            samples[(start + d) * samples_per_ms:(end + d) * samples_per_ms] for d in SHIFTS_MS
        ])
        # window_embeddings truncates seconds to integer samples. Round toward
        # the next float so an exact crop never loses one sample to conversion.
        window = float(np.nextafter((end - start) / 1000, np.inf))
        embeddings = voiceprint.window_embeddings(clips, model, win=window, hop=window, device="cpu")
        scores = voiceprint.score_windows(embeddings, enrollment)[:, pair]
        checked += 1
        old = pair.index(current)
        alternative = stable_alternative(scores, old)
        if alternative is None:
            continue
        candidates.append({
            "cue_id": cue["id"], "start_ms": start, "end_ms": end, "ja": cue["ja"],
            "current": track.members[current], "alternative": track.members[pair[alternative]],
            "top_scores": scores[:, alternative].astype(float).round(6).tolist(),
            "margins": (scores[:, alternative] - scores[:, old]).astype(float).round(6).tolist(),
        })
    return {"schema": "cue-speaker-probe/v1", "shifts_ms": list(SHIFTS_MS), "pending": len(pending),
            "checked": checked, "candidates": candidates}
