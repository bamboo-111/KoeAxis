"""Pure deterministic speaker cache reader and cue speaker assignment (zero torch/model loads)."""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

LOGGER = logging.getLogger(__name__)

STEP = 0.01
CACHE_VERSION = 2

DEFAULT_MIN_MARGIN = 0.1
DEFAULT_REPEAT_MARGIN: float | None = 0.08
DEFAULT_OTHERS_THRESHOLD = 0.27
OTHERS_SPEAKER = "others"
ALLOW_OTHERS_ENV = "KOEAXIS_ALLOW_OTHERS"
ACTIVE_SPEAKERS_ENV = "KOEAXIS_ACTIVE_SPEAKERS"
UNKNOWN = ""


def resolve_speaker_runtime_options(
    track_members: Sequence[str],
    *,
    allow_others: bool | None = None,
    others_threshold: float | None = None,
    active_speakers: Sequence[str] | None = None,
) -> tuple[list[int], list[str], bool, float]:
    """Resolve active enrolled member indices and open-set `others` configuration."""
    if allow_others is None:
        raw_allow = str(os.environ.get(ALLOW_OTHERS_ENV, "") or "").strip().lower()
        allow = raw_allow in ("1", "true", "yes", "on")
    else:
        allow = bool(allow_others)
    thresh = float(DEFAULT_OTHERS_THRESHOLD if others_threshold is None else others_threshold)
    requested: list[str]
    if active_speakers is not None:
        requested = [str(x).strip() for x in active_speakers if str(x).strip()]
    else:
        raw_active = str(os.environ.get(ACTIVE_SPEAKERS_ENV, "") or "").strip()
        requested = [x.strip() for x in raw_active.replace("，", ",").split(",") if x.strip()]
    if requested:
        allowed = set(requested)
        indices = [i for i, m in enumerate(track_members) if m in allowed]
        if not indices:
            indices = list(range(len(track_members)))
    else:
        indices = list(range(len(track_members)))
    members = [str(track_members[i]) for i in indices]
    return indices, members, allow, thresh


@dataclass
class Enrollment:
    members: list[str]
    centroids: np.ndarray  # (members, dim), L2-normalised
    model: str = "redimnet_m"
    win: float = 0.75
    hop: float = 0.2
    digest: str = ""
    ass: dict[str, Any] = field(default_factory=dict)

    def subset(self, names: list[str]) -> "Enrollment":
        index = [self.members.index(name) for name in names]
        return Enrollment(list(names), self.centroids[index], self.model, self.win, self.hop, self.digest, self.ass)


@dataclass
class SpeakerTrack:
    members: list[str]
    scores: np.ndarray  # (frames, members) mean cosine cosine scores
    step: float = STEP
    info: dict[str, Any] = field(default_factory=dict)

    def span_scores(self, start_s: float, end_s: float, pad: float = 0.05) -> np.ndarray:
        """Mean member scores over [start - pad, end + pad] (zeros outside the audio)."""
        n = len(self.scores)
        a = max(int((start_s - pad) / self.step), 0)
        b = min(max(int((end_s + pad) / self.step) + 1, a + 1), n)
        if b <= a:
            return np.zeros(len(self.members), np.float32)
        return self.scores[a:b].astype(np.float32).mean(0)

    def save(self, path: Path, key: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(
            tmp,
            scores=self.scores.astype(np.float16),
            members=np.array(self.members),
            step=self.step,
            meta=json.dumps({"key": key, "info": self.info}, ensure_ascii=False),
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, key: dict[str, Any] | None = None) -> "SpeakerTrack | None":
        """The cached track, or None when missing, unreadable, or key mismatches."""
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                if key is not None and meta.get("key") != key:
                    return None
                return cls(
                    [str(m) for m in z["members"]],
                    z["scores"].astype(np.float32),
                    float(z["step"]),
                    meta.get("info") or {},
                )
        except (OSError, ValueError, KeyError) as exc:
            LOGGER.warning("Ignoring unreadable speaker score cache %s: %s", path, exc)
            return None


def speaker_scores_path(manifests_dir: Path) -> Path:
    return manifests_dir / "speaker_scores.npz"


def _voiceprint_digest(data: dict[str, Any]) -> str:
    """Hash of what the scores depend on (centroids, model, windows), not display settings."""
    keyed = {k: data.get(k) for k in ("members", "model", "weights", "win", "hop")}
    return hashlib.sha256(json.dumps(keyed, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def load_enrollment(path: Path | str) -> Enrollment:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    members = [str(name) for name in data["members"]]
    centroids = np.asarray([data["members"][name] for name in members], dtype=np.float32)
    if centroids.ndim != 2 or not len(members):
        raise ValueError(f"Speaker enrollment {path} has no member centroids")
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    return Enrollment(
        members=members,
        centroids=centroids,
        model=str(data.get("model", "redimnet_m")),
        win=float(data.get("win", 0.75)),
        hop=float(data.get("hop", 0.2)),
        digest=_voiceprint_digest(data),
        ass=data.get("ass") if isinstance(data.get("ass"), dict) else {},
    )


def cache_key(audio_path: Path | str, enrollment: Enrollment, speakers: list[str] | None) -> dict[str, Any]:
    stat = Path(audio_path).stat()
    return {
        "version": CACHE_VERSION,
        "audio_size": stat.st_size,
        "audio_mtime_ns": stat.st_mtime_ns,
        "enrollment": enrollment.digest,
        "speakers": list(speakers or []),
    }


def load_cached_speaker_track(
    audio_path: Path | str,
    manifests_dir: Path,
    enrollment_path: Path | str,
    *,
    speakers: list[str] | None = None,
) -> SpeakerTrack | None:
    """Strictly load precomputed speaker_scores.npz when key matches; never compute embeddings."""
    enrollment = load_enrollment(enrollment_path)
    key = cache_key(audio_path, enrollment, speakers)
    return SpeakerTrack.load(speaker_scores_path(manifests_dir), key)


@dataclass(frozen=True)
class CueSpeaker:
    speaker: str  # UNKNOWN when there are no scored tokens
    margin: float  # best minus runner-up mean score; < min_margin means "not sure"


def _norm_chars(text: str) -> list[tuple[str, int]]:
    """(normalised char, index in text) for alphanumeric content of text (NFKC + casefold)."""
    out = []
    for index, ch in enumerate(text):
        for n in unicodedata.normalize("NFKC", ch).casefold():
            if n.isalnum():
                out.append((n, index))
    return out


def map_tokens_to_cues(token_texts: Sequence[str], cue_texts: Sequence[str]) -> list[tuple[int, int] | None]:
    """For each token: (cue index, position in that cue's text of token's first matched char), or None."""
    tchars, towner = [], []
    for i, text in enumerate(token_texts):
        chars = _norm_chars(text)
        tchars += [c for c, _ in chars]
        towner += [i] * len(chars)
    cchars, cref = [], []
    for j, text in enumerate(cue_texts):
        for c, pos in _norm_chars(text):
            cchars.append(c)
            cref.append((j, pos))
    votes: list[dict[int, list[int]]] = [{} for _ in token_texts]
    matcher = difflib.SequenceMatcher(None, tchars, cchars, autojunk=False)
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            j, pos = cref[b + k]
            votes[towner[a + k]].setdefault(j, []).append(pos)
    lengths = [len(_norm_chars(text)) for text in token_texts]
    out: list[tuple[int, int] | None] = []
    for i, vote in enumerate(votes):
        if not vote:
            out.append(None)
            continue
        j = max(vote, key=lambda c: len(vote[c]))
        out.append((j, min(vote[j])) if len(vote[j]) * 2 >= lengths[i] else None)
    return out


def _runs(labels: list[int]) -> list[tuple[int, int]]:
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((start, i))
            start = i
    return out


def _margin(scores: np.ndarray, member: int) -> float:
    if scores.shape[1] < 2:
        return float("inf")
    others = np.delete(scores, member, axis=1).max(1)
    return float((scores[:, member] - others).mean())


def vote_labels(scores: np.ndarray, min_margin: float = DEFAULT_MIN_MARGIN) -> list[int]:
    """Member index per token of one cue after merging unconfident runs into their neighbours."""
    labels = [int(row.argmax()) for row in scores]
    while True:
        runs = _runs(labels)
        if len(runs) <= 1:
            return labels
        weak = [(_margin(scores[a:b], labels[a]), a, b) for a, b in runs]
        weak = [item for item in weak if item[0] < min_margin]
        if not weak:
            return labels
        _, a, b = min(weak)
        k = runs.index((a, b))
        neighbours = [labels[runs[x][0]] for x in (k - 1, k + 1) if 0 <= x < len(runs)]
        mean = scores[a:b].mean(0)
        target = max(neighbours, key=lambda m: mean[m])
        labels[a:b] = [target] * (b - a)


def cue_speaker(scores: np.ndarray, members: Sequence[str]) -> CueSpeaker:
    if not len(scores):
        return CueSpeaker(UNKNOWN, 0.0)
    mean = scores.mean(0)
    best = int(mean.argmax())
    if len(members) < 2:
        return CueSpeaker(members[best], float("inf"))
    return CueSpeaker(members[best], float(mean[best] - np.delete(mean, best).max()))


def _key(texts: Sequence[str]) -> str:
    return "".join(c for text in texts for c, _ in _norm_chars(text))


def repeat_cuts(
    token_texts: Sequence[str],
    scores: np.ndarray,
    min_margin: float,
    *,
    max_tokens: int = 8,
    min_chars: int = 3,
    similarity: float = 0.75,
) -> list[int]:
    """Token positions inside one cue where a repeated phrase is said again by somebody else."""
    n = len(token_texts)
    if scores.ndim != 2 or scores.shape[1] < 2 or n < 2:
        return []
    candidates: list[tuple[float, int, int, int]] = []
    for k in range(1, n):
        best: tuple[float, int, int] | None = None
        for i in range(max(0, k - max_tokens), k):
            a = _key(token_texts[i:k])
            if len(a) < min_chars:
                continue
            for m in range(k + 1, min(n, k + max_tokens) + 1):
                b = _key(token_texts[k:m])
                if len(b) < min_chars or len(b) > len(a) * 1.5 or len(a) > len(b) * 1.5:
                    continue
                quality = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
                if quality >= similarity and (best is None or quality + 0.1 * (a[0] == b[0]) > best[0]):
                    best = (quality + 0.1 * (a[0] == b[0]), i, m)
        if best is not None:
            candidates.append((best[0], k, best[1], best[2]))
    chosen: list[tuple[int, int, int]] = []
    for _, k, i, m in sorted(candidates, key=lambda item: (-item[0], item[1])):
        spacing = max(min_chars, min(len(_key(token_texts[i:k])), len(_key(token_texts[k:m]))) / 2)
        if all(len(_key(token_texts[min(k, o):max(k, o)])) >= spacing for o, _, _ in chosen):
            chosen.append((k, i, m))
    out: list[int] = []
    for k, i, m in chosen:
        left = cue_speaker(scores[i:k], range(scores.shape[1]))
        right = cue_speaker(scores[k:m], range(scores.shape[1]))
        if left.speaker != right.speaker and min(left.margin, right.margin) >= min_margin:
            out.append(k)
    return sorted(out)


@dataclass
class SpeakerAssigner:
    """Speaker decisions for one episode: word tokens (text, start_ms, end_ms) scored on a SpeakerTrack."""

    members: list[str]
    token_texts: list[str]
    token_times: list[tuple[int, int]]  # ms
    token_scores: np.ndarray  # (tokens, members)
    min_margin: float = DEFAULT_MIN_MARGIN
    repeat_margin: float | None = DEFAULT_REPEAT_MARGIN

    @classmethod
    def from_track(
        cls,
        track: Any,
        tokens: Sequence[Any],
        min_margin: float = DEFAULT_MIN_MARGIN,
        pad: float = 0.05,
        repeat_margin: float | None = None,
        *,
        allow_others: bool | None = None,
        others_threshold: float | None = None,
        active_speakers: Sequence[str] | None = None,
    ) -> "SpeakerAssigner":
        texts = [str(t.text) for t in tokens]
        times = [(int(t.start_time), int(t.end_time)) for t in tokens]
        indices, effective_members, enable_others, threshold = resolve_speaker_runtime_options(
            track.members,
            allow_others=allow_others,
            others_threshold=others_threshold,
            active_speakers=active_speakers,
        )
        raw_scores = np.zeros((len(texts), len(track.members)), np.float32)
        for i, (start, end) in enumerate(times):
            raw_scores[i] = track.span_scores(start / 1000, end / 1000, pad)
        scores = raw_scores[:, indices] if indices else np.zeros((len(texts), 0), np.float32)
        if enable_others and OTHERS_SPEAKER not in effective_members:
            others_col = np.full((len(texts), 1), np.float32(threshold), dtype=np.float32)
            scores = np.hstack([scores, others_col]) if scores.size or len(effective_members) else others_col
            effective_members = [*effective_members, OTHERS_SPEAKER]
        if repeat_margin is None:
            repeat_margin = DEFAULT_REPEAT_MARGIN
        return cls(effective_members, texts, times, scores, min_margin, repeat_margin)

    def _tokens_by_cue(self, cue_texts: Sequence[str]) -> tuple[dict[int, list[int]], list[tuple[int, int] | None]]:
        where = map_tokens_to_cues(self.token_texts, cue_texts)
        by_cue: dict[int, list[int]] = {}
        for i, hit in enumerate(where):
            if hit is not None:
                by_cue.setdefault(hit[0], []).append(i)
        return by_cue, where

    def label_cues(self, cues: Sequence[Any]) -> list[CueSpeaker]:
        """Majority voice of each cue (mean token scores), with its margin."""
        by_cue, _ = self._tokens_by_cue([str(c.text) for c in cues])
        return [cue_speaker(self.token_scores[by_cue.get(j, [])], self.members) for j in range(len(cues))]

    def split_cues(
        self,
        cues: Sequence[Any],
        new_cue: Callable[[str, int, int], Any],
        *,
        voice_runs: bool = True,
    ) -> tuple[list[Any], int]:
        """Cut cues at confident speaker changes. new_cue(text, start_ms, end_ms) builds a piece."""
        if len(self.members) < 2:
            return list(cues), 0
        by_cue, where = self._tokens_by_cue([str(c.text) for c in cues])
        out: list[Any] = []
        cuts = 0
        for j, cue in enumerate(cues):
            idx = by_cue.get(j, [])
            text = str(cue.text)
            labels = vote_labels(self.token_scores[idx], self.min_margin) if idx and voice_runs else []
            starts = {a for a, _ in _runs(labels)[1:]}
            if self.repeat_margin is not None and idx:
                texts = [self.token_texts[i] for i in idx]
                runs = set(starts)
                for k in repeat_cuts(texts, self.token_scores[idx], self.repeat_margin):
                    if all(len(_key(texts[min(k, s):max(k, s)])) >= 3 for s in runs):
                        starts.add(k)
            bounds: list[tuple[int, int, int]] = []
            last = 0
            for a2 in sorted(starts):
                pos = where[idx[a2]][1]  # type: ignore[index]
                if pos <= last or not text[last:pos].strip() or not text[pos:].strip():
                    continue
                bounds.append((pos, self.token_times[idx[a2 - 1]][1], self.token_times[idx[a2]][0]))
                last = pos
            if not bounds:
                out.append(cue)
                continue
            start_char, start_ms = 0, int(cue.start_time)
            for pos, prev_end, next_start in bounds:
                end_ms = max(min(prev_end, next_start), start_ms + 1)
                out.append(new_cue(text[start_char:pos].strip(), start_ms, end_ms))
                start_char, start_ms = pos, max(next_start, end_ms)
                cuts += 1
            out.append(new_cue(text[start_char:].strip(), start_ms, max(int(cue.end_time), start_ms + 1)))
        return out, cuts
