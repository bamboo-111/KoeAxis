"""Pure deterministic speaker cache reader and cue speaker assignment (zero torch/model loads)."""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from modules.official.common.program_rules import GENERIC, ProgramRules

import numpy as np

LOGGER = logging.getLogger(__name__)

STEP = 0.01
CACHE_VERSION = 2

DEFAULT_MIN_MARGIN = 0.1
DEFAULT_REPEAT_MARGIN: float | None = 0.08
DEFAULT_OTHERS_THRESHOLD = 0.27
UNSURE_MARGIN = 0.05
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
    prototypes: dict[str, np.ndarray] | None = None
    prototype_agg: str = "max"

    def subset(self, names: list[str]) -> "Enrollment":
        index = [self.members.index(name) for name in names]
        sub_protos = (
            {name: self.prototypes[name] for name in names if name in self.prototypes}
            if self.prototypes is not None
            else None
        )
        return Enrollment(
            list(names),
            self.centroids[index],
            self.model,
            self.win,
            self.hop,
            self.digest,
            self.ass,
            prototypes=sub_protos,
            prototype_agg=self.prototype_agg,
        )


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
    """Hash of what the scores depend on (centroids, prototypes, model, windows), not display settings."""
    keyed = {k: data.get(k) for k in ("members", "model", "weights", "win", "hop")}
    if "prototypes" in data:
        keyed["prototypes"] = data.get("prototypes")
        keyed["prototype_agg"] = data.get("prototype_agg", "max")
    return hashlib.sha256(json.dumps(keyed, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def load_enrollment(path: Path | str) -> Enrollment:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    members = [str(name) for name in data["members"]]
    centroids = np.asarray([data["members"][name] for name in members], dtype=np.float32)
    if centroids.ndim != 2 or not len(members):
        raise ValueError(f"Speaker enrollment {path} has no member centroids")
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    raw_protos = data.get("prototypes")
    prototypes: dict[str, np.ndarray] | None = None
    if isinstance(raw_protos, dict) and raw_protos:
        dim = centroids.shape[1]
        prototypes = {}
        for idx, name in enumerate(members):
            mat = np.asarray(raw_protos[name] if name in raw_protos else [centroids[idx]], dtype=np.float32)
            if mat.ndim == 1:
                mat = mat[None, :]
            if mat.ndim != 2 or mat.shape[1] != dim or not len(mat):
                raise ValueError(f"Speaker enrollment {path} has invalid prototypes for {name}")
            mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
            prototypes[name] = mat
    prototype_agg = str(data.get("prototype_agg") or "max").strip().lower()
    return Enrollment(
        members=members,
        centroids=centroids,
        model=str(data.get("model", "redimnet_m")),
        win=float(data.get("win", 0.75)),
        hop=float(data.get("hop", 0.2)),
        digest=_voiceprint_digest(data),
        ass=data.get("ass") if isinstance(data.get("ass"), dict) else {},
        prototypes=prototypes,
        prototype_agg=prototype_agg,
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
    span_margin: float = 0.0  # Corroboration for the ASS note, never for speaker changes.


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


_POLITE_REPEAT_KEY_RE = re.compile(r"(?:ありがとう|こんにちは|こんばんは|お疲れ様|お願い)")
_COUNT_IN_RE = re.compile(r"^[\s「『]*せー?の[\s、，！!]*")
_HANDOFF_ZH_SEPS_RE = re.compile(r"(?:和|与|、|\s+)")
_SENO_ZH_RE = re.compile(r"^(\s*(?:预备|准备|一二|来)[!！。、，,\s]*)(.+)$")


def _signoff_offset(text: str, program: ProgramRules) -> int:
    lead = _COUNT_IN_RE.match(text)
    return lead.end() if lead and text.startswith(program.signoffs, lead.end()) else 0


def _deterministic_handoff_cut_offsets(text: str, members: Sequence[str], program: ProgramRules = GENERIC) -> list[int]:
    """Find name handoffs and configured sign-offs, without rewriting names."""
    offsets: list[int] = []
    if len(members) >= 2 and text:
        clean_members = [m for m in members if m != OTHERS_SPEAKER]
        for ma in clean_members:
            pat_a = "|".join(map(re.escape, program.names_for(ma)))
            for mb in clean_members:
                if mb == ma:
                    continue
                pat_b = "|".join(map(re.escape, program.names_for(mb)))
                rx = re.compile(rf"(?:{pat_a})と[\s、，]*(?=(?:{pat_b})(?:です|でした))")
                for m in rx.finditer(text):
                    pos = m.end()
                    if 0 < pos < len(text) and text[pos:].strip():
                        offsets.append(pos)
    if pos := _signoff_offset(text, program):
        offsets.append(pos)
    return sorted(set(offsets))


def _split_bilingual_pair_text(orig_left: str, orig_right: str, translated: str, members: Sequence[str],
                               program: ProgramRules = GENERIC) -> tuple[str, str]:
    zh = str(translated or "").strip()
    if not zh:
        return "", ""
    if _signoff_offset(orig_left + orig_right, program):
        m_zh = _SENO_ZH_RE.match(zh)
        if m_zh and m_zh.group(2).strip():
            return m_zh.group(1).strip(" ，,、"), m_zh.group(2).strip()
    # Two-member `<A>と` / `<B>です(でした)` handoff (match kanji or kana aliases of member B)
    clean_members = [m for m in members if m != OTHERS_SPEAKER]
    for mb in clean_members:
        aliases_b = program.names_for(mb)
        if any(a in orig_right for a in aliases_b) and mb in zh:
            idx = zh.rfind(mb)
            if idx > 0:
                left_zh = zh[:idx].rstrip()
                right_zh = zh[idx:].strip()
                if left_zh and right_zh:
                    return left_zh, right_zh
    # Repeated phrase or multi-clause whitespace/comma split
    parts = [p.strip() for p in re.split(r"[\s，,、]+", zh) if p.strip()]
    if len(parts) == 2:
        return parts[0], parts[1]
    if len(parts) > 2:
        total = max(1, len(orig_left) + len(orig_right))
        ratio = len(orig_left) / total
        target_chars = round(len(zh) * ratio)
        best_split = 1
        acc = 0
        best_diff = 10**9
        for idx in range(1, len(parts)):
            acc += len(parts[idx - 1])
            diff = abs(acc - target_chars)
            if diff < best_diff:
                best_diff = diff
                best_split = idx
        return " ".join(parts[:best_split]), " ".join(parts[best_split:])
    if _POLITE_REPEAT_KEY_RE.search(orig_left) and _POLITE_REPEAT_KEY_RE.search(orig_right) and len(zh) <= 8:
        return zh, zh
    return zh, ""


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
        eff_margin = min(min_margin, 0.04) if _POLITE_REPEAT_KEY_RE.search(_key(token_texts[i:k])) else min_margin
        if left.speaker != right.speaker and min(left.margin, right.margin) >= eff_margin:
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
    track: SpeakerTrack | None = None
    active_indices: tuple[int, ...] = ()
    others_threshold: float | None = None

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
        applied_others_threshold: float | None = None
        if enable_others and OTHERS_SPEAKER not in effective_members:
            others_col = np.full((len(texts), 1), np.float32(threshold), dtype=np.float32)
            scores = np.hstack([scores, others_col]) if scores.size or len(effective_members) else others_col
            effective_members = [*effective_members, OTHERS_SPEAKER]
            applied_others_threshold = float(threshold)
        if repeat_margin is None:
            repeat_margin = DEFAULT_REPEAT_MARGIN
        return cls(
            effective_members,
            texts,
            times,
            scores,
            min_margin,
            repeat_margin,
            track=track,
            active_indices=tuple(indices),
            others_threshold=applied_others_threshold,
        )

    def _tokens_by_cue(self, cue_texts: Sequence[str]) -> tuple[dict[int, list[int]], list[tuple[int, int] | None]]:
        where = map_tokens_to_cues(self.token_texts, cue_texts)
        by_cue: dict[int, list[int]] = {}
        for i, hit in enumerate(where):
            if hit is not None:
                by_cue.setdefault(hit[0], []).append(i)
        return by_cue, where

    def _adjust_short_cue(
        self,
        cue_index: int,
        tids: list[int],
        base_labels: list[CueSpeaker],
    ) -> CueSpeaker:
        base = base_labels[cue_index]
        if (
            self.track is None
            or len(self.members) < 2
            or not self.active_indices
            or not tids
            or not base.speaker
            or base.speaker == OTHERS_SPEAKER
        ):
            return base
        start_ms = min(self.token_times[i][0] for i in tids)
        end_ms = max(self.token_times[i][1] for i in tids)
        dur = (end_ms - start_ms) / 1000.0
        if dur <= 0.0 or dur >= 0.85 or base.margin >= 0.05:
            return base
        prev_spk = base_labels[cue_index - 1].speaker if cue_index > 0 else ""
        next_spk = base_labels[cue_index + 1].speaker if cue_index + 1 < len(base_labels) else ""
        if prev_spk == base.speaker and next_spk == base.speaker:
            return base
        s, e = start_ms / 1000.0, end_ms / 1000.0
        idx_list = list(self.active_indices)
        sc = self.track.span_scores(s, e, pad=0.0)[idx_list].astype(np.float32)
        bg_l = self.track.span_scores(max(0.0, s - 1.5), max(0.0, s - 0.15), pad=0.0)[idx_list]
        bg_r = self.track.span_scores(e + 0.15, e + 1.5, pad=0.0)[idx_list]
        adj = sc - np.float32(0.25) * np.float32(0.5) * (bg_l + bg_r)
        if self.others_threshold is not None and OTHERS_SPEAKER in self.members:
            non_others = [i for i, m in enumerate(self.members) if m != OTHERS_SPEAKER]
            best = non_others[int(adj.argmax())] if non_others else int(adj.argmax())
        else:
            best = int(adj.argmax())
        return CueSpeaker(self.members[best], base.margin)

    def label_cues(self, cues: Sequence[Any]) -> list[CueSpeaker]:
        """Majority voice of each cue (mean token scores), with conservative short-cue refinement and span corroboration."""
        by_cue, _ = self._tokens_by_cue([str(c.text) for c in cues])
        base_labels = [cue_speaker(self.token_scores[by_cue.get(j, [])], self.members) for j in range(len(cues))]
        labels = []
        for j, cue in enumerate(cues):
            tids = by_cue.get(j, [])
            label = self._adjust_short_cue(j, tids, base_labels)
            if (
                len(tids) >= 2
                and 0 < label.margin < UNSURE_MARGIN
                and label.speaker == base_labels[j].speaker
                and label.speaker != OTHERS_SPEAKER
            ):
                label = self._corroborate_span(cue, tids, label)
            labels.append(label)
        return labels

    def _corroborate_span(self, cue: Any, tids: list[int], label: CueSpeaker) -> CueSpeaker:
        """Check equal-token voting against time-weighted voice and display spans."""
        if self.track is None or len(self.active_indices) < 2 or self.others_threshold is not None:
            return label
        start = min(self.token_times[i][0] for i in tids)
        end = max(self.token_times[i][1] for i in tids)
        if end - start < 500 or min(end, cue.end_time) - max(start, cue.start_time) < 500:
            return label
        margins = []
        for a, b in ((start, end), (cue.start_time, cue.end_time)):
            scores = self.track.span_scores(a / 1000, b / 1000, pad=0.0)[list(self.active_indices)]
            vote = cue_speaker(scores[None, :], self.members)
            if vote.speaker != label.speaker or not np.isfinite(vote.margin):
                return label
            margins.append(vote.margin)
        return CueSpeaker(label.speaker, label.margin, min(margins))

    def split_cues(
        self,
        cues: Sequence[Any],
        new_cue: Callable[[str, int, int], Any],
        *,
        voice_runs: bool = True,
        min_piece_ms: int = 0,
        program: ProgramRules = GENERIC,
    ) -> tuple[list[Any], int]:
        """Cut cues at confident speaker changes without slicing inside Japanese words or after opening brackets."""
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
            legal_offsets = _legal_speaker_cut_offsets(text)
            bounds: list[tuple[int, int, int]] = []
            last = 0
            for a2 in sorted(starts):
                chosen_idx = _resolve_legal_cut_token_index(a2, idx, where, text, last, legal_offsets)
                if chosen_idx is None:
                    continue
                pos = where[idx[chosen_idx]][1]  # type: ignore[index]
                if pos <= last or not text[last:pos].strip() or not text[pos:].strip():
                    continue
                bounds.append((pos, self.token_times[idx[chosen_idx - 1]][1], self.token_times[idx[chosen_idx]][0]))
                last = pos
            for hand_pos in _deterministic_handoff_cut_offsets(text, self.members, program):
                if any(abs(existing_pos - hand_pos) <= 2 for existing_pos, _, _ in bounds):
                    continue
                if not text[:hand_pos].strip() or not text[hand_pos:].strip():
                    continue
                tok_hit = next(
                    (
                        ti
                        for ti in range(1, len(idx))
                        if where[idx[ti]] is not None and abs(where[idx[ti]][1] - hand_pos) <= 1
                    ),
                    None,
                )
                if tok_hit is not None:
                    prev_end_ms = self.token_times[idx[tok_hit - 1]][1]
                    next_start_ms = self.token_times[idx[tok_hit]][0]
                else:
                    ratio = hand_pos / max(1, len(text))
                    cut_ms = int(cue.start_time) + round((int(cue.end_time) - int(cue.start_time)) * ratio)
                    prev_end_ms = cut_ms
                    next_start_ms = cut_ms
                bounds.append((hand_pos, prev_end_ms, next_start_ms))
            bounds.sort(key=lambda item: item[0])
            dedup_bounds: list[tuple[int, int, int]] = []
            prev_p = 0
            for pos, pe, ns in bounds:
                if pos > prev_p and text[prev_p:pos].strip() and text[pos:].strip():
                    dedup_bounds.append((pos, pe, ns))
                    prev_p = pos
            bounds = dedup_bounds
            if not bounds:
                out.append(cue)
                continue
            orig_zh = str(getattr(cue, "translated_text", "") or "").strip()
            start_char, start_ms = 0, int(cue.start_time)
            cue_end_ms = int(cue.end_time)
            piece_items: list[tuple[str, int, int]] = []
            for pos, prev_end, next_start in bounds:
                clamped_next = min(max(next_start, start_ms + 1), max(start_ms + 1, cue_end_ms - 1))
                end_ms = max(min(prev_end, clamped_next), start_ms + 1)
                piece_items.append((text[start_char:pos].strip(), start_ms, end_ms))
                start_char, start_ms = pos, min(max(clamped_next, end_ms), max(end_ms, cue_end_ms - 1))
            piece_items.append((text[start_char:].strip(), start_ms, max(cue_end_ms, start_ms + 1)))
            if min_piece_ms > 0 and any(pe - ps < min_piece_ms for _, ps, pe in piece_items):
                out.append(cue)
                continue
            cuts += len(piece_items) - 1
            if len(piece_items) == 2 and orig_zh:
                zh_l, zh_r = _split_bilingual_pair_text(piece_items[0][0], piece_items[1][0], orig_zh, self.members, program)
                piece_zhs = [zh_l, zh_r]
            else:
                piece_zhs = [orig_zh if i == 0 else "" for i in range(len(piece_items))] if orig_zh else [""] * len(piece_items)
            for (ptxt, ps, pe), pzh in zip(piece_items, piece_zhs, strict=True):
                created = new_cue(ptxt, ps, pe)
                if pzh and hasattr(created, "translated_text") and not getattr(created, "translated_text", ""):
                    created.translated_text = pzh
                out.append(created)
        return out, cuts


_SPEAKER_CUT_OPENERS = frozenset("「『（(【《〈“‘[")
_SPEAKER_CUT_PUNCT = frozenset("。！？!?、，,")


def _legal_speaker_cut_offsets(text: str) -> set[int] | None:
    if not text:
        return None
    try:
        from modules.official.common.bunsetsu import speaker_cut_offsets

        offsets = speaker_cut_offsets(text)
    except Exception:
        return None
    if offsets is None:
        return None
    legal = set(offsets)
    for idx in range(1, len(text)):
        if text[idx - 1] in _SPEAKER_CUT_PUNCT and text[idx] not in _SPEAKER_CUT_PUNCT:
            legal.add(idx)
        if text[idx - 1] in _SPEAKER_CUT_OPENERS:
            legal.discard(idx)
    return legal


def _resolve_legal_cut_token_index(
    candidate: int,
    idx: list[int],
    where: list[tuple[int, int] | None],
    text: str,
    last_pos: int,
    legal_offsets: set[int] | None,
) -> int | None:
    def _ok(tok_idx: int) -> bool:
        if not (1 <= tok_idx < len(idx)):
            return False
        hit = where[idx[tok_idx]]
        if hit is None:
            return False
        pos = hit[1]
        if pos <= last_pos or not text[last_pos:pos].strip() or not text[pos:].strip():
            return False
        if legal_offsets is None:
            return True
        return pos in legal_offsets

    if _ok(candidate):
        return candidate
    if legal_offsets is None:
        return None
    for dist in (1, 2):
        for step in (-dist, dist):
            alt = candidate + step
            if _ok(alt):
                return alt
    return None
