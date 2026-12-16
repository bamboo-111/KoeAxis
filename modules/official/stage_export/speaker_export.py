"""Pure deterministic speaker cache reader, cue speaker assignment, and ASS formatting (zero torch/model loads)."""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from modules.official.common.program_rules import GENERIC, ProgramRules

import numpy as np

from modules.official.common.asr_data import VALID_LANGUAGE_MODES, format_bilingual_subtitle
from modules.official.common.speaker_assign import (
    DEFAULT_OTHERS_THRESHOLD,
    OTHERS_SPEAKER,
    _POLITE_REPEAT_KEY_RE,
    _deterministic_handoff_cut_offsets,
    _split_bilingual_pair_text,
    resolve_speaker_runtime_options,
)
from modules.official.common.text_utils import clean_subtitle_text

LOGGER = logging.getLogger(__name__)

STEP = 0.01
CACHE_VERSION = 2

DEFAULT_MIN_MARGIN = 0.1
DEFAULT_REPEAT_MARGIN: float | None = 0.08
UNKNOWN = ""

SPEAKER_UNSURE = "说话人待确认"
SPEAKER_UNISON_NAME = "齐声"
SPEAKER_OVERLAP_NAME = "重叠"
UNSURE_MARGIN = 0.05
DEFAULT_STYLE_NAME = "Default"
STYLE_FORMAT = (
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
    "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
    "MarginV, Encoding"
)
FALLBACK_STYLE = "{name},思源黑体 Heavy,80,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,4,1.2,2,10,10,10,1"
OTHERS_STYLE = "others,思源黑体 Heavy,72,&H00F2F4F8,&H000000FF,&H00181C24,&H64000000,0,0,0,0,100,100,0,0,1,3.2,1.0,2,20,20,18,1"
EVENT_FORMAT = "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"


@dataclass
class Enrollment:
    members: list[str]
    centroids: np.ndarray
    model: str = "redimnet_m"
    win: float = 0.75
    hop: float = 0.2
    digest: str = ""
    ass: dict[str, Any] = field(default_factory=dict)
    prototypes: dict[str, np.ndarray] | None = None
    prototype_agg: str = "max"


@dataclass
class SpeakerTrack:
    members: list[str]
    scores: np.ndarray
    step: float = STEP
    info: dict[str, Any] = field(default_factory=dict)

    def span_scores(self, start_s: float, end_s: float, pad: float = 0.05) -> np.ndarray:
        n = len(self.scores)
        a = max(int((start_s - pad) / self.step), 0)
        b = min(max(int((end_s + pad) / self.step) + 1, a + 1), n)
        if b <= a:
            return np.zeros(len(self.members), np.float32)
        return self.scores[a:b].astype(np.float32).mean(0)

    @classmethod
    def load(cls, path: Path, key: dict[str, Any] | None = None) -> "SpeakerTrack | None":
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
) -> SpeakerTrack:
    """Load precomputed speaker_scores.npz if its key matches audio & enrollment, else fail closed."""
    enrollment = load_enrollment(enrollment_path)
    key = cache_key(audio_path, enrollment, speakers)
    path = speaker_scores_path(manifests_dir)
    track = SpeakerTrack.load(path, key)
    if track is None:
        raise RuntimeError("speaker cache mismatch; refusing unguarded model load")
    return track


@dataclass(frozen=True)
class CueSpeaker:
    speaker: str
    margin: float
    span_margin: float = 0.0  # Corroboration for the ASS note, never for speaker changes.


def _norm_chars(text: str) -> list[tuple[str, int]]:
    out = []
    for index, ch in enumerate(text):
        for n in unicodedata.normalize("NFKC", ch).casefold():
            if n.isalnum():
                out.append((n, index))
    return out


def map_tokens_to_cues(token_texts: Sequence[str], cue_texts: Sequence[str]) -> list[tuple[int, int] | None]:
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
        left, right = cue_speaker(scores[i:k], range(scores.shape[1])), cue_speaker(scores[k:m], range(scores.shape[1]))
        eff_margin = min(min_margin, 0.04) if _POLITE_REPEAT_KEY_RE.search(_key(token_texts[i:k])) else min_margin
        if left.speaker != right.speaker and min(left.margin, right.margin) >= eff_margin:
            out.append(k)
    return sorted(out)


@dataclass
class SpeakerAssigner:
    members: list[str]
    token_texts: list[str]
    token_times: list[tuple[int, int]]
    token_scores: np.ndarray
    min_margin: float = DEFAULT_MIN_MARGIN
    repeat_margin: float | None = DEFAULT_REPEAT_MARGIN
    track: SpeakerTrack | None = None
    active_indices: tuple[int, ...] = ()
    others_threshold: float | None = None

    @classmethod
    def from_track(
        cls,
        track: SpeakerTrack,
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
        by_cue, _ = self._tokens_by_cue([str(c.text) for c in cues])
        base_labels = [cue_speaker(self.token_scores[by_cue.get(j, [])], self.members) for j in range(len(cues))]
        labels = []
        for j, cue in enumerate(cues):
            tids = by_cue.get(j, [])
            label = self._adjust_short_cue(j, tids, base_labels)
            if (len(tids) >= 2 and 0 < label.margin < UNSURE_MARGIN
                    and label.speaker == base_labels[j].speaker and label.speaker != OTHERS_SPEAKER):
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
        from modules.official.stage_split.splitter_bunsetsu import speaker_cut_offsets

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


def _style_name(style_line: str) -> str:
    return style_line.split(":", 1)[1].split(",", 1)[0].strip()


def member_styles(members: Sequence[str], configured: dict[str, str]) -> dict[str, str]:
    out = {}
    for index, member in enumerate(members, 1):
        line = configured.get(member)
        if line:
            out[member] = line
        elif member == OTHERS_SPEAKER:
            out[member] = "Style: " + OTHERS_STYLE
        else:
            out[member] = "Style: " + FALLBACK_STYLE.format(name=f"{index}.{member}")
    return out


def _ass_time(ms: int) -> str:
    cs = max(int(round(ms / 10)), 0)
    hours, rest = divmod(cs, 360000)
    minutes, rest = divmod(rest, 6000)
    seconds, cs = divmod(rest, 100)
    return f"{hours}:{minutes:02}:{seconds:02}.{cs:02}"


def _ass_text(text: str) -> str:
    lines = [line.strip() for line in str(text or "").replace("\r", "").split("\n")]
    joined = r"\N".join(line for line in lines if line)
    return joined.replace("{", "｛").replace("}", "｝")


_UNISON_PUNCT_RE = re.compile(r"[\s\u3000。、，,！？!?.・…「」『』（）()【】《》〈〉\-—~〜～]+")
_UNISON_CHEER_RE = re.compile(r"^(?:フレー|フレ)+$|^(?:フレー|フレ)+.{1,16}(?:さん|ちゃん|くん)$")


def _normalize_unison_text(text: str) -> str:
    return _UNISON_PUNCT_RE.sub("", unicodedata.normalize("NFKC", str(text or "")))


def _is_signoff(text: str, program: ProgramRules) -> bool:
    return any(text in (word, word + "ー", word + "さま") for word in program.signoffs)


def _station_jingle_component_count(folded: str, program: ProgramRules) -> int:
    """Return >0 component count if `folded` is completely formed by concatenating station jingle parts."""
    if not program.jingle_parts or not folded or len(folded) > 32:
        return 0
    memo: dict[int, int] = {len(folded): 0}

    def _solve(pos: int) -> int:
        if pos in memo:
            return memo[pos]
        best = -1
        for part in program.jingle_parts:
            if folded.startswith(part, pos):
                sub = _solve(pos + len(part))
                if sub >= 0:
                    best = max(best, 1 + sub)
        memo[pos] = best
        return best

    res = _solve(0)
    return res if res > 0 else 0


def is_fixed_unison_cue(segments: Sequence[Any], index: int, program: ProgramRules = GENERIC) -> bool:
    """Return True when a cue matches a fixed program unison jingle, sign-off, or cheer."""
    if not (0 <= index < len(segments)):
        return False
    seg = segments[index]
    norm = _normalize_unison_text(getattr(seg, "text", ""))
    if not norm:
        return False
    folded = norm.casefold()
    start_ms = int(getattr(seg, "start_time", 0) or 0)
    end_ms = int(getattr(seg, "end_time", 0) or 0)
    if norm in program.bumpers:
        if len(segments) == 1 or start_ms <= 45000:
            return True
        if index > 0:
            prev = segments[index - 1]
            prev_folded = _normalize_unison_text(getattr(prev, "text", "")).casefold()
            if _station_jingle_component_count(prev_folded, program) and start_ms - int(getattr(prev, "end_time", 0) or 0) <= 3500:
                return True
        if index + 1 < len(segments):
            nxt = segments[index + 1]
            nxt_folded = _normalize_unison_text(getattr(nxt, "text", "")).casefold()
            if _station_jingle_component_count(nxt_folded, program) and int(getattr(nxt, "start_time", 0) or 0) - end_ms <= 3500:
                return True
        left_isolated = index == 0 or (start_ms - int(getattr(segments[index - 1], "end_time", 0) or 0)) >= 1500
        right_isolated = (
            index + 1 == len(segments) or (int(getattr(segments[index + 1], "start_time", 0) or 0) - end_ms) >= 1500
        )
        return left_isolated and right_isolated
    jingle_parts = _station_jingle_component_count(folded, program)
    if jingle_parts > 0:
        if start_ms <= 45000:
            return True
        if jingle_parts >= 2 and len(norm) >= 15 and any(anchor in folded for anchor in program.jingle_anchors):
            return True
        head = index
        while head > 0:
            prev = segments[head - 1]
            prev_folded = _normalize_unison_text(getattr(prev, "text", "")).casefold()
            gap = int(getattr(segments[head], "start_time", 0) or 0) - int(getattr(prev, "end_time", 0) or 0)
            if _station_jingle_component_count(prev_folded, program) and gap <= 3000:
                head -= 1
            else:
                break
        if head == 0:
            return True
        head_gap = int(getattr(segments[head], "start_time", 0) or 0) - int(getattr(segments[head - 1], "end_time", 0) or 0)
        if head_gap >= 1500:
            return True
        tail = index
        while tail + 1 < len(segments):
            nxt = segments[tail + 1]
            nxt_folded = _normalize_unison_text(getattr(nxt, "text", "")).casefold()
            gap = int(getattr(nxt, "start_time", 0) or 0) - int(getattr(segments[tail], "end_time", 0) or 0)
            if nxt_folded in program.bumpers and gap <= 3500:
                return True
            if _station_jingle_component_count(nxt_folded, program) and gap <= 3000:
                tail += 1
            else:
                break
        return False
    if start_ms <= 45000 and norm in program.openings:
        return True
    if len(norm) <= 14 and norm.startswith("せーの") and any(word in norm for word in program.signoffs):
        return True
    if len(norm) <= 10 and norm.startswith(program.signoffs):
        if index > 0:
            prev = segments[index - 1]
            prev_norm = _normalize_unison_text(getattr(prev, "text", ""))
            prev_gap = start_ms - int(getattr(prev, "end_time", 0) or 0)
            if prev_norm == "せーの" and prev_gap <= 2500:
                return True
        if _is_signoff(folded, program):
            return True
    if len(norm) <= 24 and _UNISON_CHEER_RE.match(norm):
        return True
    if len(norm) <= 28 and "頑張る" in norm and (norm.endswith("大好きだ") or norm.endswith("大好きだー")):
        return True
    return False


def _is_solo_high_margin_signoff(segments: Sequence[Any], index: int, label: Any, program: ProgramRules) -> bool:
    if len(segments) <= 1 or float(getattr(label, "margin", 0.0) or 0.0) < 0.11:
        return False
    seg = segments[index]
    folded = _normalize_unison_text(getattr(seg, "text", "")).casefold()
    if not _is_signoff(folded, program):
        return False
    if index > 0:
        prev = segments[index - 1]
        prev_norm = _normalize_unison_text(getattr(prev, "text", ""))
        prev_gap = int(getattr(seg, "start_time", 0) or 0) - int(getattr(prev, "end_time", 0) or 0)
        if prev_norm == "せーの" and prev_gap <= 2500:
            return False
    return True


def _is_solo_high_margin_opening(segments: Sequence[Any], index: int, label: Any, program: ProgramRules) -> bool:
    if len(segments) <= 1 or float(getattr(label, "margin", 0.0) or 0.0) < 0.14:
        return False
    norm = _normalize_unison_text(getattr(segments[index], "text", ""))
    return norm in program.openings


def _is_solo_high_margin_jingle(segments: Sequence[Any], index: int, label: Any, program: ProgramRules) -> bool:
    if len(segments) <= 1 or not (0 <= index < len(segments)):
        return False
    seg = segments[index]
    start_ms = int(getattr(seg, "start_time", 0) or 0)
    if start_ms <= 45000:
        return False
    folded = _normalize_unison_text(getattr(seg, "text", "")).casefold()
    if not _station_jingle_component_count(folded, program):
        return False
    margin = float(getattr(label, "margin", 0.0) or 0.0)
    if margin >= 0.18:
        return True
    if margin >= 0.08:
        for step in (1, 2):
            nxt_idx = index + step
            if nxt_idx >= len(segments):
                break
            nxt = segments[nxt_idx]
            prev = segments[nxt_idx - 1]
            if int(getattr(nxt, "start_time", 0) or 0) - int(getattr(prev, "end_time", 0) or 0) > 600:
                break
            nxt_norm = _normalize_unison_text(getattr(nxt, "text", ""))
            if nxt_norm.startswith(program.solo_continuations):
                return True
            if not _station_jingle_component_count(nxt_norm.casefold(), program):
                break
    return False


def _is_detached_cheer_unison(segments: Sequence[Any], index: int, label: Any) -> bool:
    if not (0 <= index < len(segments)) or float(getattr(label, "margin", 0.0) or 0.0) >= 0.08:
        return False
    seg = segments[index]
    norm = _normalize_unison_text(getattr(seg, "text", ""))
    if not norm or len(norm) > 20:
        return False
    if "頑張る" not in norm and not (norm.endswith("大好きだ") or norm.endswith("大好きだー")):
        return False
    cur_start = int(getattr(seg, "start_time", 0) or 0)
    for prev_idx in range(index - 1, -1, -1):
        prev_seg = segments[prev_idx]
        if cur_start - int(getattr(prev_seg, "end_time", 0) or 0) > 8000:
            break
        prev_norm = _normalize_unison_text(getattr(prev_seg, "text", ""))
        if _UNISON_CHEER_RE.match(prev_norm):
            return True
    return False


def is_unison_cue(segments: Sequence[Any], index: int, label: Any, program: ProgramRules) -> bool:
    return (
        is_fixed_unison_cue(segments, index, program)
        and not _is_solo_high_margin_signoff(segments, index, label, program)
        and not _is_solo_high_margin_opening(segments, index, label, program)
        and not _is_solo_high_margin_jingle(segments, index, label, program)
    ) or _is_detached_cheer_unison(segments, index, label)


def _style_fontsize(style_line: str) -> float:
    raw = style_line[6:] if style_line.startswith("Style:") else style_line
    fields = raw.split(",")
    if len(fields) >= 3:
        try:
            return float(fields[2].strip())
        except ValueError:
            return 0.0
    return 0.0


def _normalize_script_info_canvas(info: dict[str, str], style_lines: Sequence[str]) -> dict[str, str]:
    """Guard against legacy SD (e.g. 640x480) script_info headers paired with 1080p font sizes."""
    out = dict(info)
    try:
        res_x = int(float(out.get("PlayResX", "1920")))
        res_y = int(float(out.get("PlayResY", "1080")))
    except (TypeError, ValueError):
        return out
    max_font = max((_style_fontsize(line) for line in style_lines), default=0.0)
    if (res_x < 1280 or res_y < 720) and max_font >= 55.0:
        LOGGER.warning(
            "Upgrading mismatched ASS canvas %sx%s -> 1920x1080 for 1080p font size %.1f",
            res_x,
            res_y,
            max_font,
        )
        out["PlayResX"] = "1920"
        out["PlayResY"] = "1080"
        out.setdefault("YCbCr Matrix", "None")
    return out


_DOUBLED_EMAIL_DISPLAY_RE = re.compile(
    r"^\s*([A-Za-z0-9._+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})(?:[\s、,，/・]+)\1\s*$",
    re.IGNORECASE,
)


def _dedupe_doubled_email_line(line: str) -> str:
    m = _DOUBLED_EMAIL_DISPLAY_RE.fullmatch(line)
    return m.group(1) if m else line


def _estimate_line_em(text: str) -> float:
    """Estimate horizontal em-width of one ASS line (CJK full-width=1.0, ASCII=0.56, space=0.30)."""
    clean = re.sub(r"\{[^}]*\}", "", text)
    total = 0.0
    for ch in clean:
        if ch.isspace():
            total += 0.30
        elif unicodedata.east_asian_width(ch) in ("W", "F"):
            total += 1.00
        else:
            total += 0.56
    return total


def _fit_wide_ass_text(raw_text: str, *, style_line: str, info: dict[str, str]) -> str:
    """Deduplicate doubled standalone email lines and apply minimal per-line {\\fsNN} shrink only when overflowing."""
    if not raw_text:
        return raw_text
    base_fs = _style_fontsize(style_line)
    try:
        res_x = float(info.get("PlayResX", "1920"))
    except (TypeError, ValueError):
        res_x = 1920.0
    safe_width = max(320.0, res_x * 0.95)
    parts = [_dedupe_doubled_email_line(p) for p in raw_text.split(r"\N")]
    if base_fs <= 0:
        return r"\N".join(parts)
    out_parts: list[str] = []
    min_fs = max(18, round(base_fs * 0.55))
    for part in parts:
        em = _estimate_line_em(part)
        est_px = em * base_fs
        if est_px > safe_width and em > 0:
            target_fs = max(min_fs, min(int(round(base_fs)) - 1, int(safe_width / em)))
            out_parts.append(f"{{\\fs{target_fs}}}{part}")
        else:
            out_parts.append(part)
    return r"\N".join(out_parts)


def _overlay_margin_v(info: dict[str, str], language_mode: str) -> int:
    """Vertical margin for Layer 1 overlay cues so they stack cleanly above Layer 0 without colliding."""
    try:
        res_y = int(float(info.get("PlayResY", "1080")))
    except (TypeError, ValueError):
        res_y = 1080
    ratio = 0.176 if language_mode == "bilingual" else 0.097
    return max(10, round(res_y * ratio))


def build_speaker_ass(
    segments: Sequence[Any],
    labels: Sequence[Any],
    *,
    members: Sequence[str],
    ass_config: dict[str, Any] | None = None,
    unsure_margin: float = UNSURE_MARGIN,
    title: str = "",
    language_mode: str = "bilingual",
    overlay_cues: Sequence[tuple[Any, Any]] | None = None,
    program: ProgramRules = GENERIC,
) -> str:
    if language_mode not in VALID_LANGUAGE_MODES:
        raise ValueError(f"Unsupported subtitle language_mode: {language_mode!r}")
    config = ass_config or {}
    configured_styles = dict(config.get("styles") or {})
    styles = member_styles(members, configured_styles)
    others_style_line = configured_styles.get(OTHERS_SPEAKER) or ("Style: " + OTHERS_STYLE)
    unison_style_line = configured_styles.get("unison")
    info = {"WrapStyle": "0", "PlayResX": "1920", "PlayResY": "1080", "ScaledBorderAndShadow": "yes", "YCbCr Matrix": "None"}
    info.update({str(k): str(v) for k, v in (config.get("script_info") or {}).items()})
    probe_styles = [styles[m] for m in members]
    if unison_style_line:
        probe_styles.append(unison_style_line)
    info = _normalize_script_info_canvas(info, probe_styles or ["Style: " + FALLBACK_STYLE.format(name=DEFAULT_STYLE_NAME)])
    events, used_default, used_others, used_unison = [], False, False, False
    sortable: list[tuple[int, int, int, str]] = []
    for index, (segment, label) in enumerate(zip(segments, labels, strict=True)):
        speaker = getattr(label, "speaker", "") or ""
        is_unison = len(members) >= 2 and is_unison_cue(segments, index, label, program)
        if is_unison:
            if unison_style_line:
                style = _style_name(unison_style_line)
                used_unison = True
            else:
                style = DEFAULT_STYLE_NAME
                used_default = True
            name = SPEAKER_UNISON_NAME
        elif speaker in styles:
            style = _style_name(styles[speaker])
            confirmed = float(getattr(label, "margin", 0.0)) >= unsure_margin
            if not confirmed and float(getattr(label, "span_margin", 0.0)) >= unsure_margin:
                confirmed = not any(
                    ov.start_time < segment.end_time and ov.end_time > segment.start_time
                    for ov, _ in overlay_cues or ()
                )
            name = "" if confirmed else SPEAKER_UNSURE
        elif speaker == OTHERS_SPEAKER:
            style = _style_name(others_style_line)
            name = ""
            used_others = True
        else:
            style, name, used_default = DEFAULT_STYLE_NAME, SPEAKER_UNSURE, True
        text = format_bilingual_subtitle(
            str(segment.text or ""),
            str(getattr(segment, "translated_text", "") or ""),
            language_mode=language_mode,
        )
        style_line_for_cue = (
            unison_style_line
            if (is_unison and unison_style_line)
            else (
                styles[speaker]
                if (not is_unison and speaker in styles)
                else (
                    others_style_line
                    if (not is_unison and speaker == OTHERS_SPEAKER)
                    else ("Style: " + FALLBACK_STYLE.format(name=DEFAULT_STYLE_NAME))
                )
            )
        )
        fitted_text = _fit_wide_ass_text(_ass_text(text), style_line=style_line_for_cue, info=info)
        line = (
            f"Dialogue: 0,{_ass_time(int(segment.start_time))},{_ass_time(int(segment.end_time))},{style},{name},"
            f"0,0,0,,{fitted_text}"
        )
        events.append(line)
        sortable.append((int(segment.start_time), int(segment.end_time), 0, line))
    if overlay_cues:
        ov_margin_v = _overlay_margin_v(info, language_mode)
        for ov_seg, ov_label in overlay_cues:
            ov_spk = getattr(ov_label, "speaker", "") or ""
            if ov_spk in styles:
                ov_style = _style_name(styles[ov_spk])
            elif ov_spk == OTHERS_SPEAKER:
                ov_style = _style_name(others_style_line)
                used_others = True
            else:
                ov_style = DEFAULT_STYLE_NAME
                used_default = True
            ov_text = format_bilingual_subtitle(
                str(ov_seg.text or ""),
                str(getattr(ov_seg, "translated_text", "") or ""),
                language_mode=language_mode,
            )
            ov_style_line = (
                styles[ov_spk]
                if ov_spk in styles
                else (
                    others_style_line
                    if ov_spk == OTHERS_SPEAKER
                    else ("Style: " + FALLBACK_STYLE.format(name=DEFAULT_STYLE_NAME))
                )
            )
            ov_fitted = _fit_wide_ass_text(_ass_text(ov_text), style_line=ov_style_line, info=info)
            ov_line = (
                f"Dialogue: 1,{_ass_time(int(ov_seg.start_time))},{_ass_time(int(ov_seg.end_time))},{ov_style},{SPEAKER_OVERLAP_NAME},"
                f"0,0,{ov_margin_v},,{ov_fitted}"
            )
            sortable.append((int(ov_seg.start_time), int(ov_seg.end_time), 1, ov_line))
        sortable.sort(key=lambda row: (row[0], row[1], row[2]))
        events = [row[3] for row in sortable]
    style_lines = [styles[m] for m in members]
    if used_others and OTHERS_SPEAKER not in styles:
        style_lines.append(others_style_line)
    if used_unison and unison_style_line:
        style_lines.append(unison_style_line)
    if used_default:
        style_lines.append("Style: " + FALLBACK_STYLE.format(name=DEFAULT_STYLE_NAME))
    info = _normalize_script_info_canvas(info, style_lines)
    head = ["[Script Info]", f"Title: {title or 'KoeAxis'}", "ScriptType: v4.00+"]
    head += [f"{key}: {value}" for key, value in info.items()]
    body = ["", "[V4+ Styles]", STYLE_FORMAT, *style_lines, "", "[Events]", EVENT_FORMAT, *events]
    return "\ufeff" + "\r\n".join(head + body) + "\r\n"
