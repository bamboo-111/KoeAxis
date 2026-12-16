"""Voiceprint embedding & sliding-window speaker scoring (ReDimNet-M)."""
from __future__ import annotations

import json
import logging
import wave
from pathlib import Path
from typing import Any

import numpy as np

from modules.official.common.speaker_assign import (
    CACHE_VERSION,
    STEP,
    Enrollment,
    SpeakerTrack,
    cache_key,
    load_enrollment,
    speaker_scores_path,
)

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_RATE = 16000
DEFAULT_WEIGHTS = PROJECT_ROOT / ".model-cache" / "speaker" / "redimnet" / "M-vb2+vox2+cnc-ft_mix.pt"
WEIGHTS_URL = "https://github.com/IDRnD/ReDimNet/releases/download/latest/M-vb2+vox2+cnc-ft_mix.pt"

DETECT_MIN_SHARE = 0.02
DETECT_MIN_P95 = 0.52
DETECT_MARGIN = 0.1
DETECT_STRONG_SHARE = 0.05
LOCAL_BLOCK = 30.0
LOCAL_STEP = 5.0
LOCAL_MIN_SHARE = 0.15
LOCAL_MIN_ABS = 0.40
LOCAL_DOMINANCE = 1.5
LOCAL_PAD = 2.0
SHORT_LOCAL_BLOCK = 10.0
SHORT_LOCAL_STEP = 2.0
SHORT_LOCAL_MIN_HITS = 4
SHORT_LOCAL_MIN_ABS = 0.42
SHORT_LOCAL_MARGIN = 0.12
SHORT_LOCAL_MIN_CONSECUTIVE = 3
BLOCKED_SCORE = -1.0


def read_wav_16k(path: Path | str) -> np.ndarray:
    """Read mono float32 samples resampled to 16 kHz if needed."""
    with wave.open(str(path), "rb") as source:
        rate, channels, width = source.getframerate(), source.getnchannels(), source.getsampwidth()
        raw = source.readframes(source.getnframes())
    if width != 2:
        raise ValueError(f"{path}: only 16-bit PCM wav is supported (sample width {width})")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(1)
    if rate != SAMPLE_RATE:
        import torch
        import torchaudio.functional as AF

        samples = AF.resample(torch.from_numpy(samples), rate, SAMPLE_RATE).numpy()
    return samples


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to 'cuda' if available, else 'cpu'."""
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:  # pragma: no cover
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_redimnet(weights: Path | str | None = None, device: str = "cpu"):
    """Load ReDimNetWrap model and checkpoint state_dict strictly."""
    import torch

    from modules.official.stage_speaker.redimnet_model import ReDimNetWrap

    path = Path(weights) if weights else DEFAULT_WEIGHTS
    if not path.exists():
        raise FileNotFoundError(f"ReDimNet weights not found: {path} (download {WEIGHTS_URL})")
    full = torch.load(path, map_location="cpu", weights_only=False)
    model = ReDimNetWrap(**full["model_config"])
    result = model.load_state_dict(full["state_dict"])
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"ReDimNet weights do not match the model: {result}")
    return model.eval().to(device)


def window_embeddings(
    samples: np.ndarray,
    model,
    *,
    win: float,
    hop: float,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Compute L2-normalised sliding-window embeddings (fp16 autocast on CUDA)."""
    import torch

    w, h = int(win * SAMPLE_RATE), int(hop * SAMPLE_RATE)
    x = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))
    if len(x) < w:
        x = torch.nn.functional.pad(x, (0, w - len(x)))
    on_cuda = str(device).startswith("cuda")
    if on_cuda:
        model = model.to(memory_format=torch.channels_last)
    frames = x.unfold(0, w, h)
    target_device = str(device)
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=on_cuda):
        for k in range(0, len(frames), batch_size):
            batch = frames[k : k + batch_size].contiguous()
            if target_device != "cpu":
                batch = batch.to(device)
            out.append(model(batch).float().cpu())
    emb = torch.cat(out).numpy()
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)


def detect_members(
    window_scores: np.ndarray,
    members: list[str],
    *,
    min_share: float = DETECT_MIN_SHARE,
    min_p95: float = DETECT_MIN_P95,
    margin: float = DETECT_MARGIN,
    strong_share: float = DETECT_STRONG_SHARE,
) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Identify globally present enrolled members from window cosine scores."""
    stats: dict[str, dict[str, float]] = {}
    if len(members) < 2 or not len(window_scores):
        return list(members), stats
    top = np.sort(window_scores, 1)
    best, gap = window_scores.argmax(1), top[:, -1] - top[:, -2]
    for j, name in enumerate(members):
        share = float(np.mean((best == j) & (gap > margin)))
        p95 = float(np.percentile(window_scores[:, j], 95))
        stats[name] = {"share": round(share, 4), "p95": round(p95, 4)}
    present = [
        name
        for name in members
        if (stats[name]["share"] >= min_share and stats[name]["p95"] >= min_p95)
        or stats[name]["share"] >= strong_share
    ]
    if not present:
        present = list(members)
    return present, stats


_GUEST_CORNER_MARKERS = ("声ログ", "コエログ")
_GUEST_CORNER_MIN_SPAN_S = 15.0
_GUEST_CORNER_MAX_SPAN_S = 210.0
_GUEST_MIN_HITS = 4
_GUEST_MIN_SHARE = 0.02
_GUEST_MIN_CONSECUTIVE_HITS = 3


def _longest_consecutive_true(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for flag in mask:
        if bool(flag):
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def detect_guest_corner_spans(work_dir: Path | str) -> list[tuple[float, float]]:
    """Locate bounded `声ログ` corner spans between opening and closing jingles."""
    base = Path(work_dir)
    manifest = base / "alignment/aligned_segments.json"
    if not manifest.is_file():
        manifest = base / "transcript_segments.json"
    if not manifest.is_file():
        return []
    try:
        rows = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(rows, list):
        return []

    markers: list[tuple[float, float]] = []
    for seg in rows:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "")
        if not any(m in text for m in _GUEST_CORNER_MARKERS):
            continue
        toks = seg.get("tokens")
        found_tok = False
        if isinstance(toks, list) and toks:
            tok_spans: list[tuple[str, float, float]] = []
            for tok in toks:
                if not isinstance(tok, dict):
                    continue
                t_txt = str(tok.get("text") or "")
                s_val = float(tok.get("global_start_time", tok.get("start_time", 0.0)) or 0.0)
                e_val = float(tok.get("global_end_time", tok.get("end_time", s_val)) or s_val)
                if e_val > s_val and t_txt:
                    tok_spans.append((t_txt, s_val, e_val))
            full_tok_text = "".join(t for t, _, _ in tok_spans)
            char_times: list[tuple[float, float]] = []
            for t_txt, s_val, e_val in tok_spans:
                for _ in t_txt:
                    char_times.append((s_val, e_val))
            matched_spans: list[tuple[float, float]] = []
            for marker in _GUEST_CORNER_MARKERS:
                pos = 0
                while True:
                    idx_hit = full_tok_text.find(marker, pos)
                    if idx_hit < 0:
                        break
                    s_hit = char_times[idx_hit][0]
                    e_hit = char_times[idx_hit + len(marker) - 1][1]
                    matched_spans.append((s_hit, e_hit))
                    pos = idx_hit + len(marker)
            if matched_spans:
                markers.extend(matched_spans)
                found_tok = True
        if not found_tok:
            s_seg = float(seg.get("global_start_time", 0.0) or 0.0)
            e_seg = float(seg.get("global_end_time", s_seg) or s_seg)
            if e_seg > s_seg:
                markers.append((s_seg, e_seg))

    markers.sort(key=lambda pair: pair[0])
    spans: list[tuple[float, float]] = []
    idx = 0
    while idx + 1 < len(markers):
        open_start, open_end = markers[idx]
        close_start, _close_end = markers[idx + 1]
        gap_s = close_start - open_end
        if _GUEST_CORNER_MIN_SPAN_S <= gap_s <= _GUEST_CORNER_MAX_SPAN_S:
            spans.append((round(open_end, 2), round(close_start, 2)))
            idx += 2
        elif close_start - open_start < _GUEST_CORNER_MIN_SPAN_S:
            # Two markers in the same intro sequence; advance by 1 to pair the later one cleanly.
            idx += 1
        else:
            idx += 1
    return spans


def local_regions(
    window_scores: np.ndarray,
    members: list[str],
    present: list[str],
    hop: float,
    *,
    block: float = LOCAL_BLOCK,
    step: float = LOCAL_STEP,
    min_share: float = LOCAL_MIN_SHARE,
    min_abs: float = LOCAL_MIN_ABS,
    dominance: float = LOCAL_DOMINANCE,
    margin: float = DETECT_MARGIN,
    pad: float = LOCAL_PAD,
    win: float = 0.75,
    guest_spans: list[tuple[float, float]] | None = None,
) -> dict[str, list[tuple[float, float]]]:
    """Locate localized stretches where an otherwise absent member dominates."""
    if len(members) < 2 or not len(window_scores):
        return {}
    top = np.sort(window_scores, 1)
    gap = top[:, -1] - top[:, -2]
    best = window_scores.argmax(1)
    conf = np.stack([(best == j) & (gap > margin) for j in range(len(members))], 1)
    block_conf = np.stack(
        [(best == j) & (gap > margin) & (window_scores[:, j] >= min_abs) for j in range(len(members))],
        1,
    )
    t = np.arange(len(window_scores)) * hop
    total = float(t[-1] + win)
    out: dict[str, list[tuple[float, float]]] = {}
    for j, name in enumerate(members):
        if name in present:
            continue
        spans: list[list[float]] = []
        for b0 in np.arange(0.0, max(total - block, 0.0) + step, step):
            sel = (t >= b0) & (t < b0 + block)
            if not sel.any():
                continue
            share = block_conf[sel].mean(0)
            others = float(np.delete(share, j).max())
            if share[j] >= min_share and share[j] >= dominance * others:
                hits = t[sel][block_conf[sel, j]]
                spans.append([float(hits.min()) - pad, float(hits.max()) + max(win, hop * 4) + pad])
        for gs, ge in guest_spans or ():
            if ge <= gs:
                continue
            sel = (t >= float(gs)) & (t <= float(ge))
            if not sel.any():
                continue
            strong_hits = int(conf[sel, j].sum())
            span_share = float(conf[sel, j].mean())
            consec_hits = _longest_consecutive_true(conf[sel, j])
            if (
                strong_hits >= _GUEST_MIN_HITS
                and span_share >= _GUEST_MIN_SHARE
                and consec_hits >= _GUEST_MIN_CONSECUTIVE_HITS
            ):
                spans.append([float(gs) - pad, float(ge) + pad])
        short_strong = (best == j) & (gap > SHORT_LOCAL_MARGIN) & (window_scores[:, j] >= SHORT_LOCAL_MIN_ABS)
        for b0 in np.arange(0.0, max(total - SHORT_LOCAL_BLOCK, 0.0) + SHORT_LOCAL_STEP, SHORT_LOCAL_STEP):
            sel = (t >= b0) & (t < b0 + SHORT_LOCAL_BLOCK)
            if not sel.any():
                continue
            mask = short_strong[sel]
            if int(mask.sum()) >= SHORT_LOCAL_MIN_HITS and _longest_consecutive_true(mask) >= SHORT_LOCAL_MIN_CONSECUTIVE:
                hits = t[sel][mask]
                spans.append([float(hits.min()) - pad, float(hits.max()) + max(win, hop * 4) + pad])
        merged: list[list[float]] = []
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if merged:
            out[name] = [(round(max(a, 0.0), 2), round(min(b, total), 2)) for a, b in merged]
    return out


def member_scores(
    window_scores: np.ndarray,
    members: list[str],
    n_frames: int,
    *,
    win: float,
    hop: float,
    speakers: list[str] | None = None,
    guest_spans: list[tuple[float, float]] | None = None,
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Convert window scores into gated per-10ms-frame speaker scores."""
    present, stats = detect_members(window_scores, members)
    regions = {} if speakers else local_regions(window_scores, members, present, hop, win=win, guest_spans=guest_spans)
    chosen = list(speakers) if speakers else [name for name in members if name in present or name in regions]
    index = [members.index(name) for name in chosen]
    scores = frame_scores(window_scores[:, index], n_frames, win=win, hop=hop)
    for k, name in enumerate(chosen):
        if name not in regions:
            continue
        allowed = np.zeros(n_frames, bool)
        for a, b in regions[name]:
            allowed[int(a / STEP) : int(b / STEP) + 1] = True
        scores[~allowed, k] = BLOCKED_SCORE
    info = {
        "members": chosen,
        "detected": present,
        "local": {name: [list(span) for span in spans] for name, spans in regions.items()},
        "manual": bool(speakers),
        "detection": stats,
    }
    return chosen, scores, info


def format_local(regions: dict[str, Any]) -> str:
    """Format locally present speaker spans as `name mm:ss.s-mm:ss.s`."""
    def clock(s: float) -> str:
        return f"{int(s // 60)}:{s % 60:04.1f}"

    return "; ".join(
        f"{name} {', '.join(f'{clock(a)}-{clock(b)}' for a, b in spans)}"
        for name, spans in regions.items()
    )


def frame_scores(window_scores: np.ndarray, n_frames: int, *, win: float, hop: float) -> np.ndarray:
    """Average window cosine scores over each 10ms frame using difference arrays."""
    starts = (np.arange(len(window_scores)) * hop / STEP).round().astype(int)
    length = int(round(win / STEP))
    m = window_scores.shape[1]
    acc = np.zeros((n_frames + 1, m), np.float64)
    cover = np.zeros(n_frames + 1, np.float64)
    a = np.minimum(starts, n_frames)
    b = np.minimum(starts + length, n_frames)
    np.add.at(acc, a, window_scores)
    np.add.at(acc, b, -window_scores)
    np.add.at(cover, a, 1)
    np.add.at(cover, b, -1)
    total = np.cumsum(acc, 0)[:n_frames]
    count = np.cumsum(cover)[:n_frames]
    return (total / np.maximum(count, 1)[:, None]).astype(np.float32)


def score_windows(emb: np.ndarray, enrollment: Enrollment) -> np.ndarray:
    """Compute per-window cosine similarities using centroids and optional member sub-prototypes."""
    protos = getattr(enrollment, "prototypes", None)
    if not protos:
        return emb @ enrollment.centroids.T
    agg = str(getattr(enrollment, "prototype_agg", "max") or "max").strip().lower()
    if agg == "centroid":
        return emb @ enrollment.centroids.T
    blend_alpha: float | None = None
    if agg.startswith("blend"):
        suffix = agg[len("blend") :]
        if suffix.isdigit():
            pct = int(suffix)
            if 0 <= pct <= 100:
                blend_alpha = pct / 100.0
    cols = []
    for idx, name in enumerate(enrollment.members):
        mat = protos.get(name)
        if mat is None or not len(mat):
            cols.append(emb @ enrollment.centroids[idx])
            continue
        sims = emb @ mat.T
        if agg == "max":
            col = sims.max(1)
        elif agg == "top2":
            k2 = min(2, sims.shape[1])
            col = np.partition(sims, -k2, axis=1)[:, -k2:].mean(1)
        elif blend_alpha is not None:
            col = blend_alpha * (emb @ enrollment.centroids[idx]) + (1.0 - blend_alpha) * sims.max(1)
        else:
            raise ValueError(f"Unsupported prototype_agg: {agg!r}")
        cols.append(col)
    return np.stack(cols, axis=1).astype(np.float32)


def compute_speaker_track(
    audio_path: Path | str,
    enrollment: Enrollment,
    *,
    speakers: list[str] | None = None,
    weights: Path | str | None = None,
    device: str = "auto",
    guest_spans: list[tuple[float, float]] | None = None,
) -> SpeakerTrack:
    """Run ReDimNet sliding-window inference and build a SpeakerTrack."""
    unknown = [name for name in speakers or [] if name not in enrollment.members]
    if unknown:
        raise ValueError(f"Speakers not in the enrollment file: {', '.join(unknown)}")
    device = resolve_device(device)
    samples = read_wav_16k(audio_path)
    model = load_redimnet(weights, device)
    try:
        emb = window_embeddings(samples, model, win=enrollment.win, hop=enrollment.hop, device=device)
    finally:
        del model
        if device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()
    window_scores = score_windows(emb, enrollment)
    n_frames = int(len(samples) / SAMPLE_RATE / STEP) + 1
    chosen, scores, info = member_scores(
        window_scores, enrollment.members, n_frames, win=enrollment.win, hop=enrollment.hop, speakers=speakers,
        guest_spans=guest_spans,
    )
    info.update({"windows": int(len(emb)), "device": device})
    stats = info["detection"]
    LOGGER.info(
        "Speaker track: %s (%s); window stats %s%s",
        ", ".join(chosen),
        "manual" if speakers else "auto-detected",
        ", ".join(f"{k}: {v['share'] * 100:.1f}% p95 {v['p95']:.2f}" for k, v in stats.items()),
        f"; only locally present: {format_local(info['local'])}" if info["local"] else "",
    )
    return SpeakerTrack(chosen, scores, STEP, info)


def ensure_speaker_track(
    audio_path: Path | str,
    manifests_dir: Path,
    enrollment_path: Path | str,
    *,
    speakers: list[str] | None = None,
    weights: Path | str | None = None,
    device: str = "auto",
    guest_spans: list[tuple[float, float]] | None = None,
) -> SpeakerTrack:
    """Return cached speaker track or compute and persist speaker_scores.npz."""
    enrollment = load_enrollment(enrollment_path)
    key = cache_key(audio_path, enrollment, speakers)
    path = speaker_scores_path(manifests_dir)
    track = SpeakerTrack.load(path, key)
    if track is not None:
        return track
    track = compute_speaker_track(
        audio_path, enrollment, speakers=speakers, weights=weights, device=device, guest_spans=guest_spans
    )
    track.save(path, key)
    return track


def parse_speakers(value: str | None) -> list[str] | None:
    """Split a comma-separated speaker list or return None when empty."""
    names = [name.strip() for name in str(value or "").replace("，", ",").split(",") if name.strip()]
    return names or None
