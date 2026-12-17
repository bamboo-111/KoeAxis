"""Voiceprint embedding & sliding-window speaker scoring (ReDimNet-M)."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import tempfile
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
SILENCE_WINDOW_RMS = 1e-3
VAD_SPEECH_PAD_S = 0.5
VAD_MIN_COVERAGE_RATIO = 0.20
ORT_CPU_BATCH_SIZE = 8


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


def _extract_backbone_spec(model, wav_batch):
    spec = model.spec(wav_batch)
    if getattr(model, "tf_optimized_arch", False):
        spec = spec.permute(0, 2, 1)
    if spec.ndim == 3:
        spec = spec.unsqueeze(1)
    return spec


def _make_backbone_module(model):
    import torch.nn as nn

    class _RedimnetBackboneWrap(nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.backbone = wrapped.backbone
            self.pool = wrapped.pool
            self.bn = wrapped.bn
            self.linear = wrapped.linear
            self.bn2 = wrapped.bn2
            self.cls_head = wrapped.cls_head

        def forward(self, x):
            out = self.backbone(x)
            out = self.bn(self.pool(out))
            out = self.linear(out)
            if self.bn2 is not None:
                out = self.bn2(out)
            if self.cls_head is not None:
                out = self.cls_head(out)
            return out

    return _RedimnetBackboneWrap(model).eval()


def _resolve_ort_threads() -> int:
    for key in ("KOEAXIS_CPU_THREADS", "OMP_NUM_THREADS"):
        raw = str(os.environ.get(key) or "").strip()
        if raw.isdigit() and int(raw) >= 1:
            return min(int(raw), os.cpu_count() or 1)
    try:
        import torch

        t = int(torch.get_num_threads())
        if t >= 1:
            return t
    except Exception:
        pass
    return max(1, min(8, os.cpu_count() or 1))


def _weights_onnx_fingerprint(weights_path: Path, win: float) -> str:
    st = weights_path.stat()
    h = hashlib.sha256()
    with weights_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return f"{h.hexdigest()}:{st.st_size}:{round(float(win), 4)}"


def export_redimnet_onnx(
    weights: Path | str | None = None,
    output_path: Path | str | None = None,
    *,
    win: float = 0.75,
) -> Path:
    """Export ReDimNet backbone (post-MelSpectrogram) to FP32 ONNX with sidecar fingerprint."""
    import torch

    wpath = Path(weights) if weights else DEFAULT_WEIGHTS
    target = Path(output_path) if output_path else wpath.with_suffix(".backbone.onnx")
    model = load_redimnet(wpath, device="cpu")
    wrap = _make_backbone_module(model)
    w_len = max(1, int(round(float(win) * SAMPLE_RATE)))
    with torch.no_grad():
        dummy_spec = _extract_backbone_spec(model, torch.randn(2, w_len)).clone()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".onnx.tmp")
    torch.onnx.export(
        wrap,
        (dummy_spec,),
        str(tmp),
        input_names=["spec"],
        output_names=["emb"],
        dynamic_axes={"spec": {0: "batch"}, "emb": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    os.replace(tmp, target)
    sig_path = target.with_suffix(target.suffix + ".sig")
    sig_path.write_text(_weights_onnx_fingerprint(wpath, win) + "\n", encoding="utf-8", newline="\n")
    return target


def _load_or_build_onnx_session(
    model,
    *,
    weights_path: Path,
    win: float,
    cache_dir: Path | None = None,
):
    """Return a validated FP32 ONNX Runtime CPU session for ReDimNet backbone, or None to use PyTorch."""
    if str(os.environ.get("KOEAXIS_SPEAKER_ONNX", "1")).strip().lower() in ("0", "false", "off", "no"):
        return None
    if not hasattr(model, "spec") or not hasattr(model, "backbone"):
        return None
    try:
        import onnxruntime as ort
        import torch
    except ImportError:
        return None

    expected_sig = _weights_onnx_fingerprint(weights_path, win)
    sibling = weights_path.with_suffix(".backbone.onnx")
    candidates: list[Path] = [sibling]
    if cache_dir is not None:
        candidates.append(Path(cache_dir) / f"redimnet_{expected_sig[:12]}.onnx")

    onnx_path: Path | None = None
    for cand in candidates:
        sig_file = cand.with_suffix(cand.suffix + ".sig")
        if cand.is_file() and sig_file.is_file():
            try:
                if sig_file.read_text(encoding="utf-8").strip() == expected_sig:
                    onnx_path = cand
                    break
            except OSError:
                pass

    if onnx_path is None:
        # Try exporting alongside weights first; fall back to writable cache_dir / temp dir.
        export_targets = [sibling]
        if cache_dir is not None:
            export_targets.append(Path(cache_dir) / f"redimnet_{expected_sig[:12]}.onnx")
        else:
            export_targets.append(Path(tempfile.gettempdir()) / f"koeaxis_redimnet_{expected_sig[:12]}.onnx")
        for target in export_targets:
            try:
                wrap = _make_backbone_module(model)
                w_len = max(1, int(round(float(win) * SAMPLE_RATE)))
                with torch.no_grad():
                    dummy_spec = _extract_backbone_spec(model, torch.randn(2, w_len)).clone()
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(".onnx.tmp")
                torch.onnx.export(
                    wrap,
                    (dummy_spec,),
                    str(tmp),
                    input_names=["spec"],
                    output_names=["emb"],
                    dynamic_axes={"spec": {0: "batch"}, "emb": {0: "batch"}},
                    opset_version=17,
                    do_constant_folding=True,
                    dynamo=False,
                )
                os.replace(tmp, target)
                target.with_suffix(target.suffix + ".sig").write_text(
                    expected_sig + "\n", encoding="utf-8", newline="\n"
                )
                onnx_path = target
                break
            except Exception as exc:
                LOGGER.debug("ReDimNet ONNX export skipped for %s: %s", target, exc)
                continue

    if onnx_path is None:
        return None
    try:
        return _RedimnetOrtRunner(onnx_path, total_threads=_resolve_ort_threads())
    except Exception as exc:
        LOGGER.warning("ReDimNet ONNX Runtime session init failed, falling back to PyTorch: %s", exc)
        return None


class _RedimnetOrtRunner:
    """FP32 ORT CPU runner: single session for small inputs, sharded 1-thread sessions for large tracks."""

    def __init__(self, onnx_path: Path, *, total_threads: int = 4) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.total_threads = max(1, int(total_threads))
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.total_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._single = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self._shard_sessions: list[Any] | None = None

    def _get_shard_sessions(self, n_workers: int) -> list[Any]:
        if self._shard_sessions is not None and len(self._shard_sessions) == n_workers:
            return self._shard_sessions
        import onnxruntime as ort

        sessions = []
        for _ in range(n_workers):
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sessions.append(
                ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
            )
        self._shard_sessions = sessions
        return sessions

    def run(self, output_names, input_feed):
        return self._single.run(output_names, input_feed)

    def run_specs(self, all_specs: np.ndarray, *, batch_size: int = ORT_CPU_BATCH_SIZE) -> np.ndarray:
        n = len(all_specs)
        if n == 0:
            return np.empty((0, 0), dtype=np.float32)
        n_workers = min(4, self.total_threads) if (self.total_threads >= 2 and n >= 400) else 1
        if n_workers <= 1:
            parts = [self._single.run(["emb"], {"spec": all_specs[k : k + batch_size]})[0] for k in range(0, n, batch_size)]
            return np.concatenate(parts, axis=0).astype(np.float32, copy=False)

        sessions = self._get_shard_sessions(n_workers)
        shards = np.array_split(all_specs, n_workers)

        def _worker(args):
            sess, shard = args
            outs = [sess.run(["emb"], {"spec": shard[k : k + batch_size]})[0] for k in range(0, len(shard), batch_size)]
            return np.concatenate(outs, axis=0)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            parts = list(executor.map(_worker, zip(sessions, shards)))
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def _load_vad_speech_regions(manifests_dir: Path) -> list[tuple[float, float]] | None:
    """Load optional VAD speech intervals written by `stage.prepare`."""
    if str(os.environ.get("KOEAXIS_SPEAKER_VAD_SKIP", "1")).strip().lower() in ("0", "false", "off", "no"):
        return None
    path = manifests_dir / "vad_speech_regions.json"
    if not path.is_file():
        return None
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(rows, list) or not rows:
        return None
    regions: list[tuple[float, float]] = []
    for item in rows:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            s, e = float(item[0]), float(item[1])
            if e > s:
                regions.append((s, e))
    return regions or None


def _vad_active_window_mask(
    total_windows: int,
    *,
    win: float,
    hop: float,
    speech_regions: list[tuple[float, float]] | None,
    pad_s: float = VAD_SPEECH_PAD_S,
) -> np.ndarray | None:
    """Return boolean mask of windows overlapping any padded VAD speech region, or None to keep all."""
    if not speech_regions or total_windows <= 0:
        return None
    total_dur = (total_windows - 1) * hop + win
    if total_dur <= 0.0:
        return None
    padded: list[list[float]] = []
    for s, e in sorted(speech_regions):
        a, b = max(0.0, float(s) - pad_s), min(total_dur, float(e) + pad_s)
        if b <= a:
            continue
        if padded and a <= padded[-1][1]:
            padded[-1][1] = max(padded[-1][1], b)
        else:
            padded.append([a, b])
    if not padded:
        return None
    coverage = sum(b - a for a, b in padded) / total_dur
    if coverage < VAD_MIN_COVERAGE_RATIO:
        return None
    mask = np.zeros(total_windows, dtype=bool)
    win_starts = np.arange(total_windows, dtype=np.float64) * hop
    win_ends = win_starts + win
    for a, b in padded:
        mask |= (win_ends > a) & (win_starts < b)
    return mask


def window_embeddings(
    samples: np.ndarray,
    model,
    *,
    win: float,
    hop: float,
    device: str,
    batch_size: int = 32,
    onnx_session=None,
    silence_rms: float = SILENCE_WINDOW_RMS,
    speech_regions: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Compute L2-normalised sliding-window embeddings (ORT FP32 on CPU, fp16 autocast on CUDA)."""
    import torch

    w, h = int(win * SAMPLE_RATE), int(hop * SAMPLE_RATE)
    x = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))
    if len(x) < w:
        x = torch.nn.functional.pad(x, (0, w - len(x)))
    frames = x.unfold(0, w, h)
    total_windows = len(frames)
    if total_windows == 0:
        return np.zeros((0, 0), dtype=np.float32)

    active_mask = np.ones(total_windows, dtype=bool)
    if silence_rms > 0.0:
        rms = torch.sqrt(torch.mean(frames * frames, dim=1)).numpy()
        active_mask &= rms >= silence_rms
    vad_mask = _vad_active_window_mask(total_windows, win=win, hop=hop, speech_regions=speech_regions)
    if vad_mask is not None:
        active_mask &= vad_mask
    active_indices = np.flatnonzero(active_mask)

    active_frames = frames[active_indices] if len(active_indices) < total_windows else frames
    on_cuda = str(device).startswith("cuda")

    if len(active_indices) == 0:
        # Degenerate all-silence audio: probe 1 zero frame to determine embedding dimension safely.
        with torch.inference_mode():
            probe = frames[:1].contiguous()
            if on_cuda:
                probe = probe.to(device)
            dim = int(model(probe).shape[-1])
        return np.zeros((total_windows, dim), dtype=np.float32)

    if onnx_session is not None and not on_cuda:
        eff_bs = min(batch_size, ORT_CPU_BATCH_SIZE) if batch_size >= ORT_CPU_BATCH_SIZE else max(1, batch_size)
        if hasattr(onnx_session, "run_specs") and callable(onnx_session.run_specs) and len(active_frames) >= 400:
            spec_parts: list[np.ndarray] = []
            with torch.inference_mode():
                for k in range(0, len(active_frames), 64):
                    batch = active_frames[k : k + 64].contiguous()
                    spec_parts.append(_extract_backbone_spec(model, batch).numpy())
            all_specs = np.concatenate(spec_parts, axis=0)
            active_emb = onnx_session.run_specs(all_specs, batch_size=eff_bs)
        else:
            out_parts: list[np.ndarray] = []
            with torch.inference_mode():
                for k in range(0, len(active_frames), eff_bs):
                    batch = active_frames[k : k + eff_bs].contiguous()
                    spec = _extract_backbone_spec(model, batch).numpy()
                    out_parts.append(onnx_session.run(["emb"], {"spec": spec})[0])
            active_emb = np.concatenate(out_parts, axis=0).astype(np.float32, copy=False)
    else:
        if on_cuda:
            model = model.to(memory_format=torch.channels_last)
        target_device = str(device)
        out_tensors = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=on_cuda):
            for k in range(0, len(active_frames), batch_size):
                batch = active_frames[k : k + batch_size].contiguous()
                if target_device != "cpu":
                    batch = batch.to(device)
                out_tensors.append(model(batch).float().cpu())
        active_emb = torch.cat(out_tensors).numpy().astype(np.float32, copy=False)

    active_emb = active_emb / np.maximum(np.linalg.norm(active_emb, axis=1, keepdims=True), 1e-12)
    if len(active_indices) == total_windows:
        return active_emb
    full_emb = np.zeros((total_windows, active_emb.shape[1]), dtype=np.float32)
    full_emb[active_indices] = active_emb
    return full_emb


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
    onnx_cache_dir: Path | None = None,
    speech_regions: list[tuple[float, float]] | None = None,
) -> SpeakerTrack:
    """Run ReDimNet sliding-window inference and build a SpeakerTrack."""
    unknown = [name for name in speakers or [] if name not in enrollment.members]
    if unknown:
        raise ValueError(f"Speakers not in the enrollment file: {', '.join(unknown)}")
    device = resolve_device(device)
    samples = read_wav_16k(audio_path)
    weights_path = Path(weights) if weights else DEFAULT_WEIGHTS
    model = load_redimnet(weights_path, device)
    onnx_session = None
    if device == "cpu":
        onnx_session = _load_or_build_onnx_session(
            model,
            weights_path=weights_path,
            win=enrollment.win,
            cache_dir=onnx_cache_dir,
        )
    used_onnx = onnx_session is not None
    try:
        emb = window_embeddings(
            samples,
            model,
            win=enrollment.win,
            hop=enrollment.hop,
            device=device,
            onnx_session=onnx_session,
            speech_regions=speech_regions,
        )
    finally:
        onnx_session = None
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
    info.update({"windows": int(len(emb)), "device": device, "backend": "onnxruntime" if used_onnx else "pytorch"})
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
    speech_regions: list[tuple[float, float]] | None = None,
) -> SpeakerTrack:
    """Return cached speaker track or compute and persist speaker_scores.npz."""
    enrollment = load_enrollment(enrollment_path)
    key = cache_key(audio_path, enrollment, speakers)
    path = speaker_scores_path(manifests_dir)
    track = SpeakerTrack.load(path, key)
    if track is not None:
        return track
    eff_regions = speech_regions if speech_regions is not None else _load_vad_speech_regions(Path(manifests_dir))
    track = compute_speaker_track(
        audio_path,
        enrollment,
        speakers=speakers,
        weights=weights,
        device=device,
        guest_spans=guest_spans,
        onnx_cache_dir=manifests_dir,
        speech_regions=eff_regions,
    )
    track.save(path, key)
    return track


def parse_speakers(value: str | None) -> list[str] | None:
    """Split a comma-separated speaker list or return None when empty."""
    names = [name.strip() for name in str(value or "").replace("，", ",").split(",") if name.strip()]
    return names or None
