"""Voice activity detection adapters (pyannote_onnx_v3 and Silero) and silence derivation."""
from __future__ import annotations

import concurrent.futures
import logging
import os
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf

from modules.official.common.models import SilenceRegion, SpeechRegion

LOGGER = logging.getLogger(__name__)


class VADAdapter(Protocol):
    def detect(self, audio_path: Path) -> list[SpeechRegion]:
        ...


class SileroVADAdapter:
    """Silero VAD wrapper."""

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 400,
        speech_pad_ms: int = 150,
    ) -> None:
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_pad_ms = speech_pad_ms

    def detect(self, audio_path: Path) -> list[SpeechRegion]:
        try:
            import torch
            from silero_vad import get_speech_timestamps  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "silero-vad is required for VAD. Install dependencies from requirements.txt."
            ) from exc

        LOGGER.info("Running CPU VAD on %s", audio_path)
        audio_tensor = _load_audio_tensor(audio_path)
        timestamps = get_speech_timestamps(
            audio_tensor,
            model=self._load_model(),
            threshold=self.threshold,
            sampling_rate=16000,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
            speech_pad_ms=self.speech_pad_ms,
            return_seconds=True,
        )
        del audio_tensor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        regions = [SpeechRegion(float(item["start"]), float(item["end"])) for item in timestamps]
        return normalize_speech_regions(regions)

    _model = None

    @classmethod
    def _load_model(cls):
        if cls._model is not None:
            return cls._model
        try:
            from silero_vad import load_silero_vad  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "silero-vad is required for VAD. Install dependencies from requirements.txt."
            ) from exc
        cls._model = load_silero_vad()
        return cls._model


class PyannoteONNXV3Adapter:
    """pyannote-onnx segmentation-3.0 VAD wrapper."""

    def __init__(
        self,
        onset: float = 0.5,
        offset: float = 0.35,
        min_speech_duration_ms: int = 180,
        min_silence_duration_ms: int = 250,
        speech_pad_ms: int = 120,
        model_name: str = "segmentation-3.0",
        show_progress: bool = True,
    ) -> None:
        self.onset = onset
        self.offset = offset
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_pad_ms = speech_pad_ms
        self.model_name = _normalize_pyannote_model_name(model_name)
        self.show_progress = show_progress

    def detect(self, audio_path: Path) -> list[SpeechRegion]:
        try:
            from pyannote_onnx import PyannoteONNX  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "pyannote_onnx_v3 VAD requires pyannote-onnx and onnxruntime. Install requirements.txt first."
            ) from exc

        LOGGER.info("Running pyannote_onnx_v3 VAD on %s", audio_path)
        model = PyannoteONNX(model_name=self.model_name, show_progress=self.show_progress)
        tracks = self._detect_tracks_fast(model, audio_path)
        if tracks is None:
            tracks = list(model.itertracks(str(audio_path), onset=self.onset, offset=self.offset))
        regions = [
            SpeechRegion(float(item["start"]), float(item["stop"]))
            for item in tracks
            if isinstance(item, dict) and "start" in item and "stop" in item
        ]
        regions = _filter_short_regions(regions, self.min_speech_duration_ms / 1000.0)
        regions = _pad_regions(regions, self.speech_pad_ms / 1000.0, audio_path)
        regions = normalize_speech_regions(regions, merge_gap_seconds=self.min_silence_duration_ms / 1000.0)
        LOGGER.info("pyannote_onnx_v3 VAD found %d speech regions", len(regions))
        return regions

    def _detect_tracks_fast(self, model, audio_path: Path) -> list[dict] | None:
        """Run batched multi-session FP32 ORT inference for segmentation-3.0 (numerically identical to itertracks)."""
        if str(os.environ.get("KOEAXIS_VAD_FAST", "1")).strip().lower() in ("0", "false", "off", "no"):
            return None
        if self.model_name != "segmentation-3.0":
            return None
        try:
            import onnxruntime as ort
        except ImportError:
            return None

        onnx_path = getattr(getattr(model, "session", None), "_model_path", None)
        if not onnx_path or not Path(onnx_path).is_file():
            try:
                from pyannote_onnx.pyannote_onnx import model_file_download  # type: ignore

                onnx_path = model_file_download("pengzhendong/pyannote-audio", f"{self.model_name}.onnx")
            except Exception:
                return None

        try:
            wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            if sr != model.sample_rate:
                return None
            if isinstance(wav, np.ndarray) and wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = np.asarray(wav, dtype=np.float32)

            duration = int(model.duration)
            step = duration // 2
            windows = list(model.sliding_window(wav, duration, step))
            if not windows:
                return []

            n_threads = _resolve_vad_threads()
            n_workers = min(4, max(1, n_threads), len(windows))
            batch_size = 8
            sessions = []
            for _ in range(n_workers):
                so = ort.SessionOptions()
                so.intra_op_num_threads = 1 if n_workers > 1 else n_threads
                so.inter_op_num_threads = 1
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sessions.append(ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]))

            in_name = sessions[0].get_inputs()[0].name
            win_arr = np.stack([w[1] for w in windows], axis=0)[:, None, :].astype(np.float32, copy=False)

            def _run_shard(args):
                sess, shard = args
                outs = []
                for pos in range(0, len(shard), batch_size):
                    outs.append(sess.run(None, {in_name: shard[pos : pos + batch_size]})[0])
                return np.concatenate(outs, axis=0) if outs else np.empty((0, 0, 7), dtype=np.float32)

            if n_workers == 1:
                raw_outs = _run_shard((sessions[0], win_arr))
            else:
                shards = np.array_split(win_arr, n_workers)
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
                    raw_outs = np.concatenate(list(executor.map(_run_shard, zip(sessions, shards))), axis=0)

            overlap = model.sample2frame(duration - step)
            overlap_chunk = np.zeros((overlap, model.num_speakers), dtype=np.float64)
            current_samples = 721
            is_active = [False] * model.num_speakers
            start = [0] * model.num_speakers
            tracks: list[dict] = []
            n_win = len(windows)
            for idx, (window_size, _window) in enumerate(windows):
                ort_outs = np.exp(raw_outs[idx])
                ort_outs[:, 1] += ort_outs[:, 4] + ort_outs[:, 5]
                ort_outs[:, 2] += ort_outs[:, 4] + ort_outs[:, 6]
                ort_outs[:, 3] += ort_outs[:, 5] + ort_outs[:, 6]
                ort_outs = ort_outs[:, 1:4]
                ort_outs = model.reorder(overlap_chunk, ort_outs)
                if idx != 0:
                    ort_outs[:overlap, :] = (ort_outs[:overlap, :] + overlap_chunk) / 2.0
                if idx != n_win - 1:
                    overlap_chunk = ort_outs[-overlap:, :]
                    ort_outs = ort_outs[:-overlap, :]
                else:
                    ort_outs = ort_outs[: model.sample2frame(window_size), :]
                for speech_probs in ort_outs:
                    current_samples += 270
                    for spk_idx, prob in enumerate(speech_probs):
                        if is_active[spk_idx]:
                            if prob < self.offset:
                                tracks.append(
                                    {
                                        "speaker": spk_idx,
                                        "start": round(start[spk_idx] / model.sample_rate, 3),
                                        "stop": round(current_samples / model.sample_rate, 3),
                                    }
                                )
                                is_active[spk_idx] = False
                        elif prob > self.onset:
                            start[spk_idx] = current_samples
                            is_active[spk_idx] = True
            for spk_idx in range(model.num_speakers):
                if is_active[spk_idx]:
                    tracks.append(
                        {
                            "speaker": spk_idx,
                            "start": round(start[spk_idx] / model.sample_rate, 3),
                            "stop": round(current_samples / model.sample_rate, 3),
                        }
                    )
            return tracks
        except Exception as exc:
            LOGGER.warning("Fast batched PyannoteONNX VAD fell back to itertracks: %s", exc)
            return None


def _resolve_vad_threads() -> int:
    for key in ("KOEAXIS_CPU_THREADS", "OMP_NUM_THREADS"):
        raw = str(os.environ.get(key) or "").strip()
        if raw.isdigit() and int(raw) >= 1:
            return min(int(raw), os.cpu_count() or 1)
    return max(1, min(4, os.cpu_count() or 1))


def create_vad_adapter(
    backend: str = "pyannote_onnx_v3",
    *,
    threshold: float = 0.5,
    onset: float = 0.5,
    offset: float = 0.35,
    min_speech_duration_ms: int = 180,
    min_silence_duration_ms: int = 250,
    speech_pad_ms: int = 120,
    pyannote_model: str = "segmentation-3.0",
) -> VADAdapter:
    """Create the requested VAD adapter instance."""
    normalized = str(backend or "pyannote_onnx_v3").strip().lower().replace("-", "_")
    if normalized in {"pyannote", "pyannote_onnx", "pyannote_onnx_v3", "segmentation_3_0"}:
        return PyannoteONNXV3Adapter(
            onset=onset,
            offset=offset,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
            model_name=pyannote_model,
        )
    if normalized == "silero":
        return SileroVADAdapter(
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
        )
    raise ValueError(f"Unsupported VAD backend: {backend}")


def _load_audio_tensor(audio_path: Path):
    import torch

    audio, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if sample_rate != 16000:
        raise RuntimeError(f"Expected 16kHz WAV for VAD, got {sample_rate} Hz: {audio_path}")
    if isinstance(audio, np.ndarray) and audio.ndim > 1:
        audio = audio.mean(axis=1)
    return torch.from_numpy(np.asarray(audio, dtype=np.float32))


def normalize_speech_regions(regions: list[SpeechRegion], merge_gap_seconds: float = 0.0) -> list[SpeechRegion]:
    """Sort and merge overlapping or close speech regions."""
    if not regions:
        return []
    ordered = sorted(regions, key=lambda item: item.start_time)
    merged: list[SpeechRegion] = [ordered[0]]
    for region in ordered[1:]:
        current = merged[-1]
        if region.start_time <= current.end_time + merge_gap_seconds:
            current.end_time = max(current.end_time, region.end_time)
            continue
        merged.append(region)
    return merged


def _normalize_pyannote_model_name(model_name: str) -> str:
    value = str(model_name or "segmentation-3.0").strip()
    if value in {"pyannote_onnx_v3", "pyannote-onnx-v3", "segmentation_3_0"}:
        return "segmentation-3.0"
    return value


def _filter_short_regions(regions: list[SpeechRegion], min_duration: float) -> list[SpeechRegion]:
    return [item for item in regions if item.end_time - item.start_time >= min_duration]


def _pad_regions(regions: list[SpeechRegion], pad_seconds: float, audio_path: Path) -> list[SpeechRegion]:
    if pad_seconds <= 0 or not regions:
        return regions
    _, duration = _load_audio_duration(audio_path)
    return [
        SpeechRegion(start_time=max(0.0, item.start_time - pad_seconds), end_time=min(duration, item.end_time + pad_seconds))
        for item in regions
    ]


def _load_audio_duration(audio_path: Path) -> tuple[int, float]:
    info = sf.info(str(audio_path))
    return int(info.samplerate), float(info.frames / info.samplerate)


def derive_silence_regions(
    speech_regions: list[SpeechRegion],
    audio_duration: float,
) -> list[SilenceRegion]:
    """Invert sorted speech regions over `[0, audio_duration]` into silence intervals."""
    if not speech_regions:
        return [SilenceRegion(start_time=0.0, end_time=audio_duration)]

    silences: list[SilenceRegion] = []
    cursor = 0.0
    for region in speech_regions:
        if region.start_time > cursor:
            silences.append(SilenceRegion(start_time=cursor, end_time=region.start_time))
        cursor = max(cursor, region.end_time)
    if cursor < audio_duration:
        silences.append(SilenceRegion(start_time=cursor, end_time=audio_duration))
    return silences
