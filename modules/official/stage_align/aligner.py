"""Forced alignment wrapper and timing collapse validation/repair for official `stage.align`."""
from __future__ import annotations

import importlib
import logging
import math
import os
import re
import sys
import threading
from dataclasses import dataclass
from typing import Any, Sequence

from modules.official.common.program_rules import GENERIC, ProgramRules

import numpy as np

from modules.official.common.model_runtime import (
    cleanup_torch as _cleanup_torch,
    normalize_device_map as _normalize_device_map,
    offline_model_loading as _offline_model_loading,
    sanitize_raw_output as _sanitize_raw_output,
)
from modules.official.common.models import AlignedSegment, AlignedToken, TranscriptSegment
from modules.official.common.performance import measure_operation
from modules.official.common.vendor_qwen import get_qwen3_forced_aligner_class

LOGGER = logging.getLogger(__name__)

BAD_ZERO_RUN = 8
MIN_COVERAGE_RATIO = 0.2
MIN_DENSE_COVERAGE_RATIO = 0.5
DENSE_ZERO_RATIO = 0.5
LOCAL_COLLAPSE_MIN_CHARS = 8
LOCAL_COLLAPSE_MAX_DURATION = 0.5
LOCAL_COLLAPSE_MAX_CPS = 35.0
LOCAL_COLLAPSE_MAX_TOKENS = 12
COVERAGE_EXPECTED_CPS = 6.0
REPAIR_MAX_CHAR_RATIO = 0.35
REPAIR_TARGET_CPS = 15.0
REPAIR_NATURAL_CPS = 8.0
REPAIR_MAX_EXPAND_TOKENS = 3
COLLAPSED_TOKEN_MAX_DURATION = 0.04

DEFAULT_ALIGN_DECODER = "dp"
DEFAULT_DP_ZERO_PENALTY = 0.0
DEFAULT_DP_MULTI_CHAR_ZERO_PENALTY = 2.0
DEFAULT_ALIGN_SHIFT_ENSEMBLE = "auto"
DEFAULT_ALIGN_SUBBIN = "auto"
DEFAULT_ALIGN_SUBBIN_RADIUS = 1
DEFAULT_ALIGN_LEADING_VAD_PENALTY = 4.0
DEFAULT_ALIGN_LEADING_VAD_THRESHOLD = 0.15
DEFAULT_ALIGN_LEADING_VAD_MIN_PEAK = 0.35
DEFAULT_ALIGN_LEADING_VAD_PAD_LEFT_MS = 40.0
DEFAULT_ALIGN_LEADING_VAD_PAD_RIGHT_MS = 80.0
_VALID_ALIGN_DECODERS = frozenset({"dp", "argmax"})
_VALID_SUBBIN_MODES = frozenset({"all", "zero", "off"})


@dataclass(frozen=True, slots=True)
class AlignTimingValidationConfig:
    min_coverage_ratio: float = MIN_COVERAGE_RATIO
    bad_zero_run: int = BAD_ZERO_RUN
    min_dense_coverage_ratio: float = MIN_DENSE_COVERAGE_RATIO
    dense_zero_ratio: float = DENSE_ZERO_RATIO
    local_collapse_min_chars: int = LOCAL_COLLAPSE_MIN_CHARS
    local_collapse_max_duration: float = LOCAL_COLLAPSE_MAX_DURATION
    local_collapse_max_cps: float = LOCAL_COLLAPSE_MAX_CPS
    local_collapse_max_tokens: int = LOCAL_COLLAPSE_MAX_TOKENS
    coverage_expected_cps: float = COVERAGE_EXPECTED_CPS
    repair_local_collapse: bool = True
    repair_max_char_ratio: float = REPAIR_MAX_CHAR_RATIO
    repair_target_cps: float = REPAIR_TARGET_CPS
    repair_natural_cps: float = REPAIR_NATURAL_CPS
    repair_max_expand_tokens: int = REPAIR_MAX_EXPAND_TOKENS


class QwenForcedAligner:
    """Forced aligner wrapper using the installed `qwen-asr` distribution."""

    def __init__(
        self,
        model_name: str,
        dtype: str = "fp16",
        device: str = "cuda",
        attn_implementation: str | None = None,
        keep_raw_model_output: bool = False,
        keep_failed_tokens: bool = False,
        model_cache_dir: str | None = None,
        local_files_only: bool = True,
        timing_validation_config: AlignTimingValidationConfig | None = None,
    ) -> None:
        self.model_name = model_name
        self.dtype = dtype
        self.device = device
        self.attn_implementation = attn_implementation
        self.keep_raw_model_output = keep_raw_model_output
        self.keep_failed_tokens = keep_failed_tokens
        self.model_cache_dir = model_cache_dir
        self.local_files_only = local_files_only
        self.timing_validation_config = timing_validation_config or AlignTimingValidationConfig()
        self._model: Any = None

    def load(self) -> None:
        LOGGER.info("Loading aligner model: %s", self.model_name)
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("torch is required for alignment") from exc

        torch_dtype = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }.get(self.dtype)
        if torch_dtype is None:
            raise ValueError(f"Unsupported dtype: {self.dtype}")

        try:
            Qwen3ForcedAligner = get_qwen3_forced_aligner_class()
        except ImportError as exc:
            raise RuntimeError("qwen-asr package is required for alignment. Install dependencies first.") from exc

        kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "device_map": _normalize_device_map(self.device),
        }
        if self.attn_implementation:
            kwargs["attn_implementation"] = self.attn_implementation
        if self.model_cache_dir:
            kwargs["cache_dir"] = self.model_cache_dir
        kwargs["local_files_only"] = self.local_files_only

        with measure_operation(
            "model_load",
            component="align",
            model=self.model_name,
            device=self.device,
            dtype=self.dtype,
            local_files_only=self.local_files_only,
        ):
            with _offline_model_loading(self.local_files_only):
                self._model = Qwen3ForcedAligner.from_pretrained(self.model_name, **kwargs)

    def run_segment(self, transcript_segment: TranscriptSegment, cleanup: bool = True) -> AlignedSegment:
        if self._model is None:
            raise RuntimeError("Aligner model is not loaded")

        LOGGER.info("Aligning %s", transcript_segment.segment_id)
        raw_output = None
        try:
            with measure_operation(
                "model_inference",
                component="align",
                model=self.model_name,
                batch_size=1,
                audio_seconds=round(
                    max(0.0, transcript_segment.global_end_time - transcript_segment.global_start_time),
                    3,
                ),
            ):
                raw_output = self._run_model_align(transcript_segment)
            return self._finalize_raw_output(transcript_segment, raw_output)
        except Exception as exc:
            LOGGER.exception("Alignment failed for %s", transcript_segment.segment_id)
            return AlignedSegment(
                segment_id=transcript_segment.segment_id,
                audio_path=transcript_segment.audio_path,
                global_start_time=transcript_segment.global_start_time,
                global_end_time=transcript_segment.global_end_time,
                text=transcript_segment.text,
                language=transcript_segment.language,
                tokens=[],
                raw_model_output=_sanitize_raw_output(raw_output) if self.keep_raw_model_output else None,
                status="failed",
                error=str(exc),
            )
        finally:
            if cleanup:
                with measure_operation("model_cleanup", component="align", full=False):
                    _cleanup_torch()

    def _finalize_raw_output(self, transcript_segment: TranscriptSegment, raw_output: Any) -> AlignedSegment:
        tokens: list[AlignedToken] = []
        try:
            tokens = _extract_tokens(raw_output, transcript_segment.global_start_time)
            timing_error = validate_aligned_token_timing(
                tokens,
                transcript_segment.global_start_time,
                transcript_segment.global_end_time,
                config=self.timing_validation_config,
            )
            recovery = None
            if timing_error and self.timing_validation_config.repair_local_collapse:
                repair = repair_local_token_collapse(
                    tokens,
                    transcript_segment.global_start_time,
                    transcript_segment.global_end_time,
                    config=self.timing_validation_config,
                )
                if repair is not None:
                    tokens, spans = repair
                    LOGGER.info(
                        "Repaired %d locally collapsed span(s) in %s: %s",
                        len(spans),
                        transcript_segment.segment_id,
                        timing_error,
                    )
                    recovery = {
                        "method": "align-local-repair",
                        "original_error": timing_error,
                        "repaired_spans": spans,
                    }
                    timing_error = None
            if timing_error:
                raise RuntimeError(timing_error)
            return AlignedSegment(
                segment_id=transcript_segment.segment_id,
                audio_path=transcript_segment.audio_path,
                global_start_time=transcript_segment.global_start_time,
                global_end_time=transcript_segment.global_end_time,
                text=transcript_segment.text,
                language=transcript_segment.language,
                tokens=tokens,
                raw_model_output=_sanitize_raw_output(raw_output) if self.keep_raw_model_output else None,
                status="completed",
                recovery=recovery,
            )
        except Exception as exc:
            LOGGER.exception("Alignment failed for %s", transcript_segment.segment_id)
            return AlignedSegment(
                segment_id=transcript_segment.segment_id,
                audio_path=transcript_segment.audio_path,
                global_start_time=transcript_segment.global_start_time,
                global_end_time=transcript_segment.global_end_time,
                text=transcript_segment.text,
                language=transcript_segment.language,
                tokens=tokens if self.keep_failed_tokens else [],
                raw_model_output=_sanitize_raw_output(raw_output) if self.keep_raw_model_output else None,
                status="failed",
                error=str(exc),
            )

    def run_segments_batch(
        self,
        transcript_segments: Sequence[TranscriptSegment],
        *,
        max_batch_size: int = 4,
        max_duration_ratio: float = 1.6,
        cleanup: bool = False,
    ) -> list[AlignedSegment]:
        """Align a batch of short segments with duration-bucketed left-padded DP decoding."""
        if self._model is None:
            raise RuntimeError("Aligner model is not loaded")
        segs = list(transcript_segments)
        if not segs:
            return []
        decoder = _resolve_align_decoder()
        can_local_batch = _supports_dp_decoder(self._model)
        can_proxy_batch = hasattr(self._model, "align_dp_batch") and callable(getattr(self._model, "align_dp_batch"))
        use_shift = _resolve_shift_ensemble(self._model) if can_local_batch else False
        if max_batch_size <= 1 or len(segs) <= 1 or decoder != "dp" or use_shift or not (can_local_batch or can_proxy_batch):
            return [self.run_segment(seg, cleanup=cleanup) for seg in segs]

        zero_penalty = _resolve_dp_zero_penalty()
        subbin_mode = _resolve_subbin_mode(False)
        indexed = sorted(
            enumerate(segs),
            key=lambda pair: max(0.01, pair[1].global_end_time - pair[1].global_start_time),
        )
        buckets: list[list[tuple[int, TranscriptSegment]]] = []
        current: list[tuple[int, TranscriptSegment]] = []
        bucket_min_dur = 0.0
        for idx, seg in indexed:
            dur = max(0.01, seg.global_end_time - seg.global_start_time)
            if not current:
                current = [(idx, seg)]
                bucket_min_dur = dur
                continue
            if len(current) < max_batch_size and dur <= bucket_min_dur * max_duration_ratio:
                current.append((idx, seg))
            else:
                buckets.append(current)
                current = [(idx, seg)]
                bucket_min_dur = dur
        if current:
            buckets.append(current)

        results: list[AlignedSegment | None] = [None] * len(segs)
        for bucket in buckets:
            if len(bucket) == 1:
                orig_idx, seg = bucket[0]
                results[orig_idx] = self.run_segment(seg, cleanup=cleanup)
                continue
            payload = [
                {
                    "segment_id": seg.segment_id,
                    "audio": seg.audio_path,
                    "text": seg.text,
                    "language": seg.language,
                }
                for _, seg in bucket
            ]
            raw_list: list[Any] | None = None
            try:
                with measure_operation(
                    "model_inference",
                    component="align",
                    model=self.model_name,
                    batch_size=len(bucket),
                    audio_seconds=round(
                        sum(max(0.0, seg.global_end_time - seg.global_start_time) for _, seg in bucket),
                        3,
                    ),
                ):
                    if can_local_batch:
                        raw_list = align_dp_batch_on_model(
                            self._model,
                            payload,
                            zero_dur_penalty=zero_penalty,
                            subbin_mode=subbin_mode,
                            padding_side="left",
                        )
                    else:
                        raw_list = self._model.align_dp_batch(
                            items=payload,
                            zero_dur_penalty=zero_penalty,
                            subbin_mode=subbin_mode,
                            padding_side="left",
                        )
            except Exception as exc:
                LOGGER.warning("Batched DP alignment failed (%s); falling back to single-segment alignment", exc)
                raw_list = None
            if not isinstance(raw_list, list) or len(raw_list) != len(bucket):
                for orig_idx, seg in bucket:
                    results[orig_idx] = self.run_segment(seg, cleanup=cleanup)
                continue
            for (orig_idx, seg), raw_output in zip(bucket, raw_list):
                if raw_output is None:
                    results[orig_idx] = self.run_segment(seg, cleanup=cleanup)
                else:
                    results[orig_idx] = self._finalize_raw_output(seg, raw_output)
        if cleanup:
            with measure_operation("model_cleanup", component="align", full=False):
                _cleanup_torch()
        return [res for res in results if res is not None]

    def _run_model_align(self, transcript_segment: TranscriptSegment) -> Any:
        decoder = _resolve_align_decoder()
        if decoder == "dp" and _supports_dp_decoder(self._model):
            zero_penalty = _resolve_dp_zero_penalty()
            use_shift = _resolve_shift_ensemble(self._model)
            subbin_mode = _resolve_subbin_mode(use_shift)
            dp_output = _align_with_dp_decoder(
                self._model,
                transcript_segment,
                zero_dur_penalty=zero_penalty,
                use_shift_ensemble=use_shift,
                subbin_mode=subbin_mode,
            )
            if dp_output is not None:
                return dp_output
        elif decoder == "dp" and hasattr(self._model, "align_dp") and callable(getattr(self._model, "align_dp")):
            zero_penalty = _resolve_dp_zero_penalty()
            subbin_mode = _resolve_subbin_mode(False)
            dp_output = self._model.align_dp(
                segment_id=transcript_segment.segment_id,
                audio=transcript_segment.audio_path,
                text=transcript_segment.text,
                language=transcript_segment.language,
                zero_dur_penalty=zero_penalty,
                subbin_mode=subbin_mode,
            )
            if dp_output is not None:
                return dp_output
        return self._model.align(
            audio=transcript_segment.audio_path,
            text=_prepare_aligner_text(transcript_segment.text),
            language=transcript_segment.language,
        )

    def close(self) -> None:
        self._model = None
        with measure_operation("model_cleanup", component="align", full=True):
            _cleanup_torch(full=True)


def _resolve_align_decoder() -> str:
    raw = os.environ.get("KOEAXIS_ALIGN_DECODER", DEFAULT_ALIGN_DECODER).strip().lower()
    if raw not in _VALID_ALIGN_DECODERS:
        raise ValueError(f"KOEAXIS_ALIGN_DECODER must be one of {sorted(_VALID_ALIGN_DECODERS)}, got {raw!r}")
    return raw


def _resolve_dp_zero_penalty() -> float | None:
    raw = os.environ.get("KOEAXIS_ALIGN_DP_ZERO_PENALTY")
    if raw is None or not raw.strip():
        return None
    stripped = raw.strip()
    try:
        value = float(stripped)
    except ValueError as exc:
        raise ValueError(f"KOEAXIS_ALIGN_DP_ZERO_PENALTY must be a finite number, got {stripped!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"KOEAXIS_ALIGN_DP_ZERO_PENALTY must be >= 0, got {stripped!r}")
    return value


def _resolve_leading_vad_penalty() -> float:
    raw = os.environ.get("KOEAXIS_ALIGN_LEADING_VAD_PENALTY")
    if raw is None or not raw.strip():
        return DEFAULT_ALIGN_LEADING_VAD_PENALTY
    stripped = raw.strip()
    try:
        value = float(stripped)
    except ValueError as exc:
        raise ValueError(f"KOEAXIS_ALIGN_LEADING_VAD_PENALTY must be a finite number, got {stripped!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"KOEAXIS_ALIGN_LEADING_VAD_PENALTY must be >= 0, got {stripped!r}")
    return value


def _default_dp_word_penalties(
    word_list: Sequence[str],
    zero_dur_penalty: float | None,
) -> list[float]:
    if zero_dur_penalty is not None:
        return [float(zero_dur_penalty)] * len(word_list)
    return [0.0 if len(word) <= 1 else DEFAULT_DP_MULTI_CHAR_ZERO_PENALTY for word in word_list]


def _silero_frame_probs_16k(audio_16k: np.ndarray) -> np.ndarray | None:
    """Compute per-32ms Silero VAD speech probabilities for a 16kHz mono waveform."""
    global _SILERO_CACHE
    chunk_size = 512
    samples = np.asarray(audio_16k, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    num_chunks = len(samples) // chunk_size
    if num_chunks <= 0:
        return None
    try:
        import torch
        from silero_vad import load_silero_vad
    except ImportError:
        return None
    try:
        with _SILERO_LOCK:
            if _SILERO_CACHE is None:
                _SILERO_CACHE = load_silero_vad()
            _SILERO_CACHE.reset_states()
            probs = np.empty(num_chunks, dtype=np.float64)
            with torch.inference_mode():
                for idx in range(num_chunks):
                    chunk = samples[idx * chunk_size : (idx + 1) * chunk_size]
                    probs[idx] = float(_SILERO_CACHE(torch.from_numpy(chunk), 16000).item())
            return probs
    except Exception:  # pragma: no cover - defensive audio/VAD guard
        LOGGER.debug("Leading VAD frame probability check skipped", exc_info=True)
        return None


def _apply_leading_vad_bias(
    score_mat: Any,
    audio_16k: np.ndarray,
    *,
    step_ms: float,
    penalty: float | None = None,
    threshold: float = DEFAULT_ALIGN_LEADING_VAD_THRESHOLD,
    min_peak: float = DEFAULT_ALIGN_LEADING_VAD_MIN_PEAK,
    pad_left_ms: float = DEFAULT_ALIGN_LEADING_VAD_PAD_LEFT_MS,
    pad_right_ms: float = DEFAULT_ALIGN_LEADING_VAD_PAD_RIGHT_MS,
    vad_probs: np.ndarray | None = None,
) -> Any:
    """Suppress false aligner peaks in leading non-speech padding before the first speech onset."""
    eff_penalty = _resolve_leading_vad_penalty() if penalty is None else float(penalty)
    if eff_penalty <= 0.0:
        return score_mat
    arr = _to_numpy_2d_float64(score_mat, name="score_mat")
    slots, num_bins = arr.shape
    if slots == 0 or num_bins <= 1 or step_ms <= 0.0:
        return score_mat
    probs = vad_probs if vad_probs is not None else _silero_frame_probs_16k(audio_16k)
    if probs is None or len(probs) == 0 or float(np.max(probs)) < min_peak:
        return score_mat
    num_chunks = len(probs)
    first_speech_bin = num_bins
    for bin_idx in range(num_bins):
        center_ms = bin_idx * step_ms
        c0 = max(0, int(math.floor((center_ms - pad_left_ms) / 32.0)))
        c1 = min(num_chunks - 1, int(math.floor((center_ms + pad_right_ms) / 32.0)))
        bin_prob = float(np.max(probs[c0 : c1 + 1])) if c0 <= c1 else float(probs[-1])
        if bin_prob >= threshold:
            first_speech_bin = bin_idx
            break
    if first_speech_bin <= 0 or first_speech_bin >= num_bins:
        return score_mat
    biased = arr.copy()
    valid = biased[:, :first_speech_bin] > -1e8
    biased[:, :first_speech_bin] = np.where(
        valid,
        biased[:, :first_speech_bin] - eff_penalty,
        biased[:, :first_speech_bin],
    )
    return biased


def _resolve_shift_ensemble(model: Any) -> bool:
    raw = os.environ.get("KOEAXIS_ALIGN_SHIFT_ENSEMBLE", DEFAULT_ALIGN_SHIFT_ENSEMBLE).strip().lower()
    if raw in ("1", "on", "true"):
        return True
    if raw in ("0", "off", "false"):
        return False
    if raw == "auto":
        device = getattr(getattr(model, "model", None), "device", None)
        return getattr(device, "type", "") == "cuda"
    raise ValueError(
        "KOEAXIS_ALIGN_SHIFT_ENSEMBLE must be one of ['auto', '1', '0', 'on', 'off', 'true', 'false'], "
        f"got {raw!r}"
    )


def _resolve_subbin_mode(use_shift: bool) -> str:
    raw = os.environ.get("KOEAXIS_ALIGN_SUBBIN", DEFAULT_ALIGN_SUBBIN).strip().lower()
    if raw == "auto":
        return "all" if use_shift else "zero"
    if raw in ("off", "0", "none"):
        return "off"
    if raw in ("all", "zero"):
        return raw
    raise ValueError(
        "KOEAXIS_ALIGN_SUBBIN must be one of ['auto', 'all', 'zero', 'off', '0', 'none'], "
        f"got {raw!r}"
    )


def _supports_dp_decoder(model: Any) -> bool:
    return (
        hasattr(model, "model")
        and hasattr(model.model, "thinker")
        and hasattr(model, "processor")
        and hasattr(model, "aligner_processor")
        and hasattr(model, "timestamp_token_id")
        and hasattr(model, "timestamp_segment_time")
    )


def _resolve_normalize_audios(model: Any) -> Any:
    model_module = sys.modules.get(type(model).__module__)
    fn = getattr(model_module, "normalize_audios", None) if model_module is not None else None
    if callable(fn):
        return fn
    return importlib.import_module("qwen_asr.inference.utils").normalize_audios


def _to_numpy_2d_float64(ts_logits: Any, *, name: str = "ts_logits") -> np.ndarray:
    if hasattr(ts_logits, "detach"):
        tensor = ts_logits.detach()
        if hasattr(tensor, "float"):
            tensor = tensor.float()
        arr = tensor.cpu().numpy()
    else:
        arr = np.asarray(ts_logits)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (N, T), got shape {arr.shape}")
    return arr


def _log_softmax_2d(logits: np.ndarray) -> np.ndarray:
    if logits.shape[0] == 0:
        return np.asarray(logits, dtype=np.float64)
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = logits - row_max
    return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))


def _softmax_2d(logits_or_log_probs: np.ndarray) -> np.ndarray:
    if logits_or_log_probs.shape[0] == 0:
        return np.asarray(logits_or_log_probs, dtype=np.float64)
    row_max = np.max(logits_or_log_probs, axis=1, keepdims=True)
    exps = np.exp(logits_or_log_probs - row_max)
    return exps / np.sum(exps, axis=1, keepdims=True)


def interleave_shifted_log_probs(ts_logits_base: Any, ts_logits_shifted: Any) -> np.ndarray:
    """Merge unshifted (80ms*k) and half-bin prepended (80ms*k'-40ms) logits onto a 40ms grid."""
    arr0 = _to_numpy_2d_float64(ts_logits_base, name="ts_logits_base")
    arr1 = _to_numpy_2d_float64(ts_logits_shifted, name="ts_logits_shifted")
    if arr0.shape[0] != arr1.shape[0]:
        raise ValueError(f"Slot mismatch between base {arr0.shape} and shifted {arr1.shape}")
    slots, b0 = arr0.shape
    b1 = arr1.shape[1]
    if slots == 0 or b0 == 0:
        return np.zeros((slots, 0), dtype=np.float64)
    if b1 < 2:
        raise ValueError(f"ts_logits_shifted must have at least 2 bins, got shape {arr1.shape}")

    lp0 = _log_softmax_2d(arr0)
    lp1 = _log_softmax_2d(arr1)
    total_u = max(2 * b0 - 1, 2 * (b1 - 1))
    grid = np.full((slots, total_u), -1e9, dtype=np.float64)
    grid[:, 0 : 2 * b0 : 2] = lp0
    grid[:, 1 : 2 * b1 - 1 : 2] = lp1[:, 1:]
    return grid


def dp_monotonic_decode_bins(
    ts_logits: Any,
    *,
    zero_dur_penalty: float = 0.0,
    word_zero_penalties: Sequence[float] | None = None,
) -> list[int]:
    """Decode monotonic timestamp bin indices globally from raw slot logits via prefix-max DP."""
    arr = _to_numpy_2d_float64(ts_logits, name="ts_logits")
    slots, bins = arr.shape
    if slots == 0 or bins == 0:
        return []
    if word_zero_penalties is not None:
        if len(word_zero_penalties) * 2 != slots:
            raise ValueError(
                f"word_zero_penalties length must be slots//2 ({slots // 2}), got {len(word_zero_penalties)}"
            )
        for p in word_zero_penalties:
            if not math.isfinite(float(p)) or float(p) < 0.0:
                raise ValueError(f"word_zero_penalties entries must be finite and >= 0, got {p!r}")
    elif zero_dur_penalty < 0.0 or not math.isfinite(zero_dur_penalty):
        raise ValueError(f"zero_dur_penalty must be finite and >= 0, got {zero_dur_penalty!r}")

    log_probs = _log_softmax_2d(arr)

    dp = np.empty((slots, bins), dtype=np.float64)
    backptr = np.zeros((slots, bins), dtype=np.int64)
    dp[0] = log_probs[0]

    for i in range(1, slots):
        prev = dp[i - 1]
        prefix_val = np.empty(bins, dtype=np.float64)
        prefix_idx = np.empty(bins, dtype=np.int64)
        best_v = float(prev[0])
        best_k = 0
        prefix_val[0] = best_v
        prefix_idx[0] = 0
        for t in range(1, bins):
            val = float(prev[t])
            if val > best_v:
                best_v = val
                best_k = t
            prefix_val[t] = best_v
            prefix_idx[t] = best_k

        if i % 2 == 0:
            pen = 0.0
        elif word_zero_penalties is not None:
            pen = float(word_zero_penalties[(i - 1) // 2])
        else:
            pen = float(zero_dur_penalty)

        if pen <= 0.0:
            dp[i] = log_probs[i] + prefix_val
            backptr[i] = prefix_idx
        else:
            dp[i, 0] = log_probs[i, 0] + prev[0] - pen
            backptr[i, 0] = 0
            for t in range(1, bins):
                pos_score = float(prefix_val[t - 1])
                zero_score = float(prev[t]) - pen
                if pos_score >= zero_score:
                    dp[i, t] = log_probs[i, t] + pos_score
                    backptr[i, t] = prefix_idx[t - 1]
                else:
                    dp[i, t] = log_probs[i, t] + zero_score
                    backptr[i, t] = t

    path = [0] * slots
    cur = int(np.argmax(dp[slots - 1]))
    for i in range(slots - 1, -1, -1):
        path[i] = cur
        if i > 0:
            cur = int(backptr[i, cur])
    return path


def refine_subbin_times_ms(
    bins: Sequence[int],
    logits_or_log_probs: Any,
    *,
    seg_time_ms: float,
    max_ms: float,
    mode: str = "all",
    radius: int = DEFAULT_ALIGN_SUBBIN_RADIUS,
) -> list[float]:
    """Refine decoded integer timestamp bins to millisecond times via local probability centroids."""
    if mode not in _VALID_SUBBIN_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_SUBBIN_MODES)}, got {mode!r}")
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius!r}")
    slots = len(bins)
    if slots == 0:
        return []

    effective_max = max(0.0, float(max_ms))
    if mode == "off" or radius == 0:
        out: list[float] = []
        for b in bins:
            val = max(0.0, min(effective_max, float(b) * seg_time_ms))
            if out and val < out[-1]:
                val = out[-1]
            out.append(val)
        return out

    arr = _to_numpy_2d_float64(logits_or_log_probs, name="logits_or_log_probs")
    if arr.shape[0] != slots:
        raise ValueError(f"Slot count mismatch: bins={slots}, logits={arr.shape[0]}")
    probs = _softmax_2d(arr)
    num_bins = probs.shape[1]

    centroids: list[float] = []
    for i, b in enumerate(bins):
        lo = max(0, int(b) - radius)
        hi = min(num_bins - 1, int(b) + radius)
        w = probs[i, lo : hi + 1]
        w_sum = float(np.sum(w))
        if w_sum > 0.0:
            grid = np.arange(lo, hi + 1, dtype=np.float64)
            f_bin = float(np.sum(grid * w) / w_sum)
        else:
            f_bin = float(b)
        centroids.append(max(0.0, min(effective_max, f_bin * seg_time_ms)))

    if mode == "all":
        out = []
        for val in centroids:
            if out and val < out[-1]:
                val = out[-1]
            out.append(val)
        return out

    times_ms: list[float] = []
    for b in bins:
        val = max(0.0, min(effective_max, float(b) * seg_time_ms))
        if times_ms and val < times_ms[-1]:
            val = times_ms[-1]
        times_ms.append(val)

    zero_slot = [False] * slots
    for w in range(slots // 2):
        if bins[2 * w] == bins[2 * w + 1]:
            zero_slot[2 * w] = True
            zero_slot[2 * w + 1] = True

    idx = 0
    while idx < slots:
        if not zero_slot[idx]:
            idx += 1
            continue
        left = idx
        right = idx
        while right + 1 < slots and zero_slot[right + 1]:
            right += 1
        lo_bound = times_ms[left - 1] if left > 0 else 0.0
        hi_bound = times_ms[right + 1] if right + 1 < slots else effective_max
        for pos in range(left, right + 1):
            val = min(hi_bound, max(lo_bound, centroids[pos]))
            if pos > left:
                val = max(val, times_ms[pos - 1])
            times_ms[pos] = val
        idx = right + 1
    return times_ms


def _extract_ts_logits_single_pass(
    model: Any,
    aligner_input_text: str,
    audio: np.ndarray,
    seg_time_ms: float,
) -> np.ndarray:
    import torch

    dur_ms = len(audio) / 16.0
    inputs = model.processor(
        text=[aligner_input_text],
        audio=[audio],
        return_tensors="pt",
        padding=True,
    )
    inner_model = model.model
    inputs = inputs.to(inner_model.device).to(inner_model.dtype)
    try:
        with torch.inference_mode():
            logits = inner_model.thinker(**inputs).logits
        max_bin = min(logits.shape[-1] - 1, max(1, int(math.ceil(dur_ms / seg_time_ms)) + 1))
        ts_mask = inputs["input_ids"][0] == int(model.timestamp_token_id)
        return logits[0, ts_mask, : max_bin + 1].detach().to(dtype=torch.float32, device="cpu").numpy()
    finally:
        if "logits" in locals():
            del logits
        del inputs


_ALIGNER_ASCII_SEP_RE = re.compile(r"([A-Za-z0-9])([@/。、！？!?,;:]+)([A-Za-z0-9])")
_ALIGNER_ASCII_DOT_LEFT_RE = re.compile(r"([A-Za-z])(\.)([A-Za-z0-9])")
_ALIGNER_ASCII_DOT_RIGHT_RE = re.compile(r"([A-Za-z0-9])(\.)([A-Za-z])")


def _prepare_aligner_text(text: str) -> str:
    """Separate ASCII-adjacent punctuation so Qwen3ForceAlignProcessor keeps word boundaries."""
    current = text
    while True:
        updated = _ALIGNER_ASCII_SEP_RE.sub(r"\1 \2 \3", current)
        updated = _ALIGNER_ASCII_DOT_LEFT_RE.sub(r"\1 \2 \3", updated)
        updated = _ALIGNER_ASCII_DOT_RIGHT_RE.sub(r"\1 \2 \3", updated)
        if updated == current:
            return updated
        current = updated


def _align_with_dp_decoder(
    model: Any,
    transcript_segment: TranscriptSegment,
    *,
    zero_dur_penalty: float | None = None,
    use_shift_ensemble: bool = False,
    subbin_mode: str = "zero",
) -> dict[str, Any] | None:
    normalize_audios = _resolve_normalize_audios(model)
    audios = normalize_audios(transcript_segment.audio_path)
    if not audios:
        return {"tokens": []}
    audio0 = np.asarray(audios[0], dtype=np.float32)
    if len(audio0) == 0:
        return {"tokens": []}

    word_list, aligner_input_text = model.aligner_processor.encode_timestamp(
        _prepare_aligner_text(transcript_segment.text),
        transcript_segment.language,
    )
    if not word_list:
        return {"tokens": []}

    seg_time_ms = float(model.timestamp_segment_time)
    orig_dur_ms = len(audio0) / 16.0
    ts_logits_0 = _extract_ts_logits_single_pass(model, aligner_input_text, audio0, seg_time_ms)
    if ts_logits_0.shape[0] != 2 * len(word_list):
        LOGGER.warning(
            "DP decoder slot mismatch for %s (got %d slots for %d words); falling back to model.align()",
            transcript_segment.segment_id,
            ts_logits_0.shape[0],
            len(word_list),
        )
        return None

    active_shift = use_shift_ensemble
    score_mat: Any = ts_logits_0
    step_ms = seg_time_ms
    if active_shift:
        prepend_samples = max(1, int(round((seg_time_ms / 2.0) * 16.0)))
        audio1 = np.concatenate([np.zeros(prepend_samples, dtype=audio0.dtype), audio0])
        ts_logits_1 = _extract_ts_logits_single_pass(model, aligner_input_text, audio1, seg_time_ms)
        if ts_logits_1.shape[0] != 2 * len(word_list) or ts_logits_1.shape[1] < 2:
            LOGGER.warning(
                "Shift-ensemble pass mismatch for %s (shape %s for %d words); using single-pass DP",
                transcript_segment.segment_id,
                ts_logits_1.shape,
                len(word_list),
            )
            active_shift = False
        else:
            score_mat = interleave_shifted_log_probs(ts_logits_0, ts_logits_1)
            step_ms = seg_time_ms / 2.0

    word_penalties = _default_dp_word_penalties(word_list, zero_dur_penalty)
    score_mat = _apply_leading_vad_bias(score_mat, audio0, step_ms=step_ms)

    resolved_subbin = subbin_mode
    if not active_shift and os.environ.get("KOEAXIS_ALIGN_SUBBIN", DEFAULT_ALIGN_SUBBIN).strip().lower() == "auto":
        resolved_subbin = "zero"

    bins = dp_monotonic_decode_bins(score_mat, word_zero_penalties=word_penalties)
    times_ms = refine_subbin_times_ms(
        bins,
        score_mat,
        seg_time_ms=step_ms,
        max_ms=orig_dur_ms,
        mode=resolved_subbin,
        radius=DEFAULT_ALIGN_SUBBIN_RADIUS,
    )
    return {
        "tokens": [
            {
                "text": word,
                "start_time": round(times_ms[2 * idx] / 1000.0, 3),
                "end_time": round(times_ms[2 * idx + 1] / 1000.0, 3),
            }
            for idx, word in enumerate(word_list)
        ]
    }


def align_dp_single_on_model(
    model: Any,
    *,
    segment_id: str = "segment",
    audio: str,
    text: str,
    language: str = "Japanese",
    zero_dur_penalty: float | None = None,
    subbin_mode: str = "zero",
) -> dict[str, Any] | None:
    """Run single-segment DP monotonic alignment directly on a loaded Qwen3ForcedAligner."""
    if not _supports_dp_decoder(model):
        return None
    seg = TranscriptSegment(
        segment_id=segment_id,
        audio_path=audio,
        global_start_time=0.0,
        global_end_time=0.0,
        text=text,
        language=language,
    )
    use_shift = _resolve_shift_ensemble(model)
    return _align_with_dp_decoder(
        model,
        seg,
        zero_dur_penalty=zero_dur_penalty,
        use_shift_ensemble=use_shift,
        subbin_mode=subbin_mode,
    )


def align_dp_batch_on_model(
    model: Any,
    items: Sequence[dict[str, Any]],
    *,
    zero_dur_penalty: float | None = None,
    subbin_mode: str = "zero",
    padding_side: str = "left",
) -> list[dict[str, Any] | None]:
    """Run left-padded batched single-pass DP alignment on a loaded Qwen3ForcedAligner."""
    import torch

    if not items:
        return []
    if not _supports_dp_decoder(model):
        return [None] * len(items)

    normalize_audios = _resolve_normalize_audios(model)
    seg_time_ms = float(model.timestamp_segment_time)
    ts_token_id = int(model.timestamp_token_id)
    results: list[dict[str, Any] | None] = [None] * len(items)

    active_indices: list[int] = []
    texts: list[str] = []
    word_lists: list[list[str]] = []
    audios: list[np.ndarray] = []
    durs_ms: list[float] = []

    for idx, item in enumerate(items):
        raw_audios = normalize_audios(item["audio"])
        if not raw_audios:
            results[idx] = {"tokens": []}
            continue
        audio0 = np.asarray(raw_audios[0], dtype=np.float32)
        if len(audio0) == 0:
            results[idx] = {"tokens": []}
            continue
        word_list, aligner_input_text = model.aligner_processor.encode_timestamp(
            _prepare_aligner_text(str(item.get("text") or "")),
            str(item.get("language") or "Japanese"),
        )
        if not word_list:
            results[idx] = {"tokens": []}
            continue
        active_indices.append(idx)
        texts.append(aligner_input_text)
        word_lists.append(word_list)
        audios.append(audio0)
        durs_ms.append(len(audio0) / 16.0)

    if not active_indices:
        return results

    tokenizer = getattr(model.processor, "tokenizer", None)
    prev_padding_side = getattr(tokenizer, "padding_side", None) if tokenizer is not None else None
    inner_model = model.model
    inputs = None
    logits = None
    try:
        if tokenizer is not None and padding_side:
            tokenizer.padding_side = padding_side
        inputs = model.processor(
            text=texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(inner_model.device).to(inner_model.dtype)
        with torch.inference_mode():
            logits = inner_model.thinker(**inputs).logits
        resolved_subbin = subbin_mode
        if os.environ.get("KOEAXIS_ALIGN_SUBBIN", DEFAULT_ALIGN_SUBBIN).strip().lower() == "auto":
            resolved_subbin = "zero"
        for batch_pos, orig_idx in enumerate(active_indices):
            word_list = word_lists[batch_pos]
            dur_ms = durs_ms[batch_pos]
            max_bin = min(logits.shape[-1] - 1, max(1, int(math.ceil(dur_ms / seg_time_ms)) + 1))
            ts_mask = inputs["input_ids"][batch_pos] == ts_token_id
            ts_logits = logits[batch_pos, ts_mask, : max_bin + 1].detach().to(dtype=torch.float32, device="cpu").numpy()
            if ts_logits.shape[0] != 2 * len(word_list):
                LOGGER.warning(
                    "Batched DP decoder slot mismatch for %s (got %d slots for %d words); item will fallback",
                    items[orig_idx].get("segment_id", orig_idx),
                    ts_logits.shape[0],
                    len(word_list),
                )
                results[orig_idx] = None
                continue
            word_penalties = _default_dp_word_penalties(word_list, zero_dur_penalty)
            score_mat = _apply_leading_vad_bias(ts_logits, audios[batch_pos], step_ms=seg_time_ms)
            bins = dp_monotonic_decode_bins(score_mat, word_zero_penalties=word_penalties)
            times_ms = refine_subbin_times_ms(
                bins,
                score_mat,
                seg_time_ms=seg_time_ms,
                max_ms=dur_ms,
                mode=resolved_subbin,
                radius=DEFAULT_ALIGN_SUBBIN_RADIUS,
            )
            results[orig_idx] = {
                "tokens": [
                    {
                        "text": word,
                        "start_time": round(times_ms[2 * w] / 1000.0, 3),
                        "end_time": round(times_ms[2 * w + 1] / 1000.0, 3),
                    }
                    for w, word in enumerate(word_list)
                ]
            }
    finally:
        if tokenizer is not None and prev_padding_side is not None:
            tokenizer.padding_side = prev_padding_side
        if logits is not None:
            del logits
        if inputs is not None:
            del inputs
    return results


def _extract_tokens(raw_output: Any, global_offset: float) -> list[AlignedToken]:
    if isinstance(raw_output, list):
        if not raw_output:
            return []
        return _extract_tokens(raw_output[0], global_offset)
    token_rows = None
    if isinstance(raw_output, dict):
        token_rows = raw_output.get("tokens") or raw_output.get("words") or raw_output.get("timestamps")
    elif hasattr(raw_output, "items"):
        token_rows = raw_output.items
    elif hasattr(raw_output, "tokens"):
        token_rows = raw_output.tokens
    if token_rows is None:
        return []

    tokens: list[AlignedToken] = []
    for item in token_rows:
        if isinstance(item, dict):
            text = item.get("text") or item.get("token") or item.get("word") or ""
            start_time = float(item.get("start") or item.get("start_time") or 0.0)
            end_time = float(item.get("end") or item.get("end_time") or start_time)
        else:
            text = str(getattr(item, "text", getattr(item, "token", "")))
            start_time = float(getattr(item, "start_time", getattr(item, "start", 0.0)))
            end_time = float(getattr(item, "end_time", getattr(item, "end", start_time)))
        tokens.append(
            AlignedToken(
                text=str(text),
                start_time=round(global_offset + start_time, 3),
                end_time=round(global_offset + end_time, 3),
            )
        )
    return tokens


def validate_aligned_token_timing(
    tokens: list[AlignedToken],
    global_start_time: float,
    global_end_time: float,
    *,
    config: AlignTimingValidationConfig | None = None,
) -> str | None:
    config = config or AlignTimingValidationConfig()
    if not tokens:
        return "alignment returned no tokens"

    zero_count = 0
    zero_run = 0
    max_zero_run = 0
    positive_start: float | None = None
    positive_end: float | None = None
    previous_start: float | None = None

    for token in tokens:
        if token.end_time <= token.start_time:
            zero_count += 1
            zero_run += 1
            max_zero_run = max(max_zero_run, zero_run)
        else:
            zero_run = 0
            positive_start = token.start_time if positive_start is None else min(positive_start, token.start_time)
            positive_end = token.end_time if positive_end is None else max(positive_end, token.end_time)
        if previous_start is not None and token.start_time < previous_start:
            return "alignment token timestamps are not monotonic"
        previous_start = token.start_time

    segment_duration = max(0.0, global_end_time - global_start_time)
    covered_duration = max(0.0, (positive_end or global_start_time) - (positive_start or global_start_time))
    reference_duration = _coverage_reference_duration(tokens, segment_duration, config)
    if reference_duration > 0 and covered_duration / reference_duration < config.min_coverage_ratio:
        return f"alignment token timing unreliable: covered {covered_duration:.3f}s of {segment_duration:.3f}s"

    zero_ratio = zero_count / max(len(tokens), 1)
    if max_zero_run > config.bad_zero_run:
        return f"alignment token timing unreliable: zero-duration run {max_zero_run}"
    if (
        reference_duration > 0
        and zero_ratio >= config.dense_zero_ratio
        and covered_duration / reference_duration < config.min_dense_coverage_ratio
    ):
        return (
            "alignment token timing unreliable: "
            f"zero-duration ratio {zero_ratio:.2f} with covered {covered_duration:.3f}s of {segment_duration:.3f}s"
        )
    collapse_error = _validate_local_token_density(tokens, config=config)
    if collapse_error:
        return collapse_error
    return None


def _coverage_reference_duration(
    tokens: list[AlignedToken],
    segment_duration: float,
    config: AlignTimingValidationConfig,
) -> float:
    if config.coverage_expected_cps <= 0:
        return segment_duration
    chars = sum(len(token.text.strip()) for token in tokens)
    return min(segment_duration, chars / config.coverage_expected_cps)


def _local_density_windows(
    tokens: list[AlignedToken],
    *,
    config: AlignTimingValidationConfig,
):
    indexed = [
        (index, token)
        for index, token in enumerate(tokens)
        if token.text.strip() and token.end_time >= token.start_time
    ]
    for position, (first_index, first) in enumerate(indexed):
        chars = 0
        window_start = first.start_time
        window_end = first.end_time
        for index, token in indexed[position : position + config.local_collapse_max_tokens]:
            chars += len(token.text.strip())
            window_end = max(window_end, token.end_time)
            duration = window_end - window_start
            if duration <= 0:
                continue
            if (
                chars >= config.local_collapse_min_chars
                and duration <= config.local_collapse_max_duration
                and chars / duration >= config.local_collapse_max_cps
            ):
                yield first_index, index, chars, duration


def _validate_local_token_density(
    tokens: list[AlignedToken],
    *,
    config: AlignTimingValidationConfig,
) -> str | None:
    for _first, _last, chars, duration in _local_density_windows(tokens, config=config):
        cps = chars / duration
        return f"alignment token timing unreliable: local density {chars} chars in {duration:.3f}s ({cps:.1f} cps)"
    return None


def _collapsed_token_indices(tokens: list[AlignedToken], *, config: AlignTimingValidationConfig) -> list[int]:
    collapsed: set[int] = set()
    for first, last, _chars, _duration in _local_density_windows(tokens, config=config):
        for index in range(first, last + 1):
            token = tokens[index]
            length = max(len(token.text.strip()), 1)
            duration = token.end_time - token.start_time
            if duration <= COLLAPSED_TOKEN_MAX_DURATION or length / max(duration, 1e-6) >= config.local_collapse_max_cps:
                collapsed.add(index)
    return sorted(collapsed)


def _index_runs(indices: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for index in indices:
        if runs and index <= runs[-1][1] + 2:
            runs[-1] = (runs[-1][0], index)
        else:
            runs.append((index, index))
    return runs


def repair_local_token_collapse(
    tokens: list[AlignedToken],
    global_start_time: float,
    global_end_time: float,
    *,
    config: AlignTimingValidationConfig | None = None,
) -> tuple[list[AlignedToken], list[dict[str, Any]]] | None:
    config = config or AlignTimingValidationConfig()
    collapsed = _collapsed_token_indices(tokens, config=config)
    if not collapsed:
        return None
    total_chars = sum(len(token.text.strip()) for token in tokens)
    collapsed_chars = sum(len(tokens[index].text.strip()) for index in collapsed)
    if total_chars <= 0 or collapsed_chars / total_chars > config.repair_max_char_ratio:
        return None

    repaired = [AlignedToken(token.text, token.start_time, token.end_time) for token in tokens]
    count = len(repaired)
    spans: list[dict[str, Any]] = []
    for run_start, run_end in _index_runs(collapsed):
        low, high = run_start, run_end
        for _ in range(config.repair_max_expand_tokens + 1):
            left, right, chars = _repair_window(repaired, low, high, global_start_time, global_end_time)
            if right - left > 0 and chars / (right - left) <= config.repair_target_cps:
                break
            if low == 0 and high == count - 1:
                break
            low, high = max(0, low - 1), min(count - 1, high + 1)
        left, right, chars = _repair_window(repaired, low, high, global_start_time, global_end_time)
        if right - left <= 0:
            return None
        needed = chars / config.repair_natural_cps if config.repair_natural_cps > 0 else right - left
        if needed < right - left:
            anchor = tokens[run_start].start_time
            left = min(max(anchor - needed / 2, left), right - needed)
            right = left + needed
        cursor = left
        for index in range(low, high + 1):
            duration = (right - left) * max(len(repaired[index].text.strip()), 1) / chars
            repaired[index] = AlignedToken(repaired[index].text, round(cursor, 3), round(cursor + duration, 3))
            cursor += duration
        spans.append(
            {
                "token_start": low,
                "token_end": high,
                "collapsed_text": "".join(tokens[index].text for index in range(run_start, run_end + 1)),
                "text": "".join(token.text for token in repaired[low : high + 1]),
                "start_time": round(left, 3),
                "end_time": round(right, 3),
            }
        )
    if validate_aligned_token_timing(repaired, global_start_time, global_end_time, config=config):
        return None
    return repaired, spans


def _repair_window(
    tokens: list[AlignedToken],
    low: int,
    high: int,
    global_start_time: float,
    global_end_time: float,
) -> tuple[float, float, int]:
    left = tokens[low - 1].end_time if low > 0 else global_start_time
    right = tokens[high + 1].start_time if high + 1 < len(tokens) else global_end_time
    chars = sum(max(len(tokens[index].text.strip()), 1) for index in range(low, high + 1))
    return left, right, chars


_SILERO_CACHE: Any = None
_SILERO_LOCK = threading.Lock()
_LEADING_PARTICLE_CHARS = frozenset("がをはにでのとも")


def _silero_speech_intervals(audio_path: str | os.PathLike[str], start_s: float, end_s: float) -> list[tuple[float, float]]:
    """Run Silero VAD over `[max(0, start_s - 1.0), end_s + 1.5]` returning global `(s, e)` speech spans."""
    global _SILERO_CACHE
    try:
        import soundfile as sf
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError:
        return []
    path_str = str(audio_path)
    if not path_str or not os.path.isfile(path_str):
        return []
    try:
        info = sf.info(path_str)
        sr = int(info.samplerate)
        total_frames = int(info.frames)
        if sr <= 0 or total_frames <= 0:
            return []
        pad_pre_s = 1.0
        pad_post_s = 1.5
        win_start_s = max(0.0, float(start_s) - pad_pre_s)
        win_end_s = min(total_frames / sr, float(end_s) + pad_post_s)
        frame_start = max(0, int(round(win_start_s * sr)))
        frame_count = max(0, int(round(win_end_s * sr)) - frame_start)
        if frame_count <= 0:
            return []
        wav, read_sr = sf.read(path_str, start=frame_start, frames=frame_count, dtype="float32", always_2d=False)
        if isinstance(wav, np.ndarray) and wav.ndim > 1:
            wav = wav.mean(axis=1)
        if read_sr != 16000:
            import torchaudio.functional as AF  # pragma: no cover

            wav = AF.resample(torch.from_numpy(np.asarray(wav, dtype=np.float32)), read_sr, 16000).numpy()
            eval_sr = 16000
        else:
            eval_sr = read_sr
        with _SILERO_LOCK:
            if _SILERO_CACHE is None:
                _SILERO_CACHE = load_silero_vad()
            timestamps = get_speech_timestamps(
                torch.from_numpy(np.asarray(wav, dtype=np.float32)),
                model=_SILERO_CACHE,
                threshold=0.35,
                sampling_rate=eval_sr,
                min_speech_duration_ms=150,
                min_silence_duration_ms=250,
                speech_pad_ms=60,
                return_seconds=True,
            )
        return [(win_start_s + float(item["start"]), win_start_s + float(item["end"])) for item in timestamps]
    except Exception:  # pragma: no cover - defensive audio read guard
        LOGGER.debug("VAD slice check skipped for %s [%.2f, %.2f]", path_str, start_s, end_s, exc_info=True)
        return []


def repair_collapsed_name_timing(
    rows: list[dict[str, Any]], words: list[dict[str, Any]], program: ProgramRules,
) -> int:
    """Recover timing, not spelling, from a second name + honorific in a silent gap."""
    names = {alias for member in program.aliases for alias in program.names_for(member)}
    if not names or not words:
        return 0
    changes = 0
    for row in rows:
        tokens = row.get("tokens") or []
        for i, (name, honor) in enumerate(zip(tokens, tokens[1:])):
            if name["text"] not in names or name["end_time"] != name["start_time"]:
                continue
            suffix = honor["text"]
            if suffix not in ("さん", "ちゃん", "くん", "様"):
                continue
            start, end = round(name["start_time"] * 1000), round(honor["start_time"] * 1000)
            if not 500 <= end - start <= 3000:
                continue
            window = [w for w in words if start <= w["start_ms"] <= end + 200]
            anchors = [j for j, w in enumerate(window) if w["text"].startswith(suffix)
                       and abs(w["start_ms"] - end) <= 200]
            if len(anchors) != 1:
                continue
            j = anchors[0]
            # Require contiguous words and a known reading immediately before the honorific.
            for k in range(j - 1, -1, -1):
                if window[k + 1]["start_ms"] - window[k]["end_ms"] > 120:
                    break
                reading = "".join(w["text"] for w in window[k:j])
                onset = window[k]["start_ms"]
                if reading not in names or not start + 250 <= onset <= end - 80:
                    continue
                if i and tokens[i - 1]["end_time"] > onset / 1000:
                    break
                name.update(start_time=onset / 1000, end_time=honor["start_time"])
                changes += 1
                # A preceding repeated token can have collapsed into the same frame.
                if i >= 2 and k and tokens[i - 2]["text"] == tokens[i - 1]["text"]:
                    prev = tokens[i - 1]
                    if (prev["end_time"] - prev["start_time"] <= 0.0011
                            and "".join(w["text"] for w in window[:k]) == prev["text"]
                            and start <= window[0]["start_ms"] < window[k - 1]["end_ms"] <= onset):
                        prev.update(start_time=window[0]["start_ms"] / 1000, end_time=window[k - 1]["end_ms"] / 1000)
                        changes += 1
                break
    return changes


def trim_leading_bgm_and_gap_drift(
    aligned_rows: list[dict[str, Any]],
    source_audio_path: str | os.PathLike[str] | None = None,
    *,
    vad_detector: Any = None,
    enable_vad: bool = True,
    program: ProgramRules = GENERIC,
) -> int:
    """Repair anomalous leading BGM token onsets, overlapping leading phrases across long gaps, and email+SNS drift."""
    changes = 0
    detector = vad_detector
    if detector is None and enable_vad:
        detector = _silero_speech_intervals

    def _row_audio(row: dict[str, Any]) -> str:
        p = str(source_audio_path or "") if source_audio_path else ""
        if p and os.path.isfile(p):
            return p
        return str(row.get("audio_path") or "")

    # Pass 1: Leading BGM long-token onset tightening & overlapped prefix across internal laughter/silence gaps.
    prev_last_tok_end: float | None = None
    for row in aligned_rows:
        if not isinstance(row, dict) or row.get("status") not in {None, "completed"}:
            continue
        toks = row.get("tokens")
        if not isinstance(toks, list) or not toks:
            continue

        # Rule A: Super-long leading token (or post-silence token >= 1.2s gap) pulled early by BGM.
        tok0 = toks[0]
        if isinstance(tok0, dict):
            t0_s = float(tok0.get("start_time", 0.0) or 0.0)
            t0_e = float(tok0.get("end_time", t0_s) or t0_s)
            t0_txt = str(tok0.get("text") or "").strip()
            t0_dur = t0_e - t0_s
            threshold_s = max(2.4, 0.30 * max(1, len(t0_txt)))
            gap_from_prev = (t0_s - prev_last_tok_end) if prev_last_tok_end is not None else 99.0
            if t0_txt and t0_dur > threshold_s and gap_from_prev >= 1.2 and detector is not None:
                audio_p = _row_audio(row)
                vad_spans = detector(audio_p, t0_s, t0_e) if audio_p else []
                overlapping = [(vs, ve) for vs, ve in vad_spans if ve > t0_s and vs <= t0_e + 0.15]
                new_s: float | None = None
                if overlapping:
                    first_vs, _ = min(overlapping, key=lambda pair: pair[0])
                    if first_vs > t0_s + 0.50 and (t0_e - first_vs) >= 0.20:
                        min_word_span = max(0.35, 0.05 * len(t0_txt))
                        new_s = max(t0_s, min(first_vs - 0.08, t0_e - min_word_span))
                elif t0_dur > 3.5:
                    new_s = max(t0_s, t0_e - max(1.5, 0.22 * len(t0_txt)))
                if new_s is not None and new_s > t0_s + 0.15 and new_s < t0_e - 0.15:
                    tok0["start_time"] = round(new_s, 3)
                    changes += 1

        # Rule B: Segment-leading 1..3 tokens overlapped onto previous segment + followed by >=1.5s gap + particle.
        if prev_last_tok_end is not None and len(toks) >= 2:
            first_s = float(toks[0].get("start_time", 0.0) or 0.0)
            if first_s < prev_last_tok_end - 0.05:
                for k in range(1, min(4, len(toks))):
                    prefix = toks[:k]
                    nxt = toks[k]
                    pre_end = float(prefix[-1].get("end_time", 0.0) or 0.0)
                    nxt_s = float(nxt.get("start_time", 0.0) or 0.0)
                    prefix_dur = pre_end - first_s
                    prefix_chars = sum(len(str(t.get("text") or "").strip()) for t in prefix)
                    nxt_txt = str(nxt.get("text") or "").strip()
                    gap_s = nxt_s - pre_end
                    if (
                        0.05 <= prefix_dur <= 1.2
                        and 1 <= prefix_chars <= 12
                        and gap_s >= 1.5
                        and nxt_txt
                        and nxt_txt[0] in _LEADING_PARTICLE_CHARS
                    ):
                        target_span = min(1.0, max(0.50, 0.075 * prefix_chars))
                        new_start = max(pre_end, nxt_s - target_span)
                        weights = [max(1, len(str(t.get("text") or "").strip())) for t in prefix]
                        total_w = max(1, sum(weights))
                        cursor = new_start
                        for idx_p, (ptok, w) in enumerate(zip(prefix, weights, strict=True)):
                            piece_end = nxt_s if idx_p == len(prefix) - 1 else cursor + (nxt_s - new_start) * (w / total_w)
                            ptok["start_time"] = round(cursor, 3)
                            ptok["end_time"] = round(piece_end, 3)
                            cursor = piece_end
                        changes += 1
                        break

        prev_last_tok_end = max(float(t.get("end_time", 0.0) or 0.0) for t in toks)

    # Pass 2: Email + isolated short ASCII/SNS token anchored before long blank followed by continuation particle.
    markers = ("@", *program.mail_locals, *(d.split(".")[0] for d in program.mail_domains))
    marker_re = re.compile("|".join(map(re.escape, markers)), re.IGNORECASE)
    domains = "|".join(re.escape(d).replace(r"\.", r"\.?") for d in program.mail_domains)
    merged_sns = re.compile(rf"^(.+?(?:{domains}))(sns)$", re.IGNORECASE) if domains else None
    flat_refs: list[tuple[dict[str, Any], int]] = []
    for row in aligned_rows:
        if not isinstance(row, dict) or row.get("status") not in {None, "completed"}:
            continue
        toks = row.get("tokens")
        if isinstance(toks, list):
            for idx_t in range(len(toks)):
                flat_refs.append((row, idx_t))

    idx = 0
    while idx + 1 < len(flat_refs):
        row_a, i_a = flat_refs[idx]
        tok_a = row_a["tokens"][i_a]
        txt_a = str(tok_a.get("text") or "").strip()
        row_next, i_next = flat_refs[idx + 1]
        tok_next = row_next["tokens"][i_next]
        nxt_txt = str(tok_next.get("text") or "").strip()
        recent_email = any(
            marker_re.search(str(flat_refs[idx - off][0]["tokens"][flat_refs[idx - off][1]].get("text") or ""))
            for off in range(1, min(4, idx + 1))
        )
        m_merged = merged_sns.match(txt_a) if merged_sns else None
        if (
            m_merged
            and recent_email
            and nxt_txt
            and nxt_txt[0] in _LEADING_PARTICLE_CHARS
        ):
            t_s = float(tok_a.get("start_time", 0.0) or 0.0)
            t_e = float(tok_a.get("end_time", t_s) or t_s)
            nxt_s = float(tok_next.get("start_time", 0.0) or 0.0)
            if nxt_s - t_e >= 1.5:
                sns_dur = 0.55
                new_mid = round(max(t_s + 0.5, nxt_s - sns_dur), 3)
                tok_a["text"] = m_merged.group(1)
                tok_a["end_time"] = new_mid
                sns_tok = {"text": m_merged.group(2), "start_time": new_mid, "end_time": round(nxt_s, 3)}
                row_a["tokens"].insert(i_a + 1, sns_tok)
                flat_refs = [
                    (r, j)
                    for r in aligned_rows
                    if isinstance(r, dict) and r.get("status") in {None, "completed"} and isinstance(r.get("tokens"), list)
                    for j in range(len(r["tokens"]))
                ]
                changes += 1
                idx += 2
                continue
        if (
            txt_a.casefold() == "sns"
            and recent_email
            and nxt_txt
            and nxt_txt[0] in _LEADING_PARTICLE_CHARS
            and idx > 0
        ):
            t_s = float(tok_a.get("start_time", 0.0) or 0.0)
            t_e = float(tok_a.get("end_time", t_s) or t_s)
            nxt_s = float(tok_next.get("start_time", 0.0) or 0.0)
            if nxt_s - t_e >= 1.5:
                row_prev, i_prev = flat_refs[idx - 1]
                tok_prev = row_prev["tokens"][i_prev]
                sns_dur = min(0.75, max(0.45, t_e - t_s))
                new_sns_s = round(max(t_s, nxt_s - sns_dur), 3)
                if marker_re.search(str(tok_prev.get("text") or "")):
                    tok_prev["end_time"] = max(float(tok_prev.get("end_time", 0.0) or 0.0), new_sns_s)
                tok_a["start_time"] = new_sns_s
                tok_a["end_time"] = round(nxt_s, 3)
                changes += 1
        idx += 1

    return changes
