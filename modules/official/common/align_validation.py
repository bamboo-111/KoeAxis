"""Deterministic aligned token timing validation and adapter conversion."""
from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass
from typing import Any

from modules.official.common.asr_data import ASRData, ASRDataSeg
from modules.official.common.models import AlignedToken, WorkPaths
from modules.official.common.storage import read_json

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

ALIGN_LOCAL_INTERPOLATION_MAX_GAP_MS = 800
ALIGN_ZERO_TOKEN_DEFAULT_DURATION_MS = 160
ALIGN_ZERO_TOKEN_MAX_DURATION_MS = 500
FALLBACK_SHORT_TEXT_MAX_NORMALIZED_CHARS = 4
FALLBACK_SHORT_TEXT_MIN_DURATION_MS = 500
FALLBACK_SHORT_TEXT_MAX_DURATION_MS = 900
FALLBACK_SHORT_TEXT_LONG_DURATION_MS = 3000
FALLBACK_SHORT_RESPONSE_NORMALIZED = {
    "\u306f\u3044",
    "\u3046\u3093",
    "\u3046\u3046\u3093",
    "\u3048",
    "\u3042",
    "\u3044\u3084",
    "\u3044\u3044\u3048",
    "\u3060\u3081",
    "\u30c0\u30e1",
}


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


def validate_aligned_token_timing(
    tokens: list[Any],
    global_start_time: float,
    global_end_time: float,
    *,
    config: AlignTimingValidationConfig | None = None,
) -> str | None:
    """Validate monotonicity, coverage, zero-duration runs, and local collapse."""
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
    tokens: list[Any],
    segment_duration: float,
    config: AlignTimingValidationConfig,
) -> float:
    if config.coverage_expected_cps <= 0:
        return segment_duration
    chars = sum(len(token.text.strip()) for token in tokens)
    return min(segment_duration, chars / config.coverage_expected_cps)


def _local_density_windows(
    tokens: list[Any],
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
    tokens: list[Any],
    *,
    config: AlignTimingValidationConfig,
) -> str | None:
    for _first, _last, chars, duration in _local_density_windows(tokens, config=config):
        cps = chars / duration
        return f"alignment token timing unreliable: local density {chars} chars in {duration:.3f}s ({cps:.1f} cps)"
    return None


def _skip_empty_alignment(item: Any, transcript_by_id: dict[str, Any]) -> bool:
    """Only the explicit, corroborated empty-text marker permits skipping a row."""
    if not isinstance(item, dict) or "align_skipped" not in item:
        return False
    transcript = transcript_by_id.get(str(item.get("segment_id")))
    if (
        item.get("align_skipped") != "empty_text"
        or item.get("segment_id") is None
        or item.get("status") != "completed"
        or not isinstance(item.get("text"), str)
        or item["text"].strip()
        or item.get("tokens") != []
        or not isinstance(transcript, dict)
        or transcript.get("status") != "completed"
        or not isinstance(transcript.get("text"), str)
        or transcript["text"].strip()
    ):
        raise ValueError("invalid empty_text alignment: " + str(item.get("segment_id")))
    return True


def aligned_manifest_to_asr_data(
    work_paths: WorkPaths,
    asr_data_cls: Any = ASRData,
    asr_seg_cls: Any = ASRDataSeg,
) -> ASRData:
    """Convert aligned_segments.json into token-level ASRData while tolerating corroborated empty_text skips."""
    aligned_payload = read_json(work_paths.aligned_manifest, default=[])
    transcript_payload = read_json(work_paths.transcript_manifest, default=[])
    transcript_by_id = {
        str(item.get("segment_id")): item
        for item in transcript_payload
        if isinstance(item, dict)
    }
    chunks: list[dict[str, Any]] = []
    failures: list[str] = []
    for index, item in enumerate(aligned_payload):
        if _skip_empty_alignment(item, transcript_by_id):
            continue
        owned_start_ms, owned_end_ms = _owned_segment_bounds_ms(aligned_payload, index)
        segment_start_ms = int(round(float(item.get("global_start_time", 0.0)) * 1000))
        segment_end_ms = int(round(float(item.get("global_end_time", 0.0)) * 1000))
        if item.get("status") != "completed":
            segment_id = str(item.get("segment_id", "<unknown>"))
            transcript = transcript_by_id.get(segment_id)
            if not transcript:
                failures.append(f"{segment_id}: status={item.get('status')} error={item.get('error')}")
                continue
            text = str(transcript.get("text", "")).strip()
            if not text:
                failures.append(f"{segment_id}: status={item.get('status')} empty transcript")
                continue
            if owned_end_ms <= owned_start_ms:
                failures.append(f"{segment_id}: transcript timing is not positive")
                continue
            chunks.append(
                {
                    "segment_id": segment_id,
                    "segment_start_ms": segment_start_ms,
                    "segment_end_ms": segment_end_ms,
                    "owned_start_ms": owned_start_ms,
                    "owned_end_ms": owned_end_ms,
                    "pieces": [{"text": text, "start_ms": owned_start_ms, "end_ms": owned_end_ms}],
                }
            )
            LOGGER.warning(
                "Using transcript-level timing for %s because forced alignment failed: %s",
                segment_id,
                item.get("error"),
            )
            continue
        tokens = [
            AlignedToken(
                text=str(token.get("text", "")),
                start_time=float(token.get("start_time", 0.0)),
                end_time=float(token.get("end_time", token.get("start_time", 0.0))),
            )
            for token in item.get("tokens", [])
            if str(token.get("text", "")).strip()
        ]
        segment_id = str(item.get("segment_id", "<unknown>"))
        transcript = transcript_by_id.get(segment_id)
        transcript_text = str(transcript.get("text", "")).strip() if transcript else ""
        error = validate_aligned_token_timing(
            tokens,
            float(item.get("global_start_time", 0.0)),
            float(item.get("global_end_time", 0.0)),
        )
        if error:
            if transcript_text and owned_end_ms > owned_start_ms:
                chunks.append(
                    {
                        "segment_id": segment_id,
                        "segment_start_ms": segment_start_ms,
                        "segment_end_ms": segment_end_ms,
                        "owned_start_ms": owned_start_ms,
                        "owned_end_ms": owned_end_ms,
                        "pieces": [
                            {
                                "text": transcript_text,
                                "start_ms": owned_start_ms,
                                "end_ms": owned_end_ms,
                            }
                        ],
                    }
                )
                LOGGER.warning(
                    "Using transcript-level timing for %s because completed alignment timing is unreliable: %s",
                    segment_id,
                    error,
                )
                continue
            failures.append(f"{segment_id}: {error}")
            continue
        aligned_text = "".join(token.text for token in tokens)
        if transcript_text and _normalize_content(transcript_text) != _normalize_content(aligned_text):
            chunks.append(
                {
                    "segment_id": segment_id,
                    "segment_start_ms": segment_start_ms,
                    "segment_end_ms": segment_end_ms,
                    "owned_start_ms": owned_start_ms,
                    "owned_end_ms": owned_end_ms,
                    "pieces": [
                        {
                            "text": transcript_text,
                            "start_ms": owned_start_ms,
                            "end_ms": owned_end_ms,
                        }
                    ],
                }
            )
            LOGGER.warning(
                "Using transcript-level timing for %s because completed alignment changed content",
                segment_id,
            )
            continue
        pieces: list[dict[str, Any]] = []
        for token in item.get("tokens", []):
            text = str(token.get("text", "")).strip()
            if not text:
                continue
            start_ms = int(round(float(token.get("start_time", 0.0)) * 1000))
            end_ms = int(round(float(token.get("end_time", 0.0)) * 1000))
            pieces.append({"text": text, "start_ms": start_ms, "end_ms": end_ms})
        if transcript_text:
            pieces = _restore_transcript_surface_to_pieces(transcript_text, pieces)
        chunks.append(
            {
                "segment_id": segment_id,
                "segment_start_ms": segment_start_ms,
                "segment_end_ms": segment_end_ms,
                "owned_start_ms": owned_start_ms,
                "owned_end_ms": owned_end_ms,
                "pieces": pieces,
            }
        )
    if failures:
        preview = "; ".join(failures[:5])
        more = f"; +{len(failures) - 5} more" if len(failures) > 5 else ""
        raise RuntimeError(f"Alignment timing is unreliable and cannot fall back to transcript timing: {preview}{more}")
    segments = _chunks_to_asr_segments(chunks, asr_seg_cls)
    return asr_data_cls(segments)


def _owned_segment_bounds_ms(
    aligned_payload: list[dict[str, Any]],
    index: int,
) -> tuple[int, int]:
    item = aligned_payload[index]
    start_ms = int(round(float(item.get("global_start_time", 0.0)) * 1000))
    end_ms = int(round(float(item.get("global_end_time", 0.0)) * 1000))
    owned_start_ms = start_ms
    owned_end_ms = end_ms
    if index > 0:
        previous_end_ms = int(round(float(aligned_payload[index - 1].get("global_end_time", 0.0)) * 1000))
        if previous_end_ms > start_ms:
            owned_start_ms = (previous_end_ms + start_ms) // 2
    if index + 1 < len(aligned_payload):
        next_start_ms = int(round(float(aligned_payload[index + 1].get("global_start_time", 0.0)) * 1000))
        if end_ms > next_start_ms:
            owned_end_ms = (end_ms + next_start_ms) // 2
    if owned_end_ms <= owned_start_ms:
        owned_end_ms = owned_start_ms + 1
    return owned_start_ms, owned_end_ms


def _chunks_to_asr_segments(chunks: list[dict[str, Any]], asr_seg_cls: Any) -> list[Any]:
    result: list[Any] = []
    previous_text = ""
    previous_end_ms: int | None = None
    previous_segment_end_ms: int | None = None

    for chunk in chunks:
        pieces = list(chunk["pieces"])
        segment_start_ms = int(chunk["segment_start_ms"])
        segment_end_ms = int(chunk["segment_end_ms"])
        overlaps_previous = previous_segment_end_ms is not None and previous_segment_end_ms > segment_start_ms
        if overlaps_previous and previous_text:
            pieces = _remove_exact_boundary_duplicate(previous_text, pieces)
        ranges = _repair_piece_ranges(pieces, int(chunk["owned_start_ms"]), int(chunk["owned_end_ms"]))
        ranges = _narrow_overlong_short_text_ranges(pieces, ranges)
        for piece, (start_ms, end_ms) in zip(pieces, ranges, strict=True):
            if previous_end_ms is not None and start_ms < previous_end_ms:
                start_ms = previous_end_ms
            if end_ms <= start_ms:
                end_ms = start_ms + 1
            result.append(
                _new_asr_data_seg(
                    asr_seg_cls,
                    text=str(piece["text"]),
                    translated_text="",
                    start_time=start_ms,
                    end_time=end_ms,
                )
            )
            previous_end_ms = end_ms
        chunk_text = "".join(str(piece["text"]) for piece in pieces)
        if chunk_text:
            previous_text = chunk_text
        previous_segment_end_ms = segment_end_ms
    return result


def _remove_exact_boundary_duplicate(
    previous_text: str,
    pieces: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    previous = _normalize_content(previous_text)
    if not previous:
        return pieces
    prev_ends_sentence = previous_text.rstrip().endswith(("。", "！", "？", "!", "?"))
    best_count = 0
    prefix = ""
    for count, piece in enumerate(pieces[:40], 1):
        piece_text = str(piece.get("text", ""))
        prefix += _normalize_content(piece_text)
        if not prefix or len(prefix) > 80:
            break
        if previous.endswith(prefix):
            if not prev_ends_sentence or count == len(pieces) or piece_text.rstrip().endswith(
                ("。", "！", "？", "!", "?", "、", ",", ".")
            ):
                best_count = count
    return pieces[best_count:]


def _narrow_overlong_short_text_ranges(
    pieces: list[dict[str, Any]],
    ranges: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    if not pieces or len(pieces) != len(ranges):
        return ranges
    narrowed: list[tuple[int, int]] = []
    for piece, (start_ms, end_ms) in zip(pieces, ranges, strict=True):
        duration = end_ms - start_ms
        normalized_length = len(_normalize_content(str(piece.get("text", ""))))
        if (
            _is_fallback_short_response_text(str(piece.get("text", "")))
            and duration > FALLBACK_SHORT_TEXT_LONG_DURATION_MS
        ):
            target_duration = min(
                FALLBACK_SHORT_TEXT_MAX_DURATION_MS,
                max(FALLBACK_SHORT_TEXT_MIN_DURATION_MS, normalized_length * ALIGN_ZERO_TOKEN_DEFAULT_DURATION_MS),
            )
            center = start_ms + duration // 2
            new_start = max(start_ms, center - target_duration // 2)
            new_end = min(end_ms, new_start + target_duration)
            if (
                new_end - new_start < FALLBACK_SHORT_TEXT_MIN_DURATION_MS
                and end_ms - start_ms >= FALLBACK_SHORT_TEXT_MIN_DURATION_MS
            ):
                new_end = min(end_ms, new_start + FALLBACK_SHORT_TEXT_MIN_DURATION_MS)
                new_start = max(start_ms, new_end - FALLBACK_SHORT_TEXT_MIN_DURATION_MS)
            narrowed.append((new_start, max(new_start + 1, new_end)))
            continue
        narrowed.append((start_ms, end_ms))
    return narrowed


def _is_fallback_short_response_text(text: str) -> bool:
    normalized = _normalize_content(text)
    return (
        bool(normalized)
        and len(normalized) <= FALLBACK_SHORT_TEXT_MAX_NORMALIZED_CHARS
        and normalized in FALLBACK_SHORT_RESPONSE_NORMALIZED
    )


def _repair_piece_ranges(
    pieces: list[dict[str, Any]],
    owned_start_ms: int,
    owned_end_ms: int,
) -> list[tuple[int, int]]:
    if not pieces:
        return []
    owned_end_ms = max(owned_end_ms, owned_start_ms + len(pieces))
    raw_ranges = [_raw_piece_range(piece) for piece in pieces]
    repaired: list[tuple[int, int] | None] = [None] * len(pieces)
    for index, (start_ms, end_ms) in enumerate(raw_ranges):
        if end_ms > start_ms:
            start_ms = max(owned_start_ms, min(start_ms, owned_end_ms - 1))
            end_ms = max(start_ms + 1, min(end_ms, owned_end_ms))
            repaired[index] = (start_ms, end_ms)
    index = 0
    while index < len(pieces):
        if repaired[index] is not None:
            index += 1
            continue
        run_start = index
        while index < len(pieces) and repaired[index] is None:
            index += 1
        run_end = index - 1
        _fill_missing_range_run(repaired, run_start, run_end, owned_start_ms, owned_end_ms, raw_ranges=raw_ranges)
    return _enforce_monotonic_ranges(repaired, owned_start_ms, owned_end_ms)


def _raw_piece_range(piece: dict[str, Any]) -> tuple[int, int]:
    start_ms = int(piece.get("start_ms", 0))
    end_ms = int(piece.get("end_ms", start_ms))
    return start_ms, end_ms


def _fill_missing_range_run(
    repaired: list[tuple[int, int] | None],
    run_start: int,
    run_end: int,
    owned_start_ms: int,
    owned_end_ms: int,
    raw_ranges: list[tuple[int, int]] | None = None,
) -> None:
    left = repaired[run_start - 1] if run_start > 0 else None
    right = repaired[run_end + 1] if run_end + 1 < len(repaired) else None
    count = run_end - run_start + 1
    if left and right:
        gap_start = left[1]
        gap_end = right[0]
        gap = gap_end - gap_start
        if gap >= count and gap <= ALIGN_LOCAL_INTERPOLATION_MAX_GAP_MS:
            cursor = gap_start
            for index in range(run_start, run_end + 1):
                remaining = run_end - index + 1
                step = max(1, round((gap_end - cursor) / remaining))
                end_ms = min(gap_end - (remaining - 1), cursor + step)
                repaired[index] = (cursor, max(cursor + 1, end_ms))
                cursor = repaired[index][1]
            return
    base_cursor = left[1] if left else owned_start_ms
    limit = right[0] if right else owned_end_ms
    duration = min(ALIGN_ZERO_TOKEN_MAX_DURATION_MS, max(1, ALIGN_ZERO_TOKEN_DEFAULT_DURATION_MS))
    cursor = base_cursor
    if raw_ranges is not None:
        raw_start = raw_ranges[run_start][0]
        if base_cursor <= raw_start <= limit - count:
            cursor = raw_start
        elif right is not None and raw_start >= limit - count:
            # Collapsed token(s) pinned against the next positive token: back off locally
            # instead of snapping all the way back to owned_start_ms or left[1].
            cursor = max(base_cursor, min(limit - count, limit - count * duration))
    for index in range(run_start, run_end + 1):
        remaining = run_end - index
        latest_end = max(cursor + 1, limit - remaining)
        if raw_ranges is not None and index > run_start:
            raw_i = raw_ranges[index][0]
            if cursor < raw_i <= latest_end - 1:
                cursor = raw_i
        end_ms = min(cursor + duration, latest_end)
        if right and end_ms > right[0] - remaining:
            end_ms = right[0] - remaining
        repaired[index] = (cursor, max(cursor + 1, end_ms))
        cursor = repaired[index][1]


def _enforce_monotonic_ranges(
    repaired: list[tuple[int, int] | None],
    owned_start_ms: int,
    owned_end_ms: int,
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    cursor = owned_start_ms
    total = len(repaired)
    for index, value in enumerate(repaired):
        remaining = total - index - 1
        latest_end = max(cursor + 1, owned_end_ms - remaining)
        if value is None:
            start_ms = cursor
            end_ms = min(cursor + ALIGN_ZERO_TOKEN_DEFAULT_DURATION_MS, latest_end)
        else:
            start_ms = max(cursor, min(value[0], latest_end - 1))
            end_ms = max(start_ms + 1, min(value[1], latest_end))
        ranges.append((start_ms, end_ms))
        cursor = end_ms
    return ranges


def _normalize_content(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _restore_transcript_surface_to_pieces(
    transcript_text: str,
    pieces: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not pieces:
        return pieces
    targets = [_normalize_content(str(piece.get("text", ""))) for piece in pieces]
    if not all(targets) or "".join(targets) != _normalize_content(transcript_text):
        return pieces
    restored: list[dict[str, Any]] = []
    cursor = 0
    for target, piece in zip(targets, pieces, strict=True):
        start = cursor
        matched = ""
        while cursor < len(transcript_text) and len(matched) < len(target):
            matched += _normalize_content(transcript_text[cursor])
            cursor += 1
            if not target.startswith(matched):
                return pieces
        if matched != target:
            return pieces
        while cursor < len(transcript_text) and not _normalize_content(transcript_text[cursor]):
            cursor += 1
        surface = transcript_text[start:cursor]
        if not surface.strip():
            return pieces
        restored.append({**piece, "text": surface})
    if cursor != len(transcript_text):
        return pieces
    return restored


def _new_asr_data_seg(
    asr_seg_cls: Any,
    *,
    text: str,
    translated_text: str,
    start_time: int,
    end_time: int,
) -> Any:
    try:
        return asr_seg_cls(
            text=text,
            translated_text=translated_text,
            start_time=start_time,
            end_time=end_time,
        )
    except TypeError:
        return asr_seg_cls(text=text, start_time=start_time, end_time=end_time)
