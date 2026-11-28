"""Alignment fallback windowing, row validation, and coarse degradation helpers."""
from __future__ import annotations

import hashlib
import json
import math
import time
import unicodedata
import wave
from contextlib import contextmanager
from pathlib import Path

from modules.official.common.models import AlignedToken, AudioSegment, TranscriptSegment, dataclass_to_dict


def load_rows(path: str | Path) -> list[dict]:
    rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("transcript must be a nonempty list")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not all(
            k in row
            for k in ("segment_id", "audio_path", "global_start_time", "global_end_time", "text", "status")
        ):
            raise ValueError("invalid transcript row")
        ident = row["segment_id"]
        if not isinstance(ident, str) or not ident or ident in ids:
            raise ValueError("missing or duplicate segment id")
        ids.add(ident)
    return rows


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    """Host json_bytes accepts only None, str, bool, int, finite float, list, and dict."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    if type(value) is dict:
        return {str(key): plain(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return [plain(item) for item in value]
    module = type(value).__module__
    if type(module) is str and module.startswith("numpy") and hasattr(value, "item"):
        try:
            return plain(value.item())
        except Exception:
            return str(value)
    return str(value)


@contextmanager
def timed(records: list[dict], phase: str, **metadata):
    started = time.perf_counter()
    status = "error"
    try:
        yield
        status = "ok"
    finally:
        records.append(
            {
                "phase": phase,
                "elapsed_ms": (time.perf_counter() - started) * 1000,
                "status": status,
                **metadata,
            }
        )


def coarse_row(row: dict, initial: dict, reason: str) -> dict:
    result = dict(initial)
    if initial.get("status") != "completed" or not initial.get("tokens"):
        text = row["text"]
        start, end = float(row["global_start_time"]), float(row["global_end_time"])
        if not isinstance(text, str) or not text or not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError("invalid coarse alignment input")
        edges = [start + (end - start) * i / len(text) for i in range(len(text) + 1)]
        edges[0], edges[-1] = start, end
        if any(a >= b for a, b in zip(edges, edges[1:])):
            raise ValueError("coarse alignment time resolution too small")
        result.update({key: row[key] for key in ("segment_id", "audio_path", "global_start_time", "global_end_time", "text")})
        result.update(
            tokens=[{"text": char, "start_time": edges[i], "end_time": edges[i + 1]} for i, char in enumerate(text)],
            status="completed",
            error=None,
            alignment_state="completed_coarse",
            alignment_backend="uniform",
            alignment_unit="token",
        )
    result["align_degraded"] = reason
    return result


def align_rows(rows, initial, recover, mfa, short_window_asr=True, on_content_mismatch="fail"):
    """Generate initial results first; preserve default short-window/MFA recovery behavior."""
    if type(short_window_asr) is not bool or on_content_mismatch not in ("fail", "keep_initial"):
        raise ValueError("invalid alignment recovery policy")
    aligned = [initial(row) for row in rows]
    if len(aligned) != len(rows) or any(a.get("segment_id") != r["segment_id"] for r, a in zip(rows, aligned)):
        raise ValueError("initial alignment identity mismatch")
    initial_rows = list(aligned)
    branches = []
    for index, row in enumerate(rows):
        first = initial_rows[index]
        if first.get("status") != "failed":
            continue
        if not short_window_asr:
            if "alignment token timing unreliable" not in str(first.get("error") or ""):
                continue
            result = coarse_row(row, first, "short_window_disabled")
            aligned[index] = result
            branches.append(
                {
                    "segment_id": row["segment_id"],
                    "align_degraded": "short_window_disabled",
                    "initial_error": first.get("error"),
                    "reference_chars": len(row["text"]),
                }
            )
            continue
        short = recover(row, first, initial_rows)
        result = short["aligned_row"]
        if result.get("segment_id") != row["segment_id"]:
            raise ValueError("recovered alignment identity mismatch")
        mfa_report = None
        short_info = short.get("short_window") or {}
        if on_content_mismatch == "keep_initial" and short_info.get("content_error"):
            result = coarse_row(row, first, "content_mismatch")
        elif short["enter_mfa"]:
            mfa_report = mfa(row, short)
            result = mfa_report["aligned_row"]
            if result.get("segment_id") != row["segment_id"]:
                raise ValueError("recovered alignment identity mismatch")
            if on_content_mismatch == "keep_initial" and mfa_report.get("error_code") == "MFA_CONTENT_MISMATCH":
                result = coarse_row(row, first, "content_mismatch")
        if result.get("segment_id") != row["segment_id"]:
            raise ValueError("recovered alignment identity mismatch")
        aligned[index] = result
        branch = {"segment_id": row["segment_id"], "short_window": short, "mfa": mfa_report}
        if result.get("align_degraded"):
            branch.update(
                align_degraded=result["align_degraded"],
                reference_chars=len(row["text"]),
                aligned_chars=(
                    len(short_info["merged_asr_text"])
                    if isinstance(short_info.get("merged_asr_text"), str)
                    else None
                ),
                content_score=(mfa_report or {}).get("content_score"),
            )
        branches.append(branch)
    return aligned, branches


def initial_row(row: dict, model, cleanup: bool) -> dict:
    if row["status"] != "completed":
        raise ValueError("unusable transcript: " + row["segment_id"])
    if not row["text"].strip():
        return {
            "segment_id": row["segment_id"],
            "audio_path": row["audio_path"],
            "global_start_time": row["global_start_time"],
            "global_end_time": row["global_end_time"],
            "text": row["text"],
            "language": row.get("language") or "Japanese",
            "tokens": [],
            "raw_model_output": None,
            "status": "completed",
            "error": None,
            "alignment_backend": "none",
            "alignment_unit": "token",
            "alignment_coverage": None,
            "alignment_unknown_count": 0,
            "alignment_failure_reason": "",
            "alignment_state": "completed_coarse",
            "recovery": None,
            "align_skipped": "empty_text",
        }
    item = TranscriptSegment(
        segment_id=row["segment_id"],
        audio_path=row["audio_path"],
        global_start_time=row["global_start_time"],
        global_end_time=row["global_end_time"],
        text=row["text"],
        language=row.get("language") or "Japanese",
        status=row["status"],
    )
    return dataclass_to_dict(model.run_segment(item, cleanup=cleanup))


def normalize_alignment_content(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if character.isalnum())


def validate_fallback_alignment_content(transcript_text: str, tokens: list[AlignedToken]) -> str | None:
    reference = normalize_alignment_content(transcript_text)
    aligned = normalize_alignment_content("".join(token.text for token in tokens))
    if not reference:
        return None
    if aligned != reference:
        return (
            "ASR short-window fallback changed transcript content: "
            f"reference_chars={len(reference)} aligned_chars={len(aligned)}"
        )
    return None


def export_align_fallback_windows(
    audio_path: Path,
    transcript: TranscriptSegment,
    output_dir: Path,
    window_seconds: float,
) -> list[AudioSegment]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with wave.open(str(audio_path), "rb") as source:
        sample_rate = source.getframerate()
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        total_frames = source.getnframes()
        total_duration = total_frames / sample_rate if sample_rate else 0.0
        windows: list[AudioSegment] = []
        start = 0.0
        index = 1
        while start < total_duration:
            end = min(total_duration, start + window_seconds)
            start_frame = int(round(start * sample_rate))
            end_frame = int(round(end * sample_rate))
            source.setpos(start_frame)
            frames = source.readframes(max(0, end_frame - start_frame))
            window_path = output_dir / f"{transcript.segment_id}-w{index:02d}.wav"
            with wave.open(str(window_path), "wb") as target:
                target.setnchannels(channels)
                target.setsampwidth(sample_width)
                target.setframerate(sample_rate)
                target.writeframes(frames)
            windows.append(
                AudioSegment(
                    segment_id=f"{transcript.segment_id}-w{index:02d}",
                    audio_path=str(window_path),
                    source_audio_path=str(audio_path),
                    global_start_time=round(transcript.global_start_time + start, 3),
                    global_end_time=round(transcript.global_start_time + end, 3),
                    duration=round(max(0.0, end - start), 3),
                    status="completed",
                )
            )
            start = end
            index += 1
    return windows


def merge_fallback_metadata(raw_model_output: object, metadata: dict[str, object]) -> dict[str, object]:
    if isinstance(raw_model_output, dict):
        return {**raw_model_output, "align_fallback": metadata}
    return {"raw_model_output": raw_model_output, "align_fallback": metadata}
