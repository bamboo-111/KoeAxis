"""Glossary filtering and nearby WAV clip extraction for official audio review."""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

from modules.official.common.storage import ensure_directory
from modules.official.resources_llm.glossary import read_glossary


def _write_audio_clip_from_pcm(
    clips_dir: Path,
    stem: str,
    params: Any,
    frames: bytes,
) -> Path:
    """Write clip as compact 16kHz mono 48kbps MP3 when ffmpeg is available, else PCM WAV."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as target:
        target.setparams(params)
        target.writeframes(frames)
    wav_bytes = buf.getvalue()

    pref = str(os.environ.get("KOEAXIS_AUDIO_REVIEW_FORMAT", "mp3")).strip().lower()
    ffmpeg = shutil.which("ffmpeg") if pref == "mp3" else None
    if ffmpeg:
        try:
            proc = subprocess.run(
                [
                    ffmpeg, "-nostdin", "-v", "error",
                    "-f", "wav", "-i", "pipe:0",
                    "-ac", "1", "-ar", "16000", "-b:a", "48k",
                    "-f", "mp3", "pipe:1",
                ],
                input=wav_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=True,
            )
            if proc.stdout:
                mp3_path = clips_dir / f"{stem}.mp3"
                mp3_path.write_bytes(proc.stdout)
                return mp3_path
        except Exception:
            pass

    wav_path = clips_dir / f"{stem}.wav"
    wav_path.write_bytes(wav_bytes)
    return wav_path


def load_glossary(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    return [
        {
            "group": entry.group,
            "source": entry.source,
            "target": entry.target,
            "note": entry.note,
        }
        for entry in read_glossary(path)
    ]


def subtitle_entries_for_segment(
    translated: dict[str, Any],
    segment: dict[str, Any],
) -> dict[str, Any]:
    start_ms = int(round(float(segment.get("global_start_time", 0.0)) * 1000))
    end_ms = int(round(float(segment.get("global_end_time", 0.0)) * 1000))
    return {
        str(key): value
        for key, value in translated.items()
        if isinstance(value, dict)
        and int(value.get("end_time", 0)) > start_ms
        and int(value.get("start_time", 0)) < end_ms
    }


_ALWAYS_GROUPS = {"names", "show_terms"}
_SHOW_TERM_GROUPS = {"show_terms", "通用日语", "广播用"}
_KATAKANA_TERM = re.compile(r"[\u30a0-\u30ffー・]{3,}")
_NOTE_LIMIT = 24


def _always_relevant(entry: dict[str, str]) -> bool:
    group = str(entry.get("group") or "")
    if group in _ALWAYS_GROUPS or "名" in group:
        return True
    return group in _SHOW_TERM_GROUPS and bool(_KATAKANA_TERM.fullmatch(str(entry.get("source") or "")))


def filter_glossary(
    glossary: list[dict[str, str]],
    subtitle_entries: dict[str, Any],
    limit: int,
) -> list[dict[str, str]]:
    if not glossary or limit <= 0:
        return []
    haystack = "\n".join(
        f"{item.get('original_subtitle', '')}\n{item.get('translated_subtitle', '')}"
        for item in subtitle_entries.values()
        if isinstance(item, dict)
    )
    exact_matches, general = [], []
    for entry in glossary:
        source, target = entry["source"], entry.get("target") or ""
        if (source and source in haystack) or (len(target) >= 2 and target in haystack):
            exact_matches.append(entry)
        elif _always_relevant(entry):
            general.append(entry)
    return [_compact_entry(entry) for entry in (exact_matches + general)[:limit]]


def _compact_entry(entry: dict[str, str]) -> dict[str, str]:
    compact = {"source": entry["source"], "target": entry.get("target", "")}
    note = str(entry.get("note") or "").strip()
    if note:
        compact["note"] = note if len(note) <= _NOTE_LIMIT else note[:_NOTE_LIMIT] + "…"
    return compact


def segment_for_subtitle_id(
    subtitle_id: str,
    segments: list[dict[str, Any]],
    translated: dict[str, Any],
) -> dict[str, Any]:
    item = translated.get(subtitle_id)
    if not isinstance(item, dict):
        raise KeyError(f"subtitle id not found: {subtitle_id}")
    start_ms = int(item.get("start_time", 0))
    for segment in segments:
        segment_start = int(round(float(segment.get("global_start_time", 0.0)) * 1000))
        segment_end = int(round(float(segment.get("global_end_time", 0.0)) * 1000))
        if segment_start <= start_ms < segment_end:
            return segment
    raise RuntimeError(f"No audio segment covers subtitle id {subtitle_id}")


def _audio_group_key(segment: dict[str, Any]) -> str:
    raw_source = str(segment.get("source_audio_path", "") or "").strip()
    if raw_source:
        src_path = Path(raw_source)
        if src_path.exists():
            try:
                return "src:" + str(src_path.resolve())
            except OSError:
                return "src:" + raw_source
    return "seg:" + str(segment.get("segment_id", ""))


def build_nearby_audio_batches(
    *,
    subtitle_ids: list[str],
    segments: list[dict[str, Any]],
    translated: dict[str, Any],
    context_subtitles: int,
    batch_size: int,
    max_gap_s: float,
    max_span_s: float = 32.0,
) -> list[list[str]]:
    candidates: list[tuple[str, str, int, int]] = []
    for subtitle_id in subtitle_ids:
        item = translated.get(subtitle_id)
        if not isinstance(item, dict):
            continue
        try:
            segment = segment_for_subtitle_id(subtitle_id, segments, translated)
        except RuntimeError:
            continue
        entries = nearby_entries_for_subtitle_id(subtitle_id, translated, context_subtitles)
        start_ms = min(int(entry.get("start_time", 0)) for entry in entries.values())
        end_ms = max(int(entry.get("end_time", 0)) for entry in entries.values())
        candidates.append((subtitle_id, _audio_group_key(segment), start_ms, end_ms))

    candidates.sort(key=lambda row: (row[1], row[2], int(row[0])))
    batches: list[list[str]] = []
    current: list[str] = []
    current_group = ""
    current_start_ms = 0
    current_end_ms = 0
    max_gap_ms = int(round(max_gap_s * 1000))
    max_span_ms = int(round(max_span_s * 1000)) if max_span_s > 0 else 0

    for subtitle_id, group_key, start_ms, end_ms in candidates:
        span_ok = max_span_ms <= 0 or (max(current_end_ms, end_ms) - current_start_ms) <= max_span_ms
        can_join = (
            current
            and group_key == current_group
            and len(current) < batch_size
            and start_ms - current_end_ms <= max_gap_ms
            and span_ok
        )
        if not can_join:
            if current:
                batches.append(current)
            current = [subtitle_id]
            current_group = group_key
            current_start_ms = start_ms
            current_end_ms = end_ms
            continue
        current.append(subtitle_id)
        current_end_ms = max(current_end_ms, end_ms)

    if current:
        batches.append(current)
    return batches


def nearby_entries_for_subtitle_id(
    subtitle_id: str,
    translated: dict[str, Any],
    context_subtitles: int,
) -> dict[str, Any]:
    if not subtitle_id.isdigit():
        raise ValueError(f"subtitle id must be numeric: {subtitle_id}")
    center = int(subtitle_id)
    start = max(1, center - context_subtitles)
    end = center + context_subtitles
    entries: dict[str, Any] = {}
    for index in range(start, end + 1):
        key = str(index)
        item = translated.get(key)
        if isinstance(item, dict):
            entries[key] = item
    return entries


def nearby_entries_for_subtitle_ids(
    subtitle_ids: list[str],
    translated: dict[str, Any],
    context_subtitles: int,
) -> dict[str, Any]:
    numeric_ids = [int(subtitle_id) for subtitle_id in subtitle_ids if subtitle_id.isdigit()]
    if not numeric_ids:
        return {}
    start = max(1, min(numeric_ids) - context_subtitles)
    end = max(numeric_ids) + context_subtitles
    entries: dict[str, Any] = {}
    for index in range(start, end + 1):
        key = str(index)
        item = translated.get(key)
        if isinstance(item, dict):
            entries[key] = item
    return entries


def write_nearby_audio_clip(
    *,
    subtitle_id: str,
    segment: dict[str, Any],
    entries: dict[str, Any],
    audio_path: Path,
    clips_dir: Path,
    padding_s: float,
) -> tuple[Path, dict[str, float]]:
    if not entries:
        raise ValueError(f"No nearby entries for subtitle id {subtitle_id}")
    ensure_directory(clips_dir)
    source_audio_path = Path(str(segment.get("source_audio_path", "")))
    try:
        using_source_audio = source_audio_path.exists() and audio_path.resolve() == source_audio_path.resolve()
    except OSError:
        using_source_audio = False
    segment_global_start_ms = 0 if using_source_audio else int(
        round(float(segment.get("global_start_time", 0.0)) * 1000)
    )
    min_start_ms = min(int(item.get("start_time", 0)) for item in entries.values())
    max_end_ms = max(int(item.get("end_time", 0)) for item in entries.values())
    local_start_s = max(0.0, (min_start_ms - segment_global_start_ms) / 1000.0 - padding_s)
    local_end_s = max(local_start_s + 0.2, (max_end_ms - segment_global_start_ms) / 1000.0 + padding_s)

    with wave.open(str(audio_path), "rb") as source:
        frame_rate = source.getframerate()
        total_frames = source.getnframes()
        start_frame = max(0, min(total_frames, int(round(local_start_s * frame_rate))))
        end_frame = max(start_frame + 1, min(total_frames, int(round(local_end_s * frame_rate))))
        source.setpos(start_frame)
        frames = source.readframes(end_frame - start_frame)
        params = source.getparams()

    clip_path = _write_audio_clip_from_pcm(clips_dir, f"subtitle_{subtitle_id}_nearby", params, frames)

    duration_s = (end_frame - start_frame) / max(frame_rate, 1)
    return clip_path, {
        "start_s": start_frame / max(frame_rate, 1),
        "end_s": end_frame / max(frame_rate, 1),
        "duration_s": duration_s,
    }


def resolve_source_audio_path(segments: list[dict[str, Any]]) -> Path | None:
    """Return the first existing episode-level source_audio_path from segment metadata."""
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        raw_source = str(segment.get("source_audio_path", "") or "").strip()
        if not raw_source:
            continue
        src_path = Path(raw_source)
        if src_path.is_file():
            return src_path
    return None


def build_contiguous_overlap_windows(
    *,
    segments: list[dict[str, Any]],
    branch: dict[str, Any],
    window_s: float = 45.0,
    overlap_s: float = 3.0,
    gap_merge_s: float = 12.0,
    pad_s: float = 1.0,
    max_windows: int | None = 96,
) -> list[dict[str, Any]]:
    """Cover active speech regions using contiguous overlapping time windows."""
    cues: list[tuple[int, int, str]] = []
    for key in sorted((str(k) for k in branch if str(k).isdigit()), key=int):
        item = branch.get(key)
        if not isinstance(item, dict):
            continue
        try:
            s_ms = int(item.get("start_time", 0))
            e_ms = int(item.get("end_time", 0))
        except (TypeError, ValueError):
            continue
        if e_ms > s_ms:
            cues.append((s_ms, e_ms, key))
    if not cues:
        return []

    cues.sort(key=lambda row: (row[0], row[1], int(row[2])))
    gap_merge_ms = max(0, int(round(gap_merge_s * 1000)))
    pad_ms = max(0, int(round(pad_s * 1000)))
    win_ms = max(5000, int(round(window_s * 1000)))
    stride_ms = max(2000, int(round(max(1.0, window_s - overlap_s) * 1000)))
    tail_merge_ms = 8000

    max_audio_end_ms = 0
    for segment in segments:
        if isinstance(segment, dict):
            try:
                max_audio_end_ms = max(max_audio_end_ms, int(round(float(segment.get("global_end_time", 0.0) or 0.0) * 1000)))
            except (TypeError, ValueError):
                continue

    regions: list[list[int]] = []
    for s_ms, e_ms, _ in cues:
        if not regions or s_ms - regions[-1][1] > gap_merge_ms:
            regions.append([s_ms, e_ms])
        else:
            regions[-1][1] = max(regions[-1][1], e_ms)

    windows: list[dict[str, Any]] = []
    for raw_start, raw_end in regions:
        reg_start = max(0, raw_start - pad_ms)
        reg_end = raw_end + pad_ms
        if max_audio_end_ms > 0:
            reg_end = min(reg_end, max_audio_end_ms)
        if reg_end <= reg_start:
            continue

        cur = reg_start
        while cur < reg_end:
            nxt = min(reg_end, cur + win_ms)
            if nxt < reg_end and (reg_end - (cur + stride_ms)) < tail_merge_ms and (reg_end - cur) <= (win_ms + tail_merge_ms):
                nxt = reg_end
            entry_ids = [
                cid for cs, ce, cid in cues
                if ce > cur and cs < nxt
            ]
            if entry_ids:
                windows.append({
                    "window_id": f"w{len(windows) + 1:03d}_{cur}_{nxt}",
                    "start_ms": cur,
                    "end_ms": nxt,
                    "entry_ids": entry_ids,
                })
            if nxt >= reg_end:
                break
            cur += stride_ms

    if max_windows is not None and max_windows > 0 and len(windows) > max_windows:
        windows = windows[:max_windows]
    return windows


def write_time_range_audio_clip(
    *,
    clip_name: str,
    audio_path: Path,
    clips_dir: Path,
    start_ms: int,
    end_ms: int,
    segment_start_ms: int = 0,
) -> tuple[Path, dict[str, float]]:
    """Slice a fixed [start_ms, end_ms] WAV clip without clamping across segment cuts."""
    ensure_directory(clips_dir)
    local_start_s = max(0.0, (start_ms - segment_start_ms) / 1000.0)
    local_end_s = max(local_start_s + 0.2, (end_ms - segment_start_ms) / 1000.0)
    with wave.open(str(audio_path), "rb") as source:
        frame_rate = source.getframerate()
        total_frames = source.getnframes()
        start_frame = max(0, min(max(0, total_frames - 1), int(round(local_start_s * frame_rate))))
        end_frame = max(start_frame + 1, min(total_frames, int(round(local_end_s * frame_rate))))
        source.setpos(start_frame)
        frames = source.readframes(end_frame - start_frame)
        params = source.getparams()

    clip_path = _write_audio_clip_from_pcm(clips_dir, clip_name, params, frames)

    global_start_s = segment_start_ms / 1000.0 + start_frame / max(frame_rate, 1)
    global_end_s = segment_start_ms / 1000.0 + end_frame / max(frame_rate, 1)
    return clip_path, {
        "start_s": global_start_s,
        "end_s": global_end_s,
        "duration_s": max(0.0, global_end_s - global_start_s),
    }
