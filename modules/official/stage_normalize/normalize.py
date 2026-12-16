"""Deterministic subtitle timing normalization and display punctuation cleanup."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from modules.official.common.asr_data import (
    ASRData,
    ASRDataSeg,
    DisplayDurationConfig,
    redistribute_zero_gap_short_display_durations,
)
from modules.official.stage_normalize.subtitle_layout import (
    content_key,
    reflow_subtitle_segments,
    strip_display_punctuation,
)


@dataclass(slots=True)
class NormalizeParams:
    extend_ms: int = 350
    snap_gap_ms: int = 200
    min_blank_ms: int = 300
    min_duration_ms: int = 500
    join_fragments: bool = False


def normalize_asr_data(
    asr_data: ASRData,
    params: NormalizeParams | None = None,
    *,
    timing_tokens: list[ASRDataSeg] | None = None,
    layout_events: list[dict[str, Any]] | None = None,
) -> ASRData:
    params = params or NormalizeParams()
    _validate_params(params)

    if not asr_data.segments:
        return ASRData([])

    segments = reflow_subtitle_segments(
        asr_data.segments,
        timing_tokens=timing_tokens,
        events=layout_events,
        display_extension_ms=params.extend_ms,
        join_fragments=params.join_fragments,
    )

    normalized = []
    extend_ms = params.extend_ms
    snap_gap_ms = params.snap_gap_ms
    min_blank_ms = params.min_blank_ms

    for index, seg in enumerate(segments):
        display_start = seg.start_time
        display_end = seg.end_time + extend_ms
        normalized.append(
            {
                "index": index + 1,
                "start_time": display_start,
                "end_time": display_end,
                "voice_end_time": seg.end_time,
                "text": seg.text,
                "translated_text": seg.translated_text,
            }
        )

    for index in range(len(normalized) - 1):
        current = normalized[index]
        next_item = normalized[index + 1]
        gap = next_item["start_time"] - current["end_time"]

        if gap < snap_gap_ms:
            current["end_time"] = next_item["start_time"]
        elif gap <= min_blank_ms:
            current["end_time"] = max(
                current["voice_end_time"],
                next_item["start_time"] - min_blank_ms,
            )

    result: list[ASRDataSeg] = []
    for item in normalized:
        end_time = item["end_time"]
        if end_time <= item["start_time"]:
            end_time = item["voice_end_time"]
        result.append(
            ASRDataSeg(
                text=item["text"],
                translated_text=item["translated_text"],
                start_time=int(item["start_time"]),
                end_time=int(end_time),
            )
        )

    for index in range(len(result) - 1):
        if result[index].end_time > result[index + 1].start_time:
            result[index].end_time = result[index + 1].start_time

    for index, seg in enumerate(result):
        if seg.end_time - seg.start_time >= params.min_duration_ms:
            continue
        max_end_time = (
            result[index + 1].start_time
            if index + 1 < len(result)
            else seg.start_time + params.min_duration_ms
        )
        seg.end_time = min(seg.start_time + params.min_duration_ms, max_end_time)

    result = _merge_non_positive_segments(result)
    for index, seg in enumerate(result):
        missing = params.min_duration_ms - (seg.end_time - seg.start_time)
        if missing > 0:
            previous_end = result[index - 1].end_time if index > 0 else 0
            seg.start_time = max(previous_end, seg.start_time - missing)
    redistribute_zero_gap_short_display_durations(
        result,
        DisplayDurationConfig(
            protected_short_min_duration=params.min_duration_ms,
            ordinary_subtitle_min_duration=params.min_duration_ms,
        ),
    )
    _borrow_short_display_from_previous(result, params.min_duration_ms)
    for segment in result:
        segment.text = strip_display_punctuation(segment.text)
        segment.translated_text = strip_display_punctuation(segment.translated_text)
    result = [segment for segment in result if content_key(segment.text) or content_key(segment.translated_text)]
    result = _merge_split_spelled_email_cues(result)
    result = _consolidate_tiny_l0_fillers(result, min_duration_ms=params.min_duration_ms)
    _reanchor_split_email_suffix_cues(result)
    _strip_orphan_singleton_quotes(result)
    return ASRData(result)


_EMAIL_TOKEN_PIECE_RE = re.compile(r"^[A-Za-z0-9.@_+\-・,\s]+$")
_VALID_EMAIL_RE = re.compile(r"^[A-Za-z0-9._+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _compact_email_piece(text: str) -> str:
    return re.sub(r"[・,\s]", "", str(text or ""))


def _merge_split_spelled_email_cues(segments: list[ASRDataSeg]) -> list[ASRDataSeg]:
    """Merge consecutive short fragments (e.g. `TOGER` + `ADI@` + `interfm.jp`) into one email cue."""
    out: list[ASRDataSeg] = []
    idx = 0
    while idx < len(segments):
        merged_Seg: ASRDataSeg | None = None
        for span in (3, 2):
            if idx + span > len(segments):
                continue
            window = segments[idx : idx + span]
            if any(
                window[k + 1].start_time - window[k].end_time > 1600
                for k in range(span - 1)
            ):
                continue
            raw_texts = [str(s.text or "").strip() for s in window]
            if not all(t and _EMAIL_TOKEN_PIECE_RE.fullmatch(t) for t in raw_texts):
                continue
            compacts = [_compact_email_piece(t) for t in raw_texts]
            if not all(1 <= len(c) <= 16 for c in compacts):
                continue
            if any(_VALID_EMAIL_RE.fullmatch(c) for c in compacts):
                continue
            combined = "".join(compacts)
            if not _VALID_EMAIL_RE.fullmatch(combined):
                continue
            canonical = combined.lower()
            merged_Seg = ASRDataSeg(
                text=canonical,
                translated_text=canonical,
                start_time=int(window[0].start_time),
                end_time=int(window[-1].end_time),
            )
            idx += span
            break
        if merged_Seg is not None:
            out.append(merged_Seg)
        else:
            out.append(segments[idx])
            idx += 1
    return out


_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ("「", "」"),
    ("『", "』"),
    ("《", "》"),
    ("\u201c", "\u201d"),
)


def _strip_orphan_singleton_quotes(segments: list[ASRDataSeg]) -> None:
    """Remove truly dangling single-sided quotes whose counterpart is absent from adjacent cues."""
    n = len(segments)
    for field in ("text", "translated_text"):
        texts = [str(getattr(seg, field) or "") for seg in segments]
        for idx, val in enumerate(texts):
            if not val:
                continue
            updated = val
            for opener, closer in _QUOTE_PAIRS:
                o_cnt = updated.count(opener)
                c_cnt = updated.count(closer)
                if o_cnt == c_cnt:
                    continue
                if o_cnt == 0 and c_cnt == 1:
                    prev_has_open = idx > 0 and texts[idx - 1].count(opener) > texts[idx - 1].count(closer)
                    if not prev_has_open:
                        updated = updated.replace(closer, "", 1)
                elif c_cnt == 0 and o_cnt == 1:
                    next_has_close = idx + 1 < n and texts[idx + 1].count(closer) > texts[idx + 1].count(opener)
                    if not next_has_close:
                        updated = updated.replace(opener, "", 1)
            if updated != val:
                setattr(segments[idx], field, updated.strip())


def _consolidate_tiny_l0_fillers(segments: list[ASRDataSeg], *, min_duration_ms: int = 500) -> list[ASRDataSeg]:
    """Merge adjacent tiny identical fillers and eliminate sub-500ms flash cues without overlap."""
    if not segments or min_duration_ms <= 0:
        return list(segments)
    cur = list(segments)
    changed = True
    while changed:
        changed = False
        nxt_list: list[ASRDataSeg] = []
        idx = 0
        while idx < len(cur):
            if idx + 1 < len(cur):
                a, b = cur[idx], cur[idx + 1]
                ka, kb = content_key(a.text), content_key(b.text)
                gap = b.start_time - a.end_time
                dur_a = a.end_time - a.start_time
                dur_b = b.end_time - b.start_time
                if (
                    ka
                    and ka == kb
                    and len(ka) <= 3
                    and gap <= 50
                    and min(dur_a, dur_b) < min_duration_ms
                    and max(dur_a, dur_b) < min_duration_ms + 100
                ):
                    za = str(a.translated_text or "").strip()
                    zb = str(b.translated_text or "").strip()
                    if za and zb and za == zb and len(za) <= 2:
                        z_merged = f"{za}{zb}"
                    else:
                        z_merged = za or zb
                    nxt_list.append(
                        ASRDataSeg(
                            text=f"{a.text}{b.text}",
                            translated_text=z_merged,
                            start_time=a.start_time,
                            end_time=max(a.end_time, b.end_time),
                        )
                    )
                    idx += 2
                    changed = True
                    continue
            nxt_list.append(cur[idx])
            idx += 1
        cur = nxt_list

    for idx, seg in enumerate(cur):
        dur = seg.end_time - seg.start_time
        if dur >= min_duration_ms:
            continue
        next_start = cur[idx + 1].start_time if idx + 1 < len(cur) else seg.start_time + min_duration_ms
        if next_start > seg.end_time:
            seg.end_time = min(seg.start_time + min_duration_ms, next_start)
        dur = seg.end_time - seg.start_time
        if dur >= min_duration_ms:
            continue
        prev_end = cur[idx - 1].end_time if idx > 0 else 0
        if seg.start_time > prev_end:
            seg.start_time = max(prev_end, seg.end_time - min_duration_ms)
        dur = seg.end_time - seg.start_time
        if dur < min_duration_ms and idx + 1 < len(cur):
            nxt = cur[idx + 1]
            if nxt.end_time - nxt.start_time >= min_duration_ms + 250 and nxt.start_time == seg.end_time:
                borrow = min(min_duration_ms - dur, (nxt.end_time - nxt.start_time) - min_duration_ms)
                if borrow > 0:
                    seg.end_time += borrow
                    nxt.start_time += borrow
                    dur = seg.end_time - seg.start_time
        if dur < min_duration_ms and idx > 0:
            prev = cur[idx - 1]
            if prev.end_time - prev.start_time >= min_duration_ms + 250 and prev.end_time == seg.start_time:
                borrow = min(min_duration_ms - dur, (prev.end_time - prev.start_time) - min_duration_ms)
                if borrow > 0:
                    prev.end_time -= borrow
                    seg.start_time -= borrow
                    dur = seg.end_time - seg.start_time
        # Multi-hop ripple shift (up to 3 neighbors) into a nearby free gap or spare duration.
        if dur < min_duration_ms:
            missing = min_duration_ms - dur
            for hop in range(1, 4):
                j = idx + hop
                if j >= len(cur):
                    break
                if cur[j].start_time > cur[j - 1].end_time:
                    break
                spare_gap = (cur[j + 1].start_time - cur[j].end_time) if j + 1 < len(cur) else missing
                spare_dur = max(0, (cur[j].end_time - cur[j].start_time) - min_duration_ms)
                if spare_gap >= missing:
                    for k in range(j, idx, -1):
                        cur[k].start_time += missing
                        cur[k].end_time += missing
                    seg.end_time += missing
                    dur = seg.end_time - seg.start_time
                    break
                if spare_dur >= missing:
                    cur[j].start_time += missing
                    for k in range(j - 1, idx, -1):
                        cur[k].start_time += missing
                        cur[k].end_time += missing
                    seg.end_time += missing
                    dur = seg.end_time - seg.start_time
                    break
        if dur < min_duration_ms:
            missing = min_duration_ms - dur
            for hop in range(1, 4):
                j = idx - hop
                if j < 0:
                    break
                if cur[j + 1].start_time > cur[j].end_time:
                    break
                spare_gap = (cur[j].start_time - cur[j - 1].end_time) if j > 0 else cur[j].start_time
                spare_dur = max(0, (cur[j].end_time - cur[j].start_time) - min_duration_ms)
                if spare_gap >= missing:
                    for k in range(j, idx):
                        cur[k].start_time -= missing
                        cur[k].end_time -= missing
                    seg.start_time -= missing
                    break
                if spare_dur >= missing:
                    cur[j].end_time -= missing
                    for k in range(j + 1, idx):
                        cur[k].start_time -= missing
                        cur[k].end_time -= missing
                    seg.start_time -= missing
                    break
    return cur


def _reanchor_split_email_suffix_cues(segments: list[ASRDataSeg]) -> None:
    """Fix spelled-out radio email windows followed by `SNS` or isolated short ASCII suffixes before a long gap."""
    for idx in range(len(segments) - 2):
        prev_seg = segments[idx]
        cur_seg = segments[idx + 1]
        next_seg = segments[idx + 2]
        prev_text = str(prev_seg.text or "")
        cur_text = str(cur_seg.text or "")
        if "@" not in prev_text or "." not in prev_text.split("@", 1)[-1]:
            continue
        gap_ms = next_seg.start_time - cur_seg.end_time
        if "@" in cur_text and "." in cur_text.split("@", 1)[-1]:
            cur_dur = cur_seg.end_time - cur_seg.start_time
            next_txt = str(next_seg.text or "").lstrip()
            if 0 < cur_dur < 2800 and 2000 <= gap_ms <= 7500 and next_txt.startswith(("SNS", "ＳＮＳ")):
                cur_seg.end_time = min(next_seg.start_time - 200, cur_seg.start_time + 6500)
            continue
        short_key = content_key(cur_text)
        if not (1 <= len(short_key) <= 4 and short_key.isascii()):
            continue
        if gap_ms < 1500:
            continue
        next_txt = str(next_seg.text or "").lstrip()
        if not next_txt.startswith(("での", "の", "で", "は", "が", "を", "に")):
            continue
        orig_dur = max(0, cur_seg.end_time - cur_seg.start_time)
        anchored_dur = max(500, min(900, orig_dur or 600))
        new_short_start = max(cur_seg.start_time, next_seg.start_time - anchored_dur)
        if prev_seg.end_time == cur_seg.start_time or cur_seg.start_time - prev_seg.end_time <= 400:
            prev_seg.end_time = new_short_start
        cur_seg.start_time = new_short_start
        cur_seg.end_time = next_seg.start_time


def _borrow_short_display_from_previous(segments: list[ASRDataSeg], minimum: int) -> None:
    for index in range(1, len(segments)):
        current = segments[index]
        previous = segments[index - 1]
        needed = minimum - (current.end_time - current.start_time)
        if needed <= 0 or previous.end_time != current.start_time:
            continue
        shift = min(needed, max(0, (previous.end_time - previous.start_time) - minimum))
        if shift > 0:
            previous.end_time -= shift
            current.start_time -= shift


def _validate_params(params: NormalizeParams) -> None:
    if params.extend_ms < 0:
        raise ValueError(f"extend_ms cannot be negative: {params.extend_ms}")
    if params.snap_gap_ms < 0:
        raise ValueError(f"snap_gap_ms cannot be negative: {params.snap_gap_ms}")
    if params.min_blank_ms < params.snap_gap_ms:
        raise ValueError(
            f"min_blank_ms ({params.min_blank_ms}) must be >= snap_gap_ms ({params.snap_gap_ms})"
        )
    if params.min_duration_ms < 0:
        raise ValueError(f"min_duration_ms cannot be negative: {params.min_duration_ms}")


def _merge_non_positive_segments(segments: list[ASRDataSeg]) -> list[ASRDataSeg]:
    cleaned: list[ASRDataSeg] = []
    index = 0
    while index < len(segments):
        current = segments[index]
        if current.end_time > current.start_time:
            cleaned.append(current)
            index += 1
            continue

        if index + 1 < len(segments):
            next_item = segments[index + 1]
            next_item.text = f"{current.text}{next_item.text}"
            if current.translated_text:
                next_item.translated_text = f"{current.translated_text}{next_item.translated_text}"
            next_item.start_time = min(current.start_time, next_item.start_time)
        elif cleaned:
            previous = cleaned[-1]
            previous.text = f"{previous.text}{current.text}"
            if current.translated_text:
                previous.translated_text = f"{previous.translated_text}{current.translated_text}"
            previous.end_time = max(previous.end_time, current.end_time)
        index += 1
    return [item for item in cleaned if item.end_time > item.start_time]
