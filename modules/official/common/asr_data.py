"""ASRData and subtitle segment structures, plus readability/display helpers."""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

from modules.official.common.models import WorkPaths
from modules.official.common.storage import read_json
from modules.official.common.text_utils import clean_subtitle_text, count_words, is_mainly_cjk

_HAS_LANGDETECT = False
try:
    from langdetect import LangDetectException, detect as langdetect_detect

    _HAS_LANGDETECT = True
except ImportError:  # pragma: no cover
    pass

LOGGER = logging.getLogger(__name__)

VALID_LANGUAGE_MODES = frozenset({"bilingual", "zh", "ja"})


def format_bilingual_subtitle(
    original: str,
    translated: str = "",
    *,
    language_mode: str = "bilingual",
) -> str:
    """Format subtitle cue lines in `zh\\nja` bilingual order or single-language mode."""
    if language_mode not in VALID_LANGUAGE_MODES:
        raise ValueError(f"Unsupported subtitle language_mode: {language_mode!r}")
    orig = clean_subtitle_text(original)
    trans = clean_subtitle_text(translated)
    if language_mode == "zh":
        return trans or orig
    if language_mode == "ja":
        return orig
    if trans and orig:
        return f"{trans}\n{orig}"
    return trans or orig


def detect_srt_original_line_index(block_lines_list: Sequence[Sequence[str]]) -> int:
    """Infer whether 4-line bilingual SRT blocks put Japanese first (2) or Chinese first (3)."""
    kana_first = 0
    kana_second = 0
    for lines in block_lines_list:
        if len(lines) < 4 or "-->" not in lines[1]:
            continue
        if any(0x3040 <= ord(ch) <= 0x30FF for ch in lines[2]):
            kana_first += 1
        if any(0x3040 <= ord(ch) <= 0x30FF for ch in lines[3]):
            kana_second += 1
    return 2 if kana_first > kana_second else 3

_WORD_SPLIT_PATTERN = (
    r"[a-zA-Z\u00c0-\u00ff\u0100-\u017f']+"
    r"|[\u0400-\u04ff]+"
    r"|[\u0370-\u03ff]+"
    r"|[\u0600-\u06ff]+"
    r"|[\u0590-\u05ff]+"
    r"|\d+"
    r"|[\u4e00-\u9fff]"
    r"|[\u3040-\u309f]"
    r"|[\u30a0-\u30ff]"
    r"|[\uac00-\ud7af]"
    r"|[\u0e00-\u0e7f][\u0e30-\u0e3a\u0e47-\u0e4e]*"
    r"|[\u0900-\u097f]"
    r"|[\u0980-\u09ff]"
    r"|[\u0e80-\u0eff]"
    r"|[\u1000-\u109f]"
)


class ASRDataSeg:
    """Single ASR / subtitle cue segment (times in integer milliseconds)."""

    def __init__(
        self,
        text: str,
        start_time: int,
        end_time: int,
        translated_text: str = "",
    ) -> None:
        self.text = text
        self.translated_text = translated_text
        self.start_time = start_time
        self.end_time = end_time

    def to_srt_ts(self) -> str:
        return (
            f"{self._ms_to_srt_time(self.start_time)} --> "
            f"{self._ms_to_srt_time(self.end_time)}"
        )

    @staticmethod
    def _ms_to_srt_time(ms: int) -> str:
        total_seconds, milliseconds = divmod(ms, 1000)
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return (
            f"{int(hours):02}:{int(minutes):02}:"
            f"{int(seconds):02},{int(milliseconds):03}"
        )

    @property
    def transcript(self) -> str:
        return self.text

    def __str__(self) -> str:
        return f"ASRDataSeg({self.text!r}, {self.start_time}, {self.end_time})"

    def __repr__(self) -> str:
        return self.__str__()


class ASRData:
    """Container holding ordered non-empty subtitle segments."""

    def __init__(self, segments: List[ASRDataSeg]) -> None:
        filtered_segments = [seg for seg in segments if seg.text and seg.text.strip()]
        filtered_segments.sort(key=lambda x: x.start_time)
        self.segments = filtered_segments

    def __iter__(self):  # noqa: ANN204
        return iter(self.segments)

    def __len__(self) -> int:
        return len(self.segments)

    def has_data(self) -> bool:
        return len(self.segments) > 0

    def _is_word_level_segment(self, segment: ASRDataSeg) -> bool:
        text = segment.text.strip()
        if is_mainly_cjk(text):
            return len(text) <= 2
        return len(text.split()) == 1

    def is_word_timestamp(self) -> bool:
        if not self.segments:
            return False
        word_level_count = sum(1 for seg in self.segments if self._is_word_level_segment(seg))
        return (word_level_count / len(self.segments)) >= 0.8

    def split_to_word_segments(self) -> "ASRData":
        chars_per_phoneme = 4
        new_segments: list[ASRDataSeg] = []
        for seg in self.segments:
            text = seg.text
            duration = seg.end_time - seg.start_time
            words_list = list(re.finditer(_WORD_SPLIT_PATTERN, text))
            if not words_list:
                continue
            total_phonemes = sum(math.ceil(len(w.group()) / chars_per_phoneme) for w in words_list)
            time_per_phoneme = duration / max(total_phonemes, 1)
            current_time = seg.start_time
            for word_match in words_list:
                word = word_match.group()
                word_phonemes = math.ceil(len(word) / chars_per_phoneme)
                word_duration = int(time_per_phoneme * word_phonemes)
                word_end_time = min(current_time + word_duration, seg.end_time)
                new_segments.append(ASRDataSeg(text=word, start_time=current_time, end_time=word_end_time))
                current_time = word_end_time
        self.segments = new_segments
        return self

    def remove_punctuation(self) -> "ASRData":
        punctuation = r"[，。]"
        for seg in self.segments:
            seg.text = re.sub(f"{punctuation}+$", "", seg.text.strip())
            seg.translated_text = re.sub(f"{punctuation}+$", "", seg.translated_text.strip())
        return self

    def to_txt(self) -> str:
        return "\n".join(seg.text for seg in self.segments)

    def to_srt(self, *, language_mode: str = "bilingual") -> str:
        srt_lines: list[str] = []
        for n, seg in enumerate(self.segments, 1):
            text = format_bilingual_subtitle(seg.text, seg.translated_text, language_mode=language_mode)
            srt_lines.append(f"{n}\n{seg.to_srt_ts()}\n{text}\n")
        return "\n".join(srt_lines)

    def to_json(self) -> dict:
        result_json: dict[str, dict] = {}
        for i, segment in enumerate(self.segments, 1):
            result_json[str(i)] = {
                "start_time": segment.start_time,
                "end_time": segment.end_time,
                "original_subtitle": clean_subtitle_text(segment.text),
                "translated_subtitle": clean_subtitle_text(segment.translated_text),
            }
        return result_json

    def save(self, save_path: str) -> None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()
        if suffix == ".srt":
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(self.to_srt())
        elif suffix == ".json":
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(self.to_json(), f, ensure_ascii=False, indent=2)
        else:
            raise ValueError(f"Unsupported file extension: {suffix}. Use .srt or .json")
        LOGGER.info("Saved ASRData to %s (%d segments)", save_path, len(self.segments))

    @staticmethod
    def from_subtitle_file(file_path: str) -> "ASRData":
        file_path_obj = Path(file_path)
        if not file_path_obj.exists():
            raise FileNotFoundError(f"File not found: {file_path_obj}")
        try:
            content = file_path_obj.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = file_path_obj.read_text(encoding="gbk")
        suffix = file_path_obj.suffix.lower()
        if suffix == ".srt":
            return ASRData.from_srt(content)
        if suffix == ".json":
            return ASRData.from_json(json.loads(content))
        raise ValueError(f"Unsupported file format: {suffix}. Use .srt or .json")

    @staticmethod
    def from_json(json_data: dict) -> "ASRData":
        segments: list[ASRDataSeg] = []
        for i in sorted(json_data.keys(), key=int):
            segment_data = json_data[i]
            segments.append(
                ASRDataSeg(
                    text=segment_data["original_subtitle"],
                    translated_text=segment_data.get("translated_subtitle", ""),
                    start_time=segment_data["start_time"],
                    end_time=segment_data["end_time"],
                )
            )
        return ASRData(segments)

    @staticmethod
    def from_srt(srt_str: str) -> "ASRData":
        segments: list[ASRDataSeg] = []
        srt_time_pattern = re.compile(
            r"(\d{2}):(\d{2}):(\d{1,2})[.,](\d{3})\s-->\s"
            r"(\d{2}):(\d{2}):(\d{1,2})[.,](\d{3})"
        )
        blocks = re.split(r"\n\s*\n", srt_str.strip())
        block_lines = [b.splitlines() for b in blocks if b.strip()]
        is_bilingual = False
        if _HAS_LANGDETECT and blocks:
            def _is_different_lang(block: str) -> bool:
                lines = block.splitlines()
                if len(lines) != 4:
                    return False
                try:
                    return langdetect_detect(lines[2]) != langdetect_detect(lines[3])
                except LangDetectException:
                    return False

            if all(len(b.splitlines()) == 4 for b in blocks):
                sample_size = min(50, len(blocks))
                if sample_size > 0:
                    diff_count = sum(_is_different_lang(b) for b in blocks[:sample_size])
                    is_bilingual = diff_count / sample_size >= 0.7
        if not is_bilingual and block_lines and all(len(lines) == 4 for lines in block_lines):
            kana_2 = sum(1 for lines in block_lines if any(0x3040 <= ord(c) <= 0x30FF for c in lines[2]))
            kana_3 = sum(1 for lines in block_lines if any(0x3040 <= ord(c) <= 0x30FF for c in lines[3]))
            is_bilingual = kana_2 != kana_3
        orig_line_idx = detect_srt_original_line_index(block_lines) if is_bilingual else 2

        for lines in block_lines:
            if len(lines) < 3:
                continue
            match = srt_time_pattern.match(lines[1])
            if not match:
                continue
            time_parts = list(map(int, match.groups()))
            start_time = (
                time_parts[0] * 3600000
                + time_parts[1] * 60000
                + time_parts[2] * 1000
                + time_parts[3]
            )
            end_time = (
                time_parts[4] * 3600000
                + time_parts[5] * 60000
                + time_parts[6] * 1000
                + time_parts[7]
            )
            if is_bilingual and len(lines) == 4:
                trans_line_idx = 5 - orig_line_idx
                segments.append(ASRDataSeg(lines[orig_line_idx], start_time, end_time, lines[trans_line_idx]))
            else:
                segments.append(ASRDataSeg(" ".join(lines[2:]), start_time, end_time))
        return ASRData(segments)

    def merge_segments(
        self,
        start_index: int,
        end_index: int,
        merged_text: Optional[str] = None,
    ) -> None:
        if start_index < 0 or end_index >= len(self.segments) or start_index > end_index:
            raise IndexError("Invalid segment index")
        merged_start_time = self.segments[start_index].start_time
        merged_end_time = self.segments[end_index].end_time
        if merged_text is None:
            merged_text = "".join(seg.text for seg in self.segments[start_index : end_index + 1])
        merged_seg = ASRDataSeg(merged_text, merged_start_time, merged_end_time)
        self.segments[start_index : end_index + 1] = [merged_seg]

    def merge_with_next_segment(self, index: int) -> None:
        if index < 0 or index >= len(self.segments) - 1:
            raise IndexError("Index out of range or no next segment to merge")
        current_seg = self.segments[index]
        next_seg = self.segments[index + 1]
        merged_text = f"{current_seg.text} {next_seg.text}"
        merged_seg = ASRDataSeg(merged_text, current_seg.start_time, next_seg.end_time)
        self.segments[index] = merged_seg
        del self.segments[index + 1]

    def optimize_timing(self, threshold_ms: int = 1000) -> "ASRData":
        if self.is_word_timestamp() or not self.segments:
            return self
        for i in range(len(self.segments) - 1):
            current_seg = self.segments[i]
            next_seg = self.segments[i + 1]
            time_gap = next_seg.start_time - current_seg.end_time
            if time_gap < threshold_ms:
                mid_time = (current_seg.end_time + next_seg.start_time) // 2 + time_gap // 4
                current_seg.end_time = mid_time
                next_seg.start_time = mid_time
        return self

    def __str__(self) -> str:
        return self.to_srt()


_MATCH_PUNCTUATION = re.compile(r"[\u3002\u3001\uff0c\uff01\uff1f,.!?;:\uff1b\uff1a\u30fb\s]")
_DIALOGUE_STANDALONE_RESPONSES = {
    "\u306f\u3044",
    "\u306f\u3044\u306f\u3044",
    "\u3046\u3093",
    "\u3046\u3046\u3093",
    "\u3048\u3048",
    "\u3044\u3084",
    "\u3044\u3044\u3048",
    "\u305d\u3046",
    "\u305d\u3046\u305d\u3046",
    "\u3042\u3042",
    "\u3048",
    "\u3042",
    "\u306a\u306b",
    "\u4f55",
    "\u306a\u3093\u3067",
    "\u3069\u3046\u3057\u3066",
}
_PROTECTED_SHORT_DISPLAY_RESPONSES = {
    "\u306f\u3044",
    "\u3046\u3093",
    "\u3046\u3046\u3093",
    "\u3048",
    "\u3042",
    "\u3044\u3084",
    "\u3044\u3044\u3048",
    "\u3060\u3081",
    "\u30c0\u30e1",
    "\u304a",
    "\u304a\u304a",
    "\u306f\u3042",
}


def normalize_filler_text(text: str) -> str:
    return _MATCH_PUNCTUATION.sub("", text.strip())


def is_dialogue_standalone_response(text: str) -> bool:
    return normalize_filler_text(text) in _DIALOGUE_STANDALONE_RESPONSES


def is_protected_short_display_response(text: str) -> bool:
    return normalize_filler_text(text) in _PROTECTED_SHORT_DISPLAY_RESPONSES


def segment_duration(seg: ASRDataSeg) -> int:
    return max(0, seg.end_time - seg.start_time)


@dataclass(frozen=True)
class DisplayDurationConfig:
    protected_short_min_duration: int = 120
    ordinary_subtitle_min_duration: int = 500
    max_subtitle_display_duration: int = 12000


DEFAULT_DISPLAY_DURATION = DisplayDurationConfig()


def minimum_display_duration(
    segment: ASRDataSeg,
    config: DisplayDurationConfig = DEFAULT_DISPLAY_DURATION,
) -> int:
    if is_protected_short_display_response(segment.text):
        return config.protected_short_min_duration
    return config.ordinary_subtitle_min_duration


def redistribute_zero_gap_short_display_durations(
    segments: List[ASRDataSeg],
    config: DisplayDurationConfig = DEFAULT_DISPLAY_DURATION,
) -> None:
    for index, segment in enumerate(segments[:-1]):
        minimum = minimum_display_duration(segment, config)
        duration = segment_duration(segment)
        if duration >= minimum:
            continue
        next_seg = segments[index + 1]
        if next_seg.start_time != segment.end_time:
            continue
        next_minimum = minimum_display_duration(next_seg, config)
        needed = minimum - duration
        available = max(0, segment_duration(next_seg) - next_minimum)
        shift = min(needed, available)
        if shift <= 0:
            continue
        segment.end_time += shift
        next_seg.start_time = segment.end_time


def transcript_manifest_to_asr_data(
    work_paths: WorkPaths,
    asr_data_cls: Any = ASRData,
    asr_seg_cls: Any = ASRDataSeg,
) -> ASRData:
    transcript_payload = read_json(work_paths.transcript_manifest, default=[])
    segments = []
    for item in transcript_payload:
        if item.get("status") != "completed":
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        start_ms = int(round(float(item.get("global_start_time", 0.0)) * 1000))
        end_ms = int(round(float(item.get("global_end_time", 0.0)) * 1000))
        if end_ms <= start_ms:
            end_ms = start_ms + 1
        segments.append(asr_seg_cls(text=text, start_time=start_ms, end_time=end_ms))
    return asr_data_cls(segments)


def load_best_asr_data(work_paths: WorkPaths) -> ASRData | None:
    if work_paths.normalized_manifest.exists():
        return ASRData.from_json(read_json(work_paths.normalized_manifest, default={}))
    if work_paths.text_proofread_manifest.exists():
        return ASRData.from_json(read_json(work_paths.text_proofread_manifest, default={}))
    if work_paths.mimo_proofread_manifest.exists():
        return ASRData.from_json(read_json(work_paths.mimo_proofread_manifest, default={}))
    if work_paths.translated_manifest.exists():
        return ASRData.from_json(read_json(work_paths.translated_manifest, default={}))
    if work_paths.split_manifest.exists():
        return ASRData.from_json(read_json(work_paths.split_manifest, default={}))
    if work_paths.transcript_manifest.exists():
        return transcript_manifest_to_asr_data(work_paths)
    return None


def load_specific_asr_data(work_paths: WorkPaths, source: str) -> ASRData | None:
    from modules.official.common.align_validation import aligned_manifest_to_asr_data

    if source == "normalized" and work_paths.normalized_manifest.exists():
        return ASRData.from_json(read_json(work_paths.normalized_manifest, default={}))
    if source == "text" and work_paths.text_proofread_manifest.exists():
        return ASRData.from_json(read_json(work_paths.text_proofread_manifest, default={}))
    if source == "mimo" and work_paths.mimo_proofread_manifest.exists():
        return ASRData.from_json(read_json(work_paths.mimo_proofread_manifest, default={}))
    if source == "translated" and work_paths.translated_manifest.exists():
        return ASRData.from_json(read_json(work_paths.translated_manifest, default={}))
    if source == "split" and work_paths.split_manifest.exists():
        return ASRData.from_json(read_json(work_paths.split_manifest, default={}))
    if source == "aligned" and work_paths.aligned_manifest.exists():
        return aligned_manifest_to_asr_data(work_paths, ASRData, ASRDataSeg)
    if source == "transcript" and work_paths.transcript_manifest.exists():
        return transcript_manifest_to_asr_data(work_paths)
    return None


def load_normalize_source(source: str, work_paths: WorkPaths) -> ASRData | None:
    if source == "auto":
        for candidate in ("text", "mimo", "translated", "split", "transcript"):
            data = load_specific_asr_data(work_paths, source=candidate)
            if data is not None and getattr(data, "segments", None):
                return data
        return None
    return load_specific_asr_data(work_paths, source=source)


def load_optimizer_export_source(source: str, work_paths: WorkPaths) -> ASRData | None:
    if source in {"normalized", "text", "mimo", "translated", "split", "transcript"}:
        return load_specific_asr_data(work_paths, source=source)
    return load_best_asr_data(work_paths)
