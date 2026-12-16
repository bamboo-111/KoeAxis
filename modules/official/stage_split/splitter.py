"""Production rule-based subtitle splitter."""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Union

from modules.official.common.program_rules import GENERIC, ProgramRules

from modules.official.common.asr_data import ASRData, ASRDataSeg
from modules.official.common.text_utils import (
    count_words,
    is_mainly_cjk,
    is_pure_punctuation,
    is_space_separated_language,
)
from modules.official.stage_split.splitter_boundaries import (
    STRONG_SENTENCE_END as _STRONG_SENTENCE_END,
    inline_dialogue_parts as _inline_dialogue_parts,
)
from modules.official.stage_split.splitter_bunsetsu import allowed_cut_indices as _allowed_cut_indices
from modules.official.stage_split.splitter_display import (
    MAX_SUBTITLE_DISPLAY_DURATION,
    ORDINARY_SUBTITLE_MIN_DURATION,
    PROTECTED_SHORT_MIN_DURATION,
    cap_long_display_durations as _cap_long_display_durations,
    extend_protected_short_display_durations as _extend_protected_short_display_durations,
    extend_segment_display_duration as _extend_segment_display_duration,
    merge_zero_gap_short_display_fragments as _merge_zero_gap_short_display_fragments,
    minimum_display_duration as _minimum_display_duration,
    redistribute_zero_gap_short_display_durations as _redistribute_zero_gap_short_display_durations,
)
from modules.official.stage_split.splitter_readability import (
    READABILITY_MERGE_MAX_CJK,
    TAIL_FRAGMENT_MERGE_MAX_GAP,
    can_merge_filler as _can_merge_filler,
    can_merge_readability as _can_merge_readability,
    is_dialogue_standalone_response as _is_dialogue_standalone_response,
    is_filler_only as _is_filler_only,
    is_numeric_fragment as _is_numeric_fragment,
    is_protected_short_display_response as _is_protected_short_display_response,
    is_protected_short_utterance as _is_protected_short_utterance,
    is_readability_short as _is_readability_short,
    is_structural_readability_fragment as _is_structural_readability_fragment,
    is_tail_fragment as _is_tail_fragment,
    normalize_filler_text as _normalize_filler_text,
    prefer_merge_next as _prefer_merge_next,
    segment_duration as _segment_duration,
    starts_with_short_filler as _starts_with_short_filler,
)
from modules.official.stage_split.splitter_timing import (
    INLINE_SHORT_UTTERANCE_MIN_DURATION,
    extend_inline_short_utterances as _extend_inline_short_utterances,
    parts_to_timed_segments as _parts_to_timed_segments,
    split_text_evenly_with_timing as _split_text_evenly_with_timing,
)

logger = logging.getLogger("optimizer.splitter")

MAX_WORD_COUNT_CJK = 18
MAX_WORD_COUNT_ENGLISH = 18
SEGMENT_WORD_THRESHOLD = 300
MAX_GAP = 1500
MERGE_SHORT_GAP = 200
MERGE_VERY_SHORT_GAP = 500
MERGE_MIN_WORDS = 5
MERGE_VERY_SHORT_WORDS = 3
SPLIT_SEARCH_RANGE = 30
TIME_GAP_WINDOW_SIZE = 5
TIME_GAP_MULTIPLIER = 3
MIN_GROUP_SIZE = 5
RULE_SPLIT_GAP = 500
RULE_MIN_SEGMENT_SIZE = 4
PREFIX_WORD_RATIO = 0.6
SUFFIX_WORD_RATIO = 0.4
READABILITY_ZERO_DURATION = 200
TAIL_FRAGMENT_MERGE_MAX_CJK = 32
_DOMAIN_OR_DECIMAL_CONTINUATION_RE = re.compile(r"^(?:jp|com|net|org|co|io|tv|fm|\d)", re.IGNORECASE)
_COMPOUND_JINGLE_MAX_GAP = 2500
_JINGLE_EDGE_PUNCT_RE = re.compile(
    r"^[\s\u3000。、，,！？!?.・…「」『』]+|[\s\u3000。、，,！？!?.・…「」『』]+$"
)
_SPELLED_AT_RE = re.compile(r"^(?:アット|@)\s*")


def preprocess_segments(segments: List[ASRDataSeg], need_lower: bool = True) -> List[ASRDataSeg]:
    new_segments: List[ASRDataSeg] = []
    for seg in segments:
        if not is_pure_punctuation(seg.text):
            text = seg.text.strip()
            if is_space_separated_language(text):
                if need_lower:
                    text = text.lower()
                seg.text = text + " "
            new_segments.append(seg)
    return new_segments


def _split_inline_dialogue_boundaries(segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
    result: List[ASRDataSeg] = []
    for segment in segments:
        parts = _inline_dialogue_parts(segment.text)
        if len(parts) <= 1:
            result.append(segment)
            continue
        result.extend(_parts_to_timed_segments(segment, parts))
    return result


def _merge_asr_segments(left: ASRDataSeg, right: ASRDataSeg) -> ASRDataSeg:
    text = f"{left.text}{right.text}"
    translated_text = ""
    if left.translated_text or right.translated_text:
        translated_text = f"{left.translated_text}{right.translated_text}"
    return ASRDataSeg(
        text,
        min(left.start_time, right.start_time),
        max(left.end_time, right.end_time),
        translated_text=translated_text,
    )


class SubtitleSplitter:
    """Production rule-based subtitle splitter."""

    def __init__(
        self,
        thread_num: int,
        model: str,
        base_url: str,
        api_key: str,
        max_word_count_cjk: int = MAX_WORD_COUNT_CJK,
        max_word_count_english: int = MAX_WORD_COUNT_ENGLISH,
        prompt_limit_ratio: float = 0.8,
        disable_thinking: bool = False,
        llm_extra_body: dict | None = None,
        timeout: float = 120.0,
        bunsetsu_boundaries: bool = True,
        program: ProgramRules = GENERIC,
    ) -> None:
        del model, base_url, api_key, prompt_limit_ratio, disable_thinking, llm_extra_body, timeout
        self.thread_num = thread_num
        self.max_word_count_cjk = max_word_count_cjk
        self.max_word_count_english = max_word_count_english
        self.bunsetsu_boundaries = bunsetsu_boundaries
        self.program = program
        self.is_running = True
        self.executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=self.thread_num)

    def stop(self) -> None:
        if not self.is_running:
            return
        self.is_running = False
        if self.executor is not None:
            try:
                self.executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.error("关闭线程池时出错: %s", e)
            finally:
                self.executor = None

    def split_subtitle(self, subtitle_data: Union[str, ASRData]) -> ASRData:
        try:
            asr_data = ASRData.from_srt(subtitle_data) if isinstance(subtitle_data, str) else subtitle_data
            if not asr_data.is_word_timestamp():
                asr_data = asr_data.split_to_word_segments()
            asr_data.segments = preprocess_segments(asr_data.segments, need_lower=False)
            txt = asr_data.to_txt().replace("\n", "")
            total_word_count = count_words(txt)
            num_segments = self._determine_num_segments(total_word_count)
            asr_data_list = self._split_asr_data(asr_data, num_segments)
            processed_segments = self._process_segments(asr_data_list)
            final_segments = self._merge_processed_segments(processed_segments)
            final_segments = self._smooth_short_fillers(final_segments)
            final_segments = self._smooth_readability_segments(final_segments)
            final_segments = self._merge_tail_fragments(final_segments)
            final_segments = self._merge_split_compound_jingles(final_segments)
            final_segments = self._smooth_readability_segments(final_segments)
            final_segments = _extend_protected_short_display_durations(final_segments)
            return ASRData(final_segments)
        except RuntimeError:
            raise
        except Exception as e:
            logger.error("分割失败: %s", e)
            raise RuntimeError(f"分割失败: {e}") from e

    def _determine_num_segments(self, word_count: int, threshold: int = SEGMENT_WORD_THRESHOLD) -> int:
        num_segments = word_count // threshold
        if word_count % threshold > 0:
            num_segments += 1
        return max(1, num_segments)

    def _split_asr_data(self, asr_data: ASRData, num_segments: int) -> List[ASRData]:
        total_segs = len(asr_data.segments)
        txt = asr_data.to_txt()
        total_word_count = count_words(txt)
        words_per_segment = total_word_count // max(num_segments, 1)
        if num_segments <= 1 or total_segs <= num_segments:
            return [asr_data]
        split_indices = [i * words_per_segment for i in range(1, num_segments)]
        adjusted_split_indices: list[int] = []
        for split_point in split_indices:
            start = max(0, split_point - SPLIT_SEARCH_RANGE)
            end = min(total_segs - 1, split_point + SPLIT_SEARCH_RANGE)
            max_gap = -1
            best_index = split_point
            for j in range(start, end):
                if j + 1 >= total_segs:
                    break
                gap = asr_data.segments[j + 1].start_time - asr_data.segments[j].end_time
                if gap > max_gap:
                    max_gap = gap
                    best_index = j
            adjusted_split_indices.append(best_index)
        adjusted_split_indices = sorted(set(adjusted_split_indices))
        segments: List[ASRData] = []
        prev_index = 0
        for index in adjusted_split_indices:
            segments.append(ASRData(asr_data.segments[prev_index : index + 1]))
            prev_index = index + 1
        if prev_index < total_segs:
            segments.append(ASRData(asr_data.segments[prev_index:]))
        return segments

    def _process_segments(self, asr_data_list: List[ASRData]) -> List[List[ASRDataSeg]]:
        if self.executor is None:
            raise ValueError("线程池未初始化")
        futures = [self.executor.submit(self._process_single_segment, asr_data) for asr_data in asr_data_list]
        processed_segments: List[List[ASRDataSeg]] = []
        for future in as_completed(futures):
            if not self.is_running:
                break
            try:
                processed_segments.append(future.result())
            except Exception as e:
                logger.error("处理分段失败: %s", e)
        return processed_segments

    def _process_single_segment(self, asr_data_part: ASRData) -> List[ASRDataSeg]:
        if not asr_data_part.segments:
            return []
        return self._process_by_rules(asr_data_part.segments)

    def _enforce_length_limit(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        result: List[ASRDataSeg] = []
        for seg in segments:
            wc = count_words(seg.text)
            max_wc = self.max_word_count_cjk if is_mainly_cjk(seg.text) else self.max_word_count_english
            if wc <= max_wc:
                result.append(seg)
            else:
                result.extend(self._split_oversized_seg(seg, max_wc))
        return result

    def _split_oversized_seg(self, seg: ASRDataSeg, max_wc: int) -> List[ASRDataSeg]:
        try:
            temp_asr = ASRData([seg])
            if not temp_asr.is_word_timestamp():
                temp_asr = temp_asr.split_to_word_segments()
            word_segs = temp_asr.segments
            if len(word_segs) >= RULE_MIN_SEGMENT_SIZE:
                return self._split_long_segment(word_segs)
        except Exception:
            pass
        total_wc = count_words(seg.text)
        num_parts = (total_wc + max_wc - 1) // max_wc
        if num_parts <= 1:
            return [seg]
        return _split_text_evenly_with_timing(seg, num_parts)

    def _process_by_rules(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        logger.info("规则分割 — 输入分段数: %d", len(segments))
        segment_groups = self._group_by_time_gaps(segments, max_gap=RULE_SPLIT_GAP, check_large_gaps=True)
        segment_groups = [
            sentence_group for group in segment_groups for sentence_group in self._split_at_sentence_boundaries(group)
        ]
        common_result_groups: List[List[ASRDataSeg]] = []
        for group in segment_groups:
            max_wc = (
                self.max_word_count_cjk
                if is_mainly_cjk("".join(seg.text for seg in group))
                else self.max_word_count_english
            )
            if count_words("".join(seg.text for seg in group)) > max_wc:
                common_result_groups.extend(self._split_by_common_words(group))
            else:
                common_result_groups.append(group)
        result_segments: List[ASRDataSeg] = []
        for group in common_result_groups:
            result_segments.extend(self._split_long_segment(group))
        return _split_inline_dialogue_boundaries(result_segments)

    @staticmethod
    def _split_at_sentence_boundaries(segments: List[ASRDataSeg]) -> List[List[ASRDataSeg]]:
        groups: List[List[ASRDataSeg]] = []
        current: List[ASRDataSeg] = []
        for segment in segments:
            current.append(segment)
            if _STRONG_SENTENCE_END.search(segment.text):
                groups.append(current)
                current = []
        if current:
            groups.append(current)
        return groups

    def _group_by_time_gaps(
        self,
        segments: List[ASRDataSeg],
        max_gap: int = MAX_GAP,
        check_large_gaps: bool = False,
    ) -> List[List[ASRDataSeg]]:
        if not segments:
            return []
        result: List[List[ASRDataSeg]] = []
        current_group: List[ASRDataSeg] = [segments[0]]
        recent_gaps: list[int] = []
        allowed = self._allowed_cuts(segments)
        for i in range(1, len(segments)):
            time_gap = segments[i].start_time - segments[i - 1].end_time
            if check_large_gaps:
                recent_gaps.append(time_gap)
                if len(recent_gaps) > TIME_GAP_WINDOW_SIZE:
                    recent_gaps.pop(0)
                if len(recent_gaps) == TIME_GAP_WINDOW_SIZE:
                    avg_gap = sum(recent_gaps) / len(recent_gaps)
                    if (
                        time_gap > avg_gap * TIME_GAP_MULTIPLIER
                        and len(current_group) > MIN_GROUP_SIZE
                        and (allowed is None or (i - 1) in allowed)
                    ):
                        result.append(current_group)
                        current_group = []
                        recent_gaps = []
            inside_bunsetsu = allowed is not None and (i - 1) not in allowed
            if time_gap > max_gap and not (inside_bunsetsu and time_gap <= MAX_GAP):
                result.append(current_group)
                current_group = []
                recent_gaps = []
            current_group.append(segments[i])
        if current_group:
            result.append(current_group)
        return result

    def _split_by_common_words(self, segments: List[ASRDataSeg]) -> List[List[ASRDataSeg]]:
        prefix_split_words = {
            "and", "or", "but", "if", "then", "because", "as", "until", "while",
            "what", "when", "where", "nor", "yet", "so", "for", "however", "moreover",
            "和", "或", "与", "但", "而", "因", "你", "他", "她", "它", "您", "这", "那", "哪",
        }
        suffix_split_words = {
            ".", ",", "!", "?", "。", "，", "！", "？",
            "的", "了", "着", "过", "吗", "呢", "吧", "啊", "呀", "嘛", "啦",
            "mine", "yours", "hers", "its", "ours", "theirs", "either", "neither",
        }
        result: List[List[ASRDataSeg]] = []
        current_group: List[ASRDataSeg] = []
        for i, seg in enumerate(segments):
            max_wc = self.max_word_count_cjk if is_mainly_cjk(seg.text) else self.max_word_count_english
            if any(seg.text.lower().startswith(word) for word in prefix_split_words) and len(current_group) >= int(
                max_wc * PREFIX_WORD_RATIO
            ):
                result.append(current_group)
                current_group = []
            if (
                i > 0
                and any(segments[i - 1].text.lower().endswith(word) for word in suffix_split_words)
                and not (
                    segments[i - 1].text.endswith(".")
                    and _DOMAIN_OR_DECIMAL_CONTINUATION_RE.match(seg.text.strip())
                )
                and len(current_group) >= int(max_wc * SUFFIX_WORD_RATIO)
            ):
                result.append(current_group)
                current_group = []
            current_group.append(seg)
        if current_group:
            result.append(current_group)
        return result

    def _split_long_segment(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        result_segs: List[ASRDataSeg] = []
        segments_to_process: List[List[ASRDataSeg]] = [segments]
        while segments_to_process:
            current_segments = segments_to_process.pop(0)
            if not current_segments:
                continue
            merged_text = "".join(seg.text for seg in current_segments)
            max_wc = self.max_word_count_cjk if is_mainly_cjk(merged_text) else self.max_word_count_english
            n = len(current_segments)
            if count_words(merged_text) <= max_wc or n < RULE_MIN_SEGMENT_SIZE:
                result_segs.append(
                    ASRDataSeg(
                        merged_text.strip(),
                        current_segments[0].start_time,
                        current_segments[-1].end_time,
                    )
                )
                continue
            gaps = [current_segments[j + 1].start_time - current_segments[j].end_time for j in range(n - 1)]
            all_equal = all(abs(gap - gaps[0]) < 1e-6 for gap in gaps)
            allowed = self._allowed_cuts(current_segments)
            if allowed:
                start_idx = max(n // 6, 1)
                end_idx = min((5 * n) // 6, n - 2)
                candidates = [j for j in range(start_idx, end_idx) if j in allowed] or sorted(
                    j for j in allowed if j < n - 1
                )
                split_index = max(candidates, key=lambda idx: (gaps[idx], -abs(idx - n // 2)))
            elif all_equal:
                split_index = n // 2
            else:
                start_idx = max(n // 6, 1)
                end_idx = min((5 * n) // 6, n - 2)
                split_index = max(
                    range(start_idx, end_idx),
                    key=lambda idx: current_segments[idx + 1].start_time - current_segments[idx].end_time,
                    default=n // 2,
                )
                if split_index == 0 or split_index == n - 1:
                    split_index = n // 2
            segments_to_process.extend([current_segments[: split_index + 1], current_segments[split_index + 1 :]])
        result_segs.sort(key=lambda seg: seg.start_time)
        return result_segs

    def _allowed_cuts(self, segments: List[ASRDataSeg]) -> set[int] | None:
        if not self.bunsetsu_boundaries:
            return None
        return _allowed_cut_indices(segments)

    def _merge_processed_segments(self, processed_segments: List[List[ASRDataSeg]]) -> List[ASRDataSeg]:
        final_segments: List[ASRDataSeg] = []
        for segs in processed_segments:
            final_segments.extend(segs)
        final_segments.sort(key=lambda seg: seg.start_time)
        return final_segments

    def _smooth_short_fillers(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        if not segments:
            return []
        smoothed: List[ASRDataSeg] = []
        merge_count = 0
        for seg in segments:
            text = seg.text.strip()
            if smoothed and _is_filler_only(text) and _can_merge_filler(smoothed[-1], seg):
                smoothed[-1] = _merge_asr_segments(smoothed[-1], seg)
                merge_count += 1
            else:
                smoothed.append(seg)
        result: List[ASRDataSeg] = []
        index = 0
        while index < len(smoothed):
            current = smoothed[index]
            if (
                index + 1 < len(smoothed)
                and _is_filler_only(current.text)
                and _can_merge_filler(current, smoothed[index + 1])
            ):
                result.append(_merge_asr_segments(current, smoothed[index + 1]))
                merge_count += 1
                index += 2
                continue
            result.append(current)
            index += 1
        if merge_count:
            logger.info("断句诊断 | 短语气词后处理合并数: %d", merge_count)
        return result

    def _smooth_readability_segments(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        if not segments:
            return []
        result: List[ASRDataSeg] = []
        merge_count = 0
        index = 0
        while index < len(segments):
            current = segments[index]
            next_seg = segments[index + 1] if index + 1 < len(segments) else None
            prev_seg = result[-1] if result else None
            if not _is_readability_short(current):
                result.append(current)
                index += 1
                continue
            can_merge_prev = prev_seg is not None and _can_merge_readability(prev_seg, current)
            can_merge_next = next_seg is not None and _can_merge_readability(current, next_seg)
            if not can_merge_prev and not can_merge_next:
                result.append(current)
                index += 1
                continue
            if can_merge_next and _prefer_merge_next(prev_seg, current, next_seg):
                result.append(_merge_asr_segments(current, next_seg))
                merge_count += 1
                index += 2
                continue
            if can_merge_prev:
                result[-1] = _merge_asr_segments(prev_seg, current)
                merge_count += 1
                index += 1
                continue
            result.append(_merge_asr_segments(current, next_seg))
            merge_count += 1
            index += 2
        if merge_count:
            logger.info("断句诊断 | 短片段可读性合并数: %d", merge_count)
        return result

    def _merge_tail_fragments(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        if not segments:
            return []
        result: List[ASRDataSeg] = []
        merge_count = 0
        for seg in segments:
            if not result or not _is_tail_fragment(seg.text):
                result.append(seg)
                continue
            previous = result[-1]
            if _STRONG_SENTENCE_END.search(str(previous.text or "")):
                result.append(seg)
                continue
            gap = max(0, seg.start_time - previous.end_time)
            merged_text = f"{previous.text}{seg.text}"
            if gap <= TAIL_FRAGMENT_MERGE_MAX_GAP and count_words(merged_text) <= TAIL_FRAGMENT_MERGE_MAX_CJK:
                result[-1] = _merge_asr_segments(previous, seg)
                merge_count += 1
                continue
            result.append(seg)
        if merge_count:
            logger.info("断句诊断 | 句尾残片合并数: %d", merge_count)
        return result

    def _merge_split_compound_jingles(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        if not segments:
            return []
        result: List[ASRDataSeg] = []
        merge_count = 0
        for seg in segments:
            if result:
                prev = result[-1]
                left_norm = _JINGLE_EDGE_PUNCT_RE.sub("", str(prev.text or "")).casefold()
                right_norm = _JINGLE_EDGE_PUNCT_RE.sub("", str(seg.text or "")).casefold()
                gap = max(0, seg.start_time - prev.end_time)
                is_pair = (left_norm, right_norm) in self.program.compound_pairs
                at = _SPELLED_AT_RE.match(right_norm)
                is_spelled_email = (left_norm in self.program.mail_locals and at is not None
                                    and right_norm.startswith(self.program.spoken_domains, at.end()))
                if (is_pair or is_spelled_email) and gap <= _COMPOUND_JINGLE_MAX_GAP:
                    result[-1] = _merge_asr_segments(prev, seg)
                    merge_count += 1
                    continue
            result.append(seg)
        if merge_count:
            logger.info("断句诊断 | 栏目短播报合并数: %d", merge_count)
        return result
