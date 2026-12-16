"""Official split stage runner using official common/ and stage_split/ components."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from modules.official.common.align_validation import (
    _new_asr_data_seg,
    _normalize_content,
    aligned_manifest_to_asr_data,
)
from modules.official.common.asr_data import ASRData, ASRDataSeg
from modules.official.common.models import WorkPaths
from modules.official.common.speaker_assign import OTHERS_SPEAKER, SpeakerAssigner, load_cached_speaker_track, map_tokens_to_cues
from modules.official.stage_normalize.subtitle_layout import content_key
from modules.official.common.storage import write_json_atomic
from modules.official.stage_split import bridge_guards
from modules.official.stage_split.repeat_chains import (
    char_spans,
    merge_repeat_chains,
    move_degenerate_copies,
    rejoin_split_copies,
)
from modules.official.stage_split.semantic_boundary_merge import (
    consolidate_same_speaker_hanging_phrases,
    consolidate_same_speaker_short_cues,
    merge_adjacent_boundaries,
    refine_low_margin_speakers,
)
from modules.official.common.program_rules import GENERIC, ProgramRules
from modules.official.stage_split.splitter import SubtitleSplitter
from modules.official.stage_split.splitter_display import extend_protected_short_display_durations

LOGGER = logging.getLogger(__name__)


def run_split_stage(
    work_paths: WorkPaths,
    llm_model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    thread_num: int = 4,
    max_word_count_cjk: int = 18,
    max_word_count_english: int = 18,
    prompt_limit_ratio: float = 0.8,
    disable_thinking: bool = False,
    llm_extra_body: dict[str, Any] | None = None,
    timeout: float = 120.0,
    split_mode: str = "rule",
    split_boundaries: str = "bunsetsu",
    speaker_enroll: Path | str | None = None,
    speakers: list[str] | None = None,
    speaker_min_margin: float = 0.1,
    speaker_weights: Path | str | None = None,
    speaker_device: str = "auto",
    max_merge_chars: int | None = None,
    max_merge_gap_ms: int = 1000,
    slot_pool: Any = None,
    program: ProgramRules = GENERIC,
) -> None:
    del prompt_limit_ratio, speaker_weights, speaker_device
    if split_mode != "rule":
        raise ValueError(f"Unsupported split mode: {split_mode}. Only 'rule' is available.")
    source = aligned_manifest_to_asr_data(work_paths, ASRData, ASRDataSeg)
    if not source.segments:
        raise RuntimeError("No aligned token data available for split stage.")

    LOGGER.info("Using the production rule split implementation.")
    splitter = SubtitleSplitter(
        thread_num=1,
        model="",
        base_url="",
        api_key="",
        max_word_count_cjk=max_word_count_cjk,
        max_word_count_english=max_word_count_english,
        timeout=timeout,
        bunsetsu_boundaries=split_boundaries != "off",
        program=program,
    )
    try:
        processed = splitter._process_by_rules(source.segments)
        processed = postprocess_split_segments(splitter, processed)
        assigner = None
        if speaker_enroll:
            assigner = load_speaker_assigner(
                work_paths,
                source.segments,
                speaker_enroll=speaker_enroll,
                speakers=speakers,
                min_margin=speaker_min_margin,
            )
        if assigner is not None:
            processed, cuts = assigner.split_cues(
                processed,
                lambda text, start, end: _new_asr_data_seg(
                    ASRDataSeg, text=text, translated_text="", start_time=start, end_time=end
                ),
                program=program,
            )
            attach_speakers(assigner, processed)
            LOGGER.info("Speaker split: %d cuts at confident speaker changes (%s)", cuts, ", ".join(assigner.members))
        resolved_api_key = str(api_key or "").strip()
        if llm_model and base_url and resolved_api_key:
            processed = merge_adjacent_boundaries(
                processed,
                model=llm_model,
                base_url=base_url,
                api_key=resolved_api_key,
                workers=thread_num,
                max_chars=max_merge_chars if max_merge_chars is not None else max(32, max_word_count_cjk * 2),
                disable_thinking=disable_thinking,
                llm_extra_body=llm_extra_body,
                timeout=timeout,
                speaker_min_margin=speaker_min_margin,
                max_gap_ms=max_merge_gap_ms,
                slot_pool=slot_pool,
            )
        processed = split_cross_topic_long_pauses(
            processed,
            source.segments,
            lambda text, start, end: _new_asr_data_seg(
                ASRDataSeg, text=text, translated_text="", start_time=start, end_time=end
            ),
        )
        processed = tidy_repeat_chains(
            processed,
            source.segments,
            lambda text, start, end: _new_asr_data_seg(
                ASRDataSeg, text=text, translated_text="", start_time=start, end_time=end
            ),
            assigner=assigner,
            program=program,
            min_margin=speaker_min_margin,
        )
        if assigner is not None:
            attach_speakers(assigner, processed)
            before_short = len(processed)
            min_m = max(0.08, float(speaker_min_margin) * 0.8)
            processed, short_merges = consolidate_same_speaker_short_cues(processed, min_margin=min_m)
            processed, hang_merges = consolidate_same_speaker_hanging_phrases(processed, min_margin=min_m)
            total_cons = short_merges + hang_merges
            if total_cons:
                LOGGER.info(
                    "Same-speaker cue consolidation: merged %d flash/hanging cues (%d -> %d)",
                    total_cons,
                    before_short,
                    len(processed),
                )
        result = ASRData(processed)
    finally:
        splitter.stop()

    result.segments = bridge_guards.extract_protected_short_responses(
        source.segments,
        result.segments,
        normalize_content=_normalize_content,
        new_asr_data_seg=_new_asr_data_seg,
    )
    result.segments = extend_protected_short_display_durations(result.segments)
    result.segments = bridge_guards.extract_protected_short_responses(
        source.segments,
        result.segments,
        normalize_content=_normalize_content,
        new_asr_data_seg=_new_asr_data_seg,
    )
    result.segments = join_split_email_domains(result.segments)
    for prev, cur in zip(result.segments, result.segments[1:]):
        if prev.end_time > cur.start_time:
            prev.end_time = max(prev.start_time + 1, cur.start_time)
            if prev.end_time > cur.start_time:
                cur.start_time = prev.end_time
                if cur.end_time <= cur.start_time:
                    cur.end_time = cur.start_time + 1
    if assigner is not None:
        # Response extraction can leave an ordinary flash cue after the first consolidation.
        attach_speakers(assigner, result.segments)
        result.segments, _ = consolidate_same_speaker_short_cues(
            result.segments, min_margin=speaker_min_margin, short_dur_ms=500, max_gap_ms=60,
        )
    bridge_guards.validate_split_content_preserved(
        source.segments,
        result.segments,
        normalize_content=_normalize_content,
    )
    bridge_guards.validate_split_short_responses_preserved(
        source.segments,
        result.segments,
        normalize_content=_normalize_content,
    )
    payload = result.to_json()
    if assigner is not None:
        labels = assigner.label_cues(result.segments)
        llm_overrides: dict[int, tuple[str, float]] = {}
        non_other_members = [m for m in assigner.members if m != OTHERS_SPEAKER]
        if len(non_other_members) >= 2 and llm_model and base_url and resolved_api_key:
            top2_by_index = _cue_top2_candidates(assigner, result.segments)
            llm_overrides = refine_low_margin_speakers(
                result.segments,
                labels,
                top2_by_index,
                model=llm_model,
                base_url=base_url,
                api_key=resolved_api_key,
                workers=thread_num,
                disable_thinking=disable_thinking,
                llm_extra_body=llm_extra_body,
                timeout=timeout,
                slot_pool=slot_pool,
            )
            if llm_overrides:
                LOGGER.info("LLM refined %d low-margin speaker labels", len(llm_overrides))
        for index, label in enumerate(labels, 1):
            item = payload.get(str(index))
            if isinstance(item, dict):
                override = llm_overrides.get(index - 1)
                if override is not None:
                    item["speaker"] = override[0]
                    item["speaker_source"] = "llm"
                    item["speaker_llm_confidence"] = override[1]
                else:
                    eff_margin = min(speaker_min_margin, 0.04) if label.speaker == OTHERS_SPEAKER else speaker_min_margin
                    item["speaker"] = label.speaker if label.margin >= eff_margin else ""
                item["speaker_margin"] = round(min(label.margin, 1.0), 3)
    write_json_atomic(work_paths.split_manifest, payload)
    work_paths.split_srt.write_text(result.to_srt(), encoding="utf-8")


def load_speaker_assigner(
    work_paths: WorkPaths,
    tokens: list[Any],
    *,
    speaker_enroll: Path | str,
    speakers: list[str] | None,
    min_margin: float,
) -> SpeakerAssigner | None:
    """Speaker decisions strictly from cached speaker_scores.npz; None when absent."""
    try:
        track = load_cached_speaker_track(
            work_paths.audio_path,
            work_paths.aligned_manifest.parent,
            speaker_enroll,
            speakers=speakers,
        )
        if track is None:
            LOGGER.warning("Cached speaker track unavailable, splitting without speaker labels")
            return None
    except Exception as exc:
        LOGGER.warning("Speaker identification unavailable, splitting without it: %s", exc)
        return None
    return SpeakerAssigner.from_track(track, tokens, min_margin=min_margin)


def _cue_top2_candidates(assigner: SpeakerAssigner, segments: list[Any]) -> list[list[str]]:
    """Return top-2 non-others speaker names for each cue based on mean token/span scores."""
    by_cue, _ = assigner._tokens_by_cue([str(s.text) for s in segments])
    member_indices = [i for i, m in enumerate(assigner.members) if m != OTHERS_SPEAKER]
    out: list[list[str]] = []
    for idx, seg in enumerate(segments):
        tids = by_cue.get(idx, [])
        if tids:
            mean_scores = assigner.token_scores[tids].mean(axis=0)
            scored = [(float(mean_scores[i]), assigner.members[i]) for i in member_indices]
        elif assigner.track is not None and assigner.active_indices:
            span = assigner.track.span_scores(int(seg.start_time) / 1000.0, int(seg.end_time) / 1000.0)
            scored = [
                (float(span[src_idx]), assigner.members[mem_idx])
                for src_idx, mem_idx in zip(assigner.active_indices, member_indices)
            ]
        else:
            scored = []
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out.append([name for _, name in scored[:2]])
    return out


def attach_speakers(assigner: Any, segments: list[Any]) -> None:
    for segment, label in zip(segments, assigner.label_cues(segments), strict=True):
        segment.speaker = label.speaker
        segment.speaker_margin = label.margin


def tidy_repeat_chains(
    segments: list[Any],
    tokens: list[Any],
    new_cue: Any,
    *,
    assigner: Any = None,
    program: ProgramRules = GENERIC,
    min_margin: float = 0.1,
) -> list[Any]:
    segments, rejoined = rejoin_split_copies(segments, new_cue)
    segments, moved = move_degenerate_copies(segments, char_spans(tokens, segments), new_cue)
    labels = assigner.label_cues(segments) if assigner is not None else None
    segments, joins = merge_repeat_chains(segments, new_cue, labels=labels, min_margin=min_margin)
    cuts = 0
    if assigner is not None:
        segments, cuts = assigner.split_cues(segments, new_cue, voice_runs=False, program=program)
    if rejoined or moved or joins or cuts:
        LOGGER.info(
            "Repeated phrases: %d cuts inside a copy undone, %d squeezed copies moved back, %d repeat cues joined, "
            "%d cuts between copies said by different members", rejoined, moved, joins, cuts,
        )
    if assigner is not None:
        attach_speakers(assigner, segments)
    return segments


def postprocess_split_segments(splitter: Any, segments: list[Any]) -> list[Any]:
    processed = splitter._smooth_short_fillers(segments)
    processed = splitter._smooth_readability_segments(processed)
    merge_tail = getattr(splitter, "_merge_tail_fragments", None)
    if callable(merge_tail):
        processed = merge_tail(processed)
    merge_jingles = getattr(splitter, "_merge_split_compound_jingles", None)
    if callable(merge_jingles):
        processed = merge_jingles(processed)
    processed = splitter._smooth_readability_segments(processed)
    return extend_protected_short_display_durations(processed)


_CROSS_TOPIC_CLAUSE_END_RE = re.compile(
    r"(?:ですけど|んですけど|ますけど|ましたけど|でしたけど|からね|ですよ|ますよ|ですか|ますか)[。！？!?、，,\s]*$"
)


def split_cross_topic_long_pauses(
    segments: list[Any],
    tokens: list[Any],
    new_cue: Any,
    *,
    min_cue_ms: int = 5000,
    min_chars: int = 20,
    min_pause_ms: int = 700,
) -> list[Any]:
    """Split long cues at >=700ms internal pauses that follow a clear clause-closing phrase."""
    if not segments or not tokens:
        return list(segments)
    where = map_tokens_to_cues([str(t.text) for t in tokens], [str(c.text) for c in segments])
    by_cue: dict[int, list[tuple[int, int]]] = {}
    for tok_idx, hit in enumerate(where):
        if hit is not None:
            by_cue.setdefault(hit[0], []).append((tok_idx, hit[1]))

    out: list[Any] = []
    for idx, seg in enumerate(segments):
        text = str(seg.text)
        dur = int(seg.end_time) - int(seg.start_time)
        mapped = by_cue.get(idx, [])
        if dur <= min_cue_ms or len(content_key(text)) <= min_chars or len(mapped) < 2:
            out.append(seg)
            continue
        cursor_pos = 0
        cursor_start = int(seg.start_time)
        cuts: list[tuple[int, int, int]] = []
        for (ti_a, _pos_a), (ti_b, pos_b) in zip(mapped, mapped[1:], strict=False):
            if pos_b <= cursor_pos or pos_b >= len(text):
                continue
            gap_ms = int(tokens[ti_b].start_time) - int(tokens[ti_a].end_time)
            if gap_ms < min_pause_ms:
                continue
            left_slice = text[cursor_pos:pos_b].strip()
            right_slice = text[pos_b:].strip()
            if (
                len(content_key(left_slice)) >= 4
                and len(content_key(right_slice)) >= 4
                and _CROSS_TOPIC_CLAUSE_END_RE.search(left_slice)
            ):
                cuts.append((pos_b, int(tokens[ti_a].end_time), int(tokens[ti_b].start_time)))
                cursor_pos = pos_b
        if not cuts:
            out.append(seg)
            continue
        last_pos = 0
        cur_start = cursor_start
        for pos, prev_end_ms, next_start_ms in cuts:
            left_txt = text[last_pos:pos].strip()
            end_ms = max(cur_start + 1, min(prev_end_ms, next_start_ms))
            out.append(new_cue(left_txt, cur_start, end_ms))
            last_pos = pos
            cur_start = max(end_ms, next_start_ms)
        tail_txt = text[last_pos:].strip()
        if tail_txt:
            out.append(new_cue(tail_txt, cur_start, max(cur_start + 1, int(seg.end_time))))
    return out


def join_split_email_domains(cues: list[ASRDataSeg]) -> list[ASRDataSeg]:
    """Join an explicit trailing local@ to a domain-only cue before translation."""
    joined: list[ASRDataSeg] = []
    for cue in cues:
        if joined:
            left = joined[-1]
            if (0 <= cue.start_time - left.end_time <= 1600 and cue.end_time - left.start_time <= 8000
                    and re.search(r"(?:^|[、。\s])[a-zA-Z0-9_+\-]+(?:\.[a-zA-Z0-9_+\-]+)*@$", left.text.rstrip())
                    and re.fullmatch(r"(?:[a-zA-Z0-9](?:[a-zA-Z0-9\-]*[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}[。！？!?,、.]?", cue.text.strip())):
                joined[-1] = ASRDataSeg(left.text.rstrip() + cue.text.lstrip(), left.start_time, cue.end_time)
                continue
        joined.append(cue)
    return joined
