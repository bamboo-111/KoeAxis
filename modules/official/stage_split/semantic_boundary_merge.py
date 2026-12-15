"""Constrained LLM semantic boundary merge for split cues."""
from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import json_repair

from modules.official.common.speaker_assign import OTHERS_SPEAKER
from modules.official.provider_text_llm.exceptions import LLMAuthError
from modules.official.provider_text_llm.gemini_native import SmoothPacer
from modules.official.provider_text_llm.llm_client import call_llm
from modules.official.stage_split.bridge_guards import SPLIT_PROTECTED_SHORT_RESPONSE_NORMALIZED
from modules.official.stage_split.splitter_boundaries import STRONG_SENTENCE_END
from modules.official.stage_split.splitter_readability import (
    _READABILITY_LEADING_FRAGMENTS,
    _READABILITY_PREFIXES,
    _READABILITY_SUFFIXES,
    _READABILITY_TRAILING_FRAGMENTS,
    is_dialogue_standalone_response,
    normalize_filler_text,
)

MERGE_BATCH_RETRIES = 2

SPLIT_MERGE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "groups": {
            "type": "ARRAY",
            "items": {"type": "ARRAY", "items": {"type": "INTEGER"}},
        }
    },
    "required": ["groups"],
}

LOGGER = logging.getLogger(__name__)

SYSTEM_PROMPT = """Select merge boundaries for adjacent subtitle cues.
Return JSON only in this shape: {"groups":[[1,2],[3],[4,5]]}.
Every input id must appear exactly once, in order, with no duplicates or omissions.
Only merge adjacent ids when they form one incomplete phrase or a word was split across cues.
Keep complete sentences, speaker changes, short replies, questions, and reactions separate.
Never return, correct, translate, or rewrite subtitle text.
"""
SPEAKER_NOTE = (
    'Cues carry "speaker" from voice identification ("?" = not sure). '
    "Never merge cues of different speakers; a known speaker is reliable, but still keep replies separate.\n"
)


def merge_adjacent_boundaries(
    segments: list[Any],
    *,
    model: str,
    base_url: str,
    api_key: str,
    workers: int,
    max_chars: int,
    disable_thinking: bool,
    llm_extra_body: dict[str, Any] | None,
    timeout: float,
    batch_size: int = 50,
    speaker_min_margin: float = 0.1,
    max_gap_ms: int = 1000,
    slot_pool: Any = None,
) -> list[Any]:
    if not segments:
        return []
    batches = [segments[index : index + batch_size] for index in range(0, len(segments), batch_size)]
    grouped: dict[int, list[list[int]]] = {}
    pacer = SmoothPacer(0.15) if len(batches) > 1 else None
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(
                _request_groups_or_keep,
                batch,
                model=model,
                base_url=base_url,
                api_key=api_key,
                max_chars=max_chars,
                disable_thinking=disable_thinking,
                llm_extra_body=llm_extra_body,
                timeout=timeout,
                speaker_min_margin=speaker_min_margin,
                slot_pool=slot_pool,
                pacer=pacer,
            ): index
            for index, batch in enumerate(batches)
        }
        for future in as_completed(futures):
            grouped[futures[future]] = future.result()

    result: list[Any] = []
    for index, batch in enumerate(batches):
        result.extend(
            _merge_batch(
                batch,
                grouped[index],
                max_chars=max_chars,
                speaker_min_margin=speaker_min_margin,
                max_gap_ms=max_gap_ms,
            )
        )
    source_text = "".join(str(segment.text) for segment in segments)
    output_text = "".join(str(segment.text) for segment in result)
    if output_text != source_text:
        raise RuntimeError("Semantic boundary merge content guard failed")
    LOGGER.info(
        "Constrained semantic boundary merge completed: %d -> %d cues; exact content preserved",
        len(segments),
        len(result),
    )
    return result


def _request_groups_or_keep(batch: list[Any], *, retries: int = MERGE_BATCH_RETRIES, **kwargs: Any) -> list[list[int]]:
    for attempt in range(retries + 1):
        try:
            return _request_groups(batch, **kwargs)
        except LLMAuthError:
            raise
        except Exception as exc:
            LOGGER.warning(
                "Semantic boundary merge batch of %d cues failed (attempt %d/%d): %s",
                len(batch),
                attempt + 1,
                retries + 1,
                exc,
            )
            if attempt < retries:
                time.sleep(2**attempt)
    LOGGER.warning("Semantic boundary merge kept %d cues unmerged after %d attempts", len(batch), retries + 1)
    return [[index] for index in range(1, len(batch) + 1)]


def _request_groups(
    batch: list[Any],
    *,
    model: str,
    base_url: str,
    api_key: str,
    max_chars: int,
    disable_thinking: bool,
    llm_extra_body: dict[str, Any] | None,
    timeout: float,
    speaker_min_margin: float = 0.1,
    slot_pool: Any = None,
    pacer: SmoothPacer | None = None,
) -> list[list[int]]:
    payload = [
        {
            "id": index,
            "start_ms": int(segment.start_time),
            "end_ms": int(segment.end_time),
            "text": str(segment.text),
        }
        for index, segment in enumerate(batch, 1)
    ]
    with_speakers = any(getattr(segment, "speaker", None) is not None for segment in batch)
    if with_speakers:
        for item, segment in zip(payload, batch, strict=True):
            item["speaker"] = _confident_speaker(segment, speaker_min_margin) or "?"
    prompt = f"Prefer merged text no longer than {max_chars} characters.\n"
    if with_speakers:
        prompt += SPEAKER_NOTE
    prompt += json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if pacer is not None:
        pacer.wait_turn()
    active_base, active_key = slot_pool.acquire_slot() if slot_pool is not None else (base_url, api_key)
    response = call_llm(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=model,
        temperature=0.0,
        base_url=active_base,
        api_key=active_key,
        disable_thinking=disable_thinking,
        require_json=True,
        llm_extra_body=llm_extra_body,
        timeout=timeout,
        response_schema=SPLIT_MERGE_RESPONSE_SCHEMA,
    )
    content = response.choices[0].message.content or ""
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = json_repair.loads(content)
    groups = parsed.get("groups") if isinstance(parsed, dict) else None
    if not isinstance(groups, list) or not all(isinstance(group, list) and group for group in groups):
        raise RuntimeError("Semantic boundary merge returned invalid groups")
    normalized = [[int(value) for value in group] for group in groups]
    expected = list(range(1, len(batch) + 1))
    flattened = [value for group in normalized for value in group]
    if flattened != expected:
        raise RuntimeError("Semantic boundary merge coverage guard failed")
    if any(group != list(range(group[0], group[-1] + 1)) for group in normalized):
        raise RuntimeError("Semantic boundary merge returned non-adjacent ids")
    return normalized


def _merge_batch(
    batch: list[Any],
    groups: list[list[int]],
    *,
    max_chars: int,
    speaker_min_margin: float = 0.1,
    max_gap_ms: int = 1000,
) -> list[Any]:
    result: list[Any] = []
    for group in groups:
        selected = [batch[index - 1] for index in group]
        if len(selected) == 1 or _merge_allowed(
            selected,
            max_chars=max_chars,
            speaker_min_margin=speaker_min_margin,
            max_gap_ms=max_gap_ms,
        ):
            result.append(_merged_segment(selected))
            continue
        run: list[Any] = [selected[0]]
        for segment in selected[1:]:
            if _merge_allowed(
                [*run, segment],
                max_chars=max_chars,
                speaker_min_margin=speaker_min_margin,
                max_gap_ms=max_gap_ms,
            ):
                run.append(segment)
                continue
            result.append(_merged_segment(run))
            run = [segment]
        result.append(_merged_segment(run))
    return result


def _confident_speaker(segment: Any, min_margin: float) -> str:
    speaker = getattr(segment, "speaker", None)
    if not speaker or float(getattr(segment, "speaker_margin", 0.0)) < min_margin:
        return ""
    return str(speaker)


def _merge_allowed(
    selected: list[Any],
    *,
    max_chars: int,
    speaker_min_margin: float = 0.1,
    max_gap_ms: int = 1000,
) -> bool:
    text = "".join(str(segment.text) for segment in selected)
    duration = int(selected[-1].end_time) - int(selected[0].start_time)
    gaps = [
        int(selected[index + 1].start_time) - int(selected[index].end_time)
        for index in range(len(selected) - 1)
    ]
    crosses_sentence = any(STRONG_SENTENCE_END.search(str(segment.text)) for segment in selected[:-1])
    contains_response = any(is_dialogue_standalone_response(str(segment.text)) for segment in selected)
    speakers = {_confident_speaker(segment, speaker_min_margin) for segment in selected} - {""}
    return not (
        len(text) > max_chars or duration > 10000 or any(gap > max_gap_ms for gap in gaps)
        or crosses_sentence or contains_response or len(speakers) > 1
    )


SPEAKER_REFINE_MARGIN_THRESHOLD = 0.025
SPEAKER_REFINE_ACCEPT_CONFIDENCE = 0.85
SPEAKER_REFINE_MAX_WINDOW = 45
SPEAKER_REFINE_CONTEXT_PADDING = 4

SPEAKER_REFINE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "decisions": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "INTEGER"},
                    "speaker": {"type": "STRING"},
                    "confidence": {"type": "NUMBER"},
                },
                "required": ["id", "speaker", "confidence"],
            },
        }
    },
    "required": ["decisions"],
}

SPEAKER_REFINE_SYSTEM_PROMPT = """你正在对日语广播对话台词进行低置信度说话人消歧。
你会收到一段连续对话，大多数句子已有高置信度说话人（"speaker" 字段）；标记为 "?" 且附带 "candidates"（仅 2 个声纹极接近的候选人）的句子是声纹平局句（"acoustic_top1" 为声纹微弱领先的第一名）。
请只对附带 "candidates" 的句子，结合前后高置信度锚点的对话逻辑判断实际说话人：
1. 必须在对应句子的 "candidates" 列表中二选一。
2. 仅当上下文对话关系明确指向某人时（如一问一答、接续同一长句、自报姓名/回应点名、明确承接上一句主语），才给出 confidence >= 0.85；若是独立短叹词或无把握，confidence 给 < 0.70（此时下游会保留声纹结果）。
3. 只输出 JSON：{"decisions":[{"id":行号,"speaker":"候选人名","confidence":0.0到1.0}]}。
"""


def _merged_segment(selected: list[Any]) -> Any:
    if len(selected) == 1:
        return selected[0]
    first = selected[0]
    merged = type(first)(
        text="".join(str(segment.text) for segment in selected),
        translated_text="".join(str(segment.translated_text) for segment in selected),
        start_time=int(first.start_time),
        end_time=int(selected[-1].end_time),
    )
    labelled = [segment for segment in selected if getattr(segment, "speaker", None) is not None]
    if labelled:
        best = max(labelled, key=lambda segment: float(getattr(segment, "speaker_margin", 0.0)))
        merged.speaker = best.speaker
        merged.speaker_margin = float(getattr(best, "speaker_margin", 0.0))
    return merged


def refine_low_margin_speakers(
    segments: list[Any],
    labels: list[Any],
    top2_by_index: list[list[str]],
    *,
    model: str,
    base_url: str,
    api_key: str,
    workers: int,
    disable_thinking: bool,
    llm_extra_body: dict[str, Any] | None,
    timeout: float,
    margin_threshold: float = SPEAKER_REFINE_MARGIN_THRESHOLD,
    accept_confidence: float = SPEAKER_REFINE_ACCEPT_CONFIDENCE,
    anchor_margin: float = 0.10,
    slot_pool: Any = None,
) -> dict[int, tuple[str, float]]:
    """Disambiguate true voiceprint tie cues (margin < threshold) using dialogue context."""
    if not segments or len(segments) != len(labels) or len(segments) != len(top2_by_index):
        return {}
    targets: list[int] = []
    for idx, (seg, lbl) in enumerate(zip(segments, labels, strict=True)):
        speaker = str(getattr(lbl, "speaker", "") or "")
        margin = float(getattr(lbl, "margin", 0.0) or 0.0)
        if (
            speaker != OTHERS_SPEAKER
            and 0.0 <= margin < margin_threshold
            and len(top2_by_index[idx]) >= 2
            and str(getattr(seg, "text", "") or "").strip()
        ):
            targets.append(idx)
    if not targets:
        return {}

    windows: list[tuple[int, int, set[int]]] = []
    cluster: list[int] = [targets[0]]
    for t in targets[1:]:
        left = max(0, cluster[0] - SPEAKER_REFINE_CONTEXT_PADDING)
        right = min(len(segments), t + 1 + SPEAKER_REFINE_CONTEXT_PADDING)
        if t - cluster[-1] <= 10 and (right - left) <= SPEAKER_REFINE_MAX_WINDOW:
            cluster.append(t)
        else:
            win_start = max(0, cluster[0] - SPEAKER_REFINE_CONTEXT_PADDING)
            win_end = min(len(segments), cluster[-1] + 1 + SPEAKER_REFINE_CONTEXT_PADDING)
            windows.append((win_start, win_end, set(cluster)))
            cluster = [t]
    win_start = max(0, cluster[0] - SPEAKER_REFINE_CONTEXT_PADDING)
    win_end = min(len(segments), cluster[-1] + 1 + SPEAKER_REFINE_CONTEXT_PADDING)
    windows.append((win_start, win_end, set(cluster)))

    decisions: dict[int, tuple[str, float]] = {}
    pacer = SmoothPacer(0.15) if len(windows) > 1 else None
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(
                _request_speaker_window_or_empty,
                segments,
                labels,
                top2_by_index,
                win_start,
                win_end,
                target_set,
                model=model,
                base_url=base_url,
                api_key=api_key,
                disable_thinking=disable_thinking,
                llm_extra_body=llm_extra_body,
                timeout=timeout,
                accept_confidence=accept_confidence,
                anchor_margin=anchor_margin,
                slot_pool=slot_pool,
                pacer=pacer,
            ): win_start
            for win_start, win_end, target_set in windows
        }
        for future in as_completed(futures):
            decisions.update(future.result())
    return decisions


def _request_speaker_window_or_empty(
    segments: list[Any],
    labels: list[Any],
    top2_by_index: list[list[str]],
    win_start: int,
    win_end: int,
    target_set: set[int],
    *,
    retries: int = 1,
    **kwargs: Any,
) -> dict[int, tuple[str, float]]:
    for attempt in range(retries + 1):
        try:
            return _request_speaker_window(
                segments,
                labels,
                top2_by_index,
                win_start,
                win_end,
                target_set,
                **kwargs,
            )
        except LLMAuthError:
            raise
        except Exception as exc:
            LOGGER.warning(
                "Speaker tie refinement window [%d:%d] failed (attempt %d/%d): %s",
                win_start,
                win_end,
                attempt + 1,
                retries + 1,
                exc,
            )
            if attempt < retries:
                time.sleep(2**attempt)
    return {}


def _request_speaker_window(
    segments: list[Any],
    labels: list[Any],
    top2_by_index: list[list[str]],
    win_start: int,
    win_end: int,
    target_set: set[int],
    *,
    model: str,
    base_url: str,
    api_key: str,
    disable_thinking: bool,
    llm_extra_body: dict[str, Any] | None,
    timeout: float,
    accept_confidence: float,
    anchor_margin: float,
    slot_pool: Any = None,
    pacer: SmoothPacer | None = None,
) -> dict[int, tuple[str, float]]:
    payload: list[dict[str, Any]] = []
    for idx in range(win_start, win_end):
        lbl = labels[idx]
        spk = str(getattr(lbl, "speaker", "") or "")
        margin = float(getattr(lbl, "margin", 0.0) or 0.0)
        entry: dict[str, Any] = {
            "id": idx + 1,
            "start_ms": int(segments[idx].start_time),
            "end_ms": int(segments[idx].end_time),
            "text": str(segments[idx].text),
            "speaker": spk if (spk == OTHERS_SPEAKER or margin >= anchor_margin) else "?",
        }
        if idx in target_set:
            entry["candidates"] = list(top2_by_index[idx][:2])
            entry["acoustic_top1"] = spk
            entry["margin"] = round(margin, 4)
        payload.append(entry)

    if pacer is not None:
        pacer.wait_turn()
    active_base, active_key = slot_pool.acquire_slot() if slot_pool is not None else (base_url, api_key)
    response = call_llm(
        [
            {"role": "system", "content": SPEAKER_REFINE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
        ],
        model=model,
        temperature=0.0,
        base_url=active_base,
        api_key=active_key,
        disable_thinking=disable_thinking,
        require_json=True,
        llm_extra_body=llm_extra_body,
        timeout=timeout,
        response_schema=SPEAKER_REFINE_RESPONSE_SCHEMA,
    )
    content = response.choices[0].message.content or ""
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = json_repair.loads(content)
    raw_decisions = parsed.get("decisions") if isinstance(parsed, dict) else None
    if not isinstance(raw_decisions, list):
        raise RuntimeError("Speaker refinement returned invalid decisions payload")

    out: dict[int, tuple[str, float]] = {}
    for item in raw_decisions:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("id", -1)) - 1
            conf = float(item.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if idx not in target_set or conf < accept_confidence:
            continue
        chosen = str(item.get("speaker") or "").strip()
        cand = top2_by_index[idx][:2]
        cur_spk = str(getattr(labels[idx], "speaker", "") or "")
        if chosen in cand and chosen != cur_spk:
            out[idx] = (chosen, round(min(max(conf, 0.0), 1.0), 3))
    return out


_SHORT_NORM_STRIP_RE = re.compile(r"[\s、。．，,.!?！？「」『』（）()\-・…〜~～]+")
_TRAILING_SPACE_OR_OPEN_QUOTE_RE = re.compile(r"(?:\s|[、。「『（(])$")
_LEADING_SPACE_OR_CLOSE_PUNCT_RE = re.compile(r"^(?:\s|[、。！？!?」』）)])")


def _norm_short_len(text: str) -> int:
    return len(_SHORT_NORM_STRIP_RE.sub("", str(text or "")))


def _join_same_speaker_segments(left: Any, right: Any) -> Any:
    lt = str(getattr(left, "text", "") or "")
    rt = str(getattr(right, "text", "") or "")
    if lt and rt and not _TRAILING_SPACE_OR_OPEN_QUOTE_RE.search(lt) and not _LEADING_SPACE_OR_CLOSE_PUNCT_RE.search(rt):
        joined_text = f"{lt} {rt}"
    else:
        joined_text = f"{lt}{rt}"

    l_zh = str(getattr(left, "translated_text", "") or "")
    r_zh = str(getattr(right, "translated_text", "") or "")
    if l_zh and r_zh and not l_zh[-1].isspace() and not r_zh[0].isspace():
        joined_zh = f"{l_zh} {r_zh}"
    else:
        joined_zh = f"{l_zh}{r_zh}"

    merged = type(left)(
        text=joined_text,
        translated_text=joined_zh,
        start_time=int(left.start_time),
        end_time=int(right.end_time),
    )
    labelled = [seg for seg in (left, right) if getattr(seg, "speaker", None) is not None]
    if labelled:
        best = max(labelled, key=lambda seg: float(getattr(seg, "speaker_margin", 0.0)))
        merged.speaker = best.speaker
        merged.speaker_margin = float(getattr(best, "speaker_margin", 0.0))
    return merged


def _can_join_short_pair(
    left: Any,
    right: Any,
    *,
    min_margin: float,
    max_gap_ms: int,
    max_merged_chars: int,
    max_merged_dur_ms: int,
) -> bool:
    l_spk = _confident_speaker(left, min_margin)
    r_spk = _confident_speaker(right, min_margin)
    if not l_spk or l_spk != r_spk or l_spk == OTHERS_SPEAKER:
        return False
    l_norm = normalize_filler_text(str(getattr(left, "text", "") or ""))
    r_norm = normalize_filler_text(str(getattr(right, "text", "") or ""))
    if l_norm in SPLIT_PROTECTED_SHORT_RESPONSE_NORMALIZED or r_norm in SPLIT_PROTECTED_SHORT_RESPONSE_NORMALIZED:
        return False
    gap = int(right.start_time) - int(left.end_time)
    if gap < 0 or gap > max_gap_ms:
        return False
    dur = int(right.end_time) - int(left.start_time)
    if dur > max_merged_dur_ms:
        return False
    if _norm_short_len(str(getattr(left, "text", "") or "")) + _norm_short_len(str(getattr(right, "text", "") or "")) > max_merged_chars:
        return False
    l_txt = str(getattr(left, "text", "") or "").rstrip()
    if l_txt.endswith(("?", "？")) and is_dialogue_standalone_response(r_norm):
        return False
    return True


def consolidate_same_speaker_short_cues(
    segments: list[Any],
    *,
    min_margin: float = 0.08,
    short_dur_ms: int = 750,
    max_short_chars: int = 10,
    max_gap_ms: int = 240,
    max_merged_chars: int = 28,
    max_merged_dur_ms: int = 5500,
) -> tuple[list[Any], int]:
    """Conservatively merge <750ms flash fragments into an adjacent same-speaker cue."""
    if len(segments) < 2:
        return list(segments), 0

    current = list(segments)
    total_merges = 0
    while True:
        merged_idx = -1
        partner_side = ""
        for idx, seg in enumerate(current):
            dur = int(seg.end_time) - int(seg.start_time)
            if dur >= short_dur_ms or _norm_short_len(str(getattr(seg, "text", "") or "")) > max_short_chars:
                continue
            spk = _confident_speaker(seg, min_margin)
            if not spk or spk == OTHERS_SPEAKER:
                continue
            seg_norm = normalize_filler_text(str(getattr(seg, "text", "") or ""))
            if seg_norm in SPLIT_PROTECTED_SHORT_RESPONSE_NORMALIZED:
                continue

            can_prev = idx > 0 and _can_join_short_pair(
                current[idx - 1],
                seg,
                min_margin=min_margin,
                max_gap_ms=max_gap_ms,
                max_merged_chars=max_merged_chars,
                max_merged_dur_ms=max_merged_dur_ms,
            )
            can_next = idx + 1 < len(current) and _can_join_short_pair(
                seg,
                current[idx + 1],
                min_margin=min_margin,
                max_gap_ms=max_gap_ms,
                max_merged_chars=max_merged_chars,
                max_merged_dur_ms=max_merged_dur_ms,
            )
            if not can_prev and not can_next:
                continue
            if can_prev and can_next:
                prev_gap = int(seg.start_time) - int(current[idx - 1].end_time)
                next_gap = int(current[idx + 1].start_time) - int(seg.end_time)
                seg_txt = str(getattr(seg, "text", "") or "").rstrip()
                prev_txt = str(getattr(current[idx - 1], "text", "") or "").rstrip()
                prev_norm = normalize_filler_text(prev_txt)
                is_te_sou = (
                    len(prev_norm) >= 2
                    and prev_norm.endswith(("て", "で", "って", "んで"))
                    and seg_norm in {"そう", "そうです", "そうだ", "そうね", "そうだよ", "そうな", "そうなの"}
                )
                is_lead = (
                    not is_te_sou
                    and (
                        seg_norm in _READABILITY_PREFIXES
                        or seg_norm.startswith(_READABILITY_LEADING_FRAGMENTS)
                        or seg_norm in {"そう", "ちょっと", "あの", "うーん", "いや"}
                    )
                )
                is_trail = (
                    is_te_sou
                    or seg_norm in _READABILITY_SUFFIXES
                    or seg_norm.endswith(_READABILITY_TRAILING_FRAGMENTS)
                    or bool(STRONG_SENTENCE_END.search(seg_txt))
                )
                if is_lead and not is_trail:
                    partner_side = "next"
                elif is_trail and not is_lead:
                    partner_side = "prev"
                elif STRONG_SENTENCE_END.search(prev_txt) and not STRONG_SENTENCE_END.search(seg_txt):
                    partner_side = "next"
                elif next_gap < prev_gap:
                    partner_side = "next"
                else:
                    partner_side = "prev"
            else:
                partner_side = "prev" if can_prev else "next"
            merged_idx = idx
            break

        if merged_idx < 0:
            break
        if partner_side == "prev":
            combined = _join_same_speaker_segments(current[merged_idx - 1], current[merged_idx])
            current = [*current[: merged_idx - 1], combined, *current[merged_idx + 1 :]]
        else:
            combined = _join_same_speaker_segments(current[merged_idx], current[merged_idx + 1])
            current = [*current[:merged_idx], combined, *current[merged_idx + 2 :]]
        total_merges += 1
    return current, total_merges


_HANGING_SOU_SUFFIXES = frozenset({"そう", "そうです", "そうだ", "そうね", "そうだよ", "そうな", "そうなの"})
_HANGING_MODIFIER_HEADS = ("そういう", "こういう", "ああいう", "どういう", "その", "この", "あの")
_BOUND_NOMINALIZER_HEADS = ("のを", "のが", "のは", "のに")
_NON_HANGING_NO_ENDINGS = ("なの", "だの", "たの", "のの")
_SOU_MISTRANS_ZH = frozenset({"对", "是的", "是", "对啊", "嗯", "对呀"})


def _join_hanging_segments(left: Any, right: Any) -> Any:
    joined = _join_same_speaker_segments(left, right)
    l_norm = normalize_filler_text(str(getattr(left, "text", "") or ""))
    r_norm = normalize_filler_text(str(getattr(right, "text", "") or ""))
    l_zh = str(getattr(left, "translated_text", "") or "").strip()
    r_zh = str(getattr(right, "translated_text", "") or "").strip(" 。！!?？")
    if (
        len(l_norm) >= 2
        and l_norm.endswith(("て", "で", "って", "んで"))
        and r_norm in _HANGING_SOU_SUFFIXES
        and l_zh
        and r_zh in _SOU_MISTRANS_ZH
    ):
        joined.translated_text = l_zh
    return joined


def _can_join_hanging_pair(
    left: Any,
    right: Any,
    *,
    min_margin: float,
    max_gap_ms: int,
    max_merged_chars: int,
    max_merged_dur_ms: int,
) -> bool:
    l_txt = str(getattr(left, "text", "") or "").rstrip()
    r_txt = str(getattr(right, "text", "") or "").rstrip()
    if not l_txt or not r_txt or STRONG_SENTENCE_END.search(l_txt):
        return False
    gap = int(right.start_time) - int(left.end_time)
    if gap < 0:
        return False
    l_norm = normalize_filler_text(l_txt)
    r_norm = normalize_filler_text(r_txt)
    if not l_norm or not r_norm:
        return False
    if l_norm in SPLIT_PROTECTED_SHORT_RESPONSE_NORMALIZED or r_norm in SPLIT_PROTECTED_SHORT_RESPONSE_NORMALIZED:
        return False
    if _norm_short_len(l_txt) + _norm_short_len(r_txt) > max_merged_chars:
        return False
    dur = int(right.end_time) - int(left.start_time)
    if dur > max_merged_dur_ms:
        return False

    l_spk = _confident_speaker(left, min_margin)
    r_spk = _confident_speaker(right, min_margin)
    raw_l = str(getattr(left, "speaker", "") or "")
    raw_r = str(getattr(right, "speaker", "") or "")
    r_dur = int(right.end_time) - int(right.start_time)

    # Rule 1: continuative verb/adj + `そう` conjecture suffix (`なって + そう`).
    if (
        gap <= 240
        and len(l_norm) >= 2
        and l_norm.endswith(("て", "で", "って", "んで"))
        and r_norm in _HANGING_SOU_SUFFIXES
    ):
        confidently_different = bool(l_spk and r_spk and l_spk != r_spk)
        if not confidently_different and r_dur <= 650 and (not raw_l or not raw_r or raw_l == raw_r):
            return True
        return False

    if gap > max_gap_ms:
        return False
    if is_dialogue_standalone_response(r_norm):
        return False
    same_confident = bool(l_spk and l_spk == r_spk and l_spk != OTHERS_SPEAKER)
    attached_tail = bool(
        r_norm.startswith(_BOUND_NOMINALIZER_HEADS)
        and l_spk
        and l_spk != OTHERS_SPEAKER
        and (same_confident or not r_spk or raw_r == l_spk)
    )
    weak_same_raw_short = bool(
        (l_spk or r_spk)
        and raw_l
        and raw_l == raw_r
        and raw_l != OTHERS_SPEAKER
        and len(l_norm) <= 6
        and l_norm.endswith("の")
        and not l_norm.endswith(_NON_HANGING_NO_ENDINGS)
        and r_dur <= 1100
    )
    if not (same_confident or attached_tail or weak_same_raw_short):
        return False

    # Rule 2a: short hanging modifier (`行きの`, `車の`, `そういう`, ...)
    if (
        (len(l_norm) <= 6 and l_norm.endswith("の") and not l_norm.endswith(_NON_HANGING_NO_ENDINGS))
        or l_norm.endswith(_HANGING_MODIFIER_HEADS)
    ):
        return True
    # Rule 2b: bound nominalizer continuation (`のを`, `のが`, `のは`, `のに`)
    if r_norm.startswith(_BOUND_NOMINALIZER_HEADS):
        return True
    return False


def consolidate_same_speaker_hanging_phrases(
    segments: list[Any],
    *,
    min_margin: float = 0.08,
    max_gap_ms: int = 1800,
    max_merged_chars: int = 32,
    max_merged_dur_ms: int = 7500,
) -> tuple[list[Any], int]:
    """Merge syntactically incomplete same-speaker hanging modifiers/suffixes across short pauses."""
    if len(segments) < 2:
        return list(segments), 0
    current = list(segments)
    total_merges = 0
    while True:
        merged = False
        for idx in range(len(current) - 1):
            if _can_join_hanging_pair(
                current[idx],
                current[idx + 1],
                min_margin=min_margin,
                max_gap_ms=max_gap_ms,
                max_merged_chars=max_merged_chars,
                max_merged_dur_ms=max_merged_dur_ms,
            ):
                combined = _join_hanging_segments(current[idx], current[idx + 1])
                current = [*current[:idx], combined, *current[idx + 2 :]]
                total_merges += 1
                merged = True
                break
        if not merged:
            break
    return current, total_merges
