"""MiMo multimodal request builders and retry helpers (zero qwen_asr imports)."""
from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from modules.official.common.performance import (
    record_network_request,
    usage_cached_tokens,
    usage_tokens,
)

_PROMPT_SEGMENT_KEYS = ("segment_id", "global_start_time", "global_end_time", "language", "text")


def prompt_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def prompt_segment(segment: dict[str, Any]) -> dict[str, Any]:
    slim = {key: segment[key] for key in _PROMPT_SEGMENT_KEYS if key in segment}
    return slim or segment


def _prompt_nearby_entries(nearby_entries: dict[str, Any], target_entries: dict[str, Any]) -> dict[str, Any]:
    """Build compact prompt entries so degenerate metadata cannot bloat audio_review context."""
    merged = dict(nearby_entries)
    for subtitle_id, entry in target_entries.items():
        merged.setdefault(subtitle_id, entry)
    target_ids = set(target_entries)
    compact: dict[str, Any] = {}
    for subtitle_id, entry in merged.items():
        if not isinstance(entry, dict):
            compact[subtitle_id] = entry
            continue
        slim: dict[str, Any] = {
            key: entry[key]
            for key in ("start_time", "end_time", "original_subtitle", "translated_subtitle", "speaker")
            if key in entry
        }
        if subtitle_id in target_ids:
            for key in ("asr_suspect", "needs_audio_review", "suspect_confidence"):
                if key in entry:
                    slim[key] = entry[key]
            raw_types = entry.get("suspect_types")
            if isinstance(raw_types, list):
                slim["suspect_types"] = [
                    str(item).strip()[:40]
                    for item in raw_types[:5]
                    if str(item).strip()
                ]
            reason = str(entry.get("suspect_reason", "") or "").strip()
            if reason:
                slim["suspect_reason"] = reason[:160]
            alt_text = str(entry.get("asr_alt_text", "") or "").strip()
            if alt_text:
                slim["asr_alt_text"] = alt_text[:160]
        compact[subtitle_id] = slim
    return compact


def maybe_disable_thinking_text(text: str, config: Any) -> str:
    del config
    return text


def chat_completion_create(
    *,
    client: Any,
    config: Any,
    messages: list[dict[str, Any]],
) -> Any:
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    if config.extra_body is not None:
        kwargs["extra_body"] = config.extra_body
    started = time.perf_counter()
    attempts = 1
    extra_body_sent = "extra_body" in kwargs
    no_think_sent = _messages_contain_no_think(messages)
    try:
        response = client.chat.completions.create(**kwargs)
    except Exception as first_error:
        if "extra_body" not in kwargs:
            _record_mimo_request(
                config=config,
                duration_s=time.perf_counter() - started,
                success=False,
                attempts=attempts,
                usage=None,
                no_think_sent=no_think_sent,
                extra_body_sent=extra_body_sent,
                error=first_error,
            )
            raise
        kwargs.pop("extra_body", None)
        attempts += 1
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as fallback_error:
            _record_mimo_request(
                config=config,
                duration_s=time.perf_counter() - started,
                success=False,
                attempts=attempts,
                usage=None,
                no_think_sent=no_think_sent,
                extra_body_sent=extra_body_sent,
                error=fallback_error,
            )
            raise
    _record_mimo_request(
        config=config,
        duration_s=time.perf_counter() - started,
        success=True,
        attempts=attempts,
        usage=getattr(response, "usage", None),
        no_think_sent=no_think_sent,
        extra_body_sent=extra_body_sent,
        error=None,
    )
    return response


def _record_mimo_request(
    *,
    config: Any,
    duration_s: float,
    success: bool,
    attempts: int,
    usage: Any,
    no_think_sent: bool,
    extra_body_sent: bool,
    error: Exception | None,
) -> None:
    input_tokens, output_tokens, reasoning_tokens = usage_tokens(usage)
    message = str(error).lower() if error is not None else ""
    provider = "gemini-native"
    record_network_request(
        provider=provider,
        model=str(config.model),
        duration_s=duration_s,
        success=success,
        attempts=attempts,
        timeout="timeout" in message or "timed out" in message or "超时" in str(error or ""),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        thinking_disabled=bool(getattr(config, "disable_thinking", False)),
        no_think_sent=no_think_sent,
        extra_body_sent=extra_body_sent,
        error_type=type(error).__name__ if error is not None else None,
        cached_tokens=usage_cached_tokens(usage),
    )


def _messages_contain_no_think(messages: list[dict[str, Any]]) -> bool:
    def contains(value: Any) -> bool:
        if isinstance(value, str):
            return "/no_think" in value
        if isinstance(value, dict):
            return any(contains(item) for item in value.values())
        if isinstance(value, list):
            return any(contains(item) for item in value)
        return False

    return contains(messages)


def compact_schema_prompt(config: Any) -> str:
    if not config.compact_output:
        return (
            "Schema: {id, error_type, original, translation, suggested_original, suggested_translation, "
            "asr_suspect, needs_audio_review, reason, confidence}.\n"
            "Field rules: error_type must be one of translation_error, term_error, asr_suspect, needs_context, style_only; "
            "asr_suspect and needs_audio_review must be booleans; confidence must be 0.0 to 1.0.\n"
        )
    return (
        "Use compact JSON keys to save tokens: "
        "{i:id,t:error_type,o:original,tr:translation,so:suggested_original,s:suggested_translation,"
        "a:asr_suspect,n:needs_audio_review,r:reason,c:confidence}.\n"
        "Return booleans for a and n. Use t values: translation_error, term_error, asr_suspect, needs_context, style_only. "
        "Keep r short, max 18 Chinese characters or 12 English words.\n"
    )


def call_mimo_text_stage1(
    *,
    client: Any,
    config: Any,
    segment: dict[str, Any],
    subtitle_entries: dict[str, Any],
    glossary_entries: list[dict[str, str]],
) -> tuple[str, Any]:
    prompt = (
        "You are stage 1 of a two-stage subtitle QA pipeline.\n"
        "You do NOT have audio.\n"
        "Inputs: Japanese ASR subtitle text, Chinese translation, subtitle timing and neighboring context, and glossary.\n"
        "Task 1: correct Chinese translation errors that are strongly supported by the provided text and context.\n"
        "Treat any Japanese Hiragana or Katakana left in the Chinese translation as a translation error, including "
        "song titles, listener handles, organizations, and proper nouns. Replace it with a natural Simplified Chinese "
        "translation or Latin transliteration. suggested_translation must not contain Japanese kana.\n"
        "Task 2: flag Japanese ASR text as suspicious only when there is concrete textual evidence: "
        "the Japanese is grammatically broken or semantically impossible; the Chinese translation cannot reasonably "
        "follow from the Japanese text; a proper noun, number, date, venue, player name, work title, or technical term "
        "looks likely misrecognized; or neighboring subtitles strongly imply a different phrase.\n"
        "Do not guess a corrected Japanese phrase unless context strongly supports it.\n"
        "If audio is required to decide, set needs_audio_review to true and leave suggested_translation empty unless "
        "the Chinese fix is already safe.\n"
        "Return ONLY a valid JSON array. Include an object if either translation correction is needed OR audio review is needed.\n"
        "Do not include markdown or prose.\n"
        f"{compact_schema_prompt(config)}"
        f"Glossary JSON: {prompt_json(glossary_entries)}\n"
        f"Segment JSON: {prompt_json(prompt_segment(segment))}\n"
        f"Subtitle entries JSON: {prompt_json(subtitle_entries)}"
    )
    response = chat_completion_create(
        client=client,
        config=config,
        messages=[{"role": "user", "content": maybe_disable_thinking_text(prompt, config)}],
    )
    return response.choices[0].message.content or "", response.usage


def call_mimo_nearby_audio(
    *,
    client: Any,
    config: Any,
    segment: dict[str, Any],
    target_ids: list[str],
    target_entries: dict[str, Any],
    nearby_entries: dict[str, Any],
    glossary_entries: list[dict[str, str]],
    clip_path: Path,
    clip_meta: dict[str, float],
    allow_neighbor_asr_fixes: bool = False,
) -> tuple[str, Any]:
    audio_data = base64.b64encode(clip_path.read_bytes()).decode("ascii")
    speaker_guidance = (
        "Entries may include a voice-identified 'speaker' field; use it to track who is speaking, reacting, "
        "or being addressed, and never prepend speaker names to suggested_original or suggested_translation.\n"
    )
    if allow_neighbor_asr_fixes:
        neighbor_rule = (
            "4. Also listen to the remaining subtitles in Nearby entries JSON within this clip. "
            "For non-target IDs, ONLY report an item if you clearly hear an unambiguous Japanese ASR mishearing "
            "or substantive dropped phrase inside this clip (require asr_suspect=true, needs_audio_review=false, "
            "confidence>=0.95, and provide both suggested_original and a matching suggested_translation). "
            "Never modify non-target IDs for phrasing style, filler particles, or translation-only polish.\n"
        )
        return_scope = (
            "Return ONLY a valid JSON array. Include only target IDs that need correction or remain unresolved, "
            "plus any non-target nearby IDs with clear >=0.95 Japanese ASR errors. "
        )
    else:
        neighbor_rule = "4. Use nearby subtitle text only as context. Do not rewrite non-target IDs.\n"
        return_scope = "Return ONLY a valid JSON array. Include only target IDs that need correction or remain unresolved. "
    prompt = (
        "You are stage 2 of a two-stage subtitle QA pipeline.\n"
        "You HAVE a short nearby audio clip. The target subtitle IDs were flagged as suspicious by text-only QA.\n"
        "Use the audio as the source of truth.\n"
        "Tasks, in order:\n"
        "1. Listen specifically for EVERY target ID in Target IDs JSON. Multiple target IDs may be present in one clip; "
        "do not stop after checking the first ID.\n"
        "2. Decide independently for each target ID whether original_subtitle is correct, incomplete, or a mishearing.\n"
        "If it is incomplete or misheard (including nonsensical phrases or semantic errors noted in suspect_reason) and the audio is clear, "
        "you MUST put the complete corrected Japanese in suggested_original (never leave suggested_original empty while only changing translation).\n"
        "3. Pay special attention to proper nouns: player names, place names, venue or stadium names, work titles, "
        "band or member names, dates, and numbers.\n"
        "If ASR wrote a glossary member or proper name in kana (including slight long-vowel drift), "
        "put the standard glossary form in suggested_original.\n"
        "For a possible homophone or stylized title flagged in suspect_reason, verify pronunciation AND context. "
        "If both support the reference spelling, return the full corrected suggested_original even when the translation is already correct. "
        "A translation alone is not evidence. If uncertain, leave suggested_original empty and set needs_audio_review=true.\n"
        "If an entry includes asr_alt_text or asr_dual_mismatch, primary and secondary ASR diverged phonetically here: "
        "listen carefully to arbitrate between original_subtitle, asr_alt_text, or the exact words spoken.\n"
        "The translation is Simplified Chinese. Japanese Hiragana or Katakana in a translated subtitle is an error, "
        "even inside a song title, listener handle, organization, or proper noun. Return a Chinese translation or "
        "Latin transliteration in suggested_translation; never put Japanese kana in suggested_translation.\n"
        "Never include chain-of-thought reasoning, self-corrections, question marks, or notes like '（待确认）' inside translation or suggested_translation.\n"
        f"{neighbor_rule}"
        f"{speaker_guidance}"
        "5. If the target is singing, music, or a nonverbal sound, do not rewrite it merely to force dialogue.\n"
        "6. If the target phrase is unclear in this clip, set needs_audio_review to true and do not invent wording.\n"
        "When suggested_original changes the meaning, also provide a matching suggested_translation.\n"
        f"{return_scope}"
        "Use one JSON object per subtitle ID.\n"
        "Do not include markdown or prose.\n"
        f"{compact_schema_prompt(config)}"
        f"Glossary JSON: {prompt_json(glossary_entries)}\n"
        f"Target IDs JSON: {prompt_json(target_ids)}\n"
        f"Clip local start/end seconds JSON: {prompt_json(clip_meta)}\n"
        f"Segment JSON: {prompt_json(prompt_segment(segment))}\n"
        f"Nearby entries JSON (includes every target ID): {prompt_json(_prompt_nearby_entries(nearby_entries, target_entries))}"
    )
    response = chat_completion_create(
        client=client,
        config=config,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": maybe_disable_thinking_text(prompt, config)},
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_data,
                            "format": clip_path.suffix.lstrip(".") or "wav",
                        },
                    },
                ],
            }
        ],
    )
    return response.choices[0].message.content or "", response.usage


def _call_with_transient_retries(
    fn: Callable[[], tuple[str, Any]],
    *,
    max_retries: int,
    base_delay: float,
    max_delay: float,
) -> tuple[str, Any]:
    attempt = 0
    delay = max(0.0, base_delay)
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:
            if attempt > max(1, max_retries) or not is_transient_error(exc):
                raise
            wait_seconds = min(max_delay, delay or 1.0)
            time.sleep(wait_seconds)
            delay = min(max_delay, max(wait_seconds * 2.0, 1.0))


def call_mimo_text_stage1_with_retries(
    *,
    client: Any,
    config: Any,
    segment: dict[str, Any],
    subtitle_entries: dict[str, Any],
    glossary_entries: list[dict[str, str]],
    max_retries: int,
    base_delay: float,
    max_delay: float,
) -> tuple[str, Any]:
    return _call_with_transient_retries(
        lambda: call_mimo_text_stage1(
            client=client,
            config=config,
            segment=segment,
            subtitle_entries=subtitle_entries,
            glossary_entries=glossary_entries,
        ),
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
    )


def call_mimo_nearby_audio_with_retries(
    *,
    client: Any,
    config: Any,
    segment: dict[str, Any],
    target_ids: list[str],
    target_entries: dict[str, Any],
    nearby_entries: dict[str, Any],
    glossary_entries: list[dict[str, str]],
    clip_path: Path,
    clip_meta: dict[str, float],
    max_retries: int,
    base_delay: float,
    max_delay: float,
    allow_neighbor_asr_fixes: bool = False,
) -> tuple[str, Any]:
    return _call_with_transient_retries(
        lambda: call_mimo_nearby_audio(
            client=client,
            config=config,
            segment=segment,
            target_ids=target_ids,
            target_entries=target_entries,
            nearby_entries=nearby_entries,
            glossary_entries=glossary_entries,
            clip_path=clip_path,
            clip_meta=clip_meta,
            allow_neighbor_asr_fixes=allow_neighbor_asr_fixes,
        ),
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
    )


OVERLAP_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "overlaps": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "parent_id": {"type": "STRING"},
                    "start_offset_s": {"type": "NUMBER"},
                    "end_offset_s": {"type": "NUMBER"},
                    "speaker": {"type": "STRING"},
                    "original_subtitle": {"type": "STRING"},
                    "translated_subtitle": {"type": "STRING"},
                    "confidence": {"type": "NUMBER"},
                    "reason": {"type": "STRING"},
                },
                "required": [
                    "start_offset_s",
                    "end_offset_s",
                    "speaker",
                    "original_subtitle",
                    "translated_subtitle",
                    "confidence",
                    "reason",
                ],
            },
        },
    },
    "required": ["overlaps"],
}


def overlap_prompt(
    *,
    clip_start_ms: int,
    clip_duration_s: float,
    nearby_entries: dict[str, Any],
    members: list[str],
    glossary_entries: list[dict[str, str]],
) -> str:
    dur_s = round(max(0.2, float(clip_duration_s)), 3)
    compact_entries: dict[str, Any] = {}
    for cid, item in nearby_entries.items():
        if not isinstance(item, dict):
            continue
        raw_s = round((int(item.get("start_time", 0)) - clip_start_ms) / 1000.0, 3)
        raw_e = round((int(item.get("end_time", 0)) - clip_start_ms) / 1000.0, 3)
        s_off = max(0.0, raw_s)
        e_off = min(dur_s, raw_e)
        if e_off <= s_off:
            continue
        compact_entries[str(cid)] = {
            "clip_start_s": s_off,
            "clip_end_s": e_off,
            "speaker": str(item.get("speaker") or "") or "?",
            "original_subtitle": str(item.get("original_subtitle") or ""),
        }
    return (
        f"Listen to this {dur_s:.2f}s Japanese radio podcast clip (0.0s to {dur_s:.2f}s) from start to finish.\n"
        "This is a lively multi-host radio show where single-track ASR frequently drops simultaneous interjections, "
        "interruptions, quiet background remarks, half-clauses, or unison lines from another speaker.\n"
        "Task: Identify ALL overlapping speech, simultaneous interjections, interrupted reactions, or unison phrases "
        "audible in the audio clip whose spoken Japanese words are MISSING or INCOMPLETE in Main-track subtitles JSON below.\n"
        "Guidelines:\n"
        "- Listen carefully across the full clip (0.0s.."
        f"{dur_s:.2f}s) — even brief/quiet overlapping phrases spoken underneath another host's sentence count.\n"
        "- Report every clearly heard overlap with lexical/semantic content (>=2-3 kana, e.g. denials, topic words, "
        "short reactions, unfinished clauses, unison punchlines). Do NOT skip meaningful reactions (like 'そう、みんな…'); "
        "downstream code handles deduplication.\n"
        "- ONLY skip pure non-verbal laughter/sighs, totally unintelligible murmur, or isolated single-word filler acks "
        "(standalone うん/はい/そう/あー/えー/ね/うーん).\n"
        f"- Set start_offset_s and end_offset_s relative to clip start (0.0 <= start_offset_s < end_offset_s <= {dur_s:.2f}).\n"
        "- Set parent_id to the overlapping main-track entry id if clear, otherwise empty string.\n"
        "- Provide accurate Japanese original_subtitle and natural Simplified Chinese translated_subtitle (NO Japanese kana).\n"
        "- Set speaker to a name in Active speakers JSON, '全員'/'合声' for unison, or 'unknown'.\n"
        'Return ONLY valid JSON matching {"overlaps":[{"parent_id":"id","start_offset_s":0.0,"end_offset_s":0.0,'
        '"speaker":"member|全員|unknown","original_subtitle":"...","translated_subtitle":"...","confidence":0.0,"reason":"..."}]}.\n'
        f"Active speakers JSON: {prompt_json(members)}\n"
        f"Glossary JSON: {prompt_json(glossary_entries)}\n"
        f"Main-track subtitles JSON: {prompt_json(compact_entries)}"
    )


def call_mimo_overlap_audio(
    *,
    client: Any,
    config: Any,
    clip_path: Path,
    clip_start_ms: int,
    clip_duration_s: float,
    nearby_entries: dict[str, Any],
    members: list[str],
    glossary_entries: list[dict[str, str]],
    hotspot_ids: set[str] | list[str] | None = None,
) -> tuple[str, Any]:
    del hotspot_ids
    audio_data = base64.b64encode(clip_path.read_bytes()).decode("ascii")
    prompt = overlap_prompt(
        clip_start_ms=clip_start_ms, clip_duration_s=clip_duration_s, nearby_entries=nearby_entries,
        members=members, glossary_entries=glossary_entries,
    )
    extra = dict(getattr(config, "extra_body", None) or {})
    extra["response_schema"] = OVERLAP_RESPONSE_SCHEMA
    overlap_config = replace(config, extra_body=extra)
    response = chat_completion_create(
        client=client,
        config=overlap_config,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_data,
                            "format": clip_path.suffix.lstrip(".") or "wav",
                        },
                    },
                    {"type": "text", "text": maybe_disable_thinking_text(prompt, overlap_config)},
                ],
            }
        ],
    )
    return response.choices[0].message.content or "", response.usage


def call_mimo_overlap_audio_with_retries(
    *,
    client: Any,
    config: Any,
    clip_path: Path,
    clip_start_ms: int,
    clip_duration_s: float,
    nearby_entries: dict[str, Any],
    members: list[str],
    glossary_entries: list[dict[str, str]],
    max_retries: int,
    base_delay: float,
    max_delay: float,
    hotspot_ids: set[str] | list[str] | None = None,
) -> tuple[str, Any]:
    return _call_with_transient_retries(
        lambda: call_mimo_overlap_audio(
            client=client,
            config=config,
            clip_path=clip_path,
            clip_start_ms=clip_start_ms,
            clip_duration_s=clip_duration_s,
            nearby_entries=nearby_entries,
            members=members,
            glossary_entries=glossary_entries,
            hotspot_ids=hotspot_ids,
        ),
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
    )


def is_transient_error(exc: Exception) -> bool:
    text = str(exc).lower()
    transient_markers = (
        "503",
        "502",
        "504",
        "429",
        "rate limit",
        "timeout",
        "timed out",
        "upstream",
        "\u670d\u52a1\u5f02\u5e38",
        "\u7a0d\u540e\u91cd\u8bd5",
        "server_error",
    )
    return any(marker in text for marker in transient_markers)


def request_suggestions_with_parse_retries(
    request: Callable[[], tuple[str, Any]],
    *,
    max_retries: int,
    base_delay: float,
    max_delay: float,
) -> tuple[str, Any, list[dict[str, Any]]]:
    attempts = max(1, int(max_retries))
    delay = min(2.0, max(0.5, float(base_delay) if base_delay > 0 else 0.5))
    last_error: Exception | None = None
    last_content = ""
    for attempt in range(1, attempts + 1):
        content, usage = request()
        last_content = content
        try:
            return content, usage, parse_suggestions(content)
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            if attempt >= attempts:
                break
            wait_seconds = min(2.0, max_delay, delay)
            time.sleep(wait_seconds)
            delay = min(2.0, max_delay, max(wait_seconds * 2.0, 0.5))
    preview = last_content.strip().replace("\r", " ").replace("\n", " ")[:160]
    raise ValueError(f"MiMo returned invalid JSON after {attempts} attempts: {last_error}; preview={preview!r}")


def parse_suggestions(content: str) -> list[dict[str, Any]]:
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fenced:
        text = fenced.group(1).strip()
    else:
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE).strip()
    if not text.startswith("["):
        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        object_matches = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text)
        if object_matches:
            parsed = [json.loads(match) for match in object_matches]
        else:
            raise
    if not isinstance(parsed, list):
        if isinstance(parsed, dict):
            parsed = [parsed]
        else:
            raise ValueError("MiMo response is not a JSON array")
    return [item for item in parsed if isinstance(item, dict)]


def usage_to_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if hasattr(usage, "dict"):
        return usage.dict()
    return {"repr": repr(usage)}
