"""ASS speaker formatting, unison rules, and export layout helpers.

Speaker enrollment, track caching, and cue assignment live in `modules.official.common.speaker_assign`
and are re-exported here for backwards compatibility.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any, Sequence

from modules.official.common.asr_data import VALID_LANGUAGE_MODES, format_bilingual_subtitle
from modules.official.common.program_rules import GENERIC, ProgramRules
from modules.official.common.speaker_assign import (
    CACHE_VERSION,
    DEFAULT_MIN_MARGIN,
    DEFAULT_OTHERS_THRESHOLD,
    DEFAULT_REPEAT_MARGIN,
    OTHERS_SPEAKER,
    STEP,
    UNKNOWN,
    UNSURE_MARGIN,
    CueSpeaker,
    Enrollment,
    SpeakerAssigner,
    SpeakerTrack,
    _POLITE_REPEAT_KEY_RE,
    _SPEAKER_CUT_OPENERS,
    _SPEAKER_CUT_PUNCT,
    _deterministic_handoff_cut_offsets,
    _key,
    _legal_speaker_cut_offsets,
    _margin,
    _norm_chars,
    _resolve_legal_cut_token_index,
    _runs,
    _split_bilingual_pair_text,
    _voiceprint_digest,
    cache_key,
    cue_speaker,
    load_cached_speaker_track,
    load_enrollment,
    map_tokens_to_cues,
    repeat_cuts,
    resolve_speaker_runtime_options,
    speaker_scores_path,
    vote_labels,
)
from modules.official.common.text_utils import clean_subtitle_text

LOGGER = logging.getLogger(__name__)

SPEAKER_UNSURE = "说话人待确认"
SPEAKER_UNISON_NAME = "齐声"
SPEAKER_OVERLAP_NAME = "重叠"
DEFAULT_STYLE_NAME = "Default"
STYLE_FORMAT = (
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
    "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
    "MarginV, Encoding"
)
FALLBACK_STYLE = "{name},思源黑体 Heavy,80,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,4,1.2,2,10,10,10,1"
OTHERS_STYLE = "others,思源黑体 Heavy,72,&H00F2F4F8,&H000000FF,&H00181C24,&H64000000,0,0,0,0,100,100,0,0,1,3.2,1.0,2,20,20,18,1"
EVENT_FORMAT = "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"


def _style_name(style_line: str) -> str:
    return style_line.split(":", 1)[1].split(",", 1)[0].strip()


def member_styles(members: Sequence[str], configured: dict[str, str]) -> dict[str, str]:
    out = {}
    for index, member in enumerate(members, 1):
        line = configured.get(member)
        if line:
            out[member] = line
        elif member == OTHERS_SPEAKER:
            out[member] = "Style: " + OTHERS_STYLE
        else:
            out[member] = "Style: " + FALLBACK_STYLE.format(name=f"{index}.{member}")
    return out


def _ass_time(ms: int) -> str:
    cs = max(int(round(ms / 10)), 0)
    hours, rest = divmod(cs, 360000)
    minutes, rest = divmod(rest, 6000)
    seconds, cs = divmod(rest, 100)
    return f"{hours}:{minutes:02}:{seconds:02}.{cs:02}"


def _ass_text(text: str) -> str:
    lines = [line.strip() for line in str(text or "").replace("\r", "").split("\n")]
    joined = r"\N".join(line for line in lines if line)
    return joined.replace("{", "｛").replace("}", "｝")


_UNISON_PUNCT_RE = re.compile(r"[\s\u3000。、，,！？!?.・…「」『』（）()【】《》〈〉\-—~〜～]+")
_UNISON_CHEER_RE = re.compile(r"^(?:フレー|フレ)+$|^(?:フレー|フレ)+.{1,16}(?:さん|ちゃん|くん)$")


def _normalize_unison_text(text: str) -> str:
    return _UNISON_PUNCT_RE.sub("", unicodedata.normalize("NFKC", str(text or "")))


def _is_signoff(text: str, program: ProgramRules) -> bool:
    return any(text in (word, word + "ー", word + "さま") for word in program.signoffs)


def _station_jingle_component_count(folded: str, program: ProgramRules) -> int:
    """Return >0 component count if `folded` is completely formed by concatenating station jingle parts."""
    if not program.jingle_parts or not folded or len(folded) > 32:
        return 0
    memo: dict[int, int] = {len(folded): 0}

    def _solve(pos: int) -> int:
        if pos in memo:
            return memo[pos]
        best = -1
        for part in program.jingle_parts:
            if folded.startswith(part, pos):
                sub = _solve(pos + len(part))
                if sub >= 0:
                    best = max(best, 1 + sub)
        memo[pos] = best
        return best

    res = _solve(0)
    return res if res > 0 else 0


def is_fixed_unison_cue(segments: Sequence[Any], index: int, program: ProgramRules = GENERIC) -> bool:
    """Return True when a cue matches a fixed program unison jingle, sign-off, or cheer."""
    if not program.name or not (0 <= index < len(segments)):
        return False
    seg = segments[index]
    norm = _normalize_unison_text(getattr(seg, "text", ""))
    if not norm:
        return False
    folded = norm.casefold()
    start_ms = int(getattr(seg, "start_time", 0) or 0)
    end_ms = int(getattr(seg, "end_time", 0) or 0)
    if norm in program.bumpers:
        if len(segments) == 1 or start_ms <= 45000:
            return True
        if index > 0:
            prev = segments[index - 1]
            prev_folded = _normalize_unison_text(getattr(prev, "text", "")).casefold()
            if _station_jingle_component_count(prev_folded, program) and start_ms - int(getattr(prev, "end_time", 0) or 0) <= 3500:
                return True
        if index + 1 < len(segments):
            nxt = segments[index + 1]
            nxt_folded = _normalize_unison_text(getattr(nxt, "text", "")).casefold()
            if _station_jingle_component_count(nxt_folded, program) and int(getattr(nxt, "start_time", 0) or 0) - end_ms <= 3500:
                return True
        left_isolated = index == 0 or (start_ms - int(getattr(segments[index - 1], "end_time", 0) or 0)) >= 1500
        right_isolated = (
            index + 1 == len(segments) or (int(getattr(segments[index + 1], "start_time", 0) or 0) - end_ms) >= 1500
        )
        return left_isolated and right_isolated
    jingle_parts = _station_jingle_component_count(folded, program)
    if jingle_parts > 0:
        if start_ms <= 45000:
            return True
        if jingle_parts >= 2 and len(norm) >= 15 and any(anchor in folded for anchor in program.jingle_anchors):
            return True
        head = index
        while head > 0:
            prev = segments[head - 1]
            prev_folded = _normalize_unison_text(getattr(prev, "text", "")).casefold()
            gap = int(getattr(segments[head], "start_time", 0) or 0) - int(getattr(prev, "end_time", 0) or 0)
            if _station_jingle_component_count(prev_folded, program) and gap <= 3000:
                head -= 1
            else:
                break
        if head == 0:
            return True
        head_gap = int(getattr(segments[head], "start_time", 0) or 0) - int(getattr(segments[head - 1], "end_time", 0) or 0)
        if head_gap >= 1500:
            return True
        tail = index
        while tail + 1 < len(segments):
            nxt = segments[tail + 1]
            nxt_folded = _normalize_unison_text(getattr(nxt, "text", "")).casefold()
            gap = int(getattr(nxt, "start_time", 0) or 0) - int(getattr(segments[tail], "end_time", 0) or 0)
            if nxt_folded in program.bumpers and gap <= 3500:
                return True
            if _station_jingle_component_count(nxt_folded, program) and gap <= 3000:
                tail += 1
            else:
                break
        return False
    if start_ms <= 45000 and norm in program.openings:
        return True
    if len(norm) <= 14 and norm.startswith("せーの") and any(word in norm for word in program.signoffs):
        return True
    if len(norm) <= 10 and norm.startswith(program.signoffs):
        if index > 0:
            prev = segments[index - 1]
            prev_norm = _normalize_unison_text(getattr(prev, "text", ""))
            prev_gap = start_ms - int(getattr(prev, "end_time", 0) or 0)
            if prev_norm == "せーの" and prev_gap <= 2500:
                return True
        if _is_signoff(folded, program):
            return True
    if program.cheer_unison:
        if len(norm) <= 24 and _UNISON_CHEER_RE.match(norm):
            return True
        if len(norm) <= 28 and "頑張る" in norm and (norm.endswith("大好きだ") or norm.endswith("大好きだー")):
            return True
    return False


def _is_solo_high_margin_signoff(segments: Sequence[Any], index: int, label: Any, program: ProgramRules) -> bool:
    if len(segments) <= 1 or float(getattr(label, "margin", 0.0) or 0.0) < 0.11:
        return False
    seg = segments[index]
    folded = _normalize_unison_text(getattr(seg, "text", "")).casefold()
    if not _is_signoff(folded, program):
        return False
    if index > 0:
        prev = segments[index - 1]
        prev_norm = _normalize_unison_text(getattr(prev, "text", ""))
        prev_gap = int(getattr(seg, "start_time", 0) or 0) - int(getattr(prev, "end_time", 0) or 0)
        if prev_norm == "せーの" and prev_gap <= 2500:
            return False
    return True


def _is_solo_high_margin_opening(segments: Sequence[Any], index: int, label: Any, program: ProgramRules) -> bool:
    if len(segments) <= 1 or float(getattr(label, "margin", 0.0) or 0.0) < 0.14:
        return False
    norm = _normalize_unison_text(getattr(segments[index], "text", ""))
    return norm in program.openings


def _is_solo_high_margin_jingle(segments: Sequence[Any], index: int, label: Any, program: ProgramRules) -> bool:
    if len(segments) <= 1 or not (0 <= index < len(segments)):
        return False
    seg = segments[index]
    start_ms = int(getattr(seg, "start_time", 0) or 0)
    if start_ms <= 45000:
        return False
    folded = _normalize_unison_text(getattr(seg, "text", "")).casefold()
    if not _station_jingle_component_count(folded, program):
        return False
    margin = float(getattr(label, "margin", 0.0) or 0.0)
    if margin >= 0.18:
        return True
    if margin >= 0.08:
        for step in (1, 2):
            nxt_idx = index + step
            if nxt_idx >= len(segments):
                break
            nxt = segments[nxt_idx]
            prev = segments[nxt_idx - 1]
            if int(getattr(nxt, "start_time", 0) or 0) - int(getattr(prev, "end_time", 0) or 0) > 600:
                break
            nxt_norm = _normalize_unison_text(getattr(nxt, "text", ""))
            if nxt_norm.startswith(program.solo_continuations):
                return True
            if not _station_jingle_component_count(nxt_norm.casefold(), program):
                break
    return False


def _is_detached_cheer_unison(segments: Sequence[Any], index: int, label: Any, program: ProgramRules = GENERIC) -> bool:
    if not program.cheer_unison or not (0 <= index < len(segments)) or float(getattr(label, "margin", 0.0) or 0.0) >= 0.08:
        return False
    seg = segments[index]
    norm = _normalize_unison_text(getattr(seg, "text", ""))
    if not norm or len(norm) > 20:
        return False
    if "頑張る" not in norm and not (norm.endswith("大好きだ") or norm.endswith("大好きだー")):
        return False
    cur_start = int(getattr(seg, "start_time", 0) or 0)
    for prev_idx in range(index - 1, -1, -1):
        prev_seg = segments[prev_idx]
        if cur_start - int(getattr(prev_seg, "end_time", 0) or 0) > 8000:
            break
        prev_norm = _normalize_unison_text(getattr(prev_seg, "text", ""))
        if _UNISON_CHEER_RE.match(prev_norm):
            return True
    return False


def is_unison_cue(segments: Sequence[Any], index: int, label: Any, program: ProgramRules) -> bool:
    if not program.name:
        return False
    return (
        is_fixed_unison_cue(segments, index, program)
        and not _is_solo_high_margin_signoff(segments, index, label, program)
        and not _is_solo_high_margin_opening(segments, index, label, program)
        and not _is_solo_high_margin_jingle(segments, index, label, program)
    ) or _is_detached_cheer_unison(segments, index, label, program)


def _style_fontsize(style_line: str) -> float:
    raw = style_line[6:] if style_line.startswith("Style:") else style_line
    fields = raw.split(",")
    if len(fields) >= 3:
        try:
            return float(fields[2].strip())
        except ValueError:
            return 0.0
    return 0.0


def _normalize_script_info_canvas(info: dict[str, str], style_lines: Sequence[str]) -> dict[str, str]:
    """Guard against legacy SD (e.g. 640x480) script_info headers paired with 1080p font sizes."""
    out = dict(info)
    try:
        res_x = int(float(out.get("PlayResX", "1920")))
        res_y = int(float(out.get("PlayResY", "1080")))
    except (TypeError, ValueError):
        return out
    max_font = max((_style_fontsize(line) for line in style_lines), default=0.0)
    if (res_x < 1280 or res_y < 720) and max_font >= 55.0:
        LOGGER.warning(
            "Upgrading mismatched ASS canvas %sx%s -> 1920x1080 for 1080p font size %.1f",
            res_x,
            res_y,
            max_font,
        )
        out["PlayResX"] = "1920"
        out["PlayResY"] = "1080"
        out.setdefault("YCbCr Matrix", "None")
    return out


_DOUBLED_EMAIL_DISPLAY_RE = re.compile(
    r"^\s*([A-Za-z0-9._+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})(?:[\s、,，/・]+)\1\s*$",
    re.IGNORECASE,
)


def _dedupe_doubled_email_line(line: str) -> str:
    m = _DOUBLED_EMAIL_DISPLAY_RE.fullmatch(line)
    return m.group(1) if m else line


def _estimate_line_em(text: str) -> float:
    """Estimate horizontal em-width of one ASS line (CJK full-width=1.0, ASCII=0.56, space=0.30)."""
    clean = re.sub(r"\{[^}]*\}", "", text)
    total = 0.0
    for ch in clean:
        if ch.isspace():
            total += 0.30
        elif unicodedata.east_asian_width(ch) in ("W", "F"):
            total += 1.00
        else:
            total += 0.56
    return total


def _fit_wide_ass_text(raw_text: str, *, style_line: str, info: dict[str, str]) -> str:
    """Deduplicate doubled standalone email lines and apply minimal per-line {\\fsNN} shrink only when overflowing."""
    if not raw_text:
        return raw_text
    base_fs = _style_fontsize(style_line)
    try:
        res_x = float(info.get("PlayResX", "1920"))
    except (TypeError, ValueError):
        res_x = 1920.0
    safe_width = max(320.0, res_x * 0.95)
    parts = [_dedupe_doubled_email_line(p) for p in raw_text.split(r"\N")]
    if base_fs <= 0:
        return r"\N".join(parts)
    out_parts: list[str] = []
    min_fs = max(18, round(base_fs * 0.55))
    for part in parts:
        em = _estimate_line_em(part)
        est_px = em * base_fs
        if est_px > safe_width and em > 0:
            target_fs = max(min_fs, min(int(round(base_fs)) - 1, int(safe_width / em)))
            out_parts.append(f"{{\\fs{target_fs}}}{part}")
        else:
            out_parts.append(part)
    return r"\N".join(out_parts)


def _overlay_margin_v(info: dict[str, str], language_mode: str) -> int:
    """Vertical margin for Layer 1 overlay cues so they stack cleanly above Layer 0 without colliding."""
    try:
        res_y = int(float(info.get("PlayResY", "1080")))
    except (TypeError, ValueError):
        res_y = 1080
    ratio = 0.176 if language_mode == "bilingual" else 0.097
    return max(10, round(res_y * ratio))


_ASS_RESERVED_EFFECT_PREFIXES = (
    "scroll up",
    "scroll down",
    "banner",
    "karaoke",
    "template",
    "code",
    "fx",
)


def sanitize_ass_effect(effect: Any) -> str:
    """Normalize a custom ASS Dialogue Effect tag so it never breaks columns or triggers libass built-in effects."""
    raw = str(effect or "").replace("\r", " ").replace("\n", " ").replace(",", ";").strip()
    if not raw:
        return ""
    lowered = raw.lower()
    if any(lowered.startswith(prefix) for prefix in _ASS_RESERVED_EFFECT_PREFIXES):
        raw = f"CHECK:{raw}"
    return raw[:64]


def build_speaker_ass(
    segments: Sequence[Any],
    labels: Sequence[Any],
    *,
    members: Sequence[str],
    ass_config: dict[str, Any] | None = None,
    unsure_margin: float = UNSURE_MARGIN,
    title: str = "",
    language_mode: str = "bilingual",
    overlay_cues: Sequence[tuple[Any, Any]] | None = None,
    cue_effects: Sequence[str] | None = None,
    overlay_effects: Sequence[str] | None = None,
    program: ProgramRules = GENERIC,
) -> str:
    if language_mode not in VALID_LANGUAGE_MODES:
        raise ValueError(f"Unsupported subtitle language_mode: {language_mode!r}")
    config = ass_config or {}
    configured_styles = dict(config.get("styles") or {})
    styles = member_styles(members, configured_styles)
    others_style_line = configured_styles.get(OTHERS_SPEAKER) or ("Style: " + OTHERS_STYLE)
    unison_style_line = configured_styles.get("unison")
    info = {"WrapStyle": "0", "PlayResX": "1920", "PlayResY": "1080", "ScaledBorderAndShadow": "yes", "YCbCr Matrix": "None"}
    info.update({str(k): str(v) for k, v in (config.get("script_info") or {}).items()})
    probe_styles = [styles[m] for m in members]
    if unison_style_line:
        probe_styles.append(unison_style_line)
    info = _normalize_script_info_canvas(info, probe_styles or ["Style: " + FALLBACK_STYLE.format(name=DEFAULT_STYLE_NAME)])
    events, used_default, used_others, used_unison = [], False, False, False
    sortable: list[tuple[int, int, int, str]] = []
    for index, (segment, label) in enumerate(zip(segments, labels, strict=True)):
        speaker = getattr(label, "speaker", "") or ""
        is_unison = len(members) >= 2 and is_unison_cue(segments, index, label, program)
        if is_unison:
            if unison_style_line:
                style = _style_name(unison_style_line)
                used_unison = True
            else:
                style = DEFAULT_STYLE_NAME
                used_default = True
            name = SPEAKER_UNISON_NAME
        elif speaker in styles:
            style = _style_name(styles[speaker])
            confirmed = float(getattr(label, "margin", 0.0)) >= unsure_margin
            if not confirmed and float(getattr(label, "span_margin", 0.0)) >= unsure_margin:
                confirmed = not any(
                    ov.start_time < segment.end_time and ov.end_time > segment.start_time
                    for ov, _ in overlay_cues or ()
                )
            name = "" if confirmed else SPEAKER_UNSURE
        elif speaker == OTHERS_SPEAKER:
            style = _style_name(others_style_line)
            name = ""
            used_others = True
        else:
            style, name, used_default = DEFAULT_STYLE_NAME, SPEAKER_UNSURE, True
        text = format_bilingual_subtitle(
            str(segment.text or ""),
            str(getattr(segment, "translated_text", "") or ""),
            language_mode=language_mode,
        )
        style_line_for_cue = (
            unison_style_line
            if (is_unison and unison_style_line)
            else (
                styles[speaker]
                if (not is_unison and speaker in styles)
                else (
                    others_style_line
                    if (not is_unison and speaker == OTHERS_SPEAKER)
                    else ("Style: " + FALLBACK_STYLE.format(name=DEFAULT_STYLE_NAME))
                )
            )
        )
        fitted_text = _fit_wide_ass_text(_ass_text(text), style_line=style_line_for_cue, info=info)
        effect = sanitize_ass_effect(cue_effects[index]) if (cue_effects is not None and index < len(cue_effects)) else ""
        line = (
            f"Dialogue: 0,{_ass_time(int(segment.start_time))},{_ass_time(int(segment.end_time))},{style},{name},"
            f"0,0,0,{effect},{fitted_text}"
        )
        events.append(line)
        sortable.append((int(segment.start_time), int(segment.end_time), 0, line))
    if overlay_cues:
        ov_margin_v = _overlay_margin_v(info, language_mode)
        for ov_idx, (ov_seg, ov_label) in enumerate(overlay_cues):
            ov_spk = getattr(ov_label, "speaker", "") or ""
            if ov_spk in styles:
                ov_style = _style_name(styles[ov_spk])
            elif ov_spk == OTHERS_SPEAKER:
                ov_style = _style_name(others_style_line)
                used_others = True
            else:
                ov_style = DEFAULT_STYLE_NAME
                used_default = True
            ov_text = format_bilingual_subtitle(
                str(ov_seg.text or ""),
                str(getattr(ov_seg, "translated_text", "") or ""),
                language_mode=language_mode,
            )
            ov_style_line = (
                styles[ov_spk]
                if ov_spk in styles
                else (
                    others_style_line
                    if ov_spk == OTHERS_SPEAKER
                    else ("Style: " + FALLBACK_STYLE.format(name=DEFAULT_STYLE_NAME))
                )
            )
            ov_fitted = _fit_wide_ass_text(_ass_text(ov_text), style_line=ov_style_line, info=info)
            ov_effect = (
                sanitize_ass_effect(overlay_effects[ov_idx])
                if (overlay_effects is not None and ov_idx < len(overlay_effects))
                else ""
            )
            ov_line = (
                f"Dialogue: 1,{_ass_time(int(ov_seg.start_time))},{_ass_time(int(ov_seg.end_time))},{ov_style},{SPEAKER_OVERLAP_NAME},"
                f"0,0,{ov_margin_v},{ov_effect},{ov_fitted}"
            )
            sortable.append((int(ov_seg.start_time), int(ov_seg.end_time), 1, ov_line))
        sortable.sort(key=lambda row: (row[0], row[1], row[2]))
        events = [row[3] for row in sortable]
    style_lines = [styles[m] for m in members]
    if used_others and OTHERS_SPEAKER not in styles:
        style_lines.append(others_style_line)
    if used_unison and unison_style_line:
        style_lines.append(unison_style_line)
    if used_default:
        style_lines.append("Style: " + FALLBACK_STYLE.format(name=DEFAULT_STYLE_NAME))
    info = _normalize_script_info_canvas(info, style_lines)
    head = ["[Script Info]", f"Title: {title or 'KoeAxis'}", "ScriptType: v4.00+"]
    head += [f"{key}: {value}" for key, value in info.items()]
    body = ["", "[V4+ Styles]", STYLE_FORMAT, *style_lines, "", "[Events]", EVENT_FORMAT, *events]
    return "\ufeff" + "\r\n".join(head + body) + "\r\n"
