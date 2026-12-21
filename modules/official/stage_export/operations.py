"""Official Host entry for stage.export/run (SRT, speaker ASS, canvas geometry, post-export quality)."""
from __future__ import annotations

import difflib
import importlib.util
import json
import logging
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from host.contracts import ModuleError
from modules.official.common.align_validation import aligned_manifest_to_asr_data
from modules.official.common.asr_data import (
    ASRData,
    ASRDataSeg,
    DisplayDurationConfig,
    load_optimizer_export_source,
    redistribute_zero_gap_short_display_durations,
)
from modules.official.common.config_helpers import PROJECT_ROOT, config_entry, ensure_work_inside_project
from modules.official.common.models import WorkPaths
from modules.official.common.program_rules import GENERIC, ProgramRules, task_program
from modules.official.common.speaker_assign import OTHERS_SPEAKER
from modules.official.common.text_utils import strip_display_punctuation, to_kana_reading
from modules.official.common.storage import (
    ensure_directory,
    load_aligned_segments,
    load_transcripts,
    read_json,
    write_json_atomic,
    write_progress,
    write_transcript_text,
)
from modules.official.quality.final_quality import (
    require_quality_gate_before_formal_output,
    run_quality_gate,
)
from modules.official.stage_export.ass_quality import run_ass_quality
from modules.official.stage_export.review_bundle import build_review_bundle_zip, snapshot_glossary
from modules.official.stage_export.cue_review import limited_threads, review_cues
from modules.official.stage_export.speaker_export import (
    CueSpeaker,
    SpeakerAssigner,
    build_speaker_ass,
    is_unison_cue,
    UNSURE_MARGIN,
    load_cached_speaker_track,
    load_enrollment,
)
from modules.official.stage_export.subtitle import (
    SubtitleConfig,
    build_coarse_cues_from_transcripts,
    build_cues_from_aligned_segments,
    export_srt,
    export_vtt,
    export_vtt_from_optimizer_asr_data,
)

LOGGER = logging.getLogger(__name__)


def export_source(work: Path) -> dict | None:
    """Read the immutable input probe, not project.json rewritten by audio stages."""
    path = work / "media-source.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != 1 or not isinstance(data.get("media_path"), str) or not Path(data["media_path"]).is_absolute():
        raise ValueError("invalid original media metadata")
    video = data.get("video")
    if video is not None and (
        not isinstance(video, dict)
        or any(type(video.get(key)) is not int or not 0 < video[key] <= 65536 for key in ("width", "height"))
    ):
        raise ValueError("invalid original video dimensions")
    return data


def set_ass_canvas(work: Path, source: dict | None) -> None:
    """Set only Script Info geometry before final quality/checkpoint creation."""
    if not source or source.get("video") is None:
        return
    video = source["video"]
    changes = []
    for path in (
        work / "subtitles.ass",
        work / "export/subtitles.ass",
        work / "export/subtitles.zh.ass",
        work / "export/subtitles.ja.ass",
    ):
        if not path.is_file():
            continue
        data = path.read_bytes()
        section = re.search(
            rb"(?m)^\[Script Info\][^\r\n]*\r?\n(.*?)(?=^\[|\Z)",
            data.lstrip(b"\xef\xbb\xbf"),
            re.DOTALL,
        )
        if section is None:
            raise ValueError("ASS Script Info missing")
        original = section.group(1)
        updated = original
        for name, key in ((b"PlayResX", "width"), (b"PlayResY", "height")):
            updated, count = re.subn(
                rb"(?m)^" + name + rb":[ \t]*[^\r\n]*",
                name + b": " + str(video[key]).encode("ascii"),
                updated,
            )
            if count != 1:
                raise ValueError("ASS requires exactly one " + name.decode())
        changes.append((path, data.replace(original, updated, 1)))
    for path, data in changes:
        tmp = path.with_name(path.name + ".canvas.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    report = work / "reports/export-media.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {"media_path": source["media_path"], "video": video, "ass_files": [str(p) for p, _ in changes]},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def human_reference_diagnostic(work: Path, reference: Path) -> dict:
    """Read-only cue diagnostic, independent of CLI progress and quality gate."""
    from modules.official.stage_export.reference_diagnostic import evaluate_v2

    paths = [
        Path(reference),
        work / "split_segments.json",
        work / "normalized_segments.json",
        work / "export/subtitles.ass",
    ]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        return {"schema": "gold54-human-reference-diagnostic/v2", "verdict": "NOT_ASSESSED", "missing": missing}
    return evaluate_v2(*paths)


def _speaker_ass_path(work_paths: WorkPaths) -> Path:
    return work_paths.subtitles_srt.with_suffix(".ass")


def _load_project_metadata(work_paths: WorkPaths) -> dict:
    payload = read_json(work_paths.project_metadata, default={})
    return payload if isinstance(payload, dict) else {}


def _same_file_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return left.absolute() == right.absolute()


def _looks_like_file_path(path: Path) -> bool:
    if path.exists():
        return path.is_file()
    return bool(path.suffix)


def _export_targets(
    *,
    format_name: str,
    media_path: Path,
    export_mode: str,
    export_path: Path | None,
) -> dict[str, Path]:
    requested = ("srt", "vtt") if format_name == "both" else (format_name,)
    if export_mode == "source":
        base = media_path.with_suffix("")
        return {suffix: base.with_suffix(f".{suffix}") for suffix in requested}
    assert export_path is not None
    if _looks_like_file_path(export_path):
        if len(requested) == 1:
            suffix = requested[0]
            return {suffix: export_path if export_path.suffix else export_path.with_suffix(f".{suffix}")}
        return {suffix: export_path.with_suffix(f".{suffix}") for suffix in requested}
    return {suffix: export_path / f"{media_path.stem}.{suffix}" for suffix in requested}


def _finalize_exports(
    work_paths: WorkPaths,
    *,
    format_name: str = "srt",
    export_mode: str = "custom",
    export_path_str: str = "",
    media_path: Path,
    program: ProgramRules = GENERIC,
) -> list[str]:
    metadata = _load_project_metadata(work_paths)
    if export_mode not in {"source", "custom"}:
        raise RuntimeError(f"Unsupported export mode: {export_mode}")
    if export_mode == "custom" and not export_path_str:
        raise RuntimeError("Custom export mode requires --export-path.")

    targets = _export_targets(
        format_name=format_name,
        media_path=media_path,
        export_mode=export_mode,
        export_path=Path(export_path_str) if export_path_str else None,
    )
    ready: list[str] = []
    cache_paths = {"srt": work_paths.subtitles_srt, "vtt": work_paths.subtitles_vtt}
    for suffix, cache_path in cache_paths.items():
        target = targets.get(suffix)
        if target is None or not cache_path.exists():
            continue
        ensure_directory(target.parent)
        if not _same_file_path(cache_path, target):
            shutil.copy2(cache_path, target)
        ready.append(suffix)
        LOGGER.info("Saved %s export: %s", suffix, target)

    speaker_ass = _speaker_ass_path(work_paths)
    anchor = targets.get("srt") or targets.get("vtt")
    if anchor is not None and speaker_ass.exists():
        target = anchor.with_suffix(".ass")
        ensure_directory(target.parent)
        if not _same_file_path(speaker_ass, target):
            shutil.copy2(speaker_ass, target)
        targets = {**targets, "ass": target}
        ready.append("ass")
        LOGGER.info("Saved ass export: %s", target)

    payload = {
        **metadata,
        "original_media_path": str(media_path),
        "source_name": media_path.stem,
        "created_at": metadata.get("created_at") or datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "export_mode": export_mode,
        "content_context": program.name,
        "custom_export_path": export_path_str,
        "last_exported": {key: str(value) for key, value in targets.items() if key in ready},
    }
    write_json_atomic(work_paths.project_metadata, payload)
    return ready


def _load_overlay_cues(work_paths: WorkPaths, segments: list[ASRDataSeg]) -> list[tuple[ASRDataSeg, CueSpeaker]]:
    sidecar = work_paths.workdir / "experiments/mimo-proofread/overlap_subtitles.json"
    if not sidecar.is_file():
        return []
    payload = read_json(sidecar, default={})
    raw_items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(raw_items, list) or not raw_items:
        return []
    seg_kana = [(int(s.start_time), int(s.end_time), to_kana_reading(str(s.text or ""))) for s in segments]
    raw_cues: list[tuple[int, int, str, str, str]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        try:
            s_ms = int(item.get("start_time", 0))
            e_ms = int(item.get("end_time", 0))
        except (TypeError, ValueError):
            continue
        orig = str(item.get("original_subtitle") or "").strip()
        trans = str(item.get("translated_subtitle") or "").strip()
        speaker = str(item.get("speaker") or "").strip()
        orig_disp = strip_display_punctuation(orig)
        trans_disp = strip_display_punctuation(trans)
        if e_ms <= s_ms or s_ms < 0 or not orig_disp or not trans_disp or not speaker:
            continue
        orig_kana = to_kana_reading(orig_disp)
        if len(orig_kana) < 3:
            continue
        near_kana = "".join(k for ss, ee, k in seg_kana if ee >= s_ms - 800 and ss <= e_ms + 800)
        if near_kana:
            if orig_kana in near_kana:
                continue
            matched = sum(
                blk.size for blk in difflib.SequenceMatcher(None, orig_kana, near_kana, autojunk=False).get_matching_blocks()
            )
            if (matched / len(orig_kana)) >= 0.72:
                continue
        raw_cues.append((s_ms, e_ms, orig_disp, trans_disp, speaker))
    if not raw_cues:
        return []
    raw_cues.sort(key=lambda row: (row[0], row[1]))
    padded: list[list[Any]] = [[s, e, orig, trans, spk] for s, e, orig, trans, spk in raw_cues]
    min_dur_ms = 500
    for idx, row in enumerate(padded):
        if row[1] - row[0] >= min_dur_ms:
            continue
        next_start = padded[idx + 1][0] if idx + 1 < len(padded) else row[0] + min_dur_ms
        row[1] = max(row[1], min(row[0] + min_dur_ms, next_start))
    for idx, row in enumerate(padded):
        missing = min_dur_ms - (row[1] - row[0])
        if missing > 0:
            prev_end = padded[idx - 1][1] if idx > 0 else 0
            row[0] = min(row[0], max(prev_end, row[0] - missing))
    return [
        (ASRDataSeg(orig, int(s_ms), int(e_ms), trans), CueSpeaker(spk, 0.8))
        for s_ms, e_ms, orig, trans, spk in padded
    ]


def resolve_same_speaker_overlay_conflicts(
    segments: Sequence[Any],
    labels: list[CueSpeaker],
    overlay_cues: list[tuple[ASRDataSeg, CueSpeaker]],
    members: Sequence[str],
    *,
    min_margin: float = 0.1,
) -> list[tuple[ASRDataSeg, CueSpeaker]]:
    """Resolve simultaneous L0/L1 cues with different text attributed to the same speaker."""
    active = [m for m in members if m != OTHERS_SPEAKER]
    if len(active) != 2 or not overlay_cues or not segments:
        return list(overlay_cues)
    m_a, m_b = active
    resolved: list[tuple[ASRDataSeg, CueSpeaker]] = []
    for ov_seg, ov_label in overlay_cues:
        ov_spk = getattr(ov_label, "speaker", "") or ""
        if ov_spk not in (m_a, m_b):
            resolved.append((ov_seg, ov_label))
            continue
        other = m_b if ov_spk == m_a else m_a
        ov_s = int(ov_seg.start_time)
        ov_e = int(ov_seg.end_time)
        ov_kana = to_kana_reading(str(ov_seg.text or ""))
        new_ov_label = ov_label
        for idx, seg in enumerate(segments):
            if idx >= len(labels):
                break
            if min(ov_e, int(seg.end_time)) - max(ov_s, int(seg.start_time)) < 250:
                continue
            if getattr(labels[idx], "speaker", "") != ov_spk:
                continue
            if to_kana_reading(str(seg.text or "")) == ov_kana:
                continue
            l0_margin = float(getattr(labels[idx], "margin", 0.0) or 0.0)
            if l0_margin < min_margin:
                labels[idx] = CueSpeaker(speaker=other, margin=l0_margin)
            elif new_ov_label.speaker == ov_spk:
                new_ov_label = CueSpeaker(
                    speaker=other,
                    margin=float(getattr(ov_label, "margin", 0.5) or 0.5),
                )
        resolved.append((ov_seg, new_ov_label))
    return resolved


def _review_uncertain_speakers(paths, enrollment, weights, track, segments, labels, overlays, program):
    # Match the centisecond timestamps that a reviewer sees in the final ASS.
    def rounded(ms):
        return max(0, int(round(ms / 10))) * 10

    pending = [
        {"id": i + 1, "s_ms": rounded(seg.start_time), "e_ms": rounded(seg.end_time),
         "ja": seg.text, "current": label.speaker}
        for i, (seg, label) in enumerate(zip(segments, labels, strict=True))
        if label.speaker in track.members and 0 < label.margin < UNSURE_MARGIN
        and label.span_margin < UNSURE_MARGIN and not is_unison_cue(segments, i, label, program)
    ]
    spans = [(rounded(seg.start_time), rounded(seg.end_time)) for seg, _ in overlays]
    revised = list(labels)
    try:
        with limited_threads():
            report = review_cues(paths.audio_path, track, Path(enrollment), pending, spans, weights)
        for row in report["candidates"]:
            idx = row.pop("cue_id") - 1
            old = labels[idx]
            row.update(main_index=idx + 1, original_margin=float(old.margin), span_margin=float(old.span_margin))
            revised[idx] = CueSpeaker(row["alternative"], old.margin, old.span_margin)
        report.update(schema="cue-speaker-review/v1", status="completed", applied=len(report["candidates"]))
    except Exception as exc:  # Optional CPU pass: never partially change an export.
        LOGGER.warning("Cue speaker review unavailable: %s", exc)
        report = {"schema": "cue-speaker-review/v1", "status": "degraded", "applied": 0,
                  "error_type": type(exc).__name__}
        revised = labels
    write_json_atomic(paths.workdir / "reports/cue_speaker_review.json", report)
    return revised


def _demote_singleton_local_speakers(
    track: Any,
    segments: Sequence[Any],
    labels: list[CueSpeaker],
) -> list[CueSpeaker]:
    """Reassign isolated <2s single-cue attributions to a local-only (absent) member back to detected hosts."""
    info = getattr(track, "info", None) or {}
    detected = [str(m) for m in (info.get("detected") or []) if str(m) in (getattr(track, "members", None) or ())]
    local_map = info.get("local") or {}
    if not detected or not isinstance(local_map, dict):
        return labels
    local_only = {str(m) for m in local_map if str(m) not in detected}
    if not local_only:
        return labels
    by_member: dict[str, list[int]] = {m: [] for m in local_only}
    for idx, lbl in enumerate(labels):
        spk = getattr(lbl, "speaker", "")
        if spk in by_member:
            by_member[spk].append(idx)
    members = list(getattr(track, "members", None) or ())
    det_indices = [members.index(m) for m in detected]
    revised = list(labels)
    for member, indices in by_member.items():
        if len(indices) != 1:
            continue
        idx = indices[0]
        seg = segments[idx]
        if int(seg.end_time) - int(seg.start_time) >= 2000:
            continue
        span_scores = track.span_scores(seg.start_time / 1000.0, seg.end_time / 1000.0)
        ranked = sorted(((float(span_scores[k]), members[k]) for k in det_indices), reverse=True)
        if not ranked:
            continue
        top_score, top_member = ranked[0]
        second_score = ranked[1][0] if len(ranked) >= 2 else 0.0
        margin = max(0.0, top_score - second_score)
        revised[idx] = CueSpeaker(speaker=top_member, margin=min(margin, UNSURE_MARGIN - 0.01))
    return revised


def _suppress_music_segment_voiceprint_mislabels(
    work_paths: WorkPaths,
    segments: Sequence[Any],
    labels: list[CueSpeaker],
    track: Any,
    *,
    program: ProgramRules = GENERIC,
    explicit_indices: set[int] | None = None,
) -> list[CueSpeaker]:
    """Prevent external song vocals inside detected music segments from being forced onto enrolled hosts."""
    if program != GENERIC or not segments or not labels:
        return labels
    members = list(getattr(track, "members", None) or ())
    if OTHERS_SPEAKER not in members:
        return labels
    from modules.official.stage_export.review_bundle import detect_music_segments

    aligned_raw = read_json(work_paths.aligned_manifest, default=[])
    anomalies: list[dict[str, Any]] = []
    if isinstance(aligned_raw, list):
        for seg in aligned_raw:
            if not isinstance(seg, dict):
                continue
            state = str(seg.get("alignment_state") or "")
            if state != "completed":
                anomalies.append(
                    {
                        "s_ms": int(round(float(seg.get("global_start_time", 0.0) or 0.0) * 1000)),
                        "e_ms": int(round(float(seg.get("global_end_time", 0.0) or 0.0) * 1000)),
                        "state": state,
                    }
                )
    cues = [
        {
            "id": idx + 1,
            "layer": 0,
            "s_ms": int(seg.start_time),
            "e_ms": int(seg.end_time),
            "ja": str(seg.text or ""),
        }
        for idx, seg in enumerate(segments)
    ]
    music_segments = [m for m in detect_music_segments(cues, alignment_anomalies=anomalies) if not m.get("own_band_hint")]
    if not music_segments:
        return labels
    protected = explicit_indices or set()
    revised = list(labels)
    for idx, seg in enumerate(segments):
        if idx >= len(revised) or idx in protected:
            continue
        cur = revised[idx]
        if getattr(cur, "speaker", "") in ("", OTHERS_SPEAKER):
            continue
        mid_ms = (int(seg.start_time) + int(seg.end_time)) // 2
        inside_external_song = any(
            int(ms["s_ms"]) + 1000 <= mid_ms <= int(ms["e_ms"]) - 1000 for ms in music_segments
        )
        if inside_external_song and float(getattr(cur, "margin", 0.0) or 0.0) < 0.65:
            revised[idx] = CueSpeaker(speaker=OTHERS_SPEAKER, margin=0.0)
    return revised


def _derive_unresolved_cue_effects(work_paths: WorkPaths, segments: Sequence[Any]) -> list[str]:
    """Attach restrained `CHECK:...` ASS Effect tags only to objectively unresolved cues (never resolved suspects)."""
    if not segments:
        return []
    from modules.official.common.text_utils import has_asr_repetition_loop

    proofread_dir = work_paths.workdir / "experiments/mimo-proofread"
    s1_ids: set[str] = set()
    s1_path = proofread_dir / "mimo_stage1_text_suspect_report.json"
    if s1_path.is_file():
        s1_raw = read_json(s1_path, default=[])
        if isinstance(s1_raw, list):
            for row in s1_raw:
                if isinstance(row, dict):
                    for sid in row.get("suspect_ids") or ():
                        sid_s = str(sid).strip()
                        if sid_s:
                            s1_ids.add(sid_s)

    reviewed_ids: set[str] = set()
    s2_still_needs: set[str] = set()
    s2_path = proofread_dir / "mimo_stage2_nearby_audio_report.json"
    if s2_path.is_file():
        s2_raw = read_json(s2_path, default=[])
        if isinstance(s2_raw, list):
            for row in s2_raw:
                if not isinstance(row, dict):
                    continue
                if row.get("status") == "completed":
                    for tid in row.get("target_ids") or ():
                        tid_s = str(tid).strip()
                        if tid_s:
                            reviewed_ids.add(tid_s)
                for sugg in row.get("suggestions") or ():
                    if isinstance(sugg, dict) and sugg.get("needs_audio_review") is True:
                        sid_s = str(sugg.get("id") or "").strip()
                        if sid_s:
                            s2_still_needs.add(sid_s)

    unreviewed_s1 = s1_ids - reviewed_ids
    manifest_path = (
        work_paths.mimo_proofread_manifest
        if work_paths.mimo_proofread_manifest.is_file()
        else work_paths.translated_manifest
    )
    manifest = read_json(manifest_path, default={}) if manifest_path.is_file() else {}
    unresolved_spans: list[tuple[int, int, tuple[str, ...]]] = []
    if isinstance(manifest, dict):
        for raw_id, row in manifest.items():
            if not isinstance(row, dict):
                continue
            sid = str(raw_id).strip()
            try:
                s_ms = int(row.get("start_time", 0) or 0)
                e_ms = int(row.get("end_time", 0) or 0)
            except (TypeError, ValueError):
                continue
            if e_ms <= s_ms:
                continue
            orig = str(row.get("original_subtitle") or "").strip()
            trans = str(row.get("translated_subtitle") or "").strip()
            stypes = {str(t).strip() for t in (row.get("suspect_types") or ()) if str(t).strip()}
            tags: list[str] = []
            if orig and has_asr_repetition_loop(orig):
                tags.append("听辨存疑")
            elif orig and not trans:
                tags.append("听辨存疑")
            elif sid in s2_still_needs or sid in unreviewed_s1:
                if stypes & {"entity", "name"}:
                    tags.append("专名待核")
                else:
                    tags.append("听辨存疑")
            if tags:
                unresolved_spans.append((s_ms, e_ms, tuple(dict.fromkeys(tags))))

    if not unresolved_spans:
        return [""] * len(segments)

    effects: list[str] = []
    for seg in segments:
        s_ms = int(seg.start_time)
        e_ms = int(seg.end_time)
        dur = max(1, e_ms - s_ms)
        matched_tags: list[str] = []
        for us, ue, tags in unresolved_spans:
            ov = min(e_ms, ue) - max(s_ms, us)
            if ov <= 0:
                continue
            if ov / max(1, min(dur, ue - us)) >= 0.50:
                for tag in tags:
                    if tag not in matched_tags:
                        matched_tags.append(tag)
        effects.append(f"CHECK:{';'.join(matched_tags)}" if matched_tags else "")
    return effects


def _write_speaker_ass(
    work_paths: WorkPaths,
    asr_data: ASRData,
    speaker_enroll: str,
    *,
    min_margin: float = 0.1,
    program: ProgramRules = GENERIC,
    review_weights: str = "",
) -> bool:
    try:
        tokens = aligned_manifest_to_asr_data(work_paths, ASRData, ASRDataSeg).segments
        track = load_cached_speaker_track(
            work_paths.audio_path,
            work_paths.aligned_manifest.parent,
            speaker_enroll,
            speakers=None,
        )
        assigner = SpeakerAssigner.from_track(track, tokens, min_margin=min_margin)
        segments = list(asr_data.segments)
        norm_manifest = read_json(work_paths.normalized_manifest, default={})
        explicit_by_span: dict[tuple[int, int, str], str] = {}
        explicit_by_idx: dict[int, str] = {}
        if isinstance(norm_manifest, dict):
            norm_keys = sorted(
                (str(k) for k in norm_manifest if isinstance(norm_manifest.get(k), dict)),
                key=lambda k: (0, int(k)) if k.isdigit() else (1, k),
            )
            for idx, key in enumerate(norm_keys[: len(segments)]):
                row = norm_manifest.get(key) or {}
                explicit = str(row.get("speaker") or "").strip()
                if explicit:
                    explicit_by_idx[idx] = explicit
                    explicit_by_span[
                        (int(segments[idx].start_time), int(segments[idx].end_time), str(segments[idx].text or ""))
                    ] = explicit
        split_fn = getattr(assigner, "split_cues", None)
        handoff_cuts = 0
        if callable(split_fn) and segments:
            segments, handoff_cuts = split_fn(
                segments,
                lambda text, s_ms, e_ms: ASRDataSeg(text, s_ms, e_ms, ""),
                voice_runs=False,
                min_piece_ms=350,
                program=program,
            )
            if handoff_cuts > 0:
                min_dur_ms = 500
                for idx_d, seg_d in enumerate(segments):
                    if seg_d.end_time - seg_d.start_time >= min_dur_ms:
                        continue
                    nxt_s = segments[idx_d + 1].start_time if idx_d + 1 < len(segments) else seg_d.start_time + min_dur_ms
                    seg_d.end_time = max(seg_d.end_time, min(seg_d.start_time + min_dur_ms, nxt_s))
                    missing_d = min_dur_ms - (seg_d.end_time - seg_d.start_time)
                    if missing_d > 0:
                        prev_e = segments[idx_d - 1].end_time if idx_d > 0 else 0
                        seg_d.start_time = min(seg_d.start_time, max(prev_e, seg_d.start_time - missing_d))
                redistribute_zero_gap_short_display_durations(
                    segments,
                    DisplayDurationConfig(protected_short_min_duration=min_dur_ms, ordinary_subtitle_min_duration=min_dur_ms),
                )
                for idx_d in range(1, len(segments)):
                    cur_d = segments[idx_d]
                    prev_d = segments[idx_d - 1]
                    needed_d = min_dur_ms - (cur_d.end_time - cur_d.start_time)
                    if needed_d > 0 and prev_d.end_time == cur_d.start_time:
                        shift_d = min(needed_d, max(0, (prev_d.end_time - prev_d.start_time) - min_dur_ms))
                        if shift_d > 0:
                            prev_d.end_time -= shift_d
                            cur_d.start_time -= shift_d
        labels = list(assigner.label_cues(segments))
        labels = _demote_singleton_local_speakers(track, segments, labels)
        explicit_indices: set[int] = set()
        if handoff_cuts == 0:
            for idx, explicit in explicit_by_idx.items():
                if idx < len(labels):
                    labels[idx] = CueSpeaker(speaker=explicit, margin=max(labels[idx].margin, 1.0))
                    explicit_indices.add(idx)
        else:
            for idx, seg in enumerate(segments):
                explicit = explicit_by_span.get((int(seg.start_time), int(seg.end_time), str(seg.text or "")))
                if explicit:
                    labels[idx] = CueSpeaker(speaker=explicit, margin=max(labels[idx].margin, 1.0))
                    explicit_indices.add(idx)
        split_manifest = read_json(work_paths.split_manifest, default={})
        if isinstance(split_manifest, dict) and split_manifest:
            llm_entries: list[tuple[int, int, str]] = []
            for entry in split_manifest.values():
                if not isinstance(entry, dict) or entry.get("speaker_source") != "llm":
                    continue
                llm_speaker = str(entry.get("speaker") or "").strip()
                s_ms = int(entry.get("start_time", 0) or 0)
                e_ms = int(entry.get("end_time", 0) or 0)
                if llm_speaker and e_ms > s_ms:
                    llm_entries.append((s_ms, e_ms, llm_speaker))
            if llm_entries:
                for idx, seg in enumerate(segments):
                    if idx in explicit_indices:
                        continue
                    seg_s = int(seg.start_time)
                    seg_e = int(seg.end_time)
                    seg_dur = max(1, seg_e - seg_s)
                    exact = [spk for s_ms, e_ms, spk in llm_entries if s_ms == seg_s and e_ms == seg_e]
                    chosen_llm = ""
                    if len(exact) == 1:
                        chosen_llm = exact[0]
                    elif not exact:
                        overlaps = [
                            spk
                            for s_ms, e_ms, spk in llm_entries
                            if min(seg_e, e_ms) - max(seg_s, s_ms) > 0
                            and (min(seg_e, e_ms) - max(seg_s, s_ms)) / max(1, min(seg_dur, e_ms - s_ms)) >= 0.70
                        ]
                        if len(overlaps) == 1:
                            chosen_llm = overlaps[0]
                    if chosen_llm:
                        labels[idx] = CueSpeaker(speaker=chosen_llm, margin=max(labels[idx].margin, 0.5))
        labels = _suppress_music_segment_voiceprint_mislabels(
            work_paths,
            segments,
            labels,
            track,
            program=program,
            explicit_indices=explicit_indices,
        )
        overlay_cues = _load_overlay_cues(work_paths, segments)
        overlay_cues = resolve_same_speaker_overlay_conflicts(
            segments, labels, overlay_cues, assigner.members, min_margin=min_margin
        )
        if review_weights and len(track.members) >= 2 and list(assigner.members) == list(track.members):
            labels = _review_uncertain_speakers(
                work_paths, speaker_enroll, review_weights, track, segments, labels, overlay_cues, program
            )
        ass_config = load_enrollment(speaker_enroll).ass
        title = _load_project_metadata(work_paths).get("source_name", "") or work_paths.workdir.name
        cue_effects = _derive_unresolved_cue_effects(work_paths, segments)
        text = build_speaker_ass(
            segments,
            labels,
            members=assigner.members,
            ass_config=ass_config,
            title=title,
            overlay_cues=overlay_cues,
            cue_effects=cue_effects,
            program=program,
        )
        zh_text = build_speaker_ass(
            segments,
            labels,
            members=assigner.members,
            ass_config=ass_config,
            title=title,
            language_mode="zh",
            overlay_cues=overlay_cues,
            cue_effects=cue_effects,
            program=program,
        )
        ja_text = build_speaker_ass(
            segments,
            labels,
            members=assigner.members,
            ass_config=ass_config,
            title=title,
            language_mode="ja",
            overlay_cues=overlay_cues,
            cue_effects=cue_effects,
            program=program,
        )
    except Exception as exc:  # noqa: BLE001 - matching legacy optional ASS log behavior
        LOGGER.warning("Speaker ASS export skipped: %s", exc)
        return False
    path = _speaker_ass_path(work_paths)
    ensure_directory(path.parent)
    path.write_bytes(text.encode("utf-8"))
    export_dir = work_paths.workdir / "export"
    ensure_directory(export_dir)
    (export_dir / "subtitles.zh.ass").write_bytes(zh_text.encode("utf-8"))
    (export_dir / "subtitles.ja.ass").write_bytes(ja_text.encode("utf-8"))
    LOGGER.info("Wrote speaker-styled ASS: %s", path)
    return True


def _run_cmd_export(
    work_paths: WorkPaths,
    *,
    media_path: Path,
    speaker_enroll: str | None,
    program: ProgramRules = GENERIC,
    review_weights: str = "",
) -> int:
    gate_status = require_quality_gate_before_formal_output(work_paths)
    if gate_status != 0:
        return gate_status

    config = SubtitleConfig(
        max_subtitle_duration=6.0,
        min_subtitle_duration=1.0,
        max_chars_per_line_zh=18,
        max_chars_per_line_en=42,
        max_lines=2,
        pause_split_seconds=0.8,
    )
    transcripts = load_transcripts(
        work_paths.transcript_manifest,
        work_paths.transcript_checkpoint_path,
        work_paths.transcript_events_path,
    )
    write_transcript_text(work_paths.transcript_text, transcripts)

    for stale_ass in (
        _speaker_ass_path(work_paths),
        work_paths.workdir / "export/subtitles.zh.ass",
        work_paths.workdir / "export/subtitles.ja.ass",
    ):
        if stale_ass.exists():
            stale_ass.unlink()

    optimizer_asr_data = load_optimizer_export_source("normalized", work_paths)
    export_path_str = str(work_paths.workdir / "export/subtitles.srt")
    if optimizer_asr_data is not None:
        ensure_directory(work_paths.subtitles_srt.parent)
        work_paths.subtitles_srt.write_text(optimizer_asr_data.to_srt(), encoding="utf-8", newline="\n")
        export_dir = work_paths.workdir / "export"
        ensure_directory(export_dir)
        (export_dir / "subtitles.zh.srt").write_text(
            optimizer_asr_data.to_srt(language_mode="zh"), encoding="utf-8", newline="\n"
        )
        (export_dir / "subtitles.ja.srt").write_text(
            optimizer_asr_data.to_srt(language_mode="ja"), encoding="utf-8", newline="\n"
        )
        if speaker_enroll:
            _write_speaker_ass(work_paths, optimizer_asr_data, speaker_enroll,
                               program=program, review_weights=review_weights)
        ready = _finalize_exports(
            work_paths,
            format_name="srt",
            export_mode="custom",
            export_path_str=export_path_str,
            program=program,
            media_path=media_path,
        )
        write_progress(
            work_paths,
            stage="export",
            status="running",
            done=len(ready),
            total=1,
            current=", ".join(ready),
            summary=f"exported {', '.join(ready) if ready else 'no subtitle files'}",
        )
        return 0

    aligned = load_aligned_segments(
        work_paths.aligned_manifest,
        work_paths.aligned_checkpoint_path,
        work_paths.aligned_events_path,
    )
    cues = build_cues_from_aligned_segments(aligned, config) if aligned else build_coarse_cues_from_transcripts(transcripts, config)
    if not cues:
        write_progress(
            work_paths,
            stage="export",
            status="running",
            done=0,
            total=1,
            current="transcript.txt",
            summary="No timestamped cues available",
        )
        return 0 if work_paths.transcript_text.exists() else 1

    ensure_directory(work_paths.subtitles_srt.parent)
    work_paths.subtitles_srt.write_text(export_srt(cues), encoding="utf-8")
    ready = _finalize_exports(
        work_paths,
        format_name="srt",
        export_mode="custom",
        export_path_str=export_path_str,
        program=program,
        media_path=media_path,
    )
    write_progress(
        work_paths,
        stage="export",
        status="running",
        done=len(ready),
        total=1,
        current=", ".join(ready),
        summary=f"exported {', '.join(ready) if ready else 'no subtitle files'}",
    )
    return 0


class Implementation:
    def __init__(self, settings):
        self.role = settings.get("role", "export")
        self.settings = settings

    def invoke(self, operation, arguments, api):
        if operation != "run":
            raise ModuleError("UnknownOperation", operation)
        work = ensure_work_inside_project(arguments["work"])
        paths = WorkPaths.from_workdir(work)
        speaker_enroll = arguments.get("speaker") or None
        ass_reference = arguments.get("ass_reference") or None

        source = export_source(work)
        media_path = Path(source["media_path"]).resolve() if source else (work / "audio.wav").resolve()

        if speaker_enroll:
            # Verify cached speaker scores exist and match audio & enrollment before export.
            load_cached_speaker_track(
                paths.audio_path,
                paths.aligned_manifest.parent,
                speaker_enroll,
                speakers=None,
            )

        review_path = work / "reports/cue_speaker_review.json"
        review_path.unlink(missing_ok=True)
        code = _run_cmd_export(paths, media_path=media_path, speaker_enroll=speaker_enroll,
                               program=task_program(api), review_weights=config_entry(api, "speaker_review_weights", ""))
        result_path = work / "export/subtitles.srt"

        if speaker_enroll and not (work / "export/subtitles.ass").is_file():
            raise RuntimeError("speaker ASS not produced")

        if code == 0:
            set_ass_canvas(work, source)
            ass_src = work / "export/subtitles.ass"
            if ass_src.is_file():
                try:
                    snapshot_glossary(work, config_entry(api, "glossary", ""), task_program(api))
                    build_review_bundle_zip(
                        work.parent, output_zip=work / "export/review_bundle.zip", ass_path=ass_src,
                        audio_mode="full" if paths.audio_path.is_file() else "none",
                    )
                except Exception as exc:  # Optional handoff must never block core exports.
                    LOGGER.warning("Review bundle export skipped: %s", exc)
            if ass_reference:
                reference = Path(ass_reference).resolve()
                if not reference.is_file():
                    raise ValueError("ASS reference missing")
                styles = sorted(
                    {
                        parts[3].strip()
                        for line in reference.read_text(encoding="utf-8-sig").splitlines()
                        if line.startswith("Dialogue:")
                        for parts in [line.split(",", 9)]
                        if len(parts) == 10 and parts[3].strip()
                    }
                )
                if not styles:
                    raise ValueError("ASS reference has no dialogue styles")
                ass_code = run_ass_quality(
                    paths,
                    ass_path=reference,
                    source="aligned",
                    include_styles=tuple(styles),
                    exclude_style_prefixes=("OP", "ED"),
                    window_ms=1200,
                    diagnostic_window_ms=8000,
                    low_score_threshold=0.45,
                    fail_score_threshold=0.20,
                    max_cases=30,
                )
                if ass_code not in (0, 1):
                    raise RuntimeError("ASS quality command failed")

            quality_code, _ = run_quality_gate(paths, include_export=True, require_srt=True)
            if quality_code != 0:
                code = quality_code

        if not result_path.is_file() or result_path.stat().st_size == 0:
            raise RuntimeError("export produced no business artifact")
        quality_path = paths.final_quality_report
        if not quality_path.is_file():
            raise RuntimeError("post-export quality report missing")

        review = read_json(review_path, default={})
        report = {
            "stage": "export",
            "returncode": code,
            "cue_speaker_review": {k: review[k] for k in ("status", "checked", "applied", "error_type") if k in review},
            "artifact": str(result_path),
            "post_export_quality": json.loads(quality_path.read_text(encoding="utf-8")),
            "ass_reference": "provided" if ass_reference else "not provided; ASS check may be skipped",
            "legacy_ass_similarity": {
                "source": "aligned",
                "granularity": "reference dialogue versus aligned segment",
                "purpose": "existing production check; not final subtitle quality",
                "status": "preserved" if ass_reference else "NOT_ASSESSED",
            },
            "human_reference_diagnostic": (
                human_reference_diagnostic(work, Path(ass_reference).resolve())
                if ass_reference
                else {"verdict": "NOT_ASSESSED: no reference"}
            ),
        }
        return {"report": report}, []
