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

from host.contracts import ModuleError
from modules.official.common.align_validation import aligned_manifest_to_asr_data
from modules.official.common.asr_data import ASRData, ASRDataSeg, load_optimizer_export_source
from modules.official.common.config_helpers import PROJECT_ROOT, ensure_work_inside_project
from modules.official.common.models import WorkPaths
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
from modules.official.stage_export.speaker_export import (
    CueSpeaker,
    SpeakerAssigner,
    build_speaker_ass,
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
    out: list[tuple[ASRDataSeg, CueSpeaker]] = []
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
        out.append((ASRDataSeg(orig_disp, s_ms, e_ms, trans_disp), CueSpeaker(speaker, 0.8)))
    return out


def _write_speaker_ass(
    work_paths: WorkPaths,
    asr_data: ASRData,
    speaker_enroll: str,
    *,
    min_margin: float = 0.1,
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
        labels = list(assigner.label_cues(segments))
        norm_manifest = read_json(work_paths.normalized_manifest, default={})
        explicit_indices: set[int] = set()
        if isinstance(norm_manifest, dict):
            norm_keys = sorted(
                (str(k) for k in norm_manifest if isinstance(norm_manifest.get(k), dict)),
                key=lambda k: (0, int(k)) if k.isdigit() else (1, k),
            )
            for idx, key in enumerate(norm_keys[: len(labels)]):
                explicit = str((norm_manifest.get(key) or {}).get("speaker") or "").strip()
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
        overlay_cues = _load_overlay_cues(work_paths, segments)
        ass_config = load_enrollment(speaker_enroll).ass
        title = _load_project_metadata(work_paths).get("source_name", "") or work_paths.workdir.name
        text = build_speaker_ass(
            segments,
            labels,
            members=assigner.members,
            ass_config=ass_config,
            title=title,
            overlay_cues=overlay_cues,
        )
        zh_text = build_speaker_ass(
            segments,
            labels,
            members=assigner.members,
            ass_config=ass_config,
            title=title,
            language_mode="zh",
            overlay_cues=overlay_cues,
        )
        ja_text = build_speaker_ass(
            segments,
            labels,
            members=assigner.members,
            ass_config=ass_config,
            title=title,
            language_mode="ja",
            overlay_cues=overlay_cues,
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
            _write_speaker_ass(work_paths, optimizer_asr_data, speaker_enroll)
        ready = _finalize_exports(
            work_paths,
            format_name="srt",
            export_mode="custom",
            export_path_str=export_path_str,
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

        code = _run_cmd_export(paths, media_path=media_path, speaker_enroll=speaker_enroll)
        result_path = work / "export/subtitles.srt"

        if speaker_enroll and not (work / "export/subtitles.ass").is_file():
            raise RuntimeError("speaker ASS not produced")

        if code == 0:
            set_ass_canvas(work, source)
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

        report = {
            "stage": "export",
            "returncode": code,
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
