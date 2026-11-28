"""Post-completion subtitle review view, short WAV clip extraction, and fast re-export."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

MAX_EDIT_TEXT_LEN = 500
MAX_EDIT_BATCH = 2000
MAX_CLIP_SPAN_MS = 30000


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _sorted_cue_keys(manifest: dict[str, Any]) -> list[str]:
    return sorted(
        (str(k) for k in manifest if isinstance(manifest.get(k), dict)),
        key=lambda k: (0, int(k)) if k.isdigit() else (1, k),
    )


def _load_manifest_with_srt_fallback(work: Path) -> tuple[dict[str, Any], bool]:
    manifest = _read_json(work / "normalized_segments.json")
    if isinstance(manifest, dict) and manifest:
        return manifest, True
    srt_path = work / "export/subtitles.srt"
    if not srt_path.is_file():
        return {}, False
    from modules.official.common.asr_data import ASRData

    asr = ASRData.from_subtitle_file(str(srt_path))
    return asr.to_json(), False


def _speaker_lookup_by_cue(work: Path, keys: list[str], manifest: dict[str, Any]) -> dict[str, str]:
    speakers: dict[str, str] = {}
    for k in keys:
        spk = str((manifest.get(k) or {}).get("speaker") or "").strip()
        if spk:
            speakers[k] = spk
    translated = _read_json(work / "translated_segments.json", default={})
    if isinstance(translated, dict) and translated:
        by_time: dict[tuple[int, int], str] = {}
        for item in translated.values():
            if isinstance(item, dict) and item.get("speaker"):
                by_time[(int(item.get("start_time", 0)), int(item.get("end_time", 0)))] = str(item["speaker"]).strip()
        for k in keys:
            if k in speakers:
                continue
            item = manifest[k]
            spk = str((translated.get(k) or {}).get("speaker") or "").strip() if isinstance(translated.get(k), dict) else ""
            if not spk:
                spk = by_time.get((int(item.get("start_time", 0)), int(item.get("end_time", 0))), "")
            if spk:
                speakers[k] = spk
    return speakers


def _clip_source_available(run_dir: Path, upload_dir: Path | None) -> bool:
    if (run_dir / "work/audio.wav").is_file():
        return True
    if upload_dir is not None and upload_dir.is_dir():
        return any(p.is_file() for p in upload_dir.glob("media.*"))
    return False


def build_review_payload(run_dir: Path, job_config_path: Path | None = None, upload_dir: Path | None = None) -> dict[str, Any]:
    """Assemble per-cue review metadata including AI audio changes and flagged suspects."""
    work = run_dir / "work"
    manifest, _ = _load_manifest_with_srt_fallback(work)
    keys = _sorted_cue_keys(manifest)
    initial_manifest = _read_json(work / "normalized_segments.initial.json", default={})
    translated = _read_json(work / "translated_segments.json", default={})
    stage2 = _read_json(work / "experiments/mimo-proofread/mimo_stage2_nearby_audio_report.json", default=[])
    manual = _read_json(work / "reports/manual_edits.json", default={})
    quality = _read_json(work / "final_quality.json", default=None)

    enrolled_members: list[str] = []
    if job_config_path is not None and job_config_path.is_file():
        cfg = _read_json(job_config_path, default={})
        enroll_path = Path(str(((cfg or {}).get("config") or {}).get("enrollment") or ""))
        if enroll_path.is_file():
            enroll_data = _read_json(enroll_path, default={})
            if isinstance(enroll_data, dict) and isinstance(enroll_data.get("members"), dict):
                enrolled_members = sorted(str(m) for m in enroll_data["members"])

    stage2_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(stage2, list):
        for row in stage2:
            if isinstance(row, dict) and row.get("id") is not None:
                stage2_by_id[str(row["id"])] = row

    edited_ids = set(str(x) for x in ((manual or {}).get("edited_ids") or []))
    cue_speakers = _speaker_lookup_by_cue(work, keys, manifest)

    cues: list[dict[str, Any]] = []
    ai_modified_count = 0
    flagged_count = 0
    user_edited_count = 0
    for k in keys:
        item = manifest[k]
        tr_item = translated.get(k) if isinstance(translated, dict) and isinstance(translated.get(k), dict) else {}
        s2_item = stage2_by_id.get(k, {})
        applied = s2_item.get("applied_evidence") if isinstance(s2_item.get("applied_evidence"), dict) else {}
        applied_self = applied.get(k) if isinstance(applied.get(k), dict) else {}
        rejections = s2_item.get("rejections") if isinstance(s2_item.get("rejections"), list) else []
        suggestions = s2_item.get("suggestions") if isinstance(s2_item.get("suggestions"), list) else []

        ai_modified = bool(applied_self)
        before_orig = str(applied_self.get("before_original") or tr_item.get("original_subtitle") or "")
        before_trans = str(applied_self.get("before_translation") or tr_item.get("translated_subtitle") or "")
        ai_reason = str(applied_self.get("reason") or "")
        ai_conf = applied_self.get("confidence")

        flag_reasons: list[str] = []
        sug_orig = ""
        sug_trans = ""
        if rejections:
            first_rej = rejections[0] if isinstance(rejections[0], dict) else {}
            reason_code = str(first_rej.get("reason") or "rejected_suggestion")
            flag_reasons.append(f"守卫拦截: {reason_code}")
            sug_item = first_rej.get("suggestion") if isinstance(first_rej.get("suggestion"), dict) else {}
            sug_orig = str(sug_item.get("suggested_original") or "")
            sug_trans = str(sug_item.get("suggested_translation") or "")
        if not ai_modified and suggestions:
            for s in suggestions:
                if isinstance(s, dict) and (s.get("needs_audio_review") or float(s.get("confidence") or 1.0) < 0.85):
                    r = str(s.get("reason") or "需复核")
                    if r not in flag_reasons:
                        flag_reasons.append(r)
                    if not sug_orig:
                        sug_orig = str(s.get("suggested_original") or "")
                    if not sug_trans:
                        sug_trans = str(s.get("suggested_translation") or "")
        if not ai_modified and tr_item.get("needs_audio_review") and not s2_item:
            flag_reasons.append(str(tr_item.get("suspect_reason") or "待音频复核"))

        init_item = initial_manifest.get(k) if isinstance(initial_manifest, dict) and isinstance(initial_manifest.get(k), dict) else None
        user_edited = (k in edited_ids) or (
            init_item is not None
            and (
                str(init_item.get("original_subtitle") or "") != str(item.get("original_subtitle") or "")
                or str(init_item.get("translated_subtitle") or "") != str(item.get("translated_subtitle") or "")
            )
        )
        flagged = bool(flag_reasons)
        if ai_modified:
            ai_modified_count += 1
        if flagged:
            flagged_count += 1
        if user_edited:
            user_edited_count += 1

        cues.append(
            {
                "id": k,
                "start_ms": int(item.get("start_time", 0)),
                "end_ms": int(item.get("end_time", 0)),
                "speaker": cue_speakers.get(k, ""),
                "original_subtitle": str(item.get("original_subtitle") or ""),
                "translated_subtitle": str(item.get("translated_subtitle") or ""),
                "ai_modified": ai_modified,
                "before_original": before_orig if ai_modified else "",
                "before_translation": before_trans if ai_modified else "",
                "ai_reason": ai_reason,
                "ai_confidence": ai_conf,
                "flagged": flagged,
                "flag_reason": "; ".join(flag_reasons),
                "suggested_original": sug_orig,
                "suggested_translation": sug_trans,
                "user_edited": user_edited,
            }
        )

    return {
        "quality": {k: quality[k] for k in ("status", "overall", "verdict", "manual_edits") if isinstance(quality, dict) and k in quality}
        if isinstance(quality, dict)
        else None,
        "audio_available": _clip_source_available(run_dir, upload_dir),
        "speakers": [*enrolled_members, *(["others"] if "others" not in enrolled_members else [])],
        "summary": {
            "total": len(cues),
            "ai_modified": ai_modified_count,
            "flagged": flagged_count,
            "user_edited": user_edited_count,
        },
        "cues": cues,
    }


def extract_audio_clip_wav(
    run_dir: Path,
    upload_dir: Path | None,
    start_ms: int,
    end_ms: int,
    *,
    pad_ms: int = 250,
) -> bytes:
    """Slice one short subtitle audio clip as 16-bit WAV bytes."""
    if start_ms < 0 or end_ms <= start_ms or (end_ms - start_ms) > MAX_CLIP_SPAN_MS:
        raise ValueError("invalid_clip_range")
    source = run_dir / "work/audio.wav"
    if not source.is_file() and upload_dir is not None and upload_dir.is_dir():
        found = next((p for p in sorted(upload_dir.glob("media.*")) if p.is_file()), None)
        if found is not None:
            source = found
    if not source.is_file():
        raise FileNotFoundError("clip_audio_unavailable")

    clip_start = max(0, start_ms - max(0, pad_ms))
    clip_end = end_ms + max(0, pad_ms)

    if source.suffix.lower() == ".wav":
        try:
            with wave.open(str(source), "rb") as reader:
                nch = reader.getnchannels()
                sw = reader.getsampwidth()
                rate = reader.getframerate()
                total_frames = reader.getnframes()
                f0 = max(0, min(total_frames, int(clip_start * rate / 1000)))
                f1 = max(f0 + 1, min(total_frames, int(clip_end * rate / 1000)))
                reader.setpos(f0)
                frames = reader.readframes(f1 - f0)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as writer:
                writer.setnchannels(nch)
                writer.setsampwidth(sw)
                writer.setframerate(rate)
                writer.writeframes(frames)
            return buf.getvalue()
        except wave.Error:
            pass

    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{clip_start / 1000.0:.3f}",
            "-t",
            f"{(clip_end - clip_start) / 1000.0:.3f}",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            "-f",
            "wav",
            "pipe:1",
        ],
        capture_output=True,
        timeout=30,
        check=True,
    )
    return proc.stdout


def _validate_edit_text(value: Any, field: str, max_len: int = MAX_EDIT_TEXT_LEN) -> str:
    if not isinstance(value, str) or len(value) > max_len or "\x00" in value:
        raise ValueError(f"invalid_{field}")
    return value.strip()


def apply_cue_edits_and_reexport(
    run_dir: Path,
    job_config_path: Path | None,
    edits: Any,
) -> dict[str, Any]:
    """Persist user cue edits to normalized_segments.json and deterministically re-export SRT/ASS."""
    if not isinstance(edits, list) or not edits or len(edits) > MAX_EDIT_BATCH:
        raise ValueError("invalid_edits")
    work = run_dir / "work"
    manifest, from_json = _load_manifest_with_srt_fallback(work)
    if not manifest:
        raise ValueError("manifest_not_found")

    initial_backup = work / "normalized_segments.initial.json"
    if from_json and not initial_backup.exists() and (work / "normalized_segments.json").is_file():
        shutil.copy2(work / "normalized_segments.json", initial_backup)

    changed_ids: list[str] = []
    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError("invalid_edit_item")
        cid = str(edit.get("id") or "")
        if cid not in manifest or not isinstance(manifest[cid], dict):
            raise ValueError("unknown_cue_id")
        target = manifest[cid]
        dirty = False
        if "original_subtitle" in edit:
            val = _validate_edit_text(edit["original_subtitle"], "original_subtitle")
            if not val:
                raise ValueError("empty_original_subtitle")
            if val != str(target.get("original_subtitle") or ""):
                target["original_subtitle"] = val
                dirty = True
        if "translated_subtitle" in edit:
            val = _validate_edit_text(edit["translated_subtitle"], "translated_subtitle")
            if not val:
                raise ValueError("empty_translated_subtitle")
            if val != str(target.get("translated_subtitle") or ""):
                target["translated_subtitle"] = val
                dirty = True
        if "speaker" in edit:
            val = _validate_edit_text(edit["speaker"], "speaker", max_len=80)
            if val != str(target.get("speaker") or ""):
                target["speaker"] = val
                dirty = True
        if dirty and cid not in changed_ids:
            changed_ids.append(cid)

    _write_json_atomic(work / "normalized_segments.json", manifest)

    from modules.official.common.align_validation import aligned_manifest_to_asr_data
    from modules.official.common.asr_data import ASRData, ASRDataSeg
    from modules.official.common.models import WorkPaths
    from modules.official.stage_export.operations import export_source, set_ass_canvas
    from modules.official.stage_export.speaker_export import (
        CueSpeaker,
        SpeakerAssigner,
        build_speaker_ass,
        load_cached_speaker_track,
        load_enrollment,
    )

    paths = WorkPaths.from_workdir(work)
    asr_data = ASRData.from_json(manifest)
    srt_text = asr_data.to_srt()
    paths.normalized_srt.write_text(srt_text, encoding="utf-8", newline="\n")
    (work / "export").mkdir(parents=True, exist_ok=True)
    export_srt = work / "export/subtitles.srt"
    export_srt.write_text(srt_text, encoding="utf-8", newline="\n")
    paths.subtitles_srt.write_text(srt_text, encoding="utf-8", newline="\n")

    enroll_path = None
    if job_config_path is not None and job_config_path.is_file():
        cfg = _read_json(job_config_path, default={})
        raw_enroll = ((cfg or {}).get("config") or {}).get("enrollment")
        if isinstance(raw_enroll, str) and raw_enroll and Path(raw_enroll).is_file():
            enroll_path = Path(raw_enroll)

    if enroll_path is not None:
        enrollment = load_enrollment(enroll_path)
        keys = _sorted_cue_keys(manifest)
        cue_speakers = _speaker_lookup_by_cue(work, keys, manifest)
        segments = list(asr_data.segments)
        labels = None
        if paths.aligned_manifest.is_file() and (work / "speaker_scores.npz").is_file():
            try:
                tokens = aligned_manifest_to_asr_data(paths, ASRData, ASRDataSeg).segments
                track = load_cached_speaker_track(paths.audio_path, paths.aligned_manifest.parent, enroll_path, speakers=None)
                assigner = SpeakerAssigner.from_track(track, tokens)
                labels = list(assigner.label_cues(segments))
            except Exception:
                labels = None
        if labels is None:
            labels = [
                CueSpeaker(speaker=cue_speakers.get(k, ""), margin=1.0 if cue_speakers.get(k) else 0.0)
                for k in keys[: len(segments)]
            ]
        else:
            for idx, k in enumerate(keys[: len(labels)]):
                explicit_spk = str((manifest.get(k) or {}).get("speaker") or "").strip()
                if explicit_spk:
                    labels[idx] = CueSpeaker(speaker=explicit_spk, margin=1.0)
        ass_text = build_speaker_ass(
            segments,
            labels,
            members=getattr(assigner, "members", enrollment.members) if "assigner" in locals() else enrollment.members,
            ass_config=enrollment.ass,
            title=str((_read_json(paths.project_metadata, default={}) or {}).get("source_name") or work.name),
        )
        ass_bytes = ass_text.encode("utf-8")
        paths.subtitles_srt.with_suffix(".ass").write_bytes(ass_bytes)
        (work / "export/subtitles.ass").write_bytes(ass_bytes)
        set_ass_canvas(work, export_source(work))

    manual_path = work / "reports/manual_edits.json"
    prev_manual = _read_json(manual_path, default={})
    prev_ids = list((prev_manual or {}).get("edited_ids") or [])
    merged_ids = sorted(set(prev_ids) | set(changed_ids), key=lambda k: (0, int(k)) if k.isdigit() else (1, k))
    _write_json_atomic(
        manual_path,
        {"edited_ids": merged_ids, "updated_at": time.time(), "last_batch": changed_ids},
    )

    quality_data = _read_json(work / "final_quality.json", default=None)
    if isinstance(quality_data, dict):
        quality_data["manual_edits"] = len(merged_ids)
        _write_json_atomic(work / "final_quality.json", quality_data)

    return {
        "updated": len(changed_ids),
        "total_edited": len(merged_ids),
        "quality": {k: quality_data[k] for k in ("status", "overall", "verdict", "manual_edits") if isinstance(quality_data, dict) and k in quality_data}
        if isinstance(quality_data, dict)
        else None,
    }
