"""Build zero-redundancy handoff ZIP bundles for external Codex second-pass review."""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import wave
import zipfile
from pathlib import Path
from typing import Any

from modules.official.common.program_rules import GENERIC, ProgramRules, program_rules
from modules.official.common.text_utils import to_kana_reading
from modules.official.stage_export.reference_diagnostic import speaker as style_speaker
from modules.official.stage_export.review_bundle_evidence import (
    _ASR_REPETITION_LOOP_RE,
    _MIXED_INTERJECTION_RE,
    _UNISON_HINT_RE,
    _build_overlap_hotspots,
    _extract_entity_consistency,
    _extract_speaker_anchors,
    _fmt_ms,
    _in_music_segments,
    _kana_containment_ratio,
    _load_aligned_data,
    _load_cue_speaker_review,
    _load_overlap_rescan_spans,
    _load_secondary_words,
    _load_speaker_scores,
    _load_stage2_evidence,
    _parse_ass_cues,
    _sec_span,
    _speaker_label,
    _ts_to_ms,
    _word_timings_span,
    detect_music_segments,
)
from modules.official.stage_export.review_bundle_templates import (
    _REVIEW_PROMPT_MD,
    _STANDALONE_LISTEN_PY,
)

VALID_AUDIO_MODES = frozenset({"clips", "full", "none"})

def _resolve_ass_path(run_dir: Path, ass_path: Path | None) -> Path:
    if ass_path is not None:
        if not ass_path.is_file():
            raise FileNotFoundError(str(ass_path))
        return ass_path
    for cand in (run_dir / "work/export/subtitles.ass", run_dir / "work/subtitles.ass"):
        if cand.is_file():
            return cand
    raise FileNotFoundError("work/export/subtitles.ass")


def snapshot_glossary(work: Path, override: str | None, program: ProgramRules) -> None:
    """Freeze the selected CSV (or episode auto_glossary.csv) for both the initial ZIP and later downloads."""
    value = str(override or "").strip()
    source = Path(value) if value else program.glossary
    target = work / "export/review_glossary.csv"
    auto_csv = work / "auto_glossary.csv"
    if value.lower() == "none" or not source or not source.is_file():
        if auto_csv.is_file() and auto_csv.stat().st_size > 24:
            target.write_bytes(auto_csv.read_bytes())
        else:
            target.write_bytes(b"group,source,target,note\n")
    elif source.suffix.lower() == ".csv":
        target.write_bytes(source.read_bytes())
    else:
        from modules.official.resources_llm.glossary import read_glossary

        entries = read_glossary(source)
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("group", "source", "target", "note"))
            writer.writerows((e.group, e.source, e.target, e.note) for e in entries)


def _resolve_glossary_path(run_dir: Path, glossary_path: Path | None, program: ProgramRules) -> Path | None:
    if glossary_path is not None and glossary_path.is_file():
        return glossary_path
    auto_csv = run_dir / "work/auto_glossary.csv"
    for cand in (
        run_dir / "work/export/review_glossary.csv",
        auto_csv,
        run_dir / "work/glossary.csv",
        run_dir / "glossary.csv",
        run_dir / "library/glossary.csv",
    ):
        if cand.is_file():
            if cand.name == "review_glossary.csv" and cand.stat().st_size <= 24 and auto_csv.is_file() and auto_csv.stat().st_size > 24:
                return auto_csv
            return cand
    return program.glossary


def _load_program_memory_flags(run_dir: Path) -> list[dict[str, Any]]:
    for cand in (run_dir / "work/program_memory_flags.json", run_dir / "work/normalized_flags.json"):
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    return raw[:30]
            except Exception:
                pass
    return []


def _slice_wav_bytes(wf: wave.Wave_read, s_ms: int, e_ms: int, pad_ms: int = 800) -> bytes:
    sr = wf.getframerate()
    nch = wf.getnchannels()
    sw = wf.getsampwidth()
    total = wf.getnframes()
    p0 = max(0, int((s_ms - pad_ms) * sr / 1000))
    p1 = min(total, int((e_ms + pad_ms) * sr / 1000))
    wf.setpos(p0)
    pcm = wf.readframes(max(0, p1 - p0))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as ow:
        ow.setnchannels(nch)
        ow.setsampwidth(sw)
        ow.setframerate(sr)
        ow.writeframes(pcm)
    return buf.getvalue()


def _encode_compact_mp3(audio_wav: Path) -> bytes | None:
    """Encode 16kHz mono 48kbps MP3 from work/audio.wav for self-contained full-audio review bundles."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not audio_wav.is_file():
        return None
    try:
        proc = subprocess.run(
            [
                ffmpeg, "-nostdin", "-v", "error",
                "-i", str(audio_wav),
                "-ac", "1", "-ar", "16000", "-b:a", "48k", "-compression_level", "7",
                "-f", "mp3", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=180,
            check=True,
        )
        return proc.stdout if proc.stdout else None
    except Exception:
        return None


def build_review_bundle_zip(
    run_dir: Path,
    *,
    output_zip: Path | None = None,
    ass_path: Path | None = None,
    glossary_path: Path | None = None,
    audio_mode: str = "clips",
    max_clips: int = 24,
) -> bytes:
    """Build a zero-redundancy, self-contained ZIP handoff package for autonomous Codex review."""
    norm_audio = str(audio_mode or "clips").strip().lower()
    if norm_audio not in VALID_AUDIO_MODES:
        raise ValueError(f"Unsupported review_bundle audio_mode: {audio_mode!r}")

    resolved_ass = _resolve_ass_path(run_dir, ass_path)
    try:
        proj_meta = json.loads((run_dir / "work/project.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        proj_meta = {}
    program = program_rules(proj_meta.get("content_context"))
    resolved_glossary = _resolve_glossary_path(run_dir, glossary_path, program)
    styles, cues, title = _parse_ass_cues(resolved_ass)
    words = _load_secondary_words(run_dir)
    aligned_tokens, alignment_anomalies = _load_aligned_data(run_dir)
    spk_meta, spk_scores, purity_by_cue, duration_s = _load_speaker_scores(run_dir, cues)
    stage2_summary, stage2_notes = _load_stage2_evidence(run_dir)
    cue_speaker_review = _load_cue_speaker_review(run_dir)
    rescan_spans = _load_overlap_rescan_spans(run_dir)

    l1_cues = [c for c in cues if c["layer"] == 1]
    scored_candidates: list[tuple[float, dict[str, Any], list[str], str]] = []
    dual_asr_diffs: list[dict[str, Any]] = []
    borderline_scores: dict[str, dict[str, float]] = {}

    for cue in cues:
        cid = cue["id"]
        sc = spk_scores.get(cid, {})
        vals = sorted(sc.values(), reverse=True)
        gap = (vals[0] - vals[1]) if len(vals) >= 2 else 1.0
        if sc and ("待确认" in cue["name"] or cue["name"] == "齐声" or cue["layer"] == 1 or gap < 0.12):
            borderline_scores[str(cid)] = sc

        ja = cue["ja"] or cue["zh"]
        if not ja or "@" in ja or to_kana_reading(ja) in {"", "うん", "うんうん", "はい", "そう"}:
            continue
        dur = max(0, cue["e_ms"] - cue["s_ms"])
        alt_strict = _sec_span(words, cue["s_ms"], cue["e_ms"])
        alt = _sec_span(words, max(0, cue["s_ms"] - 200), cue["e_ms"] + 200)
        ja_no_ascii = re.sub(r"[A-Za-z0-9._+\-']+", "", ja)
        ja_kana_len = len(to_kana_reading(ja_no_ascii))
        sim = _kana_containment_ratio(ja_no_ascii, alt or alt_strict) if ja_kana_len >= 4 else 1.0

        if alt and dur >= 700 and sim < 0.72 and ja_kana_len >= 5:
            dual_asr_diffs.append(
                {
                    "id": cid,
                    "time": f"{_fmt_ms(cue['s_ms'])}-{_fmt_ms(cue['e_ms'])}",
                    "qwen3_alt": alt,
                }
            )

        reasons: list[str] = []
        pri = 0.0
        if alt and dur >= 700 and sim < 0.72 and ja_kana_len >= 5:
            pri += (1.0 - sim) * 5.0
            reasons.append(f"dual_asr_div({sim:.2f})")
        if re.search(r"[ァ-ヴー]{4,}", ja) and alt and sim < 0.78:
            pri += 2.4
            reasons.append("katakana_term_check")
        if "待确认" in cue["name"] and dur >= 1100:
            pri += 2.0 + max(0.0, 0.15 - gap) * 10.0
            reasons.append(f"pending_spk(gap={gap:.3f})")
        unison_hint = _UNISON_HINT_RE.search(ja) or any(word in ja for word in program.unison_hints)
        if unison_hint and (cue["name"] == "齐声" or "待确认" in cue["name"]) and dur >= 800:
            pri += 1.8
            reasons.append("unison_boundary_check")
        if _MIXED_INTERJECTION_RE.search(ja) and dur >= 1800:
            pri += 4.5
            reasons.append("possible_overlap_mix")
        if cue["layer"] == 0 and any(min(cue["e_ms"], o["e_ms"]) - max(cue["s_ms"], o["s_ms"]) >= 300 for o in l1_cues):
            pri += 1.6
            reasons.append("near_l1_overlap")
        if re.search(r"[『「《][^』」》]*$|^[^『「《]*[』」》]", ja):
            pri += 2.5
            reasons.append("quote_balance_check")
        if _ASR_REPETITION_LOOP_RE.search(ja):
            pri += 4.2
            reasons.append("asr_repetition_loop")
        if (not cue.get("has_bilingual", True)) or (cue.get("has_bilingual", True) and (not cue["zh"] or not cue["ja"])):
            pri += 5.0
            reasons.append("missing_translation")

        if pri >= 1.8:
            scored_candidates.append((pri, cue, reasons, alt))

    scored_candidates.sort(key=lambda row: (-row[0], row[1]["s_ms"]))
    chosen_queue: list[dict[str, Any]] = []
    used_spans: list[tuple[int, int]] = []
    audio_wav = run_dir / "work/audio.wav"
    full_mp3_bytes = _encode_compact_mp3(audio_wav) if (norm_audio == "full" and audio_wav.is_file()) else None
    effective_audio_mode = "full" if full_mp3_bytes else ("clips" if (norm_audio in {"clips", "full"} and audio_wav.is_file()) else "none")
    has_clips = effective_audio_mode == "clips"

    for pri, cue, reasons, alt in scored_candidates:
        if len(chosen_queue) >= max(0, int(max_clips)):
            break
        if any(min(cue["e_ms"], ue) - max(cue["s_ms"], us) > 600 for us, ue in used_spans):
            continue
        cid = cue["id"]
        entry: dict[str, Any] = {
            "id": cid,
            "layer": cue["layer"],
            "time": f"{_fmt_ms(cue['s_ms'])}-{_fmt_ms(cue['e_ms'])}",
            "s_ms": cue["s_ms"],
            "e_ms": cue["e_ms"],
            "speaker": _speaker_label(cue),
            "reasons": reasons,
            "priority": round(pri, 2),
        }
        if has_clips:
            entry["clip"] = f"clips/cue_{cid:04d}.wav"
        sc = spk_scores.get(cid)
        if sc:
            entry["scores"] = sc
        if alt:
            entry["qwen3_alt"] = alt
        wt = _word_timings_span(aligned_tokens, cue["s_ms"], cue["e_ms"], pad_ms=500)
        if wt:
            entry["word_timings"] = wt
        if cid in stage2_notes:
            entry["stage2_note"] = stage2_notes[cid]
        chosen_queue.append(entry)
        used_spans.append((cue["s_ms"], cue["e_ms"]))

    chosen_queue.sort(key=lambda item: item["s_ms"])

    dual_diff_ids = {int(item["id"]) for item in dual_asr_diffs}
    speaker_anchors = _extract_speaker_anchors(cues, spk_scores, purity_by_cue, l1_cues)
    music_segments = detect_music_segments(cues, alignment_anomalies=alignment_anomalies)
    overlap_hotspots = _build_overlap_hotspots(
        cues,
        l1_cues,
        spk_scores,
        purity_by_cue,
        rescan_spans,
        dual_diff_ids,
        duration_s,
        alignment_anomalies=alignment_anomalies,
        music_segments=music_segments,
    )

    members = [s for s in styles if style_speaker(s).casefold() not in {"", "default", "其他", "齐声"}]
    evidence = {
        "schema": "koeaxis-review-evidence/v2",
        "meta": {
            "source_name": proj_meta.get("source_name") or title or run_dir.name,
            "duration_s": duration_s,
            "detected_speakers": spk_meta.get("detected", spk_meta.get("members", [])),
            "local_speakers": spk_meta.get("local", {}),
            "valid_speakers": members + ["齐声"],
            "audio_mode": effective_audio_mode,
            "audio_file": "audio.mp3" if full_mp3_bytes else "",
            "counts": {
                "total": len(cues),
                "l0": sum(c["layer"] == 0 for c in cues),
                "l1": len(l1_cues),
                "pending_speaker": sum("待确认" in c["name"] for c in cues),
                "unison": sum(c["name"] == "齐声" for c in cues),
                "lt_500ms": sum((c["e_ms"] - c["s_ms"]) < 500 for c in cues),
            },
            "stage2_summary": stage2_summary,
        },
        "overlap_hotspots": overlap_hotspots,
        "music_segments": music_segments,
        "speaker_anchors": speaker_anchors,
        "cue_speaker_review": cue_speaker_review,
        "suspect_queue": chosen_queue,
        "alignment_anomalies": alignment_anomalies,
        "borderline_scores": borderline_scores,
        "dual_asr_diffs": dual_asr_diffs,
        "entity_consistency": _extract_entity_consistency(cues, program),
        "program_memory_flags": _load_program_memory_flags(run_dir),
    }

    prompt_text = _REVIEW_PROMPT_MD

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("subtitles.ass", resolved_ass.read_bytes())
        zf.writestr(
            "evidence.json",
            (json.dumps(evidence, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        zf.writestr("glossary.csv", resolved_glossary.read_bytes() if resolved_glossary else b"group,source,target,note\n")
        zf.writestr("AGENTS.md", prompt_text.encode("utf-8"))
        zf.writestr("PROMPT.md", prompt_text.encode("utf-8"))
        zf.writestr("listen.py", _STANDALONE_LISTEN_PY.encode("utf-8"))
        if full_mp3_bytes:
            # Store MP3 uncompressed inside ZIP to avoid wasting CPU on already-compressed audio.
            zi = zipfile.ZipInfo("audio.mp3")
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, full_mp3_bytes)
        elif has_clips and chosen_queue:
            with wave.open(str(audio_wav), "rb") as wf:
                for entry in chosen_queue:
                    clip_bytes = _slice_wav_bytes(wf, entry["s_ms"], entry["e_ms"], pad_ms=800)
                    zf.writestr(entry["clip"], clip_bytes)

    raw_zip = zip_buf.getvalue()
    if output_zip is not None:
        output_zip.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_zip.with_suffix(".zip.tmp")
        tmp.write_bytes(raw_zip)
        tmp.replace(output_zip)
    return raw_zip
