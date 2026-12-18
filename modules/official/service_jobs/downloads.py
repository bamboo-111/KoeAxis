"""Read-only downloads of production subtitles and external review bundles."""
from __future__ import annotations

from pathlib import Path


def _legacy_ass_language(data: bytes, lang: str) -> bytes:
    """Select a language in older bilingual exports without losing styles or overlay events."""
    lines = data.decode("utf-8").splitlines(keepends=True)
    pairs = []
    kana = [0, 0]
    for i, line in enumerate(lines):
        if not line.startswith("Dialogue:"):
            continue
        fields = line.rstrip("\r\n").split(",", 9)
        if len(fields) != 10:
            continue
        parts = fields[9].split(r"\N")
        if len(parts) != 2:
            continue
        for column, text in enumerate(parts):
            kana[column] += int(any("\u3040" <= c <= "\u30ff" for c in text))
        pairs.append((i, fields, parts))
    # Older jobs may use Japanese first. Current exports default to Chinese first.
    ja_column = 0 if kana[0] > kana[1] else 1
    for i, fields, parts in pairs:
        fields[9] = parts[ja_column if lang == "ja" else 1 - ja_column]
        lines[i] = ",".join(fields) + lines[i][len(lines[i].rstrip("\r\n")):]
    return "".join(lines).encode("utf-8")


def resolve_export_payload(
    run_dir: Path,
    file_key: str,
    *,
    lang: str = "bilingual",
    audio_mode: str = "full",
) -> tuple[Path | bytes, str]:
    """Return an on-disk Path for zero-copy streaming when available, else rendered bytes."""
    work = run_dir / "work"
    export = work / "export"
    if file_key == "review_bundle":
        from modules.official.stage_export.review_bundle import VALID_AUDIO_MODES, build_review_bundle_zip

        if audio_mode not in VALID_AUDIO_MODES:
            raise ValueError("invalid_review_audio_mode")
        cached = export / "review_bundle.zip"
        if audio_mode == "full" and cached.is_file():
            stamp = cached.stat().st_mtime_ns
            sources = (export / "subtitles.ass", work / "subtitles.ass", work / "normalized_segments.json",
                       work / "project.json", export / "review_glossary.csv")
            if not any(p.is_file() and p.stat().st_mtime_ns > stamp for p in sources):
                return cached, ".zip"
        return build_review_bundle_zip(run_dir, audio_mode=audio_mode), ".zip"

    from modules.official.common.asr_data import ASRData, VALID_LANGUAGE_MODES

    if lang not in VALID_LANGUAGE_MODES:
        raise ValueError("invalid_export_lang")
    base = {
        "srt": export / "subtitles.srt",
        "normalized_srt": work / "subtitles.normalized.srt",
        "ass": export / "subtitles.ass",
    }.get(file_key)
    if base is None:
        raise ValueError("invalid_export_file")
    if not base.is_file():
        raise FileNotFoundError(base)
    if lang == "bilingual":
        return base, base.suffix
    sibling = export / f"subtitles.{lang}{base.suffix}"
    if sibling.is_file() and file_key != "normalized_srt":
        return sibling, base.suffix
    if file_key == "ass":
        return _legacy_ass_language(base.read_bytes(), lang), ".ass"
    asr = ASRData.from_subtitle_file(str(base))
    return asr.to_srt(language_mode=lang).encode("utf-8"), ".srt"


def render_export_bytes(run_dir: Path, file_key: str, *, lang: str = "bilingual", audio_mode: str = "full") -> tuple[bytes, str]:
    payload, suffix = resolve_export_payload(run_dir, file_key, lang=lang, audio_mode=audio_mode)
    return (payload.read_bytes() if isinstance(payload, Path) else payload), suffix
