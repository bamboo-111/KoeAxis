"""Stage runner for `stage.prepare`: audio extraction, VAD, and segmentation."""
from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

from modules.official.common.defaults import (
    DEFAULT_MAX_SEGMENT_SECONDS,
    DEFAULT_MIN_SEGMENT_SECONDS,
    DEFAULT_MODEL_CACHE_DIR,
)
from modules.official.common.models import WorkPaths
from modules.official.common.storage import (
    ensure_directory,
    read_json,
    serialize_manifest,
    write_json_atomic,
    write_progress,
)
from modules.official.stage_prepare.audio import (
    export_segment_audio,
    extract_audio,
    load_audio_metadata,
)
from modules.official.stage_prepare.segmenter import (
    SegmenterConfig,
    build_segments,
    compute_energy_profile,
)
from modules.official.stage_prepare.vad import (
    create_vad_adapter,
    derive_silence_regions,
)

LOGGER = logging.getLogger(__name__)

PREPARE_ALLOWED_OPTIONS: dict[str, bool] = {
    "--vad-backend": True,
    "--vad-threshold": True,
    "--max-segment-seconds": True,
    "--min-segment-seconds": True,
    "--preferred-silence-ms": True,
    "--min-silence-ms": True,
    "--padding-ms": True,
    "--overlap-ms": True,
    "--eager-segment-export": False,
}


def _build_prepare_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--media", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--denoise", action="store_true")
    parser.add_argument("--denoise-backend", choices=["mdx_net", "ffmpeg"], default="mdx_net")
    parser.add_argument("--denoise-level", type=float, default=12.0)
    parser.add_argument("--denoise-profile", choices=["light", "medium", "strong", "speech"], default="strong")
    parser.add_argument("--mdx-model", default="UVR-MDX-NET-Inst_HQ_3.onnx")
    parser.add_argument("--mdx-model-dir", default=str(DEFAULT_MODEL_CACHE_DIR / "mdx-net"))
    parser.add_argument("--vad-backend", choices=["pyannote_onnx_v3", "silero"], default="pyannote_onnx_v3")
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--vad-onset", type=float, default=0.5)
    parser.add_argument("--vad-offset", type=float, default=0.35)
    parser.add_argument("--vad-min-speech-ms", type=int, default=180)
    parser.add_argument("--vad-min-silence-ms", type=int, default=250)
    parser.add_argument("--vad-speech-pad-ms", type=int, default=120)
    parser.add_argument("--pyannote-onnx-model", default="segmentation-3.0")
    parser.add_argument("--max-segment-seconds", type=float, default=DEFAULT_MAX_SEGMENT_SECONDS)
    parser.add_argument("--min-segment-seconds", type=float, default=DEFAULT_MIN_SEGMENT_SECONDS)
    parser.add_argument("--preferred-silence-ms", type=int, default=800)
    parser.add_argument("--min-silence-ms", type=int, default=500)
    parser.add_argument("--padding-ms", type=int, default=300)
    parser.add_argument("--overlap-ms", type=int, default=0)
    parser.add_argument("--eager-segment-export", action="store_true")
    return parser


def _write_project_metadata(args: argparse.Namespace, work_paths: WorkPaths, media_path: Path) -> None:
    payload_existing = read_json(work_paths.project_metadata, default={})
    existing = payload_existing if isinstance(payload_existing, dict) else {}
    export_mode = str(getattr(args, "export_mode", None) or existing.get("export_mode") or "source")
    custom_export_path = str(
        getattr(args, "export_path", None)
        or existing.get("custom_export_path")
        or ""
    )
    payload = {
        **existing,
        "original_media_path": str(media_path),
        "source_name": media_path.stem,
        "created_at": existing.get("created_at") or datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "export_mode": export_mode,
        "custom_export_path": custom_export_path,
    }
    write_json_atomic(work_paths.project_metadata, payload)


def run_prepare_command(work: Path, media: Path, prepare_options: list[str] | tuple[str, ...] = ()) -> int:
    """Execute audio extraction, VAD detection, segmentation, and manifest persistence."""
    argv = ["--workdir", str(work), "--media", str(media), *list(prepare_options)]
    args = _build_prepare_parser().parse_args(argv)
    work_paths = WorkPaths.from_workdir(work)

    ensure_directory(work_paths.workdir)
    ensure_directory(work_paths.segments_dir)
    ensure_directory(work_paths.logs_dir)

    media_path = Path(args.media).resolve()
    if not media_path.exists():
        raise FileNotFoundError(f"Media not found: {media_path}")
    _write_project_metadata(args, work_paths, media_path)

    audio_path = extract_audio(
        media_path,
        work_paths.audio_path,
        overwrite=args.force,
        denoise=args.denoise,
        denoise_level=getattr(args, "denoise_level", 12.0),
        denoise_backend=getattr(args, "denoise_backend", "mdx_net"),
        denoise_profile=getattr(args, "denoise_profile", "strong"),
        mdx_model=getattr(args, "mdx_model", "UVR-MDX-NET-Inst_HQ_3.onnx"),
        mdx_model_dir=getattr(args, "mdx_model_dir", None),
    )
    _, duration = load_audio_metadata(audio_path)

    vad = create_vad_adapter(
        getattr(args, "vad_backend", "pyannote_onnx_v3"),
        threshold=getattr(args, "vad_threshold", 0.5),
        onset=getattr(args, "vad_onset", 0.5),
        offset=getattr(args, "vad_offset", 0.35),
        min_speech_duration_ms=getattr(args, "vad_min_speech_ms", 180),
        min_silence_duration_ms=getattr(args, "vad_min_silence_ms", 250),
        speech_pad_ms=getattr(args, "vad_speech_pad_ms", 120),
        pyannote_model=getattr(args, "pyannote_onnx_model", "segmentation-3.0"),
    )
    speech_regions = vad.detect(audio_path)
    write_json_atomic(
        work_paths.workdir / "vad_speech_regions.json",
        [[round(float(item.start_time), 3), round(float(item.end_time), 3)] for item in speech_regions],
    )
    speech_duration = sum(max(0.0, item.end_time - item.start_time) for item in speech_regions)
    LOGGER.info(
        "VAD completed: backend=%s regions=%d speech_s=%.2f coverage=%.3f",
        getattr(args, "vad_backend", "pyannote_onnx_v3"),
        len(speech_regions),
        speech_duration,
        speech_duration / duration if duration > 0 else 0.0,
    )
    silence_regions = derive_silence_regions(speech_regions, duration)
    config = SegmenterConfig(
        max_segment_seconds=args.max_segment_seconds,
        min_segment_seconds=args.min_segment_seconds,
        preferred_silence_ms=args.preferred_silence_ms,
        min_silence_ms=args.min_silence_ms,
        padding_ms=args.padding_ms,
        overlap_ms=args.overlap_ms,
    )
    try:
        energy_profile = compute_energy_profile(audio_path)
    except Exception as exc:  # optional refinement; never block prepare
        LOGGER.warning("Energy profile unavailable, hard cuts stay at the max length: %s", exc)
        energy_profile = None
    segments = build_segments(
        speech_regions=speech_regions,
        silence_regions=silence_regions,
        audio_duration=duration,
        source_audio_path=audio_path,
        segments_dir=work_paths.segments_dir,
        config=config,
        energy_profile=energy_profile,
    )
    eager_segment_export = bool(getattr(args, "eager_segment_export", False))
    for segment in segments:
        if eager_segment_export:
            export_segment_audio(audio_path, segment)
        segment.status = "prepared"
    write_json_atomic(work_paths.segments_manifest, serialize_manifest(segments))
    LOGGER.info("Prepared %d segments", len(segments))
    write_progress(
        work_paths,
        stage="prepare",
        status="running",
        done=len(segments),
        total=len(segments),
        summary=f"Prepared {len(segments)} segments",
    )
    return 0 if segments else 1
