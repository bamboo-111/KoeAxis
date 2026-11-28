"""Local ASR stage runner with adaptive batching, checkpointing, and context guards."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from time import perf_counter

from modules.official.common.defaults import DEFAULT_ASR_MODEL, DEFAULT_MODEL_CACHE_DIR
from modules.official.common.models import AudioSegment, TranscriptSegment, WorkPaths
from modules.official.common.storage import (
    append_manifest_event,
    load_segments,
    load_transcripts,
    serialize_manifest,
    write_json_atomic,
    write_manifest_checkpoint,
    write_progress,
    write_transcript_text,
)
from modules.official.stage_prepare.audio import ensure_segment_audio
from modules.official.stage_transcribe.asr import ASRBatchOOMError, QwenASRTranscriber
from modules.official.stage_transcribe.asr_context import load_context_terms
from modules.official.stage_transcribe.batching import BatchPlanner
from modules.official.stage_transcribe.transcribe_profile import (
    consume_batch_memory_probes,
    resolve_model_cache_dir,
    resolve_transcribe_batch_defaults,
    write_transcribe_profile,
)

LOGGER = logging.getLogger(__name__)

TRANSCRIBE_ALLOWED_OPTIONS: dict[str, bool] = {
    "--dtype": True,
    "--device": True,
    "--batch-size": True,
    "--batch-mode": True,
    "--batch-order": True,
    "--max-new-tokens": True,
    "--language": True,
    "--asr-context-file": True,
    "--asr-context-mode": True,
}


def _build_transcribe_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--model", default=DEFAULT_ASR_MODEL)
    parser.add_argument("--model-cache-dir", default=str(DEFAULT_MODEL_CACHE_DIR))
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--keep-raw-model-output", action="store_true")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--batch-mode", choices=["fixed", "adaptive"], default="adaptive")
    parser.add_argument("--batch-order", choices=["original", "duration"], default="duration")
    parser.add_argument("--target-batch-audio-seconds", type=float, default=None)
    parser.add_argument("--single-long-segment-threshold", type=float, default=None)
    parser.add_argument("--profile-batches", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--language", default=None)
    parser.add_argument("--asr-context-terms", default=None)
    parser.add_argument("--asr-context-file", default=None)
    parser.add_argument("--asr-context-mode", choices=["merge", "full"], default="merge")
    return parser


def _ordered_transcripts(
    segments: list[AudioSegment],
    transcript_map: dict[str, TranscriptSegment],
) -> list[TranscriptSegment]:
    return [transcript_map[item.segment_id] for item in segments if item.segment_id in transcript_map]


def _should_skip(existing_item: TranscriptSegment | None, args: argparse.Namespace) -> bool:
    if args.force or not args.resume:
        return False
    return existing_item is not None and existing_item.status == "completed"


def run_transcribe_command(
    work: Path,
    model: Path,
    model_cache: Path,
    transcribe_options: list[str] | tuple[str, ...] = (),
) -> int:
    """Execute local batched ASR transcription and persist manifests/progress."""
    argv = [
        "--workdir",
        str(work),
        "--model",
        str(model),
        "--model-cache-dir",
        str(model_cache),
        "--local-files-only",
        "--no-resume",
        *list(transcribe_options),
    ]
    args = _build_transcribe_parser().parse_args(argv)
    work_paths = WorkPaths.from_workdir(work)

    segments = load_segments(work_paths.segments_manifest)
    if not segments:
        raise RuntimeError("segments.json is missing or empty. Run prepare first.")

    resolved_defaults = resolve_transcribe_batch_defaults(args, segments)
    model_cache_dir = resolve_model_cache_dir(args)
    if args.batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    LOGGER.info(
        "Resolved transcribe batch defaults: profile=%s batch_size=%s target_audio_seconds=%s single_long_segment_threshold=%s",
        resolved_defaults["profile"],
        args.batch_size,
        getattr(args, "target_batch_audio_seconds", None),
        getattr(args, "single_long_segment_threshold", None),
    )

    existing = (
        {}
        if args.force
        else {
            item.segment_id: item
            for item in load_transcripts(
                work_paths.transcript_manifest,
                work_paths.transcript_checkpoint_path,
                work_paths.transcript_events_path,
            )
        }
    )
    if (
        args.resume
        and not args.force
        and all(
            item.segment_id in existing and existing[item.segment_id].status == "completed"
            for item in segments
        )
    ):
        LOGGER.info("All transcript segments already completed. Skipping ASR model load.")
        write_transcript_text(work_paths.transcript_text, _ordered_transcripts(segments, existing))
        write_progress(
            work_paths,
            stage="transcribe",
            status="skipped",
            done=len(segments),
            total=len(segments),
            summary="All transcript segments already completed",
        )
        return 0

    manifest = list(existing.values())
    batch_reports: list[dict[str, object]] = []

    context_terms = load_context_terms(
        getattr(args, "asr_context_terms", None),
        getattr(args, "asr_context_file", None),
    )
    if context_terms:
        LOGGER.info(
            "ASR context prompt enabled (mode=%s) with %d terms: %s",
            getattr(args, "asr_context_mode", "merge"),
            len(context_terms),
            ", ".join(context_terms),
        )

    transcriber = QwenASRTranscriber(
        model_name=args.model,
        dtype=args.dtype,
        device=args.device,
        attn_implementation=args.attn_implementation,
        max_new_tokens=args.max_new_tokens,
        language=args.language,
        keep_raw_model_output=args.keep_raw_model_output,
        model_cache_dir=model_cache_dir,
        local_files_only=args.local_files_only,
        batch_size=args.batch_size,
        profile_batches=getattr(args, "profile_batches", False),
        **(
            {"context_terms": context_terms, "context_mode": getattr(args, "asr_context_mode", "merge")}
            if context_terms
            else {}
        ),
    )
    transcriber.load()
    try:
        pending_segments = []
        for segment in segments:
            existing_item = existing.get(segment.segment_id)
            if _should_skip(existing_item, args):
                LOGGER.info("Skipping completed segment %s", segment.segment_id)
                continue
            if not Path(segment.audio_path).exists() and work_paths.audio_path.exists():
                ensure_segment_audio(work_paths.audio_path, segment)
            pending_segments.append(segment)

        planner = BatchPlanner(
            pending_segments,
            mode=getattr(args, "batch_mode", "adaptive"),
            max_batch_items=args.batch_size,
            target_audio_seconds=getattr(args, "target_batch_audio_seconds", None),
            single_long_segment_threshold=getattr(args, "single_long_segment_threshold", 90.0),
            order=getattr(args, "batch_order", "duration"),
        )
        LOGGER.info("ASR batch planner initialized: %s", planner.describe_limits())

        while True:
            planned_batch = planner.next_batch()
            if planned_batch is None:
                break
            batch = planned_batch.segments
            batch_begin = perf_counter()
            padded_audio_seconds = max(
                0.0,
                (planned_batch.max_duration * len(batch)) - planned_batch.total_duration,
            )
            padded_capacity_seconds = max(0.0, planned_batch.max_duration * len(batch))
            batch_report: dict[str, object] = {
                "mode": planned_batch.mode,
                "bucket_label": planned_batch.bucket_label,
                "batch_size": len(batch),
                "total_duration": planned_batch.total_duration,
                "min_duration": planned_batch.min_duration,
                "max_duration": planned_batch.max_duration,
                "duration_spread_ratio": planned_batch.duration_spread_ratio,
                "padded_audio_seconds": round(padded_audio_seconds, 3),
                "padding_ratio": round(
                    padded_audio_seconds / padded_capacity_seconds if padded_capacity_seconds > 0 else 0.0,
                    6,
                ),
                "singleton_reason": planned_batch.singleton_reason,
                "segment_ids": [segment.segment_id for segment in batch],
                "planner_limits_before": planner.describe_limits(),
            }
            try:
                results = transcriber.run_batch(batch)
            except ASRBatchOOMError:
                batch_report["status"] = "oom_retry"
                batch_report["elapsed_s"] = round(perf_counter() - batch_begin, 3)
                batch_report["memory_probes"] = consume_batch_memory_probes(transcriber)
                if planner.current_max_batch_items <= 1:
                    batch_reports.append(batch_report)
                    write_transcribe_profile(work_paths, args, segments, batch_reports, resolved_defaults)
                    raise
                planner.report_oom(planned_batch)
                batch_report["planner_limits_after"] = planner.describe_limits()
                batch_reports.append(batch_report)
                LOGGER.warning(
                    "ASR batch OOM detected. Retrying with planner limits: %s from %s.",
                    planner.describe_limits(),
                    batch[0].segment_id,
                )
                continue
            batch_report["status"] = "completed"
            batch_report["elapsed_s"] = round(perf_counter() - batch_begin, 3)
            batch_report["memory_probes"] = consume_batch_memory_probes(transcriber)
            consume_leaks = getattr(transcriber, "consume_context_leak_segments", None)
            context_leaks = consume_leaks() if callable(consume_leaks) else []
            if context_leaks:
                batch_report["context_leak_retranscribed"] = context_leaks
            consume_edits = getattr(transcriber, "consume_context_term_edit_segments", None)
            context_edits = consume_edits() if callable(consume_edits) else []
            if context_edits:
                batch_report["context_term_edits"] = context_edits
            planner.mark_success(planned_batch)
            batch_report["planner_limits_after"] = planner.describe_limits()
            batch_reports.append(batch_report)
            for result in results:
                existing[result.segment_id] = result
                manifest = _ordered_transcripts(segments, existing)
                append_manifest_event(
                    work_paths.transcript_events_path,
                    manifest_type="transcript",
                    item=result,
                )
                write_manifest_checkpoint(work_paths.transcript_checkpoint_path, manifest)
                write_json_atomic(work_paths.transcript_manifest, serialize_manifest(manifest))
                write_transcript_text(work_paths.transcript_text, manifest)
                write_progress(
                    work_paths,
                    stage="transcribe",
                    status="running",
                    done=sum(1 for item in manifest if item.status == "completed"),
                    total=len(segments),
                    current=result.segment_id,
                    summary="transcribing segments",
                )
    finally:
        transcriber.close()

    manifest = _ordered_transcripts(segments, existing)
    successes = [item for item in manifest if item.status == "completed" and item.text.strip()]
    write_transcribe_profile(work_paths, args, segments, batch_reports, resolved_defaults)
    return 0 if successes else 1
