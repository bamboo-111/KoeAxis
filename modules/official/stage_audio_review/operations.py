"""Host entry for official stage.audio_review/run_bound (zero qwen_asr/optimizer imports)."""
from __future__ import annotations

import copy
import json
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from host.contracts import ModuleError, ref, returned
from modules.official.common.config_helpers import config_entry
from modules.official.common.speaker_assign import SpeakerTrack
from modules.official.common.storage import write_json_atomic
from modules.official.provider_audio_llm.telemetry import (
    BOUND_FILES,
    BOUND_OPERATION,
    BATCH_SIZE,
    MAX_TOKENS,
    TEMPERATURE,
    TIMEOUT_S,
    WORKERS,
    AudioLlmCapture,
    CircuitOpen,
    GeminiNativeAudioClient,
    RedactLog,
    _copy_bound_inputs,
    _inside,
    _load_bound_json,
    _output_dir,
    _resolve_upstream,
    _scrub_tree,
    _sha_bytes,
    _source_label,
    _write_json,
    classify_message,
    endpoint_view,
    load_mimo_reuse,
    resolve_audio_backend,
    scrub,
    update_progress,
)
from modules.official.provider_text_llm.telemetry import RELAY_GEMINI_MODEL, call_version
from modules.official.resources_llm.glossary import read_glossary, resolve_glossary_path
from modules.official.resources_llm.program_context import resolve_content_glossary
from modules.official.stage_audio_review import (
    dual_asr_diff,
    mimo_audio,
    mimo_candidates,
    mimo_checkpoints,
    mimo_guards,
    mimo_outputs,
    mimo_proofread,
)

REUSE_CALLS_ENV = "REAL_CHAIN_MIMO_REUSE_CALLS"
_MISSING = object()
_call_version = call_version


def _blank(
    operation: str,
    mode: str,
    status: str,
    failure_class: str,
    detail: str = "",
    *,
    model_sent: str = RELAY_GEMINI_MODEL,
) -> dict[str, Any]:
    return {
        "operation": operation,
        "mode": mode,
        "status": status,
        "live": False,
        "attempts": 0,
        "failures": 0,
        "failure_class": failure_class,
        "circuit_open": False,
        "model_sent": model_sent,
        "model_replaced": False,
        "episode_pass": False,
        "chain_pass": False,
        "migration_equivalence": "NOT_ASSESSED",
        "argv": None,
        "detail": detail,
        "endpoint": endpoint_view(""),
        "tokens": {"prompt_tokens": 0, "completion_tokens": 0},
        "elapsed_s": 0.0,
        "calls": [],
        "host_isolation": "host does not enforce network isolation; environment.network is a report field",
    }


def _bound_fields(source: Path, label: str, copied: dict[str, str]) -> dict[str, Any]:
    return {
        "operation": BOUND_OPERATION,
        "lineage": "supplied",
        "source_label": label,
        "upstream": str(source),
        "inputs": copied,
        "read_baseline_fallback": False,
        "explicit_path_is_baseline_tree": False,
        "claimed_this_round": False,
        "chain_pass": False,
        "chain_passed": False,
        "migration_equivalence": "NOT_ASSESSED",
        "coverage": "explicit_input_only",
        "required_files": list(BOUND_FILES),
        "optional_files": ["lineage.json", "audio path referenced by segments.json"],
        "audio_copied": False,
        "in_baseline_order": True,
    }


def _audio_failure_class(exc: Exception) -> str:
    message = str(exc)
    if isinstance(exc, FileNotFoundError) or message.startswith("missing upstream") or message.startswith("upstream path does not exist"):
        return "missing_upstream"
    if message.startswith("parse failed"):
        return "parse_failed"
    if message.startswith("id mismatch") or message.startswith("id dependency"):
        return "id_mismatch"
    return "invalid_upstream"


def _audio_bound_failure(output: str, phase: str, failure_class: str, detail: str) -> dict[str, Any]:
    report = _blank(BOUND_OPERATION, "online", "failed", failure_class, detail[:300])
    report["phase"] = phase
    report["live"] = False
    report["attempts"] = 0
    report["lineage"] = "supplied"
    report["read_baseline_fallback"] = False
    report["claimed_this_round"] = False
    report["chain_pass"] = False
    report["chain_passed"] = False
    report["migration_equivalence"] = "NOT_ASSESSED"
    report["coverage"] = "explicit_input_only"
    report["required_files"] = list(BOUND_FILES)
    report["optional_files"] = ["lineage.json", "audio path referenced by segments.json"]
    report["audio_copied"] = False
    try:
        if output and _output_dir(output).is_dir():
            update_progress(output, "audio-openai", phase, 0, 0, failure_class, "failed", total_known=True, archive=False)
    except (OSError, RuntimeError, ValueError):
        pass
    return report


def _validate_audio_bound(source: Path) -> tuple[str, dict[str, Any]]:
    parsed = {name: _load_bound_json(source, name) for name in BOUND_FILES}
    label = _source_label(source)
    segments = parsed["segments.json"]
    translated = parsed["translated_segments.json"]
    split = parsed["split_segments.json"]
    if not isinstance(segments, list) or not segments:
        raise ValueError("segments.json must be a non-empty list")
    seen: list[str] = []
    for item in segments:
        if not isinstance(item, dict) or not str(item.get("segment_id") or ""):
            raise ValueError("segments.json item missing segment_id")
        seen.append(str(item["segment_id"]))
    if len(seen) != len(set(seen)):
        raise ValueError("duplicate segment_id in segments.json")
    if not isinstance(translated, dict) or not translated:
        raise ValueError("translated_segments.json must be a non-empty object")
    if not isinstance(split, dict) or not split:
        raise ValueError("split_segments.json must be a non-empty object")
    split_keys = {str(key) for key in split}
    translated_keys = {str(key) for key in translated}
    missing = sorted(split_keys - translated_keys, key=lambda value: (0, int(value)) if value.isdigit() else (1, value))
    blank = sorted(
        (
            key for key in split_keys & translated_keys
            if not isinstance(translated.get(key), dict)
            or not str(translated[key].get("translated_subtitle") or "").strip()
        ),
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    if missing or blank:
        details = []
        if missing:
            details.append("missing_keys=" + ",".join(missing[:10]))
        if blank:
            details.append("blank_translation_keys=" + ",".join(blank[:10]))
        raise ValueError("id mismatch: translated_segments.json is incomplete for split_segments.json; " + "; ".join(details))
    uncovered = []
    for key, item in translated.items():
        if not isinstance(item, dict):
            raise ValueError(f"translated_segments.json {key} is not an object")
        try:
            start = int(item.get("start_time", 0))
            end = int(item.get("end_time", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError("translated cue has invalid timing") from exc
        covered = False
        for segment in segments:
            try:
                seg_start = int(round(float(segment.get("global_start_time", 0.0)) * 1000))
                seg_end = int(round(float(segment.get("global_end_time", 0.0)) * 1000))
            except (TypeError, ValueError) as exc:
                raise ValueError("segments.json item has invalid timing") from exc
            if end > seg_start and start < seg_end:
                covered = True
                break
        if not covered:
            uncovered.append(str(key))
    if uncovered:
        raise ValueError("id dependency: translated cue not covered by segments.json: " + ",".join(uncovered))
    return label, parsed


def _resolve_audio_resources(api: Any, default_version: str) -> list[dict[str, str]]:
    glossary_cfg = config_entry(api, "glossary", _MISSING)
    glossary_override = None if glossary_cfg is _MISSING else ("" if glossary_cfg is None else str(glossary_cfg))
    glossary_ver = _call_version(api, "glossary/resolve", default_version)
    if glossary_ver is not None:
        args = {} if glossary_override is None else {"override": glossary_override}
        glossary_info = returned(api.call(ref("glossary", "resolve", glossary_ver), args))["glossary"]
        base_glossary = [
            {
                "group": str(entry.get("group") or ""),
                "source": str(entry.get("source") or ""),
                "target": str(entry.get("target") or ""),
                "note": str(entry.get("note") or ""),
            }
            for entry in glossary_info.get("entries") or []
            if isinstance(entry, dict)
        ]
    else:
        path = resolve_glossary_path(override=glossary_override, config_entries=(getattr(api, "config_view", None) or {}).get("entries"))
        base_glossary = (
            [
                {
                    "group": entry.group,
                    "source": entry.source,
                    "target": entry.target,
                    "note": entry.note,
                }
                for entry in read_glossary(path)
            ]
            if path.is_file()
            else []
        )

    ctx_cfg = config_entry(api, "content_context", _MISSING)
    if ctx_cfg is not _MISSING:
        selected = str(ctx_cfg or "").strip()
    else:
        declared = (getattr(api, "declaration", None) or {}).get("environment") or []
        selected = str(api.environment("OPT54_CONTENT_CONTEXT", "") or "").strip() if "OPT54_CONTENT_CONTEXT" in declared else ""
    ctx_ver = _call_version(api, "context.program/resolve", default_version)
    if ctx_ver is not None:
        program = returned(api.call(ref("context.program", "resolve", ctx_ver), {"selected": selected}))["program"]
        context_glossary = list(program.get("glossary") or [])
    else:
        context_glossary, _ = resolve_content_glossary(selected)

    return context_glossary + base_glossary


def _stage_args(resume: bool, *, provider: str = "gemini", workers: int = WORKERS) -> SimpleNamespace:
    del provider
    resolved_workers = max(1, int(workers or WORKERS))
    return SimpleNamespace(
        resume=resume,
        segment_limit=0,
        stage1_confidence_threshold=0.75,
        stage1_apply_threshold=0.8,
        stage2_apply_threshold=0.9,
        workers=resolved_workers,
        nearby_audio_workers=resolved_workers,
        nearby_batch_size=BATCH_SIZE,
        nearby_batch_max_gap_s=12.0,
        nearby_batch_max_span_s=32.0,
        nearby_padding_s=1.5,
        nearby_context_subtitles=2,
        audio_review_scope="suspects",
        filter_rule_only_entities=True,
        allow_neighbor_asr_fixes=False,
        neighbor_apply_threshold=0.95,
        max_glossary_entries=80,
        max_retries=2,
        retry_base_delay=2.0,
        retry_max_delay=8.0,
        keep_raw=False,
        diagnostic_all=False,
    )


def _config(key: str, backend: dict[str, Any] | None = None) -> mimo_proofread.MiMoConfig:
    info = backend or {}
    return mimo_proofread.MiMoConfig(
        base_url=str(info.get("base_url") or ""),
        api_key=key,
        model=str(info.get("model_sent") or RELAY_GEMINI_MODEL),
        timeout=TIMEOUT_S,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        disable_thinking=False,
        extra_body=None,
        compact_output=False,
    )


def _client(key: str, backend: dict[str, Any] | None = None) -> Any:
    info = backend or {}
    return GeminiNativeAudioClient(
        base_url=str(info.get("base_url") or ""),
        api_key=key,
        timeout=TIMEOUT_S,
        reasoning_effort=str(info.get("reasoning_effort") or ""),
        slots=info.get("slots"),
    )


def _review_batches(
    segments: list[dict[str, Any]],
    translated: dict[str, Any],
    args: SimpleNamespace,
) -> tuple[list[dict[str, Any]], list[str], list[list[str]]]:
    stage1 = mimo_candidates.build_manifest_suspect_report(
        translated,
        confidence_threshold=args.stage1_confidence_threshold,
        filter_rule_only_entities=bool(getattr(args, "filter_rule_only_entities", False)),
    )
    suspect_ids = mimo_candidates.collect_stage1_suspects(stage1)
    batches = mimo_audio.build_nearby_audio_batches(
        subtitle_ids=suspect_ids,
        segments=segments,
        translated=translated,
        context_subtitles=args.nearby_context_subtitles,
        batch_size=args.nearby_batch_size,
        max_gap_s=args.nearby_batch_max_gap_s,
        max_span_s=max(0.0, float(getattr(args, "nearby_batch_max_span_s", 32.0))),
    )
    return stage1, suspect_ids, batches


def _run_one_batch(
    work: Path,
    client: Any,
    config: mimo_proofread.MiMoConfig,
    args: SimpleNamespace,
    segments: list[dict[str, Any]],
    translated: dict[str, Any],
    glossary: list[dict[str, str]],
    stage1: list[dict[str, Any]],
    batch: list[str],
) -> list[mimo_proofread.SegmentResult]:
    output_dir = work / "experiments" / "mimo-proofread"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "mimo_proofread_segments.json"
    report_path = output_dir / "mimo_proofread_report.json"
    stage1_path = output_dir / "mimo_stage1_text_suspect_report.json"
    stage2_path = output_dir / "mimo_stage2_nearby_audio_report.json"
    srt_path = output_dir / "subtitles.mimo-proofread.srt"
    branch = mimo_checkpoints.load_existing_branch(manifest_path, translated)
    stage2 = mimo_checkpoints.load_existing_report(stage2_path)
    results = mimo_proofread.process_stage2_nearby_audio_batch_task(
        target_ids=list(batch),
        client=client,
        config=config,
        segments=segments,
        translated=translated,
        glossary=glossary,
        clips_dir=output_dir / "nearby-audio-clips",
        context_subtitles=args.nearby_context_subtitles,
        padding_s=args.nearby_padding_s,
        max_glossary_entries=args.max_glossary_entries,
        max_retries=args.max_retries,
        base_delay=args.retry_base_delay,
        max_delay=args.retry_max_delay,
        keep_raw=False,
        apply_confidence_threshold=args.stage2_apply_threshold,
        allow_neighbor_asr_fixes=bool(getattr(args, "allow_neighbor_asr_fixes", False)),
        neighbor_apply_threshold=float(getattr(args, "neighbor_apply_threshold", 0.95)),
    )
    for result in results:
        report_id = str(result.report_item.get("id", result.segment_id))
        stage2 = mimo_outputs.replace_report_item(stage2, report_id, result.report_item, key="id")
        if result.report_item.get("status") == "completed":
            mimo_guards.apply_branch_updates(branch, result.updates, source="mimo-nearby-audio")
    mimo_outputs.write_two_stage_outputs(
        manifest_path,
        report_path,
        stage1_path,
        stage2_path,
        srt_path,
        branch,
        stage1,
        stage2,
        started=time.monotonic(),
        translated=translated,
    )
    return results


def _reuse_calls_dir(api: Any) -> str:
    declared = (getattr(api, "declaration", None) or {}).get("environment") or []
    if REUSE_CALLS_ENV in declared:
        value = str(api.environment(REUSE_CALLS_ENV, "") or "").strip()
        if value:
            return value
    return str(os.environ.get(REUSE_CALLS_ENV, "") or "").strip()


def _execute_audio(
    phase: str,
    output: str,
    key: str,
    source_dir: Path,
    source_label: str,
    glossary: list[dict[str, str]],
    reuse_raw: str,
    *,
    backend: dict[str, Any] | None = None,
    allow_partial: bool = False,
    rescan_limit: int = 0,
) -> dict[str, Any]:
    started = time.perf_counter()
    copied: dict[str, str] = {}
    archive = False
    active_provider = (backend or {}).get("provider", "gemini")
    active_model = (backend or {}).get("model_sent", RELAY_GEMINI_MODEL)
    active_base = (backend or {}).get("base_url", "")
    active_endpoint_source = (backend or {}).get("endpoint_source", "gemini-native-audio")
    secrets = list((backend or {}).get("secrets") or ([key] if key else []))

    def _finish(report: dict[str, Any]) -> dict[str, Any]:
        if report.get("status") == "passed":
            report["status"] = "partial"
        report.update(_bound_fields(source_dir, source_label, copied))
        if report.get("status") == "partial":
            detail = str(report.get("detail") or "").strip()
            if "explicit upstream consumed" not in detail:
                report["detail"] = (detail + "; " if detail else "") + "explicit upstream consumed; not a chain pass"
        return report

    capture = AudioLlmCapture(
        output,
        "audio-openai",
        phase,
        secrets,
        archive=archive,
        expected_model=active_model,
    )
    if reuse_raw:
        capture.set_reuse(load_mimo_reuse(reuse_raw, expected_model=active_model))
    log_filter = RedactLog(secrets)
    logging.getLogger().addFilter(log_filter)
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.ERROR)
    work: Path | None = None
    output_dir: Path | None = None
    translated: dict[str, Any] | None = None
    stage1: list[dict[str, Any]] = []
    suspect_ids: list[str] = []
    batches: list[list[str]] = []
    try:
        capture.install()
        directory = _output_dir(output)
        work = _inside(directory / "stages" / "audio-openai", directory)
        chain_state = directory / "chain-state.json"
        seeded: dict[str, bytes] = {}
        seed_dir = work / "experiments/mimo-proofread"
        if chain_state.is_file() and work.is_dir():
            copied.update({name: _sha_bytes((work / name).read_bytes()) for name in BOUND_FILES})
            expected = {name: _sha_bytes((source_dir / name).read_bytes()) for name in BOUND_FILES}
            if copied != expected:
                raise ValueError("bound work input mismatch")
        else:
            # The workflow seeds a verified partial attempt before the provider
            # recreates its bound workdir. Keep only resumable JSON, not exports.
            if phase == "full" and (seed_dir / ".resume_seed").is_file():
                for name in ("mimo_proofread_segments.json", "mimo_stage1_text_suspect_report.json",
                             "mimo_stage2_nearby_audio_report.json", "overlap_review_report.json",
                             "overlap_rescan_report.json"):
                    checkpoint = seed_dir / name
                    if checkpoint.is_file():
                        seeded[name] = checkpoint.read_bytes()
            copied.update(_copy_bound_inputs(work, source_dir))
        _write_json(work / "origin.json", {
            "lineage": "supplied",
            "source_label": source_label,
            "upstream": str(source_dir),
            "inputs": copied,
            "read_baseline_fallback": False,
            "claimed_this_round": False,
            "audio_copied": False,
            "note": "caller-supplied bytes; not a this-round upstream claim",
        })
        segments, translated = mimo_proofread.load_pipeline_inputs(work)
        if seeded:
            # Never skip a completed review if its corrected cue was lost.
            manifest = "mimo_proofread_segments.json"
            try:
                branch = json.loads(seeded.get(manifest, b"null"))
            except ValueError:
                branch = None
            if (not isinstance(branch, dict) or branch.keys() != translated.keys()
                    or not all(isinstance(row, dict) for row in branch.values())):
                seeded.pop(manifest, None)
                seeded.pop("mimo_stage2_nearby_audio_report.json", None)
            seed_dir.mkdir(parents=True, exist_ok=True)
            for name, content in seeded.items():
                (seed_dir / name).write_bytes(content)
        if not glossary and (source_dir / "auto_glossary.csv").is_file():
            try:
                glossary = [
                    {
                        "group": entry.group,
                        "source": entry.source,
                        "target": entry.target,
                        "note": entry.note,
                    }
                    for entry in read_glossary(source_dir / "auto_glossary.csv")
                ]
            except Exception:
                pass
        dual_asr_stats = {"evaluated_cues": 0, "mismatch_cues": 0, "mismatch_ids": []}
        secondary_payload: dict[str, Any] | None = None
        secondary_words_path = source_dir / "asr_secondary_words.json"
        if secondary_words_path.is_file():
            try:
                secondary_payload = json.loads(secondary_words_path.read_text(encoding="utf-8"))
                dual_asr_stats = dual_asr_diff.annotate_translated_with_dual_asr(translated, secondary_payload)
            except (OSError, ValueError, TypeError):
                secondary_payload = None
        args = _stage_args(resume=phase == "full", provider=active_provider, workers=int((backend or {}).get("workers") or WORKERS))
        stage1, suspect_ids, batches = _review_batches(segments, translated, args)
        capture.set_total(len(batches) if phase == "full" else min(1, len(batches)))
        client = _client(key, backend)
        config = _config(key, backend)
        results: list[mimo_proofread.SegmentResult] = []
        overlap_stats: dict[str, Any] = {"hotspots": 0, "batches": 0, "items": 0}
        code = 1
        output_dir = work / "experiments" / "mimo-proofread"
        (output_dir / ".resume_seed").unlink(missing_ok=True)
        if phase == "first-batch":
            if not batches:
                raise RuntimeError("no nearby-audio batch in the supplied manifests")
            results = _run_one_batch(work, client, config, args, segments, translated, glossary, stage1, batches[0])
            detail = "first nearby-audio batch ids=%s" % ",".join(batches[0])
        else:
            code = mimo_proofread.run_two_stage_nearby(
                args=args,
                client=client,
                config=config,
                audio_config=config,
                segments=segments,
                translated=translated,
                glossary=glossary,
                output_dir=output_dir,
                manifest_path=output_dir / "mimo_proofread_segments.json",
                report_path=output_dir / "mimo_proofread_report.json",
                srt_path=output_dir / "subtitles.mimo-proofread.srt",
            )
            if code == 0 and not capture.circuit_open:
                speaker_track = (
                    SpeakerTrack.load(source_dir / "speaker_scores.npz")
                    if (source_dir / "speaker_scores.npz").is_file()
                    else None
                )
                if speaker_track is not None:
                    try:
                        branch = mimo_checkpoints.load_existing_branch(
                            output_dir / "mimo_proofread_segments.json", translated
                        )
                        overlap_stats = mimo_proofread.run_overlap_recovery_pass(
                            client=client,
                            config=config,
                            segments=segments,
                            branch=branch,
                            glossary=glossary,
                            output_dir=output_dir,
                            speaker_track=speaker_track,
                            secondary_payload=secondary_payload,
                            workers=max(1, int(args.nearby_audio_workers)),
                            max_retries=int(args.max_retries),
                            base_delay=float(args.retry_base_delay),
                            max_delay=float(args.retry_max_delay),
                            resume=True,
                            rescan_limit=rescan_limit,
                            can_rescan=lambda: not capture.circuit_open and not capture.failures,
                        )
                    except (CircuitOpen, Exception) as exc:  # noqa: BLE001 - overlap sidecar degrades safely
                        logging.getLogger(__name__).warning("Overlap recovery pass skipped/degraded: %s", exc)
            detail = "full two-stage-nearby resume exit=%s suspects=%s batches=%s" % (code, len(suspect_ids), len(batches))

        # Optional rescans run serially after all primary calls, start only on
        # a clean capture, and stop on the first error. Keep failure telemetry.
        optional_failure = overlap_stats.get("rescan_failed") == 1 and capture.failures == 1
        business_ok = (
            (optional_failure or (not capture.circuit_open and not capture.failures))
            and (capture.completed > 0 or capture.reused > 0 or (phase == "full" and code == 0))
        )
        if phase == "first-batch":
            business_ok = business_ok and bool(results) and all(
                item.report_item.get("status") == "completed" for item in results
            )
        else:
            stage2_report = mimo_checkpoints.load_existing_report(output_dir / "mimo_stage2_nearby_audio_report.json")
            business_ok = business_ok and code == 0 and not mimo_checkpoints.pending_review_ids(
                suspect_ids, stage2_report, resume=True
            )
        status = "passed" if business_ok else "failed"
        failure = "none" if business_ok else (capture.failure_class if capture.failure_class != "none" else "business_failure")
        if not (_output_dir(output) / "chain-state.json").is_file():
            status = "passed"
            if not business_ok:
                status = "failed"
            elif capture.failures:
                status = "partial"
            if status == "passed":
                status = "partial"
            failure = capture.failure_class if status != "passed" else "none"
        report = _blank("stage.audio_review/run", "online", status, failure, detail, model_sent=active_model)
        report["audio_provider"] = active_provider
        report["reasoning_effort"] = str((backend or {}).get("reasoning_effort") or "high")
        report["business_ok"] = business_ok
        report["successful_requests"] = capture.completed - capture.failures
        report.update({
            "live": capture.completed > 0,
            "phase": phase,
            "attempts": capture.completed,
            "failures": capture.failures,
            "circuit_open": capture.circuit_open,
            "endpoint": endpoint_view(active_base),
            "endpoint_source": active_endpoint_source,
            "env_base_url": "recorded-by-caller",
            "tokens": {"prompt_tokens": capture.tokens_in, "completion_tokens": capture.tokens_out},
            "elapsed_s": round(time.perf_counter() - started, 3),
            "calls": capture.calls,
            "batch_count": len(batches),
            "suspect_count": len(suspect_ids),
            "dual_asr_mismatch_count": dual_asr_stats["mismatch_cues"],
            "dual_asr_mismatch_ids": dual_asr_stats["mismatch_ids"],
            "overlap_batches": overlap_stats["batches"],
            "overlap_count": overlap_stats["items"],
            "overlap_rescan_batches": overlap_stats.get("rescan_batches", 0),
            "overlap_rescan_reused": overlap_stats.get("rescan_reused", 0),
            "overlap_rescan_failed": overlap_stats.get("rescan_failed", 0),
            "overlap_rescan_added": overlap_stats.get("rescan_added", 0),
            "cue_count": len(translated) if isinstance(translated, dict) else 0,
            "artifact": "stages/audio-openai/experiments/mimo-proofread/mimo_proofread_segments.json",
            "argv": None,
        })
        slot_pool = getattr(getattr(getattr(client, "chat", None), "completions", None), "slot_pool", None)
        if slot_pool is not None and callable(getattr(slot_pool, "summary", None)):
            report["routing"] = slot_pool.summary()
        if capture.reuse_loaded:
            report["responses_reused"] = capture.reused
            report["requests_added"] = capture.completed
        update_progress(
            output, "audio-openai", phase, capture.completed,
            capture.total if capture.total_known else capture.completed,
            failure, status, total_known=True, archive=archive,
        )
        return _finish(report)
    except CircuitOpen as exc:
        failure = exc.failure_class or "circuit"
        if allow_partial and phase == "full" and output_dir is not None and isinstance(translated, dict):
            manifest_file = output_dir / "mimo_proofread_segments.json"
            report_file = output_dir / "mimo_proofread_report.json"
            stage1_file = output_dir / "mimo_stage1_text_suspect_report.json"
            stage2_file = output_dir / "mimo_stage2_nearby_audio_report.json"
            srt_file = output_dir / "subtitles.mimo-proofread.srt"
            if not manifest_file.is_file():
                mimo_outputs.write_two_stage_outputs(
                    manifest_file,
                    report_file,
                    stage1_file,
                    stage2_file,
                    srt_file,
                    copy.deepcopy(translated),
                    stage1,
                    [],
                    started=started,
                    translated=translated,
                )
            try:
                existing_pr = json.loads(report_file.read_text(encoding="utf-8")) if report_file.is_file() else {}
            except (OSError, ValueError):
                existing_pr = {}
            if not isinstance(existing_pr, dict):
                existing_pr = {}
            existing_pr["partial_degraded"] = True
            existing_pr["circuit_open"] = True
            existing_pr["partial_reason"] = failure
            write_json_atomic(report_file, existing_pr)
            report = _blank(
                "stage.audio_review/run",
                "online",
                "partial",
                failure,
                f"partial degraded on circuit_open ({failure})",
                model_sent=active_model,
            )
            report["audio_provider"] = active_provider
            report["business_ok"] = True
            report["partial_degraded"] = True
            report.update({
                "live": capture.completed > 0,
                "phase": phase,
                "attempts": capture.completed,
                "failures": capture.failures,
                "circuit_open": True,
                "endpoint": endpoint_view(active_base),
                "endpoint_source": active_endpoint_source,
                "tokens": {"prompt_tokens": capture.tokens_in, "completion_tokens": capture.tokens_out},
                "elapsed_s": round(time.perf_counter() - started, 3),
                "calls": capture.calls,
                "batch_count": len(batches),
                "suspect_count": len(suspect_ids),
                "cue_count": len(translated),
                "artifact": "stages/audio-openai/experiments/mimo-proofread/mimo_proofread_segments.json",
                "argv": None,
            })
            update_progress(
                output,
                "audio-openai",
                phase,
                capture.completed,
                capture.total if capture.total_known else capture.completed,
                failure,
                "partial",
                total_known=True,
                archive=archive,
            )
            return _finish(report)
        report = _blank("stage.audio_review/run", "online", "failed", failure, "deterministic stop", model_sent=active_model)
        report["audio_provider"] = active_provider
        report.update({
            "live": capture.completed > 0,
            "phase": phase,
            "attempts": capture.completed,
            "failures": capture.failures,
            "circuit_open": True,
            "endpoint": endpoint_view(active_base),
            "endpoint_source": active_endpoint_source,
            "tokens": {"prompt_tokens": capture.tokens_in, "completion_tokens": capture.tokens_out},
            "elapsed_s": round(time.perf_counter() - started, 3),
            "calls": capture.calls,
            "argv": None,
        })
        update_progress(output, "audio-openai", phase, capture.completed, capture.completed, failure, "failed", total_known=True, archive=archive)
        return _finish(report)
    except Exception as exc:
        failure = classify_message(scrub(str(exc), secrets))["class"]
        report = _blank("stage.audio_review/run", "online", "failed", failure, scrub(str(exc), secrets)[:300], model_sent=active_model)
        report["audio_provider"] = active_provider
        report.update({
            "live": capture.completed > 0,
            "phase": phase,
            "attempts": capture.completed,
            "failures": max(capture.failures, 1),
            "circuit_open": capture.circuit_open,
            "endpoint": endpoint_view(active_base),
            "elapsed_s": round(time.perf_counter() - started, 3),
            "calls": capture.calls,
            "argv": None,
        })
        update_progress(output, "audio-openai", phase, capture.completed, capture.completed, failure, "failed", total_known=True, archive=archive)
        return _finish(report)
    finally:
        capture.restore()
        logging.getLogger().removeFilter(log_filter)
        if work is not None:
            _scrub_tree(work, secrets)
        _scrub_tree(_output_dir(output) / "calls", secrets)


class Implementation:
    def __init__(self, settings: dict[str, Any] | None) -> None:
        self.settings = settings or {}
        self.interface_version = str(self.settings.get("interface_version") or "0.1.0-real-chain-runner")

    def invoke(self, operation: str, arguments: dict[str, Any], api: Any) -> tuple[dict[str, Any], list[Any]]:
        role = self.settings.get("role")
        if role != "audio_review" or operation != "run_bound":
            raise ModuleError("UnknownOperation", f"{role}/{operation}")
        mode = arguments["mode"]
        phase = arguments["phase"]
        output = arguments["output"]
        try:
            source = _resolve_upstream(arguments["upstream"])
            label, _parsed = _validate_audio_bound(source)
        except (FileNotFoundError, ValueError) as exc:
            return {"report": _audio_bound_failure(output, phase, _audio_failure_class(exc), str(exc))}, []

        policy_ver = _call_version(api, "provider.audio_llm/check_policy", self.interface_version)
        backend = resolve_audio_backend(api)
        if policy_ver is not None:
            policy = returned(api.call(ref("provider.audio_llm", "check_policy", policy_ver), {}))["policy"]
            granted = bool(policy["online_granted"])
        else:
            granted = bool(backend["granted"])
        key = str(backend["key"])
        base_state = str(backend["base_state"])
        model_sent = str(backend["model_sent"])

        if mode != "online" or not granted:
            report = _blank(BOUND_OPERATION, "offline", "offline", "none", "offline grant; no socket", model_sent=model_sent)
            report["phase"] = phase
            report["audio_provider"] = backend["provider"]
            if mode == "online" and not granted:
                report["status"] = "blocked_declaration"
                report["failure_class"] = "online_not_granted"
                report["detail"] = "explicit online grant is closed; no socket"
            report.update(_bound_fields(source, label, {}))
            return {"report": report}, []

        if not key:
            missing_msg = "GEMINI_API_KEY or GEMINI_BASE_URL unset"
            report = _blank(BOUND_OPERATION, "online", "blocked_credentials", "missing_credentials", missing_msg, model_sent=model_sent)
            report["phase"] = phase
            report["audio_provider"] = backend["provider"]
            report["env_mimo_base_url"] = base_state
            report.update(_bound_fields(source, label, {}))
            return {"report": report}, []

        if not backend["model_ok"]:
            report = _blank(BOUND_OPERATION, "online", "blocked_model", "model_not_verified", "refusing an unverified model name", model_sent=model_sent)
            report["phase"] = phase
            report["audio_provider"] = backend["provider"]
            report["model_before"] = backend["model_before"]
            report.update(_bound_fields(source, label, {}))
            return {"report": report}, []

        try:
            glossary = _resolve_audio_resources(api, self.interface_version)
            reuse_raw = _reuse_calls_dir(api)
        except (ModuleError, OSError, ValueError, json.JSONDecodeError) as exc:
            return {"report": _audio_bound_failure(output, phase, "invalid_upstream", str(exc))}, []

        allow_partial = bool(config_entry(api, "allow_partial_audio_review", False))
        report = _execute_audio(
            phase, output, key, source, label, glossary, reuse_raw, backend=backend,
            allow_partial=allow_partial, rescan_limit=config_entry(api, "overlap_rescan_limit", 0),
        )
        report["env_mimo_base_url"] = base_state
        return {"report": report}, []
