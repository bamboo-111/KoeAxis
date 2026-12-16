"""Official `stage.align` Host entrypoint with short-window recovery and MFA fallback."""
from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

from host.contracts import ModuleError, ref, returned
from modules.official.common.defaults import DEFAULT_ALIGN_MODEL, DEFAULT_ASR_MODEL, DEFAULT_MODEL_CACHE_DIR
from modules.official.common.models import AlignedSegment, AlignedToken, TranscriptSegment, WorkPaths, dataclass_to_dict
from modules.official.common.program_rules import GENERIC, ProgramRules, task_program
from modules.official.common.stage_runtime import default_legacy_root, has_declared_call
from modules.official.config_runtime.operations import config_entry
from modules.official.resource_runtime.operations import ManagedModelProxy
from modules.official.stage_align.aligner import (
    AlignTimingValidationConfig,
    QwenForcedAligner,
    repair_collapsed_name_timing,
    trim_leading_bgm_and_gap_drift,
    validate_aligned_token_timing,
)
from modules.official.stage_align.cpu_loader import (
    close_model,
    load_model,
    model_options,
    resource_device,
    validate_align_resources,
)
from modules.official.stage_align.fallback import (
    align_rows,
    digest,
    export_align_fallback_windows,
    initial_row,
    load_rows,
    merge_fallback_metadata,
    plain,
    timed,
    validate_fallback_alignment_content,
)
from modules.official.stage_transcribe.asr import QwenASRTranscriber

VERSION = "0.1.0-real-chain-runner"


def _outside_legacy(path: str | Path, legacy_root: Path | None) -> bool:
    if legacy_root is None:
        return True
    resolved = Path(path).resolve()
    legacy = legacy_root.resolve()
    return resolved != legacy and legacy not in resolved.parents


def _assert_outside(path: str | Path, label: str, legacy_root: Path | None) -> None:
    if not _outside_legacy(path, legacy_root):
        raise RuntimeError(label + " is inside the legacy repository: " + str(path))


def _dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _progress(progress_path: Path, step: str, **extra) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"steps": []}
    if progress_path.is_file():
        try:
            payload = json.loads(progress_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {"steps": []}
    if not isinstance(payload, dict):
        payload = {"steps": []}
    steps = payload.get("steps")
    if not isinstance(steps, list):
        steps = []
    steps.append({"step": step, **extra})
    payload["steps"] = steps
    payload["last_step"] = step
    temporary = progress_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, progress_path)


def _offline_env(work: Path, cache: Path, device: str, legacy_root: Path) -> dict[str, str | None]:
    home = work / "home"
    tmp = work / "tmp"
    for path in (home, tmp, work / "hf-home", work / "numba-cache", work / "mpl-cache", work / "torch-home"):
        _assert_outside(path, "writable dir", legacy_root)
        path.mkdir(parents=True, exist_ok=True)
    keys = (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "NUMBA_CACHE_DIR",
        "MPLCONFIGDIR",
        "TORCH_HOME",
        "PYTHONDONTWRITEBYTECODE",
        "CUDA_VISIBLE_DEVICES",
        "HOME",
        "USERPROFILE",
        "TEMP",
        "TMP",
        "MFA_ROOT_DIR",
    )
    previous = {key: os.environ.get(key) for key in keys}
    updates = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HOME": str(work / "hf-home"),
        "HF_HUB_CACHE": str(cache),
        "HUGGINGFACE_HUB_CACHE": str(cache),
        "NUMBA_CACHE_DIR": str(work / "numba-cache"),
        "MPLCONFIGDIR": str(work / "mpl-cache"),
        "TORCH_HOME": str(work / "torch-home"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "" if device == "cpu" else "0",
        "HOME": str(home),
        "USERPROFILE": str(home),
        "TEMP": str(tmp),
        "TMP": str(tmp),
    }
    for key in ("HF_HOME", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "TORCH_HOME", "HOME", "USERPROFILE", "TEMP", "TMP"):
        _assert_outside(updates[key], key, legacy_root)
    os.environ.update(updates)
    sys.dont_write_bytecode = True
    return previous


def _restore_env(previous: dict[str, str | None]) -> None:
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _write_recovery_inputs(
    work: Path,
    transcript_row: dict,
    failed_row: dict,
    aligned_rows: list[dict],
    source_audio: str | Path,
    legacy_root: Path,
) -> str:
    paths = WorkPaths.from_workdir(work)
    _assert_outside(work, "recovery workdir", legacy_root)
    paths.transcript_manifest.parent.mkdir(parents=True, exist_ok=True)
    neighbors = []
    segment_id = failed_row["segment_id"]
    index = next(i for i, row in enumerate(aligned_rows) if row.get("segment_id") == segment_id)
    if index > 0:
        neighbors.append(aligned_rows[index - 1])
    neighbors.append(failed_row)
    if index + 1 < len(aligned_rows):
        neighbors.append(aligned_rows[index + 1])
    _dump(paths.transcript_manifest, [transcript_row])
    _dump(paths.aligned_manifest, neighbors)
    return str(work)


def _run_short_window(
    work: Path,
    transcript_row: dict,
    initial_dict: dict,
    aligned_rows: list[dict],
    source_audio: str | Path,
    *,
    align_snap: Path,
    asr_snap: Path | None,
    cache: Path,
    device: str,
    progress_path: Path,
    legacy_root: Path,
    proxy_factory=None,
    stage_isolation: bool | None = None,
    bf16_storage: str | None = None,
) -> dict:
    """One model at a time: window export, short-window ASR retry, aligner, and content guard."""
    segment_id = transcript_row["segment_id"]
    segment_wav = Path(transcript_row["audio_path"])
    transcript = TranscriptSegment(
        segment_id=segment_id,
        audio_path=str(segment_wav),
        global_start_time=float(transcript_row["global_start_time"]),
        global_end_time=float(transcript_row["global_end_time"]),
        text=transcript_row["text"],
        language=transcript_row.get("language") or "Japanese",
        status="completed",
    )
    opts = model_options(device)
    _progress(progress_path, "short-window-export")
    output_dir = work / "diagnostics" / "align-fallback" / "asr-short-window" / segment_id
    _assert_outside(output_dir, "short-window output", legacy_root)
    windows = export_align_fallback_windows(segment_wav, transcript, output_dir, 3.0)
    asr_rows = []
    _progress(progress_path, "short-window-asr-load")
    asr_model_path = str(asr_snap or DEFAULT_ASR_MODEL)
    transcriber = QwenASRTranscriber(
        model_name=asr_model_path,
        **opts,
        attn_implementation=None,
        max_new_tokens=512,
        language=transcript.language,
        keep_raw_model_output=False,
        model_cache_dir=str(cache),
        local_files_only=True,
        batch_size=1,
    )
    load_model(
        transcriber,
        device=device,
        asr=True,
        proxy_factory=proxy_factory,
        stage_isolation=stage_isolation,
        bf16_storage=bf16_storage,
    )
    try:
        for window in windows:
            asr_result = transcriber.run_segment(window, cleanup=False)
            asr_rows.append(
                {
                    "window_segment_id": window.segment_id,
                    "global_start_time": window.global_start_time,
                    "global_end_time": window.global_end_time,
                    "asr_status": asr_result.status,
                    "asr_text": asr_result.text,
                    "asr_error": asr_result.error,
                    "audio_path": window.audio_path,
                    "language": asr_result.language or transcript.language,
                }
            )
    finally:
        close_model(transcriber, device=device)

    _progress(progress_path, "short-window-align-load", windows=len(asr_rows))
    aligner = QwenForcedAligner(
        model_name=str(align_snap),
        **opts,
        attn_implementation=None,
        keep_raw_model_output=False,
        keep_failed_tokens=False,
        model_cache_dir=str(cache),
        local_files_only=True,
        timing_validation_config=AlignTimingValidationConfig(),
    )
    load_model(
        aligner,
        device=device,
        asr=False,
        proxy_factory=proxy_factory,
        stage_isolation=stage_isolation,
        bf16_storage=bf16_storage,
    )
    completed = []
    try:
        for row in asr_rows:
            if row["asr_status"] != "completed" or not str(row["asr_text"] or "").strip():
                row["align_status"] = "skipped"
                row["align_error"] = "empty ASR reference text"
                row["token_count"] = 0
                continue
            window_transcript = TranscriptSegment(
                segment_id=row["window_segment_id"],
                audio_path=row["audio_path"],
                global_start_time=row["global_start_time"],
                global_end_time=row["global_end_time"],
                text=row["asr_text"],
                language=row["language"],
                status="completed",
            )
            alignment = aligner.run_segment(window_transcript, cleanup=False)
            aligned = dataclass_to_dict(alignment)
            row["align_status"] = aligned.get("status")
            row["align_error"] = aligned.get("error")
            row["token_count"] = len(aligned.get("tokens") or [])
            if aligned.get("status") == "completed" and aligned.get("tokens"):
                completed.extend(aligned["tokens"])
    finally:
        close_model(aligner, device=device)

    tokens = sorted(completed, key=lambda token: (token["start_time"], token["end_time"]))
    token_objects = [
        AlignedToken(text=token["text"], start_time=token["start_time"], end_time=token["end_time"])
        for token in tokens
    ]
    content_error = validate_fallback_alignment_content(transcript.text, token_objects)
    merged = "".join(str(row.get("asr_text") or "").strip() for row in asr_rows)
    timing_error = validate_aligned_token_timing(
        token_objects,
        transcript.global_start_time,
        transcript.global_end_time,
    )
    failed = (not tokens) or bool(content_error) or bool(timing_error)
    report: dict = {
        "input": "explicit transcript segment",
        "transcript_text": transcript_row.get("text"),
        "branch": "initial-align",
        "initial": {
            "status": initial_dict.get("status"),
            "error": initial_dict.get("error"),
            "alignment_state": initial_dict.get("alignment_state"),
            "token_count": len(initial_dict.get("tokens") or []),
        },
        "models": ["aligner", "asr", "aligner"],
        "one_model_at_a_time": True,
        "enter_short_window": True,
        "short_window": {
            "fallback": "asr-short-window",
            "original_error": initial_dict.get("error"),
            "window_seconds": 3.0,
            "window_count": len(windows),
            "completed_window_alignments": sum(
                1 for row in asr_rows if row.get("align_status") == "completed" and row.get("token_count")
            ),
            "merged_asr_text": merged,
            "content_error": content_error,
            "windows": [
                {
                    key: row[key]
                    for key in (
                        "window_segment_id",
                        "global_start_time",
                        "global_end_time",
                        "asr_status",
                        "asr_text",
                        "align_status",
                        "align_error",
                        "token_count",
                    )
                    if key in row
                }
                for row in asr_rows
            ],
            "branch_note": "sequential one-model; original helper keeps aligner and ASR resident together",
        },
        "enter_mfa": bool(failed),
        "mfa_skipped_reason": None if failed else "short-window content guard passed; original rule accepts it",
    }
    metadata = {k: v for k, v in report["short_window"].items() if k != "branch_note"}
    metadata["windows"] = [{k: v for k, v in row.items() if k != "language"} for row in asr_rows]
    error = content_error or timing_error or initial_dict.get("error") or "ASR short-window fallback produced no aligned tokens"
    full = AlignedSegment(
        segment_id=segment_id,
        audio_path=str(segment_wav),
        global_start_time=transcript.global_start_time,
        global_end_time=transcript.global_end_time,
        text=transcript.text,
        language=transcript.language,
        tokens=[AlignedToken(**item) for item in (initial_dict.get("tokens") or [])] if failed else token_objects,
        raw_model_output=merge_fallback_metadata(initial_dict.get("raw_model_output"), metadata),
        status="failed" if failed else "completed",
        error=error if failed else None,
    )
    full_row = dataclass_to_dict(full)
    report["aligned_row"] = full_row
    if failed:
        _write_recovery_inputs(work, transcript_row, full_row, aligned_rows, source_audio, legacy_root)
        report["work_dir"] = str(work)
        report["aligned"] = {
            "text": transcript.text,
            "status": "failed",
            "alignment_backend": "qwen",
            "alignment_state": "failed",
            "tokens": [
                {"text": t.get("text"), "start_time": t.get("start_time"), "end_time": t.get("end_time")}
                for t in (initial_dict.get("tokens") or [])
                if isinstance(t, dict)
            ],
            "error": error,
        }
    else:
        report["aligned"] = {
            "text": transcript.text,
            "status": "completed",
            "alignment_backend": "qwen",
            "alignment_state": "completed_exact",
            "tokens": [{"text": t.text, "start_time": t.start_time, "end_time": t.end_time} for t in token_objects],
            "error": None,
        }
    _progress(progress_path, "short-window-done", content_error=content_error, enter_mfa=report["enter_mfa"])
    return plain(report)


def _run_real_alignment(
    rows: list[dict],
    work: Path,
    source_audio: str | Path,
    api_mfa,
    *,
    resources: dict | None,
    short_window_asr: bool = True,
    on_content_mismatch: str = "fail",
    legacy_root: Path | None = None,
    proxy_factory=None,
    stage_isolation: bool | None = None,
    program: ProgramRules = GENERIC,
    bf16_storage: str | None = None,
) -> dict:
    effective_legacy = legacy_root or default_legacy_root()
    work = Path(work)
    _assert_outside(work, "chain work", effective_legacy)
    work.mkdir(parents=True, exist_ok=True)
    if not Path(source_audio).is_file():
        raise ValueError("source audio missing")
    if any(not Path(r["audio_path"]).is_file() for r in rows):
        raise ValueError("explicit segment audio missing")
    if resources is not None:
        resolved = validate_align_resources(resources)
        device = resolved["device"]
        cache = resolved["cache"]
        align_snap = resolved["align_model"]
        asr_snap = resolved.get("asr_model")
    else:
        device = "cuda"
        cache = Path(DEFAULT_MODEL_CACHE_DIR)
        align_snap = Path(DEFAULT_ALIGN_MODEL)
        asr_snap = Path(DEFAULT_ASR_MODEL)
    opts = model_options(device)
    progress_path = work / "progress.json"
    old_env = _offline_env(work, cache, device, effective_legacy)
    old_cwd = Path.cwd()
    timings: list[dict] = []
    try:
        os.chdir(work)
        model = QwenForcedAligner(
            model_name=str(align_snap),
            **opts,
            attn_implementation=None,
            keep_raw_model_output=False,
            keep_failed_tokens=False,
            model_cache_dir=str(cache),
            local_files_only=True,
            timing_validation_config=AlignTimingValidationConfig(),
        )
        initial: list[dict] = []
        try:
            with timed(timings, "align_load"):
                load_model(
                    model,
                    device=device,
                    asr=False,
                    proxy_factory=proxy_factory,
                    stage_isolation=stage_isolation,
                    bf16_storage=bf16_storage,
                )
            with timed(timings, "align_inference_and_loop"):
                for i, row in enumerate(rows):
                    initial.append(initial_row(row, model, cleanup=(device == "cuda" and (i + 1) % 4 == 0)))
                    if (i + 1) % 25 == 0 or i + 1 == len(rows):
                        _progress(progress_path, "initial-alignment", done=i + 1, total=len(rows))
        finally:
            with timed(timings, "align_release"):
                close_model(model, device=device)
        _dump(work / "initial_aligned_segments.json", initial)
        initial_iter = iter(initial)

        def short(row, init_row, neighbors):
            segment_work = work / "recovery" / row["segment_id"]
            segment_work.mkdir(parents=True, exist_ok=True)
            with timed(timings, "short_window_total", segment_id=row["segment_id"]):
                return _run_short_window(
                    segment_work,
                    row,
                    init_row,
                    neighbors,
                    source_audio,
                    align_snap=align_snap,
                    asr_snap=asr_snap,
                    cache=cache,
                    device=device,
                    progress_path=progress_path,
                    legacy_root=effective_legacy,
                    proxy_factory=proxy_factory,
                    stage_isolation=stage_isolation,
                    bf16_storage=bf16_storage,
                )

        def mfa(row, short_report):
            with timed(timings, "mfa_call_total", segment_id=row["segment_id"]):
                return api_mfa(short_report["work_dir"], row["segment_id"], source_audio)

        aligned, branches = align_rows(
            rows,
            lambda row: next(initial_iter),
            short,
            mfa,
            short_window_asr=short_window_asr,
            on_content_mismatch=on_content_mismatch,
        )
        trim_leading_bgm_and_gap_drift(aligned, source_audio_path=source_audio, program=program)
        secondary = work.parent / "asr_secondary_words.json"
        if program.aliases and secondary.is_file():
            words = json.loads(secondary.read_text(encoding="utf-8-sig")).get("words", [])
            repair_collapsed_name_timing(aligned, words, program)
        _dump(work / "aligned_segments.json", aligned)
        _dump(work / "branches.json", branches)
    finally:
        try:
            _dump(
                work / "alignment_timing.json",
                {
                    "schema": "alignment-timing-v1",
                    "clock": "perf_counter",
                    "records": timings,
                    "short_window_breakdown": "unknown",
                    "mfa_breakdown": "unknown",
                },
            )
        except OSError:
            pass
        os.chdir(old_cwd)
        _restore_env(old_env)

    report = {
        "count": len(aligned),
        "initial_failed": sum(r.get("status") == "failed" for r in initial),
        "failed": sum(r.get("status") != "completed" for r in aligned),
        "branches": branches,
        "legacy_changes": [],
        "aligned_path": str(work / "aligned_segments.json"),
        "aligned_sha256": digest(work / "aligned_segments.json"),
    }
    if not short_window_asr or on_content_mismatch != "fail":
        report["align_degraded_count"] = sum(bool(row.get("align_degraded")) for row in aligned)
    return report


class Implementation:
    """Host module entrypoint for official `stage.align`."""

    def __init__(self, settings):
        self.settings = settings
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation, arguments, api):
        if operation != "run_bound":
            raise ModuleError("UnknownOperation", operation)
        resources = arguments.get("resources")
        resource_device(resources)
        try:
            rows = load_rows(arguments["transcript_source"])
            raw = arguments["raw_source"]
            if raw:
                load_rows(raw)
            if arguments["mode"] == "offline":

                def initial(row):
                    return {"segment_id": row["segment_id"], "status": "failed" if row["segment_id"] == "b" else "completed"}

                def short(row, first, neighbors):
                    return {
                        "aligned_row": first,
                        "enter_mfa": True,
                        "neighbor_ids": [item["segment_id"] for item in neighbors],
                        "language": row.get("language"),
                    }

                def mfa(row, report):
                    return {"aligned_row": {"segment_id": row["segment_id"], "status": "completed"}}

                aligned, branches = align_rows(rows, initial, short, mfa)
                report = {
                    "mode": "offline",
                    "count": len(aligned),
                    "failed": sum(x["status"] != "completed" for x in aligned),
                    "neighbor_ids": branches[0]["short_window"]["neighbor_ids"],
                    "language": branches[0]["short_window"]["language"],
                    "models_run": False,
                }
            elif arguments["mode"] == "real":
                legacy_root_cfg = config_entry(api, "legacy_root", None)
                legacy_root = Path(legacy_root_cfg) if isinstance(legacy_root_cfg, str) and legacy_root_cfg else None
                stage_iso = config_entry(api, "stage_isolation", None)
                bf16_storage = config_entry(api, "align_bf16_storage", None)
                proxy_factory = None
                has_models = has_declared_call(api, "resource.models/acquire_worker")
                cm = api.resource_stage() if hasattr(api, "resource_stage") else contextlib.nullcontext()
                with cm:
                    if has_models:
                        proxy_factory = lambda model, asr=False: ManagedModelProxy(
                            api,
                            model,
                            asr=asr,
                            interface_version=self.interface_version,
                        )

                    def mfa(work_dir, segment_id, source_audio):
                        mfa_args = {"work_dir": work_dir, "segment_id": segment_id, "source_audio": source_audio}
                        if resources is not None:
                            mfa_args["resources"] = resources
                        return returned(
                            api.call(ref("provider.mfa", "align_bound", self.interface_version), mfa_args)
                        )["report"]

                    options = resources or {}
                    report = _run_real_alignment(
                        rows,
                        arguments["work_dir"],
                        arguments["source_audio"],
                        mfa,
                        resources=resources,
                        short_window_asr=options.get("short_window_asr", True),
                        on_content_mismatch=options.get("on_content_mismatch", "fail"),
                        legacy_root=legacy_root,
                        proxy_factory=proxy_factory,
                        stage_isolation=bool(stage_iso) if stage_iso is not None else None,
                        program=task_program(api),
                        bf16_storage=str(bf16_storage) if bf16_storage is not None else None,
                    )
                    report.update(
                        {
                            "mode": "real",
                            "models_run": True,
                            "transcript_sha256": digest(arguments["transcript_source"]),
                            "raw_sha256": digest(raw) if raw else None,
                        }
                    )
            else:
                raise ValueError("invalid mode")
            return {"report": report}, []
        except ModuleError as exc:
            if exc.error["category"] == "InvalidConfig":
                raise
            raise ModuleError("BoundAlignmentFailed", type(exc).__name__ + ": " + str(exc)) from exc
        except Exception as exc:
            raise ModuleError("BoundAlignmentFailed", type(exc).__name__ + ": " + str(exc)) from exc
