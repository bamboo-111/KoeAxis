"""Host entry for official stage.split/run_bound (zero qwen_asr/optimizer imports)."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from host.contracts import ModuleError, ref, returned
from modules.official.common.align_validation import _normalize_content, aligned_manifest_to_asr_data
from modules.official.common.asr_data import ASRData, ASRDataSeg
from modules.official.common.models import WorkPaths
from modules.official.common.speaker_assign import SpeakerTrack, cache_key, load_enrollment
from modules.official.provider_text_llm.telemetry import (
    BOUND_FILES,
    CircuitOpen,
    GeminiSlotPool,
    RELAY_GEMINI_MODEL,
    ROOT,
    STAGE_BOUND_OPERATION,
    STAGE_OPERATION,
    TextLlmCapture,
    WORKERS,
    RedactLog,
    _copy_inputs,
    _inside,
    _load_bound_json,
    _output_dir,
    _resolve_upstream,
    _segment_ids,
    _sha_file,
    _source_label,
    _write_json,
    classify_message,
    correct_gemini_model,
    endpoint_view,
    is_accepted_gemini_model,
    load_llm_spec,
    online_granted,
    resolve_llm_workers,
    resolve_stage_model_slots,
    resolve_stage_reasoning_effort,
    read_gemini_slots,
    call_version,
    scrub,
    update_progress,
)
from modules.official.stage_split.bridge_guards import (
    validate_split_content_preserved,
    validate_split_short_responses_preserved,
)
from modules.official.common.program_rules import GENERIC, ProgramRules, task_program
from modules.official.stage_split.split_runner import run_split_stage

SPEAKER_ENROLL_ENV = "REAL_CHAIN_LLM_SPEAKER_ENROLL"
SPEAKER_NPZ_ENV = "REAL_CHAIN_LLM_SPEAKER_NPZ"
SOURCE_AUDIO_ENV = "REAL_CHAIN_LLM_SOURCE_AUDIO"
SPEAKER_RESOURCE_ENVS = (SPEAKER_ENROLL_ENV, SPEAKER_NPZ_ENV, SOURCE_AUDIO_ENV)

_call_version = call_version


def _blank(
    mode: str,
    status: str,
    failure_class: str,
    detail: str = "",
    *,
    model_sent: str = RELAY_GEMINI_MODEL,
) -> dict[str, Any]:
    return {
        "stage": "split",
        "operation": STAGE_OPERATION["split"],
        "mode": mode,
        "status": status,
        "live": False,
        "attempts": 0,
        "failures": 0,
        "failure_class": failure_class,
        "circuit_open": False,
        "model_sent": model_sent,
        "model_before": "",
        "baseline_model": RELAY_GEMINI_MODEL,
        "alias_equivalence": False,
        "episode_pass": False,
        "chain_pass": False,
        "argv": None,
        "detail": detail,
        "endpoint": endpoint_view(""),
        "inputs": {},
        "counts": {},
        "calls": [],
        "tokens": {"prompt_tokens": 0, "completion_tokens": 0},
        "elapsed_s": 0.0,
        "artifact": "",
        "new_not_baseline": True,
        "host_isolation": "host does not enforce network isolation; environment.network is a report field",
    }


def _bound_fields(source: Path, label: str) -> dict[str, Any]:
    return {
        "operation": STAGE_BOUND_OPERATION["split"],
        "lineage": "supplied",
        "source_label": label,
        "upstream": str(source),
        "read_baseline_fallback": False,
        "explicit_path_is_baseline_tree": False,
        "claimed_this_round": False,
        "chain_pass": False,
        "chain_passed": False,
        "migration_equivalence": "NOT_ASSESSED",
        "coverage": "explicit_input_only",
        "required_files": list(BOUND_FILES["split"]),
        "optional_files": ["lineage.json"],
        "in_baseline_order": True,
        "audio_copied": False,
    }


def _bound_failure(output: str, repeat: str, failure_class: str, detail: str) -> dict[str, Any]:
    report = _blank("online", "failed", failure_class, detail[:300])
    report["repeat"] = repeat
    report["live"] = False
    report["attempts"] = 0
    report["operation"] = STAGE_BOUND_OPERATION["split"]
    report["lineage"] = "supplied"
    report["read_baseline_fallback"] = False
    report["claimed_this_round"] = False
    report["chain_pass"] = False
    report["chain_passed"] = False
    report["migration_equivalence"] = "NOT_ASSESSED"
    report["coverage"] = "explicit_input_only"
    report["required_files"] = list(BOUND_FILES["split"])
    report["optional_files"] = ["lineage.json"]
    report["in_baseline_order"] = True
    report["audio_copied"] = False
    try:
        if output and _output_dir(output).is_dir():
            update_progress(output, "split", repeat, 0, 0, failure_class, "failed", total_known=True)
    except (OSError, RuntimeError, ValueError):
        pass
    return report


def _failure_class_for_bound(exc: Exception) -> str:
    message = str(exc)
    if isinstance(exc, FileNotFoundError) or message.startswith("missing upstream") or message.startswith("upstream path does not exist"):
        return "missing_upstream"
    if message.startswith("parse failed"):
        return "parse_failed"
    if message.startswith("id mismatch") or message.startswith("id dependency"):
        return "id_mismatch"
    return "invalid_upstream"


def _validate_split_bound(source: Path) -> str:
    names = BOUND_FILES["split"]
    parsed = {name: _load_bound_json(source, name) for name in names}
    label = _source_label(source)
    aligned_ids = _segment_ids(parsed["aligned_segments.json"], "aligned_segments.json")
    transcript_ids = set(_segment_ids(parsed["transcript_segments.json"], "transcript_segments.json"))
    missing = [item for item in aligned_ids if item not in transcript_ids]
    if missing:
        raise ValueError("id mismatch: aligned segment_id not in transcript: " + ",".join(missing))
    return label


def _resource_path(api: Any, name: str) -> Path | None:
    raw = str(api.environment(name, "") or "").strip()
    if not raw:
        return None
    text = raw.replace("\\", "/")
    if ".." in text.split("/"):
        raise ValueError("resource path is unsafe: " + name)
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _speaker_requested(api: Any) -> bool:
    declared = set((getattr(api, "declaration", None) or {}).get("environment") or [])
    return any(str(api.environment(name, "") or "").strip() for name in SPEAKER_RESOURCE_ENVS if name in declared)


def _speaker_binding(api: Any, explicit: Any = None) -> dict[str, Any]:
    if explicit is None:
        enroll = _resource_path(api, SPEAKER_ENROLL_ENV)
        npz = _resource_path(api, SPEAKER_NPZ_ENV)
        audio = _resource_path(api, SOURCE_AUDIO_ENV)
    else:
        if not isinstance(explicit, dict) or set(explicit) != {"enroll", "npz", "audio"}:
            raise ValueError("speaker_resources requires enroll, npz and audio")
        if any(not isinstance(explicit[key], str) or not Path(explicit[key]).is_absolute() for key in explicit):
            raise ValueError("speaker resource paths must be absolute")
        enroll, npz, audio = (Path(explicit[key]).resolve() for key in ("enroll", "npz", "audio"))
    missing = [
        name for name, path in (
            (SPEAKER_ENROLL_ENV, enroll),
            (SPEAKER_NPZ_ENV, npz),
            (SOURCE_AUDIO_ENV, audio),
        )
        if path is None or not path.is_file()
    ]
    if missing:
        raise ValueError("speaker resource missing: " + ",".join(missing))
    assert enroll is not None and npz is not None and audio is not None
    enrollment = load_enrollment(enroll)
    with np.load(npz, allow_pickle=False) as packed:
        meta = json.loads(str(packed["meta"]))
    key = meta.get("key") if isinstance(meta, dict) else None
    if not isinstance(key, dict):
        raise ValueError("speaker cache has no key")
    stat = audio.stat()
    if int(key.get("audio_size") or -1) != stat.st_size:
        raise ValueError("speaker cache audio size does not match the source audio")
    if str(key.get("enrollment") or "") != enrollment.digest:
        raise ValueError("speaker cache enrollment digest does not match")
    if key.get("speakers") not in ([], None):
        raise ValueError("speaker cache was built for an explicit speaker subset")
    if int(key.get("version") or 0) != 2:
        raise ValueError("speaker cache version is not reusable")
    return {
        "enroll": str(enroll),
        "npz": str(npz),
        "audio": str(audio),
        "audio_sha256": _sha_file(audio),
        "npz_sha256": _sha_file(npz),
        "enrollment_digest": enrollment.digest,
        "cache_mtime_ns": int(key.get("audio_mtime_ns") or 0),
    }


def _install_speaker_cache(work: Path, binding: dict[str, Any]) -> dict[str, Any]:
    audio_dest = work / "audio.wav"
    npz_dest = work / "speaker_scores.npz"
    shutil.copy2(binding["audio"], audio_dest)
    shutil.copyfile(binding["npz"], npz_dest)
    if _sha_file(audio_dest) != binding["audio_sha256"]:
        raise ValueError("staged speaker audio hash differs from the cached source")
    enrollment = load_enrollment(binding["enroll"])
    if enrollment.digest != binding["enrollment_digest"]:
        raise ValueError("speaker enrollment digest changed")
    key = cache_key(audio_dest, enrollment, None)
    retargeted = False
    track = SpeakerTrack.load(npz_dest, key)
    if track is None:
        loose = SpeakerTrack.load(npz_dest, None)
        if loose is None:
            raise ValueError("speaker cache unreadable")
        loose.save(npz_dest, key)
        retargeted = True
        track = SpeakerTrack.load(npz_dest, key)
    if track is None:
        raise ValueError("speaker cache did not bind to the staged audio")
    public = {
        "reused": True,
        "retargeted": retargeted,
        "members": [str(item) for item in track.members],
        "npz_sha256": binding["npz_sha256"],
        "audio_sha256": binding["audio_sha256"],
        "enrollment_digest": enrollment.digest,
        "baseline_used_speaker": True,
        "gpu_used": False,
    }
    binding["public"] = public
    return public


def _norm_text(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or ""))


def _ordered_items(payload: dict[str, Any]) -> list[Any]:
    def sort_key(key: Any) -> tuple[int, int | str]:
        text = str(key)
        return (0, int(text)) if text.isdigit() else (1, text)

    return [payload[key] for key in sorted(payload, key=sort_key)]


def _split_product_error(split_file: Path, aligned_payload: Any) -> str:
    if not split_file.is_file():
        return "split artifact missing"
    try:
        payload = json.loads(split_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "split artifact parse failed"
    if not isinstance(payload, dict) or not payload:
        return "split artifact empty"
    try:
        aligned_ids = set(_segment_ids(aligned_payload, "aligned_segments.json"))
    except ValueError as exc:
        return str(exc)
    for key, item in payload.items():
        if not isinstance(item, dict) or "original_subtitle" not in item:
            return "split item missing original_subtitle: " + str(key)
        sid = item.get("segment_id")
        if sid and str(sid) not in aligned_ids:
            return "split segment_id not in aligned: " + str(sid)
    return ""


def _split_covers_aligned(split_file: Path, aligned_payload: Any) -> bool:
    if not split_file.is_file() or not isinstance(aligned_payload, list):
        return False
    try:
        payload = json.loads(split_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or not payload:
        return False
    produced = "".join(
        _norm_text(item.get("original_subtitle"))
        for item in _ordered_items(payload)
        if isinstance(item, dict)
    )
    expected = "".join(_norm_text(item.get("text")) for item in aligned_payload if isinstance(item, dict))
    return bool(expected) and produced == expected


class _GuardCue:
    def __init__(self, text: Any, start: Any, end: Any) -> None:
        self.text = str(text or "")
        self.start_time = start
        self.end_time = end


def _official_split_guard(split_file: Path, aligned_file: Path, transcript_file: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "passed": False,
        "error": "",
        "content": "not_run",
        "short_response": "not_run",
        "source_key_len": 0,
        "result_key_len": 0,
        "source_key_sha256": "",
        "result_key_sha256": "",
        "legacy_aligned_text_cover": False,
    }
    try:
        aligned_payload = json.loads(aligned_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        report["error"] = "split guard input unreadable"
        return report
    report["legacy_aligned_text_cover"] = _split_covers_aligned(split_file, aligned_payload)
    product_error = _split_product_error(split_file, aligned_payload)
    if product_error:
        report["error"] = product_error
        report["content"] = "fail"
        return report
    if aligned_file.name != "aligned_segments.json" or transcript_file.name != "transcript_segments.json":
        report["error"] = "adapter guard requires aligned_segments.json and transcript_segments.json"
        return report
    if aligned_file.parent.resolve() != transcript_file.parent.resolve():
        report["error"] = "adapter guard requires aligned and transcript in one directory"
        return report
    try:
        split_payload = json.loads(split_file.read_text(encoding="utf-8"))
        source = aligned_manifest_to_asr_data(WorkPaths.from_workdir(aligned_file.parent), ASRData, ASRDataSeg)
        cues = [
            _GuardCue(item.get("original_subtitle"), item.get("start_time"), item.get("end_time"))
            for item in _ordered_items(split_payload)
            if isinstance(item, dict)
        ]
        source_key = _normalize_content("".join(str(segment.text) for segment in source.segments))
        result_key = _normalize_content("".join(cue.text for cue in cues))
        report["source_key_len"] = len(source_key)
        report["result_key_len"] = len(result_key)
        report["source_key_sha256"] = hashlib.sha256(source_key.encode("utf-8")).hexdigest()
        report["result_key_sha256"] = hashlib.sha256(result_key.encode("utf-8")).hexdigest()
        validate_split_content_preserved(source.segments, cues, normalize_content=_normalize_content)
        report["content"] = "pass"
        validate_split_short_responses_preserved(source.segments, cues, normalize_content=_normalize_content)
        report["short_response"] = "pass"
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)[:300]
        if report["content"] != "pass":
            report["content"] = "fail"
        else:
            report["short_response"] = "fail"
    return report


def _stage_business_complete(manifest: Path | None, capture: TextLlmCapture) -> bool:
    if capture.circuit_open or manifest is None or not manifest.is_file():
        return False
    if capture.completed <= 0 and capture.reused_count <= 0:
        return False
    aligned_path = manifest.parent / "aligned_segments.json"
    transcript_path = manifest.parent / "transcript_segments.json"
    try:
        aligned_payload = json.loads(aligned_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if _split_product_error(manifest, aligned_payload):
        return False
    if transcript_path.is_file() and manifest.name == "split_segments.json":
        return bool(_official_split_guard(manifest, aligned_path, transcript_path)["passed"])
    return _split_covers_aligned(manifest, aligned_payload)


def _prepare(
    output: str,
    repeat: str,
    names: list[str],
    source_dir: Path,
    origin_extra: dict[str, Any],
    *,
    model_sent: str = RELAY_GEMINI_MODEL,
) -> tuple[Path, dict[str, str]]:
    directory = _output_dir(output)
    dest = _inside(directory / "stages" / f"split-{repeat}", directory)
    if dest.exists():
        shutil.rmtree(dest)
    copied = _copy_inputs(dest, names, source_dir)
    origin = {
        "new_not_baseline": True,
        "stage": "split",
        "repeat": repeat,
        "model_sent": model_sent,
        "baseline_model": RELAY_GEMINI_MODEL,
        "alias_equivalence": False,
        "inputs": copied,
        "note": "produced by this run; not a baseline B file",
    }
    origin.update(origin_extra)
    _write_json(dest / "origin.json", origin)
    return dest, copied


def _count_manifest(path: Path) -> int:
    if not path.is_file():
        return 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    return len(payload) if isinstance(payload, (dict, list)) else 0


def _execute_split(
    output: str,
    repeat: str,
    slots: list[dict[str, str]],
    before: str,
    source_dir: Path,
    source_label: str,
    speaker: dict[str, Any] | None = None,
    *,
    model_sent: str = RELAY_GEMINI_MODEL,
    reasoning_effort: str = "",
    workers: int = WORKERS,
    program: ProgramRules = GENERIC,
) -> dict[str, Any]:
    started = time.perf_counter()
    secrets = [slot["key"] for slot in slots]
    capture = TextLlmCapture(output, "split", repeat, secrets)
    log_filter = RedactLog(secrets)
    logging.getLogger().addFilter(log_filter)
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.ERROR)
    update_progress(output, "split", repeat, 0, 0, "none", "running", total_known=False)
    copied: dict[str, str] = {}
    origin_extra = {
        "lineage": "supplied",
        "source_label": source_label,
        "upstream": str(source_dir),
        "read_baseline_fallback": False,
        "claimed_this_round": False,
        "note": "caller-supplied bytes; not a this-round upstream claim",
        "in_baseline_order": True,
    }

    def _finish(report: dict[str, Any]) -> dict[str, Any]:
        report.update(_bound_fields(source_dir, source_label))
        if report.get("status") == "partial" and not str(report.get("detail") or "").strip():
            report["detail"] = "explicit upstream consumed; not a chain pass"
        return report

    slot_pool: GeminiSlotPool | None = None
    try:
        capture.install()
        work, copied = _prepare(
            output,
            repeat,
            ["aligned_segments.json", "transcript_segments.json"],
            source_dir,
            origin_extra,
            model_sent=model_sent,
        )
        if speaker is not None:
            _install_speaker_cache(work, speaker)
        slot = slots[0]
        slot_pool = GeminiSlotPool(slots) if len(slots) > 1 else None
        run_split_stage(
            program=program,
            work_paths=WorkPaths.from_workdir(work),
            llm_model=model_sent,
            base_url=slot["base"],
            api_key=slot["key"],
            thread_num=workers,
            max_word_count_cjk=18,
            max_word_count_english=18,
            prompt_limit_ratio=0.8,
            disable_thinking=False,
            llm_extra_body={"reasoning_effort": reasoning_effort} if reasoning_effort else None,
            timeout=180.0 if model_sent.startswith("gemini-helium") else (300.0 if model_sent.startswith("gemini-4-") else 180.0),
            split_mode="rule",
            split_boundaries="bunsetsu",
            speaker_enroll=None if speaker is None else speaker["enroll"],
            max_merge_chars=28,
            max_merge_gap_ms=600,
            slot_pool=slot_pool,
        )
        manifest = work / "split_segments.json"
        counts = {"items": _count_manifest(manifest), "requests": capture.completed}
        status = "passed"
        if capture.circuit_open or (capture.completed and capture.failures == capture.completed):
            status = "failed"
        elif capture.failures:
            status = "partial"
        elif counts["items"] <= 0 or (capture.completed <= 0 and capture.reused_count <= 0):
            status = "failed"
        failure = capture.failure_class if status != "passed" else "none"
        if status == "passed":
            status = "partial"
        update_progress(
            output, "split", repeat, capture.completed,
            capture.total if capture.total_known else capture.completed,
            failure, status, total_known=True,
        )
        report = _blank("online", status, failure, model_sent=model_sent)
        report.update({
            "live": True,
            "attempts": capture.completed,
            "failures": capture.failures,
            "circuit_open": capture.circuit_open,
            "model_before": before,
            "reasoning_effort": reasoning_effort or ("medium" if model_sent.startswith(("gemini-4-", "gemini-helium")) else "high"),
            "endpoint": endpoint_view(slots[0]["base"]),
            "routing": slot_pool.summary() if slot_pool is not None else None,
            "inputs": copied,
            "counts": counts,
            "calls": capture.calls,
            "tokens": {"prompt_tokens": capture.tokens_in, "completion_tokens": capture.tokens_out},
            "elapsed_s": round(time.perf_counter() - started, 3),
            "artifact": str(manifest.relative_to(_output_dir(output))).replace("\\", "/") if manifest.is_file() else "",
            "repeat": repeat,
            "business_complete": _stage_business_complete(manifest, capture),
            "reused_responses": capture.reused_count,
            "content_guard": manifest.is_file(),
        })
        if speaker is not None:
            report["speaker"] = speaker.get("public") or {}
        return _finish(report)
    except CircuitOpen as exc:
        failure = exc.failure_class or "circuit"
        update_progress(output, "split", repeat, capture.completed, capture.completed, failure, "failed", total_known=True)
        report = _blank("online", "failed", failure, "deterministic stop", model_sent=model_sent)
        report.update({
            "live": True,
            "attempts": capture.completed,
            "failures": capture.failures,
            "circuit_open": True,
            "model_before": before,
            "reasoning_effort": reasoning_effort or ("medium" if model_sent.startswith(("gemini-4-", "gemini-helium")) else "high"),
            "endpoint": endpoint_view(slots[0]["base"]),
            "routing": slot_pool.summary() if slot_pool is not None else None,
            "inputs": copied,
            "calls": capture.calls,
            "tokens": {"prompt_tokens": capture.tokens_in, "completion_tokens": capture.tokens_out},
            "elapsed_s": round(time.perf_counter() - started, 3),
            "repeat": repeat,
            "business_complete": False,
            "reused_responses": capture.reused_count,
        })
        return _finish(report)
    except Exception as exc:
        failure = classify_message(scrub(str(exc), secrets))["class"]
        update_progress(output, "split", repeat, capture.completed, capture.completed, failure, "failed", total_known=True)
        report = _blank("online", "failed", failure, scrub(str(exc), secrets)[:300], model_sent=model_sent)
        report.update({
            "live": capture.completed > 0,
            "attempts": capture.completed,
            "failures": max(capture.failures, 1),
            "circuit_open": capture.circuit_open,
            "model_before": before,
            "endpoint": endpoint_view(slots[0]["base"]) if slots else endpoint_view(""),
            "inputs": copied,
            "calls": capture.calls,
            "elapsed_s": round(time.perf_counter() - started, 3),
            "repeat": repeat,
            "business_complete": False,
            "reused_responses": capture.reused_count,
        })
        return _finish(report)
    finally:
        capture.restore()
        logging.getLogger().removeFilter(log_filter)


class Implementation:
    def __init__(self, settings: dict[str, Any] | None) -> None:
        self.settings = settings or {}
        self.interface_version = str(self.settings.get("interface_version") or "0.1.0-real-chain-runner")

    def invoke(self, operation: str, arguments: dict[str, Any], api: Any) -> tuple[dict[str, Any], list[Any]]:
        role = self.settings.get("role")
        if role != "split" or operation != "run_bound":
            raise ModuleError("UnknownOperation", f"{role}/{operation}")
        mode = arguments["mode"]
        repeat = arguments["repeat"]
        output = arguments["output"]
        try:
            source = _resolve_upstream("split", arguments["upstream"])
            label = _validate_split_bound(source)
        except (FileNotFoundError, ValueError) as exc:
            return {"report": _bound_failure(output, repeat, _failure_class_for_bound(exc), str(exc))}, []

        policy_ver = _call_version(api, "provider.text_llm/check_policy", self.interface_version)
        if policy_ver is not None:
            policy = returned(api.call(ref("provider.text_llm", "check_policy", policy_ver), {}))["policy"]
            granted = bool(policy["online_granted"])
            slots, before = read_gemini_slots(api)
        else:
            flag = str(api.environment("REAL_LLM_STAGES_ONLINE", "") or "")
            granted = online_granted(load_llm_spec(), flag)
            slots, before = read_gemini_slots(api)

        if mode != "online" or not granted:
            report = _blank("offline", "offline", "none", "offline grant; no socket")
            report["repeat"] = repeat
            if mode == "online" and not granted:
                report["status"] = "blocked_declaration"
                report["failure_class"] = "online_not_granted"
                report["detail"] = "explicit online grant is closed; no socket"
            report.update(_bound_fields(source, label))
            return {"report": report}, []

        if not slots:
            report = _blank("online", "blocked_credentials", "missing_credentials", "GEMINI_API_KEY or GEMINI_BASE_URL unset")
            report["repeat"] = repeat
            report["model_before"] = before
            report.update(_bound_fields(source, label))
            return {"report": report}, []

        slots, before, sent = resolve_stage_model_slots(
            api, slots, before, stage_key="split_model", stage_env="KOEAXIS_SPLIT_MODEL",
        )
        if not is_accepted_gemini_model(sent):
            report = _blank("online", "blocked_model", "model_not_verified", "refusing an unverified model name")
            report["repeat"] = repeat
            report["model_before"] = before
            report["model_sent"] = sent
            report.update(_bound_fields(source, label))
            return {"report": report}, []

        speaker = None
        explicit_speaker = arguments.get("speaker_resources")
        if explicit_speaker is not None or _speaker_requested(api):
            try:
                speaker = _speaker_binding(api, explicit_speaker)
            except ValueError as exc:
                return {"report": _bound_failure(output, repeat, "speaker_resource_missing", str(exc))}, []

        try:
            effort = resolve_stage_reasoning_effort(
                api,
                "split_reasoning_effort",
                "KOEAXIS_SPLIT_REASONING_EFFORT",
                default="medium" if sent.startswith(("gemini-4-", "gemini-helium")) else "",
            )
        except ModuleError as exc:
            return {"report": _bound_failure(output, repeat, "invalid_config", str(exc))}, []

        workers = resolve_llm_workers(api, slots, stage_key="split_concurrency")
        report = _execute_split(output, repeat, slots, before, source, label, speaker=speaker,
                                model_sent=sent, reasoning_effort=effort, workers=workers, program=task_program(api))
        return {"report": report}, []
