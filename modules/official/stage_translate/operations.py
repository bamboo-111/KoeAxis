"""Host entry for official stage.translate/run_bound (zero qwen_asr/optimizer imports)."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from host.contracts import ModuleError, ref, returned
from modules.official.common.config_helpers import config_entry
from modules.official.common.models import WorkPaths
from modules.official.common.program_rules import GENERIC, ProgramRules, task_program
from modules.official.provider_text_llm.telemetry import (
    BOUND_FILES,
    CircuitOpen,
    GeminiSlotPool,
    RELAY_GEMINI_MODEL,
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
    _source_label,
    _write_json,
    classify_message,
    correct_gemini_model,
    endpoint_view,
    is_accepted_gemini_model,
    load_llm_spec,
    load_translate_reuse,
    online_granted,
    read_gemini_slots,
    resolve_llm_workers,
    resolve_stage_model_slots,
    resolve_stage_reasoning_effort,
    call_version,
    scrub,
    update_progress,
)
from modules.official.resources_llm.glossary import (
    build_glossary_prompt,
    maybe_build_auto_glossary,
    resolve_glossary_path,
)
from modules.official.resources_llm.program_context import resolve_content_context
from modules.official.resources_llm.prompts import resolve_translate_prompt
from modules.official.stage_translate.translate_runner import run_translate_stage

REUSE_TRANSLATE_ENV = "REAL_CHAIN_LLM_REUSE_TRANSLATE"
GEMINI4_TRANSLATE_BATCH_NUM = 36
GEMINI4_TRANSLATE_CONTEXT_LINES = 3
_MISSING = object()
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
        "stage": "translate",
        "operation": STAGE_OPERATION["translate"],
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
        "operation": STAGE_BOUND_OPERATION["translate"],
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
        "required_files": list(BOUND_FILES["translate"]),
        "optional_files": ["lineage.json"],
        "in_baseline_order": True,
        "audio_copied": False,
    }


def _bound_failure(output: str, repeat: str, failure_class: str, detail: str) -> dict[str, Any]:
    report = _blank("online", "failed", failure_class, detail[:300])
    report["repeat"] = repeat
    report["live"] = False
    report["attempts"] = 0
    report["operation"] = STAGE_BOUND_OPERATION["translate"]
    report["lineage"] = "supplied"
    report["read_baseline_fallback"] = False
    report["claimed_this_round"] = False
    report["chain_pass"] = False
    report["chain_passed"] = False
    report["migration_equivalence"] = "NOT_ASSESSED"
    report["coverage"] = "explicit_input_only"
    report["required_files"] = list(BOUND_FILES["translate"])
    report["optional_files"] = ["lineage.json"]
    report["in_baseline_order"] = True
    report["audio_copied"] = False
    try:
        if output and _output_dir(output).is_dir():
            update_progress(output, "translate", repeat, 0, 0, failure_class, "failed", total_known=True)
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


def _validate_translate_bound(source: Path) -> str:
    names = BOUND_FILES["translate"]
    parsed = {name: _load_bound_json(source, name) for name in names}
    label = _source_label(source)
    split = parsed["split_segments.json"]
    if not isinstance(split, dict) or not split:
        raise ValueError("split_segments.json must be a non-empty object")
    aligned_ids = set(_segment_ids(parsed["aligned_segments.json"], "aligned_segments.json"))
    missing: list[str] = []
    for key, item in split.items():
        if not isinstance(item, dict) or "original_subtitle" not in item:
            raise ValueError(f"split_segments.json {key} missing original_subtitle")
        sid = item.get("segment_id")
        if sid and str(sid) not in aligned_ids:
            missing.append(f"{key}:{sid}")
    if missing:
        raise ValueError("id mismatch: split segment_id not in aligned: " + ",".join(missing))
    return label


def _optional_translate_reuse(api: Any, *, expected_model: str | None = None) -> dict[str, Any] | None:
    declared = (getattr(api, "declaration", None) or {}).get("environment") or []
    raw = str(api.environment(REUSE_TRANSLATE_ENV, "") or "").strip() if REUSE_TRANSLATE_ENV in declared else ""
    if not raw:
        return None
    return load_translate_reuse(raw, expected_model=expected_model)


def _norm_text(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or ""))


def _translation_covers_split(split_file: Path, translated_file: Path) -> bool:
    try:
        split_payload = json.loads(split_file.read_text(encoding="utf-8"))
        translated = json.loads(translated_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(split_payload, dict) or not split_payload or not isinstance(translated, dict):
        return False
    for key, item in split_payload.items():
        original = _norm_text(item.get("original_subtitle") if isinstance(item, dict) else "")
        out = translated.get(str(key))
        if not isinstance(out, dict):
            return False
        if original and not _norm_text(out.get("translated_subtitle")):
            return False
    return True


def _stage_business_complete(manifest: Path | None, capture: TextLlmCapture, *, resumed_chunks: int = 0) -> bool:
    if capture.circuit_open or manifest is None or not manifest.is_file():
        return False
    if capture.completed <= 0 and capture.reused_count <= 0 and resumed_chunks <= 0:
        return False
    return _translation_covers_split(manifest.parent / "split_segments.json", manifest)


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
    dest = _inside(directory / "stages" / f"translate-{repeat}", directory)
    ckpt_name = "translate_batches_checkpoint.json"
    marker_name = ".resume_seed"
    preserved_ckpt = None
    if dest.exists():
        if (dest / marker_name).is_file() and (dest / ckpt_name).is_file():
            preserved_ckpt = (dest / ckpt_name).read_bytes()
        shutil.rmtree(dest)
    copied = _copy_inputs(dest, names, source_dir)
    if preserved_ckpt is not None:
        (dest / ckpt_name).write_bytes(preserved_ckpt)
    origin = {
        "new_not_baseline": True,
        "stage": "translate",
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


def _config_or_env(api: Any, key: str, env_name: str, default: str = "") -> str:
    value = config_entry(api, key, _MISSING)
    if value is not _MISSING:
        return default if value in (None, "") else str(value)
    return os.environ.get(env_name, default)


def _resolve_translate_resources(api: Any, default_version: str) -> tuple[str, str, str, str]:
    prompt_version = _config_or_env(api, "prompt_version", "KOEAXIS_PROMPT_VERSION", "v2")
    custom_prompt = _config_or_env(api, "custom_prompt", "KOEAXIS_CUSTOM_PROMPT", "")

    prompt_ver = _call_version(api, "prompt.translate/resolve", default_version)
    if prompt_ver is not None:
        returned(
            api.call(
                ref("prompt.translate", "resolve", prompt_ver),
                {"version": prompt_version, "target_language": "简体中文", "custom_prompt": ""},
            )
        )
    else:
        resolve_translate_prompt(version=prompt_version, target_language="简体中文", custom_prompt="")

    glossary_cfg = config_entry(api, "glossary", _MISSING)
    glossary_override = None if glossary_cfg is _MISSING else ("" if glossary_cfg is None else str(glossary_cfg))
    glossary_ver = _call_version(api, "glossary/resolve", default_version)
    if glossary_ver is not None:
        args = {} if glossary_override is None else {"override": glossary_override}
        glossary_info = returned(api.call(ref("glossary", "resolve", glossary_ver), args))["glossary"]
        glossary_prompt = str(glossary_info.get("prompt_text") or "")
    else:
        path = resolve_glossary_path(override=glossary_override, config_entries=(getattr(api, "config_view", None) or {}).get("entries"))
        glossary_prompt = build_glossary_prompt(path) if path.is_file() else ""

    ctx_cfg = config_entry(api, "content_context", _MISSING)
    if ctx_cfg is not _MISSING:
        selected = str(ctx_cfg or "").strip()
    else:
        declared = (getattr(api, "declaration", None) or {}).get("environment") or []
        selected = str(api.environment("OPT54_CONTENT_CONTEXT", "") or "").strip() if "OPT54_CONTENT_CONTEXT" in declared else ""
    ctx_ver = _call_version(api, "context.program/resolve", default_version)
    if ctx_ver is not None:
        program = returned(api.call(ref("context.program", "resolve", ctx_ver), {"selected": selected}))["program"]
        context = str(program.get("context") or "")
    else:
        context, _ = resolve_content_context(selected)

    return prompt_version, custom_prompt, glossary_prompt, context


def _execute_translate(
    output: str,
    repeat: str,
    slots: list[dict[str, str]],
    before: str,
    source_dir: Path,
    source_label: str,
    *,
    model_sent: str = RELAY_GEMINI_MODEL,
    reasoning_effort: str = "",
    translate_reuse: dict[str, Any] | None = None,
    prompt_version: str = "v2",
    custom_prompt: str = "",
    glossary_prompt: str = "",
    program: ProgramRules = GENERIC,
    context: str = "",
    workers: int = WORKERS,
) -> dict[str, Any]:
    started = time.perf_counter()
    secrets = [slot["key"] for slot in slots]
    capture = TextLlmCapture(output, "translate", repeat, secrets)
    if translate_reuse:
        capture.set_reuse(translate_reuse.get("by_prompt") or {})
    log_filter = RedactLog(secrets)
    logging.getLogger().addFilter(log_filter)
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.ERROR)
    update_progress(output, "translate", repeat, 0, 0, "none", "running", total_known=False)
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
    auto_glossary_count = 0
    try:
        work, copied = _prepare(
            output,
            repeat,
            ["split_segments.json", "aligned_segments.json"],
            source_dir,
            origin_extra,
            model_sent=model_sent,
        )
        total = _count_manifest(work / "split_segments.json")
        batch_num = GEMINI4_TRANSLATE_BATCH_NUM
        context_lines = GEMINI4_TRANSLATE_CONTEXT_LINES
        slot = slots[0]
        slot_pool = GeminiSlotPool(slots) if len(slots) > 1 else None
        effective_glossary_prompt = glossary_prompt
        if not effective_glossary_prompt and program == GENERIC and not translate_reuse:
            auto_entries, auto_prompt = maybe_build_auto_glossary(
                split_manifest_path=work / "split_segments.json",
                output_csv_path=work / "auto_glossary.csv",
                model=model_sent,
                base_url=slot["base"],
                api_key=slot["key"],
                slot_pool=slot_pool,
                source_mirror_path=source_dir / "auto_glossary.csv",
            )
            if auto_prompt:
                effective_glossary_prompt = auto_prompt
                auto_glossary_count = len(auto_entries)
        capture.install()
        capture.set_total((total + batch_num - 1) // batch_num)
        secondary_asr_path = source_dir / "asr_secondary_words.json"
        if not secondary_asr_path.is_file():
            secondary_asr_path = None
        resumed_chunks = run_translate_stage(
            work_paths=WorkPaths.from_workdir(work),
            target_language="简体中文",
            llm_model=model_sent,
            base_url=slot["base"],
            api_key=slot["key"],
            thread_num=workers,
            batch_num=batch_num,
            custom_prompt=custom_prompt,
            glossary_prompt=effective_glossary_prompt,
            disable_thinking=False,
            llm_extra_body={"reasoning_effort": reasoning_effort} if reasoning_effort else None,
            timeout=180.0 if model_sent.startswith("gemini-helium") else (300.0 if model_sent.startswith("gemini-4-") else 180.0),
            prompt_version=prompt_version,
            context_lines=context_lines,
            program_context=context,
            program=program,
            slot_pool=slot_pool,
            secondary_asr_path=secondary_asr_path,
        )
        manifest = work / "translated_segments.json"
        counts = {"items": _count_manifest(manifest), "requests": capture.completed, "resumed_chunks": resumed_chunks}
        status = "passed"
        if capture.circuit_open or (capture.completed and capture.failures == capture.completed):
            status = "failed"
        elif capture.failures:
            status = "partial"
        elif counts["items"] <= 0 or (capture.completed <= 0 and capture.reused_count <= 0 and resumed_chunks <= 0):
            status = "failed"
        failure = capture.failure_class if status != "passed" else "none"
        if status == "passed":
            status = "partial"
        update_progress(
            output, "translate", repeat, capture.completed,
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
            "business_complete": _stage_business_complete(manifest, capture, resumed_chunks=resumed_chunks),
            "reused_responses": capture.reused_count,
            "resumed_chunks": resumed_chunks,
            "dual_asr_hints_enabled": secondary_asr_path is not None,
            "auto_glossary_entries": auto_glossary_count,
        })
        return _finish(report)
    except CircuitOpen as exc:
        failure = exc.failure_class or "circuit"
        update_progress(output, "translate", repeat, capture.completed, capture.completed, failure, "failed", total_known=True)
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
        update_progress(output, "translate", repeat, capture.completed, capture.completed, failure, "failed", total_known=True)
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
        if role != "translate" or operation != "run_bound":
            raise ModuleError("UnknownOperation", f"{role}/{operation}")
        mode = arguments["mode"]
        repeat = arguments["repeat"]
        output = arguments["output"]
        try:
            source = _resolve_upstream("translate", arguments["upstream"])
            label = _validate_translate_bound(source)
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
            api, slots, before, stage_key="translate_model", stage_env="KOEAXIS_TRANSLATE_MODEL",
        )
        if not is_accepted_gemini_model(sent):
            report = _blank("online", "blocked_model", "model_not_verified", "refusing an unverified model name")
            report["repeat"] = repeat
            report["model_before"] = before
            report["model_sent"] = sent
            report.update(_bound_fields(source, label))
            return {"report": report}, []

        try:
            effort = resolve_stage_reasoning_effort(
                api,
                "translate_reasoning_effort",
                "KOEAXIS_TRANSLATE_REASONING_EFFORT",
                default="medium" if sent.startswith(("gemini-4-", "gemini-helium")) else "",
            )
            translate_reuse = _optional_translate_reuse(api, expected_model=sent)
            prompt_version, custom_prompt, glossary_prompt, context = _resolve_translate_resources(
                api, self.interface_version
            )
        except (ModuleError, OSError, ValueError, json.JSONDecodeError) as exc:
            return {"report": _bound_failure(output, repeat, "invalid_upstream", str(exc))}, []

        workers = resolve_llm_workers(api, slots, stage_key="translate_concurrency")
        return {
            "report": _execute_translate(
                output,
                repeat,
                slots,
                before,
                source,
                label,
                model_sent=sent,
                reasoning_effort=effort,
                translate_reuse=translate_reuse,
                prompt_version=prompt_version,
                custom_prompt=custom_prompt,
                glossary_prompt=glossary_prompt,
                context=context,
                program=task_program(api),
                workers=workers,
            )
        }, []
