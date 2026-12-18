"""Official `workflow.pipeline` 12-stage fixed Host root orchestration."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from host.contracts import ModuleError, artifact, ref, returned
from modules.official.common.stage_runtime import has_declared_call
from modules.official.workflow_pipeline import performance as perfmod

VERSION = "0.1.0-real-chain-runner"
ROOT = Path(__file__).resolve().parents[3]


def _copy(source, destination, output):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if output not in source.parents or output not in destination.parents:
        raise ModuleError("InvalidArtifact", "stage artifact is outside Host output")
    if not source.is_file() or not source.stat().st_size:
        raise ModuleError("MissingArtifact", str(source))
    if source == destination:
        return
    if destination.exists():
        raise ModuleError("ArtifactExists", str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _reported_path(report, output):
    value = report.get("artifact")
    if not isinstance(value, str) or not value:
        raise ModuleError("MissingArtifact", "stage report has no artifact")
    path = Path(value)
    return (path if path.is_absolute() else output / path).resolve()


def _write_ref(locator, interface_version=VERSION):
    value = artifact(locator, owner="workflow.pipeline")
    value["writer_operation"] = ref("stage.correct", "run_bound", interface_version)
    return value


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_signature(config, stats=None, config_view=None):
    clean = {
        key: value
        for key, value in config.items()
        if key not in ("retry", "parallel_speaker", "resume_stages", "_resume_from")
    }
    resources = clean["align_resources"]
    paths = {
        name: clean[name]
        for name in ("media", "model", "model_cache", "enrollment", "weights", "memory")
        if name in clean
    }
    if clean.get("ass_reference"):
        paths["ass_reference"] = clean["ass_reference"]
    paths.update({"align." + name: value for name, value in resources.items() if name != "device"})
    options = clean.get("transcribe_options", [])
    if "--asr-context-file" in options:
        index = options.index("--asr-context-file")
        if index + 1 >= len(options):
            raise ModuleError("InvalidConfig", "missing asr context file")
        paths["asr-context-file"] = options[index + 1]
    entries = {}
    digests = {}
    counts = {"reads": 0, "reuse": 0, "read_seconds": 0.0}

    def digest_file(path):
        path = path.resolve()
        if path not in digests:
            started = time.perf_counter()
            try:
                digests[path] = _sha_file(path)
            finally:
                counts["reads"] += 1
                counts["read_seconds"] += time.perf_counter() - started
        else:
            counts["reuse"] += 1
        return digests[path]

    for name, value in sorted(paths.items()):
        if not isinstance(value, str):
            raise ModuleError("InvalidConfig", "invalid input path: " + name)
        path = Path(value).resolve()
        if path.is_file():
            entries[name] = {"path": str(path), "sha256": digest_file(path)}
        elif path.is_dir():
            files = {}
            for item in sorted(path.rglob("*")):
                if item.is_file():
                    files[item.relative_to(path).as_posix()] = digest_file(item)
            entries[name] = {"path": str(path), "files": files}
        else:
            raise ModuleError("InvalidConfig", "missing input path: " + name)
    if isinstance(config_view, dict) and isinstance(config_view.get("entries"), dict) and config_view["entries"]:
        view_entries = config_view["entries"]
        environment = {}
        for view_key, env_key in (
            ("content_context", "OPT54_CONTENT_CONTEXT"),
            ("glossary", "KOEAXIS_GLOSSARY"),
            ("prompt_version", "KOEAXIS_PROMPT_VERSION"),
            ("custom_prompt", "KOEAXIS_CUSTOM_PROMPT"),
        ):
            val = view_entries.get(view_key)
            if isinstance(val, str) and val:
                environment[env_key] = val
        for key, val in (view_entries.get("llm_routes") or {}).items():
            environment[key] = val
        for key, val in (view_entries.get("online_flags") or {}).items():
            if val:
                environment[key] = "1"
        for key, ref_info in (view_entries.get("secret_refs") or {}).items():
            if isinstance(ref_info, dict) and ref_info.get("present"):
                environment["SECRET_PRESENT:" + key] = True
    else:
        env_names = sorted(
            name
            for name in os.environ
            if name.startswith("GEMINI_")
            or name
            in (
                "REAL_LLM_STAGES_ONLINE",
                "OPT54_CONTENT_CONTEXT",
                "KOEAXIS_GLOSSARY",
                "KOEAXIS_PROMPT_VERSION",
                "KOEAXIS_CUSTOM_PROMPT",
            )
        )
        environment = {name: os.environ[name] for name in env_names}
    from modules.official.common.program_rules import REGISTRY, registry

    selected = clean.get("content_context", environment.get("OPT54_CONTENT_CONTEXT", ""))
    binding = registry().get(selected) if selected else None
    if selected and binding is None:
        raise ModuleError("InvalidConfig", "unknown content_context")
    if binding:
        entries["program_terms"] = digest_file(REGISTRY.parent / binding["terms"])
    glossary = environment.get("KOEAXIS_GLOSSARY", "")
    if not glossary and binding and binding.get("glossary"):
        glossary = str(REGISTRY.parent / binding["glossary"])
    if glossary and glossary.lower() != "none" and Path(glossary).is_file():
        entries["glossary"] = digest_file(Path(glossary))
    encoded = json.dumps(
        # Invalidate earlier attempts without targeted overlap recovery.
        {"text_policy": "task-program-v5", "program": binding, "config": clean, "inputs": entries, "environment": environment},
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if stats is not None:
        stats.update(counts)
    return hashlib.sha256(encoded).hexdigest()


def _save_state(path, state):
    payload = json.dumps(state, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
    temp = path.with_suffix(".tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.replace(temp, path)
        except PermissionError:
            time.sleep(0.05)
            try:
                os.replace(temp, path)
            except PermissionError:
                path.write_text(payload, encoding="utf-8", newline="\n")
    finally:
        try:
            if temp.exists():
                temp.unlink()
        except OSError:
            pass


def _record_unexpected_failure(response, stage, checkpoint, state, attempt):
    if not isinstance(response, dict) or response.get("outcome") != "raised":
        return
    error = response.get("raised")
    if not isinstance(error, dict) or error.get("category") != "UnexpectedModuleError":
        return
    identity = error.get("legacy_identity")
    if not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", identity):
        identity = "UnknownException"
    message = "Underlying exception details withheld to protect sensitive data."
    raw = error.get("message")
    if identity == "FileNotFoundError":
        message = "A required file or directory was not found."
        if isinstance(raw, str) and "gpu-lock.json" in raw and "reports" in raw:
            message = "The proofread realignment GPU-lock report could not be opened."
    attempt["stage_failure"] = {
        "stage": stage,
        "category": "UnexpectedModuleError",
        "exception_type": identity,
        "message": message,
    }
    _save_state(checkpoint, state)


def _prepare_finish_work(work):
    (work / "reports").mkdir(parents=True, exist_ok=True)


def _verify_attempts(output, state):
    for attempt in state.get("attempts", []):
        for stage in attempt.get("stages", []):
            for relative, expected in stage["artifacts"].items():
                path = (output / relative).resolve()
                if not path.is_relative_to(output) or not path.is_file() or _sha_file(path) != expected:
                    raise ModuleError("ArtifactChanged", "completed artifact changed: " + relative)


def _alignment_timing(output):
    path = output / "work/alignment/alignment_timing.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _progress(output, attempt, status):
    work = output / "work"
    work.mkdir(parents=True, exist_ok=True)
    done = len(attempt["stages"])
    progress = {
        "stage": "fixed-chain",
        "status": status,
        "done": done,
        "total": 12,
        "current": attempt["stages"][-1]["name"] if done else None,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "summary": "fixed chain " + status,
    }
    _save_state(work / "progress.json", progress)
    _save_state(output / "progress.json", progress)


class _RootState:
    """Own the fixed root's checkpoint and its two progress projections."""

    def __init__(self, host_output, output, checkpoint, state, attempt):
        self.host_output = host_output
        self.output = output
        self.checkpoint = checkpoint
        self.state = state
        self.attempt = attempt

    def mark(self, stage, paths):
        artifacts = {}
        for path in paths:
            path = Path(path).resolve()
            if not path.is_relative_to(self.output) or not path.is_file() or not path.stat().st_size:
                raise ModuleError("MissingArtifact", str(path))
            artifacts[path.relative_to(self.host_output).as_posix()] = _sha_file(path)
        self.attempt["stages"].append({"name": stage, "artifacts": artifacts})
        _save_state(self.checkpoint, self.state)
        _progress(self.output, self.attempt, "running")

    def finish(self, status):
        self.attempt["status"] = status
        _save_state(self.checkpoint, self.state)
        _progress(self.output, self.attempt, status)


@contextlib.contextmanager
def _content_environment(config, config_view=None):
    view_ctx = None
    if isinstance(config_view, dict) and isinstance(config_view.get("entries"), dict):
        view_ctx = config_view["entries"].get("content_context")
    if "content_context" in config:
        selected = config["content_context"]
    elif view_ctx is not None:
        selected = view_ctx
    else:
        selected = os.environ.get("OPT54_CONTENT_CONTEXT", "")
    if selected not in ("", "togeradi-v1"):
        raise ModuleError("InvalidConfig", "unknown content_context")
    previous = os.environ.get("OPT54_CONTENT_CONTEXT")
    if selected:
        os.environ["OPT54_CONTENT_CONTEXT"] = selected
    else:
        os.environ.pop("OPT54_CONTENT_CONTEXT", None)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("OPT54_CONTENT_CONTEXT", None)
        else:
            os.environ["OPT54_CONTENT_CONTEXT"] = previous


def _finish_arguments(config, work, module):
    values = {
        "work": str(work),
        "memory": config["memory"],
        "speaker": config["enrollment"],
        "ass_reference": config.get("ass_reference"),
    }
    if module == "stage.proofread_realign" and "proofread_realign_device" in config:
        values["device"] = config["proofread_realign_device"]
    if module == "stage.proofread_realign" and "align_resources" in config:
        values["align_resources"] = config["align_resources"]
    return values


def _should_prefetch_speaker(config, config_view, api):
    """Return True when cloud ASR I/O wait should overlap with an isolated `stage.speaker` worker."""
    mode = config.get("parallel_speaker", True)
    if mode is False:
        return False
    if config.get("device", "cpu") not in ("cpu", "cuda", "auto"):
        return False
    if not (has_declared_call(api, "stage.speaker/start_bound") and has_declared_call(api, "stage.speaker/collect_bound")):
        return False
    view_entries = config_view.get("entries") if isinstance(config_view, dict) else None
    stage_iso = view_entries.get("stage_isolation") if isinstance(view_entries, dict) else None
    if isinstance(stage_iso, bool):
        isolation_enabled = stage_iso
    elif stage_iso in ("0", "1"):
        isolation_enabled = stage_iso == "1"
    else:
        isolation_enabled = os.environ.get("KOEAXIS_STAGE_ISOLATION", "1") == "1"
    if not isolation_enabled:
        return False
    if mode == "force":
        return True
    cloud = config.get("cloud_asr")
    if isinstance(cloud, dict) and cloud.get("backend") == "local":
        return False
    if isinstance(view_entries, dict) and isinstance(view_entries.get("secret_refs"), dict):
        refs = view_entries["secret_refs"]
        return bool(
            (refs.get("QIANWEN_API_KEY") or {}).get("present")
            or (refs.get("ELEVENLABS_API_KEY") or {}).get("present")
        )
    return bool(
        os.environ.get("QIANWEN_API_KEY", "").strip()
        or os.environ.get("ELEVENLABS_API_KEY", "").strip()
    )


_STAGE_ORDER = (
    "stage.prepare",
    "stage.transcribe",
    "stage.correct",
    "stage.align",
    "stage.speaker",
    "stage.split",
    "stage.translate",
    "stage.audio_review",
    "stage.proofread_realign",
    "quality",
    "stage.normalize",
    "stage.export",
)


def _rewrite_work_paths(value, old_work, new_work):
    old_native = str(old_work)
    old_posix = old_work.as_posix()
    new_native = str(new_work)
    new_posix = new_work.as_posix()
    if isinstance(value, str):
        for prefix, target in ((old_native, new_native), (old_posix, new_posix)):
            if value == prefix or value.startswith(prefix + "/") or value.startswith(prefix + "\\"):
                return target + value[len(prefix) :]
        return value
    if isinstance(value, list):
        return [_rewrite_work_paths(item, old_work, new_work) for item in value]
    if isinstance(value, dict):
        return {k: _rewrite_work_paths(v, old_work, new_work) for k, v in value.items()}
    return value


def _copy_json_rewritten(src, dst, old_work, new_work):
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    rewritten = _rewrite_work_paths(data, old_work, new_work)
    _save_state(dst, rewritten)


def _copy_tree_rewritten(src_dir, dst_dir, old_work, new_work):
    if not Path(src_dir).is_dir():
        return
    for item in Path(src_dir).rglob("*"):
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if item.suffix.lower() == ".json":
            try:
                _copy_json_rewritten(item, target, old_work, new_work)
                continue
            except (OSError, ValueError, UnicodeError):
                pass
        shutil.copy2(item, target)


def _resolve_resume_plan(host_output, state, signature, config):
    empty = {"stages": set(), "prev_out": None, "prev_work": None, "mode": "none"}
    if not config.get("resume_stages", True):
        return empty
    prev_root = None
    prev_attempt = None
    mode = "none"
    if config.get("retry", False):
        prev_attempt = state["attempts"][-2] if len(state.get("attempts", [])) >= 2 else None
        prev_root = host_output
        mode = "same_host"
    elif config.get("_resume_from"):
        candidate = Path(str(config["_resume_from"])).resolve()
        ckpt = candidate / "fixed-chain-state.json"
        if ckpt.is_file():
            try:
                prev_state = json.loads(ckpt.read_text(encoding="utf-8"))
                if isinstance(prev_state, dict) and prev_state.get("signature") == signature:
                    _verify_attempts(candidate, prev_state)
                    attempts = [a for a in prev_state.get("attempts", []) if isinstance(a, dict) and a.get("stages")]
                    if attempts:
                        prev_attempt = attempts[-1]
                        prev_root = candidate
                        mode = "cross_process"
            except (ModuleError, OSError, ValueError):
                return empty
    if not prev_attempt or prev_root is None:
        return empty
    prev_out = (prev_root / str(prev_attempt.get("directory") or ".")).resolve()
    if not prev_out.is_relative_to(prev_root):
        return empty
    prev_work = prev_out / "work"
    if not prev_work.is_dir():
        return empty
    done_names = {
        str(entry.get("name"))
        for entry in prev_attempt.get("stages", [])
        if isinstance(entry, dict) and entry.get("name")
    }
    resumable = set()
    for name in _STAGE_ORDER:
        if name in done_names:
            resumable.add(name)
        else:
            break
    if "stage.prepare" in resumable and "stage.speaker" in done_names:
        resumable.add("stage.speaker")
    return {"stages": resumable, "prev_out": prev_out, "prev_work": prev_work, "mode": mode}


_AUDIO_REVIEW_REPORT_FILES = (
    "mimo_proofread_segments.json",
    "mimo_proofread_report.json",
    "mimo_stage1_text_suspect_report.json",
    "mimo_stage2_nearby_audio_report.json",
)
_AUDIO_REVIEW_OPTIONAL_FILES = ("overlap_subtitles.json", "overlap_review_report.json", "overlap_rescan_report.json")

_STAGE_RESUME_SPEC: dict[str, dict[str, Any]] = {
    "stage.prepare": {
        "required": (("work", "audio.wav"), ("work", "segments.json")),
        "raw_copies": (("work", "audio.wav", "work", "audio.wav"),),
        "json_copies": (("work", "segments.json", "work", "segments.json"),),
        "optional_json": (("work", "media-source.json", "work", "media-source.json"), ("work", "project.json", "work", "project.json")),
        "trees": (("work", "segments", "work", "segments"),),
    },
    "stage.transcribe": {
        "required": (("work", "transcript_segments.raw.json"),),
        "json_copies": (("work", "transcript_segments.raw.json", "work", "transcript_segments.raw.json"),),
        "optional_json": (
            ("work", "asr_secondary_words.json", "work", "asr_secondary_words.json"),
            ("work", "cloud-asr-usage.json", "work", "cloud-asr-usage.json"),
        ),
        "trees": (("work", "cloud-asr-cache", "work", "cloud-asr-cache"),),
    },
    "stage.correct": {
        "required": (
            ("out", "correct/raw-backup.json"),
            ("out", "correct/transcript_segments.json"),
            ("out", "correct/corrected_segments.json"),
        ),
        "json_copies": (
            ("out", "correct/raw-backup.json", "out", "correct/raw-backup.json"),
            ("out", "correct/transcript_segments.json", "out", "correct/transcript_segments.json"),
            ("out", "correct/corrected_segments.json", "out", "correct/corrected_segments.json"),
            ("out", "correct/transcript_segments.json", "work", "transcript_segments.corrected.json"),
        ),
    },
    "stage.align": {
        "required": (("work", "alignment/aligned_segments.json"),),
        "trees": (("work", "alignment", "work", "alignment"),),
        "post_json": (("work", "alignment/aligned_segments.json", "work", "aligned_segments.json"),),
    },
    "stage.speaker": {
        "required": (("work", "speaker_scores.npz"),),
        "raw_copies": (("work", "speaker_scores.npz", "work", "speaker_scores.npz"),),
    },
    "stage.split": {
        "required": (("work", "split_segments.json"),),
        "json_copies": (("work", "split_segments.json", "work", "split_segments.json"),),
        "trees": (("out", "stages/split-a", "out", "stages/split-a"),),
    },
    "stage.translate": {
        "required": (("work", "translated_segments.json"),),
        "json_copies": (("work", "translated_segments.json", "work", "translated_segments.json"),),
        "trees": (("out", "stages/translate-a", "out", "stages/translate-a"),),
    },
    "stage.audio_review": {
        "required": tuple(("work", f"experiments/mimo-proofread/{name}") for name in _AUDIO_REVIEW_REPORT_FILES),
        "trees": (
            ("work", "experiments/mimo-proofread", "work", "experiments/mimo-proofread"),
            ("out", "stages/audio-openai/experiments/mimo-proofread", "out", "stages/audio-openai/experiments/mimo-proofread"),
        ),
    },
}


def _restore_resumed_stage(stage_name, prev_out, prev_work, output, work):
    spec = _STAGE_RESUME_SPEC.get(stage_name)
    if spec is None:
        return False
    src_roots = {"out": prev_out, "work": prev_work}
    dst_roots = {"out": output, "work": work}
    if not all((src_roots[root_k] / rel).is_file() for root_k, rel in spec.get("required", ())):
        return False
    for src_k, src_rel, dst_k, dst_rel in spec.get("raw_copies", ()):
        dst = dst_roots[dst_k] / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_roots[src_k] / src_rel, dst)
    for src_k, src_rel, dst_k, dst_rel in spec.get("json_copies", ()):
        _copy_json_rewritten(src_roots[src_k] / src_rel, dst_roots[dst_k] / dst_rel, prev_work, work)
    for src_k, src_rel, dst_k, dst_rel in spec.get("optional_json", ()):
        src = src_roots[src_k] / src_rel
        if src.is_file():
            _copy_json_rewritten(src, dst_roots[dst_k] / dst_rel, prev_work, work)
    for src_k, src_rel, dst_k, dst_rel in spec.get("trees", ()):
        _copy_tree_rewritten(src_roots[src_k] / src_rel, dst_roots[dst_k] / dst_rel, prev_work, work)
    for src_k, src_rel, dst_k, dst_rel in spec.get("post_json", ()):
        _copy_json_rewritten(dst_roots[src_k] / src_rel, dst_roots[dst_k] / dst_rel, prev_work, work)
    if stage_name == "stage.split":
        if not (work / "transcript_segments.json").is_file() and (work / "transcript_segments.corrected.json").is_file():
            os.replace(work / "transcript_segments.corrected.json", work / "transcript_segments.json")
    return True


def _best_effort(fn):
    try:
        fn()
    except (OSError, ValueError, TypeError, RuntimeError):
        pass


def _seed_partial_stage_checkpoints(resume_plan, output, work):
    prev_out = resume_plan.get("prev_out")
    prev_work = resume_plan.get("prev_work")
    resumed = resume_plan.get("stages") or set()
    if prev_out is None or prev_work is None:
        return
    if "stage.transcribe" not in resumed and (prev_work / "cloud-asr-cache").is_dir():
        dest_asr = work / "cloud-asr-cache"
        dest_asr.mkdir(parents=True, exist_ok=True)
        for item in (prev_work / "cloud-asr-cache").glob("*.json"):
            if item.is_file() and not (dest_asr / item.name).exists():
                shutil.copy2(item, dest_asr / item.name)
    if "stage.split" in resumed and "stage.translate" not in resumed:
        ckpt = prev_out / "stages/translate-a/translate_batches_checkpoint.json"
        if ckpt.is_file():
            dest_tr = output / "stages/translate-a"
            dest_tr.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt, dest_tr / "translate_batches_checkpoint.json")
            (dest_tr / ".resume_seed").write_text("1\n", encoding="utf-8", newline="\n")
    if "stage.translate" in resumed and "stage.audio_review" not in resumed:
        src_ar = prev_out / "stages/audio-openai/experiments/mimo-proofread"
        if src_ar.is_dir():
            dest_ar = output / "stages/audio-openai/experiments/mimo-proofread"
            _copy_tree_rewritten(src_ar, dest_ar, prev_work, work)
            (dest_ar / ".resume_seed").write_text("1\n", encoding="utf-8", newline="\n")


def _run_attempt(
    arguments,
    api,
    output_name,
    host_output,
    checkpoint,
    state,
    attempt,
    perf,
    interface_version=VERSION,
    config_view=None,
):
    config = arguments["config"]
    output = (ROOT / output_name).resolve()
    work = output / "work"
    reports = []
    mark = _RootState(host_output, output, checkpoint, state, attempt).mark
    resume_plan = _resolve_resume_plan(host_output, state, state.get("signature"), config)
    resumed_stages = set(resume_plan["stages"])
    prev_out = resume_plan["prev_out"]
    prev_work = resume_plan["prev_work"]
    if prev_out is not None and prev_work is not None:
        _seed_partial_stage_checkpoints(resume_plan, output, work)

    def _try_resume(stage_name):
        if stage_name not in resumed_stages or prev_out is None or prev_work is None:
            return False
        if _restore_resumed_stage(stage_name, prev_out, prev_work, output, work):
            _best_effort(lambda: perf.stage(stage_name, 0.0))
            return True
        resumed_stages.discard(stage_name)
        return False

    def call(module, operation, args, artifacts=None):
        target = ref(module, operation, interface_version)
        started = time.perf_counter()
        started_unix = time.time()
        try:
            if config_view is not None:
                response = (
                    api.call(target, args, artifacts, config_view=config_view)
                    if artifacts is not None
                    else api.call(target, args, config_view=config_view)
                )
            else:
                response = api.call(target, args, artifacts) if artifacts is not None else api.call(target, args)
        finally:
            _best_effort(lambda: perf.timed_stage(module, started_unix, time.time(), time.perf_counter() - started))
        _record_unexpected_failure(response, module, checkpoint, state, attempt)
        report = returned(response).get("report")
        if not isinstance(report, dict):
            raise ModuleError("InvalidReport", module)
        reports.append({"stage": module, "report": report})
        return report

    def completed(report, stage):
        if report.get("status") != "completed":
            raise ModuleError("StageIncomplete", stage)

    media_config = dict(config, work=str(work))
    if _try_resume("stage.prepare"):
        reports.append({"stage": "stage.prepare", "report": {"status": "completed", "resumed": True, "artifact": str(work / "segments.json"), "audio": str(work / "audio.wav")}})
        mark("stage.prepare", [work / "segments.json", work / "audio.wav"])
    else:
        prepare = call("stage.prepare", "run_bound", {"config": media_config})
        completed(prepare, "prepare")
        if _reported_path(prepare, output) != work / "segments.json" or Path(prepare.get("audio", "")).resolve() != work / "audio.wav":
            raise ModuleError("InvalidArtifact", "prepare paths")
        _copy(work / "segments.json", work / "segments.json", output)
        _copy(work / "audio.wav", work / "audio.wav", output)
        mark("stage.prepare", [work / "segments.json", work / "audio.wav"])

    speaker_handle = None
    prefetched_speaker_report = None
    sp_start_wall = 0.0
    sp_collect_wall = 0.0
    sp_collect_u0 = None
    sp_collect_u1 = None

    def _invoke_speaker_op(op_name, op_args):
        target = ref("stage.speaker", op_name, interface_version)
        if config_view is not None:
            response = api.call(target, op_args, config_view=config_view)
        else:
            response = api.call(target, op_args)
        _record_unexpected_failure(response, "stage.speaker", checkpoint, state, attempt)
        return returned(response)

    if "stage.speaker" not in resumed_stages and _should_prefetch_speaker(config, config_view, api):
        sp_t0 = time.perf_counter()
        prefetch_res = _invoke_speaker_op("start_bound", {"config": media_config})
        sp_start_wall = time.perf_counter() - sp_t0
        prefetch_info = prefetch_res.get("prefetch")
        if not isinstance(prefetch_info, dict) or not isinstance(prefetch_info.get("handle"), str):
            raise ModuleError("InvalidReport", "stage.speaker/start_bound")
        speaker_handle = prefetch_info["handle"]

    try:
        if _try_resume("stage.transcribe"):
            raw = work / "transcript_segments.raw.json"
            reports.append({"stage": "stage.transcribe", "report": {"status": "completed", "resumed": True, "artifact": str(raw)}})
            transcribe_artifacts = [raw]
            if (work / "asr_secondary_words.json").is_file():
                transcribe_artifacts.append(work / "asr_secondary_words.json")
            mark("stage.transcribe", transcribe_artifacts)
        else:
            transcribe = call("stage.transcribe", "run_bound", {"config": media_config})
            completed(transcribe, "transcribe")
            raw = _reported_path(transcribe, output)
            if raw != work / "transcript_segments.raw.json":
                raise ModuleError("InvalidArtifact", "raw transcript path")
            _copy(raw, raw, output)
            try:
                raw_rows = json.loads(raw.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw_rows = None
            if (
                isinstance(raw_rows, list)
                and raw_rows
                and all(isinstance(row, dict) for row in raw_rows)
                and not any(str(row.get("text") or "").strip() for row in raw_rows)
            ):
                raise ModuleError(
                    "NoSpeechDetected",
                    "no_speech_detected: 未检测到可识别语音（VAD 与云端 ASR 均无词输出）",
                )
            transcribe_artifacts = [raw]
            if (work / "asr_secondary_words.json").is_file():
                transcribe_artifacts.append(work / "asr_secondary_words.json")
            mark("stage.transcribe", transcribe_artifacts)

        if _try_resume("stage.correct"):
            transcript = output / "correct/transcript_segments.json"
            corrected_rows = json.loads(transcript.read_text(encoding="utf-8"))
            correct = {"status": "completed", "resumed": True, "failed": 0, "load_transcripts": True, "input_preserved": True, "corrected_count": len(corrected_rows)}
            reports.append({"stage": "stage.correct", "report": correct})
            mark(
                "stage.correct",
                [output / "correct" / name for name in ("raw-backup.json", "transcript_segments.json", "corrected_segments.json")],
            )
        else:
            prefix = output.relative_to(host_output).as_posix()
            refs = [
                _write_ref((prefix + "/" if prefix != "." else "") + "correct/" + name, interface_version=interface_version)
                for name in ("raw-backup.json", "transcript_segments.json", "corrected_segments.json")
            ]
            correct = call(
                "stage.correct",
                "run_bound",
                {
                    "mode": "rules",
                    "raw_source": str(raw),
                    "raw_backup": refs[0],
                    "transcript_manifest": refs[1],
                    "report_manifest": refs[2],
                },
                refs,
            )
            if (
                correct.get("failed") != 0
                or correct.get("load_transcripts") is not True
                or correct.get("input_preserved") is not True
                or not isinstance(correct.get("corrected_count"), int)
                or correct["corrected_count"] <= 0
            ):
                raise ModuleError("StageIncomplete", "correct")
            transcript = output / "correct/transcript_segments.json"
            _copy(transcript, work / "transcript_segments.corrected.json", output)
            mark(
                "stage.correct",
                [output / "correct" / name for name in ("raw-backup.json", "transcript_segments.json", "corrected_segments.json")],
            )

        # Collect isolated speaker worker before `stage.align` loads so the two heavy CPU/GPU models never coexist.
        if speaker_handle is not None:
            handle_to_collect = speaker_handle
            speaker_handle = None
            sp_collect_u0 = time.time()
            sp_t0 = time.perf_counter()
            collected_res = _invoke_speaker_op("collect_bound", {"handle": handle_to_collect})
            sp_collect_wall = time.perf_counter() - sp_t0
            sp_collect_u1 = time.time()
            prefetched_speaker_report = collected_res.get("report")
            if not isinstance(prefetched_speaker_report, dict):
                raise ModuleError("InvalidReport", "stage.speaker/collect_bound")
    finally:
        if speaker_handle is not None:
            abort_handle = speaker_handle
            speaker_handle = None
            try:
                _invoke_speaker_op("collect_bound", {"handle": abort_handle, "abort": True})
            except Exception:
                pass

    if _try_resume("stage.align"):
        aligned = work / "alignment/aligned_segments.json"
        reports.append({"stage": "stage.align", "report": {"status": "completed", "resumed": True, "failed": 0, "aligned_path": str(aligned)}})
        mark("stage.align", [aligned])
    else:
        align_resources = dict(config["align_resources"])
        for option in ("short_window_asr", "on_content_mismatch"):
            if option in config:
                align_resources[option] = config[option]
        align = call(
            "stage.align",
            "run_bound",
            {
                "mode": "real",
                "transcript_source": str(transcript),
                "raw_source": str(raw),
                "work_dir": str(work / "alignment"),
                "source_audio": str(work / "audio.wav"),
                "resources": align_resources,
            },
        )
        if align.get("failed") != 0 or align.get("count") != correct["corrected_count"]:
            raise ModuleError("StageIncomplete", "align")
        aligned = Path(align.get("aligned_path", "")).resolve()
        if aligned != work / "alignment/aligned_segments.json":
            raise ModuleError("InvalidArtifact", "alignment path")
        _copy(aligned, work / "aligned_segments.json", output)
        mark("stage.align", [aligned])

    if _try_resume("stage.speaker"):
        reports.append({"stage": "stage.speaker", "report": {"status": "completed", "resumed": True, "artifact": str(work / "speaker_scores.npz")}})
        mark("stage.speaker", [work / "speaker_scores.npz"])
    else:
        if prefetched_speaker_report is not None:
            blocking_wall = sp_start_wall + sp_collect_wall
            worker_timing = prefetched_speaker_report.get("worker_timing")
            worker_wall = worker_timing.get("worker_wall_seconds") if isinstance(worker_timing, dict) else None
            overlapped_wall = round(max(0.0, float(worker_wall) - sp_collect_wall), 6) if isinstance(worker_wall, (int, float)) else None
            prefetched_speaker_report["parallel_prefetch"] = {
                "enabled": True,
                "start_wall_seconds": round(sp_start_wall, 6),
                "collect_wait_seconds": round(sp_collect_wall, 6),
                "blocking_wall_seconds": round(blocking_wall, 6),
                "worker_wall_seconds": worker_wall,
                "overlapped_wall_seconds": overlapped_wall,
                "released_before_align": True,
            }
            _best_effort(lambda: perf.timed_stage("stage.speaker", sp_collect_u0, sp_collect_u1, blocking_wall))
            reports.append({"stage": "stage.speaker", "report": prefetched_speaker_report})
            speaker = prefetched_speaker_report
        else:
            speaker = call("stage.speaker", "run_bound", {"config": media_config})
        completed(speaker, "speaker")
        if _reported_path(speaker, output) != work / "speaker_scores.npz":
            raise ModuleError("InvalidArtifact", "speaker score path")
        _copy(work / "speaker_scores.npz", work / "speaker_scores.npz", output)
        mark("stage.speaker", [work / "speaker_scores.npz"])

    if _try_resume("stage.split"):
        split_art = output / "stages/split-a/split_segments.json"
        split_paths = [split_art, work / "split_segments.json"] if split_art.is_file() else [work / "split_segments.json"]
        reports.append({"stage": "stage.split", "report": {"status": "partial", "business_complete": True, "resumed": True, "artifact": str(work / "split_segments.json")}})
        mark("stage.split", split_paths)
    else:
        if (work / "transcript_segments.corrected.json").is_file():
            os.replace(work / "transcript_segments.corrected.json", work / "transcript_segments.json")
        split = call(
            "stage.split",
            "run_bound",
            {
                "mode": "online",
                "repeat": "a",
                "output": output_name,
                "upstream": str(work),
                "speaker_resources": {
                    "enroll": str(Path(config["enrollment"]).resolve()),
                    "npz": str(work / "speaker_scores.npz"),
                    "audio": str(work / "audio.wav"),
                },
            },
        )
        if split.get("business_complete") is not True:
            raise ModuleError("StageIncomplete", "split", partial={"report": split})
        _copy(_reported_path(split, output), work / "split_segments.json", output)
        mark("stage.split", [_reported_path(split, output), work / "split_segments.json"])

    if _try_resume("stage.translate"):
        tr_art = output / "stages/translate-a/translated_segments.json"
        tr_paths = [tr_art, work / "translated_segments.json"] if tr_art.is_file() else [work / "translated_segments.json"]
        if (tr_art.parent / "auto_glossary.csv").is_file() and not (work / "auto_glossary.csv").is_file():
            _copy(tr_art.parent / "auto_glossary.csv", work / "auto_glossary.csv", output)
        reports.append({"stage": "stage.translate", "report": {"status": "partial", "business_complete": True, "resumed": True, "artifact": str(work / "translated_segments.json")}})
        mark("stage.translate", tr_paths)
    else:
        translate = call(
            "stage.translate",
            "run_bound",
            {"mode": "online", "repeat": "a", "output": output_name, "upstream": str(work)},
        )
        if translate.get("business_complete") is not True:
            raise ModuleError("StageIncomplete", "translate")
        tr_out = _reported_path(translate, output)
        _copy(tr_out, work / "translated_segments.json", output)
        if (tr_out.parent / "auto_glossary.csv").is_file() and not (work / "auto_glossary.csv").is_file():
            _copy(tr_out.parent / "auto_glossary.csv", work / "auto_glossary.csv", output)
        mark("stage.translate", [tr_out, work / "translated_segments.json"])

    if _try_resume("stage.audio_review"):
        ar_work_dir = work / "experiments/mimo-proofread"
        ar_stage_dir = output / "stages/audio-openai/experiments/mimo-proofread"
        mimo_dir = ar_stage_dir if all((ar_stage_dir / name).is_file() for name in _AUDIO_REVIEW_REPORT_FILES) else ar_work_dir
        reports.append({"stage": "stage.audio_review", "report": {"status": "partial", "phase": "full", "business_ok": True, "resumed": True, "artifact": str(ar_work_dir / "mimo_proofread_segments.json")}})
        mark("stage.audio_review", [mimo_dir / name for name in _AUDIO_REVIEW_REPORT_FILES])
    else:
        mimo = call(
            "stage.audio_review",
            "run_bound",
            {"mode": "online", "phase": "full", "output": output_name, "upstream": str(work)},
        )
        if mimo.get("phase") != "full" or (
            mimo.get("business_ok") is not True
            and not (bool(config.get("allow_partial_audio_review", False)) and mimo.get("partial_degraded") is True)
        ):
            raise ModuleError("StageIncomplete", "audio_review")
        _copy(_reported_path(mimo, output), work / "experiments/mimo-proofread/mimo_proofread_segments.json", output)
        mimo_dir = _reported_path(mimo, output).parent
        for name in _AUDIO_REVIEW_REPORT_FILES[1:]:
            _copy(mimo_dir / name, work / "experiments/mimo-proofread" / name, output)
        for opt_name in _AUDIO_REVIEW_OPTIONAL_FILES:
            if (mimo_dir / opt_name).is_file():
                _copy(mimo_dir / opt_name, work / "experiments/mimo-proofread" / opt_name, output)
        mark("stage.audio_review", [mimo_dir / name for name in _AUDIO_REVIEW_REPORT_FILES])

    _prepare_finish_work(work)
    for module in ("stage.proofread_realign", "quality", "stage.normalize", "stage.export"):
        report = call(module, "run", _finish_arguments(config, work, module))
        if report.get("returncode") != 0 or (
            module in ("stage.proofread_realign", "quality")
            and (not isinstance(report.get("business"), dict) or report["business"].get("status") == "FAIL")
        ):
            raise ModuleError("StageIncomplete", module, partial={"report": report})
        if module == "stage.export" and (
            not isinstance(report.get("post_export_quality"), dict)
            or report["post_export_quality"].get("status") == "FAIL"
        ):
            raise ModuleError("StageIncomplete", "post-export quality", partial={"report": report})
        _copy(_reported_path(report, output), _reported_path(report, output), output)
        paths = [_reported_path(report, output)]
        if module == "quality":
            quality_snapshot = output / "checkpoint-artifacts/quality.json"
            _copy(paths[0], quality_snapshot, output)
            paths = [quality_snapshot]
        if module == "stage.export":
            paths.append(work / "export/subtitles.ass")
            paths.append(work / "final_quality.json")
        mark(module, paths)
    return {"status": "completed", "stages": reports}


def run_root(arguments, api, interface_version=VERSION):
    """Validate config, manage attempt checkpoints/signatures, and execute the 12-stage fixed chain."""
    from host.runtime import _REGISTRY_LOCK

    raw_config = arguments.get("config", {})
    cpu_only = (
        isinstance(raw_config, dict)
        and raw_config.get("device") == "cpu"
        and isinstance(raw_config.get("align_resources"), dict)
        and raw_config["align_resources"].get("device") == "cpu"
    )
    enabled = raw_config.get("performance_enabled", True) if isinstance(raw_config, dict) else True
    if type(enabled) is not bool:
        raise ModuleError("InvalidConfig", "performance_enabled must be boolean")
    sampler = (lambda: perfmod.sample_resources(cpu_only=True)) if cpu_only else perfmod.sample_resources
    perf = perfmod.Performance(sampler=sampler, enabled=enabled)
    _best_effort(perf.start_sampling)
    if not _REGISTRY_LOCK.acquire(blocking=False):
        _best_effort(perf.stop_sampling)
        raise ModuleError("ConcurrentRoot", "another legacy operation is active in this process")
    host_output = None
    output = None
    hash_stats = {}
    outcome = "failed"
    try:
        config = arguments["config"]
        if not isinstance(config, dict):
            raise ModuleError("InvalidConfig", "config must be an object")
        cloud = config.get("cloud_asr")
        cloud_only = isinstance(cloud, dict) and cloud.get("backend") == "cloud" and cloud.get("fallback") == "none"
        required = ["media", "model_cache", "enrollment", "weights", "device", "memory"]
        if not cloud_only or "model" in config:
            required.insert(1, "model")
        for name in required:
            if not isinstance(config.get(name), str) or not config[name]:
                raise ModuleError("InvalidConfig", "missing " + name)
        if not isinstance(config.get("align_resources"), dict):
            raise ModuleError("InvalidConfig", "missing align_resources")
        if config["align_resources"].get("device", "cuda") not in ("cuda", "cpu"):
            raise ModuleError("InvalidConfig", "invalid align_resources.device")
        if (
            type(config.get("proofread_realign_device", "cuda")) is not str
            or config.get("proofread_realign_device", "cuda") not in ("cpu", "cuda")
        ):
            raise ModuleError("InvalidConfig", "invalid proofread_realign_device")
        if type(config.get("short_window_asr", True)) is not bool:
            raise ModuleError("InvalidConfig", "short_window_asr must be boolean")
        if config.get("on_content_mismatch", "fail") not in ("fail", "keep_initial"):
            raise ModuleError("InvalidConfig", "invalid on_content_mismatch")
        if "allow_partial_audio_review" in config and type(config["allow_partial_audio_review"]) is not bool:
            raise ModuleError("InvalidConfig", "allow_partial_audio_review must be boolean")
        retry = config.get("retry", False)
        if not isinstance(retry, bool):
            raise ModuleError("InvalidConfig", "retry must be boolean")
        parallel_speaker = config.get("parallel_speaker", True)
        if not (type(parallel_speaker) is bool or parallel_speaker == "force"):
            raise ModuleError("InvalidConfig", "invalid parallel_speaker")
        if type(config.get("resume_stages", True)) is not bool:
            raise ModuleError("InvalidConfig", "resume_stages must be boolean")
        resume_from = config.get("_resume_from")
        if resume_from is not None and (not isinstance(resume_from, str) or not Path(resume_from).is_dir()):
            raise ModuleError("InvalidConfig", "invalid _resume_from directory")
        effective_config_view = getattr(api, "config_view", None)
        if (not isinstance(effective_config_view, dict) or not effective_config_view.get("entries")) and has_declared_call(
            api, "config.manager/resolve_view"
        ):
            resolved = api.call(ref("config.manager", "resolve_view", interface_version), {"config": config})
            effective_config_view = returned(resolved)["config_view"]
        host_output_name = api.snapshot()["environment"]["output"]
        host_output = (ROOT / host_output_name).resolve()
        host_output.mkdir(parents=True, exist_ok=True)
        checkpoint = host_output / "fixed-chain-state.json"
        started = time.perf_counter()
        try:
            signature = _input_signature(config, hash_stats, config_view=effective_config_view)
        finally:
            _best_effort(lambda: perf.stage("input_signature", time.perf_counter() - started))
        if retry:
            if not checkpoint.is_file():
                raise ModuleError("InvalidResume", "no previous attempt")
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
            if state.get("signature") != signature:
                raise ModuleError("InputChanged", "input or configuration digest differs")
            _verify_attempts(host_output, state)
            if not state["attempts"] or state["attempts"][-1]["status"] != "failed":
                raise ModuleError("InvalidResume", "only a failed attempt may be retried")
        else:
            if checkpoint.exists():
                raise ModuleError("InvalidResume", "existing attempt; explicit retry required")
            state = {"schema": 1, "signature": signature, "attempts": []}
        number = len(state["attempts"]) + 1
        relative = "" if number == 1 else "attempts/%04d" % number
        output_name = host_output_name if not relative else f"{host_output_name.rstrip('/')}/{relative}"
        output = (ROOT / output_name).resolve()
        attempt = {"number": number, "directory": relative or ".", "status": "running", "stages": []}
        state["attempts"].append(attempt)
        _save_state(checkpoint, state)
        root_state = _RootState(host_output, output, checkpoint, state, attempt)
        try:
            with _content_environment(config, config_view=effective_config_view):
                result = _run_attempt(
                    arguments,
                    api,
                    output_name,
                    host_output,
                    checkpoint,
                    state,
                    attempt,
                    perf,
                    interface_version=interface_version,
                    config_view=effective_config_view,
                )
            _verify_attempts(host_output, state)
        except BaseException:
            root_state.finish("failed")
            raise
        root_state.finish("completed")
        outcome = "completed"
        result.update(attempt=number, input_signature=signature)
        return result
    finally:
        _best_effort(perf.stop_sampling)
        if enabled and output is not None:
            try:
                target = output
                target.mkdir(parents=True, exist_ok=True)
                report = perf.report()
                alignment = _alignment_timing(target)
                calls = perfmod.summarize_calls(target)
                report.update(
                    schema=1,
                    status=outcome,
                    input_hash=hash_stats,
                    calls=calls,
                    alignment_timing=alignment,
                    model_measurement="partial: Host stage and alignment boundaries; model internals unknown",
                    measurement_coverage={
                        "stage_wall": {
                            "source": "Host api.call monotonic duration",
                            "count": sum(s["name"] != "input_signature" for s in report["stages"]),
                            "scope": "whole stage including adapter overhead",
                        },
                        "alignment": {
                            "source": "alignment_timing.json",
                            "count": int(alignment is not None),
                            "missing_reason": None if alignment is not None else "alignment timing file unavailable",
                        },
                        "model_load_seconds": {
                            "value": None,
                            "count": 0,
                            "missing_reason": "legacy model lifecycle not exposed at Host boundary",
                        },
                        "model_inference_seconds": {
                            "value": None,
                            "count": 0,
                            "missing_reason": "Host stage duration includes non-inference work",
                        },
                        "model_release_seconds": {
                            "value": None,
                            "count": 0,
                            "missing_reason": "legacy release boundary not exposed",
                        },
                        "sdk_retry_count": {
                            "value": None,
                            "count": 0,
                            "missing_reason": "SDK internal HTTP attempts not observable",
                        },
                        "recorded_requests": {
                            "source": "stored call records",
                            "count": calls["network_requests"],
                            "scope": "wrapper requests, not SDK HTTP attempts",
                        },
                        "concurrency": {
                            "source": "recorded wrapper request intervals",
                            "count": calls["interval_known"],
                            "scope": "not server concurrency",
                        },
                        "resources": {
                            "source": report["resources"]["sampling_method"],
                            "count": report["resources"]["sample_count"],
                            "scope": "RSS current process; GPU sampled allocated bytes when already initialized",
                        },
                    },
                )
                _save_state(target / "performance.json", report)
            except Exception:
                pass
        _REGISTRY_LOCK.release()


class Implementation:
    """Host module entrypoint for official `workflow.pipeline`."""

    def __init__(self, settings):
        self.role = settings.get("role", "root")
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation, arguments, api):
        if self.role != "root":
            raise ModuleError("InvalidConfig", "official workflow.pipeline only supports root role")
        if operation != "run" or arguments.get("plan_id") != "CHAIN-READY-001":
            raise ModuleError("InvalidPlan", str(arguments))
        return {"report": run_root(arguments, api, interface_version=self.interface_version)}, []
