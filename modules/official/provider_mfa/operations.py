"""Official `provider.mfa` Host entrypoint and isolated MFA execution helpers."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from host.contracts import ModuleError
from modules.official.common.defaults import DEFAULT_ALIGN_MODEL, DEFAULT_MODEL_CACHE_DIR
from modules.official.common.models import WorkPaths
from modules.official.common.stage_runtime import default_legacy_root
from modules.official.provider_mfa import mfa_environment as mfa_env
from modules.official.provider_mfa import mfa_runner
from modules.official.provider_mfa.recovery_executor import execute_alignment_recovery

PROJECT = Path(__file__).resolve().parents[3]
_DEFAULT_LEGACY = default_legacy_root()
PROGRESS = PROJECT / "runs/experiments/REAL-ALIGN-RECOVERY-001/progress.json"


def outside_legacy(path: str | Path, legacy_root: str | Path | None = None) -> bool:
    base = default_legacy_root() if legacy_root is None else (Path(str(legacy_root).strip()) if str(legacy_root).strip() else None)
    if base is None:
        return True
    resolved = Path(path).resolve()
    legacy = base.resolve()
    return resolved != legacy and legacy not in resolved.parents


def assert_outside(path: str | Path, label: str, legacy_root: str | Path | None = None) -> None:
    if not outside_legacy(path, legacy_root=legacy_root):
        raise RuntimeError(label + " is inside the legacy repository: " + str(path))


def _trim(value, limit: int = 500):
    if not isinstance(value, str) or len(value) <= limit:
        return value
    return value[-limit:]


def plain(value):
    """Host json_bytes accepts only None, str, bool, int, finite float, list, and dict."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    if type(value) is dict:
        return {str(key): plain(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return [plain(item) for item in value]
    module = type(value).__module__
    if type(module) is str and module.startswith("numpy") and hasattr(value, "item"):
        try:
            return plain(value.item())
        except Exception:
            return str(value)
    return str(value)


def _load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def segment_row(path: str | Path, segment_id: str):
    for item in _load_json(path):
        if isinstance(item, dict) and item.get("segment_id") == segment_id:
            return item
    return None


def _tokens(value) -> list[dict]:
    rows = []
    for token in value or []:
        if isinstance(token, dict):
            rows.append(
                {
                    "text": token.get("text"),
                    "start_time": token.get("start_time"),
                    "end_time": token.get("end_time"),
                }
            )
    return rows


def _public_mfa(attempt) -> dict:
    if not isinstance(attempt, dict):
        return {"raw_type": type(attempt).__name__}
    evidence = attempt.get("backend_evidence") if isinstance(attempt.get("backend_evidence"), dict) else {}
    return {
        "status": attempt.get("status"),
        "alignment_state": attempt.get("alignment_state"),
        "error_code": attempt.get("error_code"),
        "error": attempt.get("error"),
        "elapsed_ms": attempt.get("elapsed_ms"),
        "writeback": attempt.get("writeback"),
        "text_source": attempt.get("text_source"),
        "selected_text": attempt.get("selected_text"),
        "original_text": attempt.get("original_text"),
        "language_route": attempt.get("language_route"),
        "strategy": attempt.get("strategy"),
        "recognized_text": evidence.get("recognized_text"),
        "content_score": evidence.get("content_score"),
        "reason": evidence.get("reason"),
        "stderr_tail": _trim(str(evidence.get("stderr_tail") or evidence.get("stderr") or "")),
    }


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


def validate_mfa_resources(resources: dict | None, *, legacy_root: Path | None = None) -> dict:
    """Validate explicit read-only MFA/align resources and return normalized paths."""
    base_legacy = legacy_root or default_legacy_root() or PROJECT
    if resources is None:
        return {
            "cache": Path(DEFAULT_MODEL_CACHE_DIR),
            "align_model": Path(DEFAULT_ALIGN_MODEL),
            "mfa_exe": base_legacy / ("tools/mfa-env/Scripts/mfa.exe" if sys.platform == "win32" else "tools/mfa-env/bin/mfa"),
            "mfa_dictionary": base_legacy / "tools/mfa-root/pretrained_models/dictionary/japanese_mfa.dict",
            "mfa_acoustic": base_legacy / "tools/mfa-root/pretrained_models/acoustic/japanese_mfa.zip",
            "device": "cuda",
        }
    device = resources.get("device", "cuda") if isinstance(resources, dict) else "cuda"
    if type(device) is not str or device not in ("cpu", "cuda"):
        raise ModuleError("InvalidConfig", "align_resources.device must be cpu or cuda")
    names = {
        "cache": True,
        "asr_model": True,
        "align_model": True,
        "mfa_exe": False,
        "mfa_dictionary": False,
        "mfa_acoustic": False,
    }
    required = set(names) - ({"asr_model"} if resources.get("short_window_asr") is False else set())
    if not isinstance(resources, dict) or not required <= set(resources) or set(resources) - set(names) - {"short_window_asr", "on_content_mismatch", "device"}:
        raise ValueError("all explicit alignment resources are required")
    if type(resources.get("short_window_asr", True)) is not bool:
        raise ValueError("short_window_asr must be boolean")
    if resources.get("on_content_mismatch", "fail") not in ("fail", "keep_initial"):
        raise ValueError("invalid on_content_mismatch")
    resolved = {"device": device}
    for key, is_dir in names.items():
        if key not in resources:
            continue
        value = resources[key]
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError("alignment resource must be absolute: " + key)
        path = Path(value).resolve()
        if not (path.is_dir() if is_dir else path.is_file()):
            raise ValueError("alignment resource missing: " + key)
        resolved[key] = path
    return resolved


def copy_mfa_root(work: str | Path, mfa_dict: Path, mfa_acoustic: Path) -> Path:
    root = Path(work) / "mfa-root"
    assert_outside(root, "mfa root")
    for source, relative in (
        (mfa_dict, "pretrained_models/dictionary/japanese_mfa.dict"),
        (mfa_acoustic, "pretrained_models/acoustic/japanese_mfa.zip"),
    ):
        if not source.is_file():
            raise RuntimeError("missing read-only MFA resource " + str(source))
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        assert_outside(target, "copied MFA resource")
    return root


def mfa_process_env(work: str | Path, mfa_root: str | Path, mfa_exe: Path) -> dict[str, str]:
    """Redirect MFA and its interpreter caches outside any read-only repository."""
    work = Path(work)
    mfa_root = Path(mfa_root)
    dirs = {
        "HOME": work / "home",
        "USERPROFILE": work / "home",
        "TEMP": work / "tmp",
        "TMP": work / "tmp",
        "APPDATA": work / "appdata",
        "LOCALAPPDATA": work / "localappdata",
        "XDG_CACHE_HOME": work / "xdg-cache",
        "XDG_CONFIG_HOME": work / "xdg-config",
        "XDG_DATA_HOME": work / "xdg-data",
        "PYTHONPYCACHEPREFIX": work / "pyc",
    }
    for path in list(dirs.values()) + [mfa_root]:
        assert_outside(path, "mfa writable path")
        path.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MFA_ROOT_DIR"] = str(mfa_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key, path in dirs.items():
        env[key] = str(path)
    prefixes = []
    env_root = mfa_exe.parent.parent
    for relative in ("Library/bin", "Library/usr/bin", "Library/mingw-w64/bin", "Scripts", "bin", "."):
        candidate = env_root / relative
        if candidate.is_dir():
            prefixes.append(str(candidate))
    current = env.get("PATH", "")
    env["PATH"] = os.pathsep.join(prefixes + ([current] if current else []))
    return env


def assert_mfa_version_clean(work: str | Path, mfa_root: str | Path, mfa_exe: Path, progress_path: Path) -> None:
    completed = subprocess.run(
        [str(mfa_exe), "version"],
        cwd=str(work),
        env=mfa_process_env(work, mfa_root, mfa_exe),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    _progress(progress_path, "mfa-version-preflight", returncode=completed.returncode, changed=0)
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "")[-300:]
        raise RuntimeError("mfa version failed: " + tail)


def run_mfa(
    work: str | Path,
    segment_id: str,
    source_audio: str | Path,
    *,
    resources: dict | None = None,
    include_row: bool = False,
    progress_path: Path | None = None,
) -> dict:
    """Call execute_alignment_recovery(strategy=mfa-local) using official `provider_mfa` modules."""
    work_path = Path(work)
    resolved = validate_mfa_resources(resources)
    mfa_exe: Path = resolved["mfa_exe"]
    mfa_dict: Path = resolved["mfa_dictionary"]
    mfa_acoustic: Path = resolved["mfa_acoustic"]
    p_path = progress_path or (work_path / "mfa-progress.json")

    mfa_root = copy_mfa_root(work_path, mfa_dict, mfa_acoustic)
    home = work_path / "home"
    tmp = work_path / "tmp"
    for path in (work_path, mfa_root, home, tmp):
        assert_outside(path, "mfa writable path")
    if not mfa_exe.is_file():
        raise RuntimeError("mfa.exe missing")
    assert_mfa_version_clean(work_path, mfa_root, mfa_exe, p_path)
    paths = replace(WorkPaths.from_workdir(work_path), audio_path=Path(source_audio))

    original_root = mfa_env.find_project_mfa_root
    original_command = mfa_env.build_project_mfa_command
    original_env_run = mfa_env.subprocess.run
    original_runner_run = mfa_runner.subprocess.run

    def patched_root(project_root=None):
        return mfa_root

    def patched_command(project_root=None):
        return [str(mfa_exe)], str(mfa_exe), "direct"

    def guarded_run(command, **kwargs):
        passed = kwargs.get("env")
        env = dict(passed) if isinstance(passed, dict) else mfa_process_env(work_path, mfa_root, mfa_exe)
        redirect = mfa_process_env(work_path, mfa_root, mfa_exe)
        for key in (
            "MFA_ROOT_DIR",
            "HOME",
            "USERPROFILE",
            "TEMP",
            "TMP",
            "APPDATA",
            "LOCALAPPDATA",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "PYTHONDONTWRITEBYTECODE",
            "PYTHONPYCACHEPREFIX",
            "PATH",
        ):
            env[key] = redirect[key]
        kwargs["env"] = env
        kwargs["cwd"] = str(work_path)
        kwargs.setdefault("timeout", 600)
        completed = original_runner_run(command, **kwargs)
        if getattr(completed, "returncode", 0) not in (0, None):
            _progress(
                p_path,
                "mfa-subprocess-failed",
                returncode=completed.returncode,
                stderr_tail=_trim(getattr(completed, "stderr", "") or ""),
                stdout_tail=_trim(getattr(completed, "stdout", "") or ""),
            )
        return completed

    def guarded_mfa_runner(work_paths, candidates, *, environment, max_run_candidates, padding_ms):
        injected = dict(environment)
        injected["available"] = True
        injected["command"] = [str(mfa_exe)]
        injected["executable"] = str(mfa_exe)
        injected["invocation"] = "direct"
        injected["root_dir"] = str(mfa_root)
        return mfa_runner.run_local_mfa_alignment_experiments(
            work_paths,
            candidates,
            environment=injected,
            max_run_candidates=max_run_candidates,
            padding_ms=padding_ms,
            run_command=guarded_run,
            environ_factory=lambda: os.environ.copy(),
        )

    configured = {
        "mfa_root": str(mfa_root),
        "mfa_exe_read_only": str(mfa_exe),
        "cwd": str(work_path),
        "home": str(home),
        "temp": str(tmp),
        "source_audio_read_only": str(source_audio),
        "all_writable_outside_legacy": True,
    }
    _progress(p_path, "mfa-start", root=str(mfa_root))
    previous_cwd = Path.cwd()
    with ExitStack() as scope:
        scope.callback(os.chdir, previous_cwd)
        scope.callback(setattr, mfa_env.subprocess, "run", original_env_run)
        scope.callback(setattr, mfa_env, "build_project_mfa_command", original_command)
        scope.callback(setattr, mfa_env, "find_project_mfa_root", original_root)
        mfa_env.find_project_mfa_root = patched_root
        mfa_env.build_project_mfa_command = patched_command
        mfa_env.subprocess.run = guarded_run
        os.chdir(work_path)
        attempt = execute_alignment_recovery(
            paths,
            segment_id=segment_id,
            strategy="mfa-local",
            language_route="japanese",
            actor="official-provider-mfa",
            settings={"mfa_padding_ms": 700, "mfa_min_content_score": 0.70, "local_files_only": True},
            mfa_runner=guarded_mfa_runner,
        )
    aligned = segment_row(paths.aligned_manifest, segment_id) or {}
    public = _public_mfa(attempt)
    public["configured_paths"] = configured
    public["tokens"] = _tokens(aligned.get("tokens"))
    public["alignment_backend"] = aligned.get("alignment_backend")
    public["alignment_state"] = aligned.get("alignment_state") or public.get("alignment_state")
    public["text"] = aligned.get("text")
    public["status_field"] = aligned.get("status")
    if include_row:
        public["aligned_row"] = aligned
    public["lab_text"] = None
    evidence = attempt.get("backend_evidence") if isinstance(attempt, dict) else None
    if isinstance(evidence, dict):
        lab_text = evidence.get("lab_text")
        if not lab_text and isinstance(evidence.get("lab"), str):
            lab_path = Path(evidence["lab"])
            if lab_path.is_file() and outside_legacy(lab_path):
                lab_text = lab_path.read_text(encoding="utf-8").strip()
        public["lab_text"] = lab_text or None
    _progress(p_path, "mfa-done", status=public.get("status"), alignment_state=public.get("alignment_state"))
    return plain(public)


class Implementation:
    """Host module entrypoint for official `provider.mfa`."""

    def __init__(self, settings):
        self.settings = settings

    def invoke(self, operation, arguments, api):
        if operation not in ("align_injected", "align_bound"):
            raise ModuleError("UnknownOperation", operation)
        work = Path(arguments["work_dir"])
        assert_outside(work, "provider.mfa workdir")
        if not work.is_dir():
            raise ModuleError("MissingWorkdir", "recovery workdir does not exist", partial={"executed": False})
        try:
            resources = arguments.get("resources")
            validate_mfa_resources(resources)
            if operation == "align_bound":
                report = run_mfa(
                    work,
                    arguments["segment_id"],
                    arguments["source_audio"],
                    resources=resources,
                    include_row=True,
                    progress_path=work / "mfa-progress.json",
                )
            else:
                legacy_base = (default_legacy_root() or PROJECT) / "workspaces/radio-54-togeradi-20261018/audio/source.wav"
                report = run_mfa(
                    work,
                    arguments.get("segment_id", "segment_000041"),
                    arguments.get("source_audio", legacy_base),
                    resources=resources,
                    include_row=False,
                    progress_path=PROGRESS,
                )
        except ModuleError as exc:
            if exc.error["category"] == "InvalidConfig":
                raise
            raise ModuleError("MfaFailed", type(exc).__name__ + ": " + str(exc), partial={"executed": False}) from exc
        except Exception as exc:
            raise ModuleError("MfaFailed", type(exc).__name__ + ": " + str(exc), partial={"executed": False}) from exc
        report["executed"] = True
        report["injected_root"] = True
        return {"report": report}, []
