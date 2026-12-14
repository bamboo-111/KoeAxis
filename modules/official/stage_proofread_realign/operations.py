"""Official `stage.proofread_realign` Host entrypoint and CPU/MFA isolation."""
from __future__ import annotations

import contextlib
import gc
import json
import os
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from host.contracts import ModuleError
from modules.official.common import model_runtime, vendor_qwen
from modules.official.common.defaults import DEFAULT_ALIGN_MODEL
from modules.official.common.models import WorkPaths
from modules.official.common.stage_runtime import default_legacy_root, has_declared_call, isolated_work
from modules.official.common.storage import read_json, write_json_atomic, write_progress
from modules.official.config_runtime.operations import config_entry
from modules.official.provider_mfa import mfa_environment
from modules.official.resource_runtime import stage_process
from modules.official.resource_runtime.operations import ManagedModelProxy, managed_execution_lock
from modules.official.stage_align.aligner import QwenForcedAligner
from modules.official.stage_proofread_realign.realign import (
    _clear_punctuation_only_realign_flags,
    _pending_items,
    run_proofread_realign_stage,
)

VERSION = "0.1.0-real-chain-runner"
PROJECT = Path(__file__).resolve().parents[3]
GPU_LOCK = PROJECT / "runs/experiments/REAL-CHAIN-ALIGN-ON/gpu.lock"
ALIGN_MODEL = Path(DEFAULT_ALIGN_MODEL)


def realign_resources(resources):
    """Validate explicit read-only align/MFA paths; None preserves historical defaults."""
    if resources is None:
        return None
    if not isinstance(resources, dict):
        raise ValueError("invalid_realign_resources")
    result = {}
    for name, directory in (
        ("align_model", True),
        ("mfa_exe", False),
        ("mfa_dictionary", False),
        ("mfa_acoustic", False),
    ):
        value = resources.get(name)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError("invalid_realign_resource_" + name)
        path = Path(value)
        if not (path.is_dir() if directory else path.is_file()):
            raise ValueError("invalid_realign_resource_" + name)
        result[name] = path
    return result


def realign_device(device: str = "cuda") -> str:
    if type(device) is not str or device not in ("cpu", "cuda"):
        raise ModuleError("InvalidConfig", "proofread_realign.device must be cpu or cuda")
    return device


@contextlib.contextmanager
def mfa_externalized(work: str | Path, resources=None, *, legacy_root=None):
    """Bind isolated MFA root/command without modifying read-only repositories."""
    base_old = (
        Path(str(legacy_root).strip())
        if (legacy_root is not None and str(legacy_root).strip())
        else (default_legacy_root() or PROJECT)
    )
    target = Path(work) / "mfa-root"
    for name, key in (("dictionary/japanese_mfa.dict", "mfa_dictionary"), ("acoustic/japanese_mfa.zip", "mfa_acoustic")):
        source = resources[key] if resources is not None else base_old / "tools/mfa-root/pretrained_models" / name
        destination = target / "pretrained_models" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            try:
                if os.path.samefile(source, destination):
                    continue
            except OSError:
                pass
            destination.unlink()
        try:
            os.link(source, destination)
        except OSError:
            shutil.copyfile(source, destination)
    exe = (
        resources["mfa_exe"]
        if resources is not None
        else base_old / ("tools/mfa-env/Scripts/mfa.exe" if sys.platform == "win32" else "tools/mfa-env/bin/mfa")
    )
    if not Path(exe).is_file():
        raise RuntimeError("MFA executable not available")
    original_root = mfa_environment.find_project_mfa_root
    original_command = mfa_environment.build_project_mfa_command
    old_path = os.environ.get("PATH", "")
    old_mfa = os.environ.get("MFA_ROOT_DIR")
    had_mfa = "MFA_ROOT_DIR" in os.environ
    envroot = Path(exe).parent.parent if resources is not None else base_old / "tools/mfa-env"

    def restore() -> None:
        mfa_environment.find_project_mfa_root = original_root
        mfa_environment.build_project_mfa_command = original_command
        os.environ["PATH"] = old_path
        if not had_mfa:
            os.environ.pop("MFA_ROOT_DIR", None)
        else:
            os.environ["MFA_ROOT_DIR"] = old_mfa

    with ExitStack() as scope:
        scope.callback(restore)
        os.environ["PATH"] = os.pathsep.join(
            [str(envroot / p) for p in ("Library/bin", "Library/usr/bin", "Library/mingw-w64/bin", "Scripts", "bin", ".")]
            + [old_path]
        )
        os.environ["MFA_ROOT_DIR"] = str(target)
        mfa_environment.find_project_mfa_root = lambda *args: target
        mfa_environment.build_project_mfa_command = lambda *args: ([str(exe)], str(exe), "direct")
        yield


def _build_cpu_aligner_class(model_proxy_factory=None, stage_isolation=None):
    """Build invocation-local CPU Aligner subclass without mutating shared classes."""

    class CpuAligner(QwenForcedAligner):
        def load(self):
            isolated = stage_process.is_enabled() if stage_isolation is None else bool(stage_isolation)
            if isolated:
                factory = model_proxy_factory or stage_process.ModelProxy
                self._model = factory(self, attn_implementation=self.attn_implementation)
                self._stage_subprocess = True
                return
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("torch is required for alignment") from exc
            try:
                factory = vendor_qwen.get_qwen3_forced_aligner_class()
            except ImportError as exc:
                raise RuntimeError("qwen-asr package is required for alignment. Install dependencies first.") from exc
            kwargs = {
                "dtype": torch.float32,
                "device_map": "cpu",
                "cache_dir": self.model_cache_dir,
                "local_files_only": self.local_files_only,
            }
            if self.attn_implementation:
                kwargs["attn_implementation"] = self.attn_implementation
            with model_runtime.offline_model_loading(self.local_files_only):
                self._model = factory.from_pretrained(self.model_name, **kwargs)

        def run_segment(self, transcript_segment, cleanup=True):
            try:
                return super().run_segment(transcript_segment, cleanup=False)
            finally:
                if cleanup:
                    gc.collect()

        def close(self):
            if getattr(self, "_stage_subprocess", False):
                try:
                    self._model.close()
                finally:
                    self._model = None
                    self._stage_subprocess = False
            else:
                self._model = None
            gc.collect()

    return CpuAligner


def _realign_args(work: Path, align_model: Path, device: str) -> SimpleNamespace:
    return SimpleNamespace(
        workdir=str(work),
        model=str(align_model),
        align_model=str(align_model),
        proofread_realign_model=str(align_model),
        model_cache_dir=str(work / "model-cache"),
        local_files_only=True,
        dtype="float32" if device == "cpu" else "fp16",
        device=device,
        attn_implementation=None,
        keep_raw_model_output=False,
        proofread_realign_primary="qwen-first",
        proofread_realign_retry_method="none",
        proofread_realign_max_items=0,
        proofread_realign_language="Japanese",
        proofread_realign_padding_ms=800,
        proofread_realign_fallback="original-timing",
        proofread_realign_mfa_fallback="local",
        proofread_realign_mfa_padding_ms=700,
        proofread_realign_mfa_min_content_score=0.70,
        proofread_realign_manifest="",
        proofread_realign_diagnostics_dir="",
        proofread_realign_report_output="",
    )


def run_proofread_realign(
    work: str | Path,
    *,
    device: str = "cuda",
    resources=None,
    model_proxy_factory=None,
    execution_lock_factory=None,
    stage_isolation=None,
    legacy_root=None,
) -> dict:
    """Execute official `stage.proofread_realign` and verify `reports/proofread_realign.json`."""
    resolved_resources = realign_resources(resources)
    validated_device = realign_device(device)
    work_path = Path(work).resolve()
    if PROJECT.resolve() not in work_path.parents:
        raise ValueError("work directory must be outside legacy repository and inside project")
    paths = WorkPaths.from_workdir(work_path)
    align_model = resolved_resources["align_model"] if resolved_resources is not None else ALIGN_MODEL
    args = _realign_args(work_path, align_model, validated_device)
    aligner_cls = (
        _build_cpu_aligner_class(model_proxy_factory=model_proxy_factory, stage_isolation=stage_isolation)
        if validated_device == "cpu"
        else QwenForcedAligner
    )

    with isolated_work(work_path, legacy_root=legacy_root):
        manifest = read_json(paths.mimo_proofread_manifest, default={})
        if isinstance(manifest, dict):
            _clear_punctuation_only_realign_flags(manifest)
            write_json_atomic(paths.mimo_proofread_manifest, manifest)
            pending = bool(_pending_items(manifest))
        else:
            pending = False
        mfa_kwargs = (
            {"legacy_root": str(legacy_root).strip()}
            if (legacy_root is not None and str(legacy_root).strip())
            else {}
        )

        def execute() -> int:
            report = run_proofread_realign_stage(args, paths, aligner_factory=aligner_cls)
            write_progress(
                paths,
                stage="proofread-realign",
                status="completed" if report["status"] != "FAIL" else "failed",
                summary=(
                    f"proofread-realign {report['status']}: "
                    f"{report.get('completed_count', 0)} completed, {report.get('failed_count', 0)} failed"
                ),
            )
            return 0 if report["status"] != "FAIL" else 1

        if pending and validated_device == "cuda":
            lock_record = work_path / "reports/gpu-lock.json"
            lock_record.parent.mkdir(parents=True, exist_ok=True)
            if execution_lock_factory is not None:
                lock_state = None
                try:
                    with execution_lock_factory(GPU_LOCK, timeout_seconds=600) as lock_state:
                        lock_record.write_text(
                            json.dumps({"pid": os.getpid(), "path": str(GPU_LOCK), "acquired": True, "released": False}),
                            encoding="utf-8",
                            newline="\n",
                        )
                        with mfa_externalized(work_path, resolved_resources, **mfa_kwargs):
                            code = execute()
                finally:
                    if lock_record.is_file():
                        lock_record.write_text(
                            json.dumps(
                                {
                                    "pid": os.getpid(),
                                    "path": str(GPU_LOCK),
                                    "acquired": True,
                                    "released": bool(lock_state and lock_state.get("released")),
                                }
                            ),
                            encoding="utf-8",
                            newline="\n",
                        )
            else:
                from filelock import FileLock

                lock = FileLock(str(GPU_LOCK), timeout=600)
                try:
                    with lock:
                        lock_record.write_text(
                            json.dumps({"pid": os.getpid(), "path": str(GPU_LOCK), "acquired": True, "released": False}),
                            encoding="utf-8",
                            newline="\n",
                        )
                        with mfa_externalized(work_path, resolved_resources, **mfa_kwargs):
                            code = execute()
                finally:
                    if lock_record.is_file():
                        lock_record.write_text(
                            json.dumps(
                                {
                                    "pid": os.getpid(),
                                    "path": str(GPU_LOCK),
                                    "acquired": True,
                                    "released": not lock.is_locked,
                                }
                            ),
                            encoding="utf-8",
                            newline="\n",
                        )
        elif pending:
            with mfa_externalized(work_path, resolved_resources, **mfa_kwargs):
                code = execute()
        else:
            code = execute()

    result_path = work_path / "reports/proofread_realign.json"
    if not result_path.is_file() or result_path.stat().st_size == 0:
        raise RuntimeError("realign produced no business artifact")
    return {
        "stage": "realign",
        "returncode": code,
        "artifact": str(result_path),
        "business": json.loads(result_path.read_text(encoding="utf-8")),
    }


class Implementation:
    """Host module entrypoint for official `stage.proofread_realign`."""

    def __init__(self, settings):
        self.settings = settings
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation, arguments, api):
        if operation != "run":
            raise ModuleError("UnknownOperation", operation)
        options = {}
        if "device" in arguments:
            options["device"] = realign_device(arguments["device"])
        if "align_resources" in arguments:
            resources = arguments["align_resources"]
            try:
                realign_resources(resources)
                if resources is None:
                    raise ValueError("invalid_realign_resources")
            except ValueError as exc:
                raise ModuleError("InvalidConfig", str(exc)) from None
            options["resources"] = resources
        stage_iso = config_entry(api, "stage_isolation", None)
        if stage_iso is not None:
            options["stage_isolation"] = bool(stage_iso)
        legacy_root = config_entry(api, "legacy_root", None)
        if isinstance(legacy_root, str) and legacy_root.strip():
            options["legacy_root"] = legacy_root.strip()
        if has_declared_call(api, "resource.models/acquire_worker"):
            options["model_proxy_factory"] = lambda model, attn_implementation=None: ManagedModelProxy(
                api,
                model,
                asr=False,
                attn_implementation=attn_implementation,
                interface_version=self.interface_version,
            )
        if has_declared_call(api, "resource.execution/acquire_lock"):
            options["execution_lock_factory"] = lambda lock_path, timeout_seconds=600: managed_execution_lock(
                api,
                lock_path,
                timeout_seconds=timeout_seconds,
                interface_version=self.interface_version,
            )
        stage_cm = api.resource_stage() if hasattr(api, "resource_stage") else contextlib.nullcontext()
        with stage_cm:
            result = run_proofread_realign(arguments["work"], **options)
        return {"report": result}, []
