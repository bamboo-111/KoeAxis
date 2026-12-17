"""Official `resource.models` and `resource.execution` ownership adapters."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

from host.contracts import ModuleError, effect, ref, returned
from modules.official.common.stage_runtime import host_output_root
from modules.official.resource_runtime import stage_process

VERSION = "0.1.0-real-chain-runner"
_ROOT = Path(__file__).resolve().parents[3]

_ENTRY_TO_WORKER_ENV = (
    ("legacy_root", "KOEAXIS_LEGACY_ROOT"),
    ("align_bf16_storage", "KOEAXIS_ALIGN_BF16_STORAGE"),
    ("cpu_threads", "KOEAXIS_CPU_THREADS"),
    ("content_context", "OPT54_CONTENT_CONTEXT"),
    ("glossary", "KOEAXIS_GLOSSARY"),
    ("prompt_version", "KOEAXIS_PROMPT_VERSION"),
    ("custom_prompt", "KOEAXIS_CUSTOM_PROMPT"),
)


def non_secret_env_overrides(api):
    """Extract declared non-secret worker environment overrides from api.config_view."""
    if api is None:
        return {}
    view = getattr(api, "config_view", None)
    if not isinstance(view, dict):
        return {}
    entries = view.get("entries")
    if not isinstance(entries, dict):
        return {}
    overrides = {}
    for key, env_name in _ENTRY_TO_WORKER_ENV:
        val = entries.get(key)
        if isinstance(val, str) and (key in ("legacy_root", "align_bf16_storage") or val != ""):
            overrides[env_name] = val
    return overrides


class ManagedModelProxy:
    """Host resource.models proxy managing isolated stage worker lifetime."""

    def __init__(self, api, model, asr=False, attn_implementation=None, interface_version=VERSION):
        fields = ("model_name", "model_cache_dir", "local_files_only", "batch_size", "max_new_tokens")
        values = {name: getattr(model, name, None) for name in fields}
        values["_stage_attn_implementation"] = attn_implementation
        for name in ("model_name", "model_cache_dir"):
            if isinstance(values[name], os.PathLike):
                values[name] = os.fspath(values[name])
        self._api = api
        self._interface_version = interface_version
        res = api.call(
            ref("resource.models", "acquire_worker", interface_version),
            {"model": values, "asr": bool(asr), "env_overrides": non_secret_env_overrides(api)},
        )
        self._handle = returned(res)["handle"]
        self._closed = False

    def align(self, **kwargs):
        res = self._api.call(
            ref("resource.models", "invoke_worker", self._interface_version),
            {"handle": self._handle, "op": "align", "kwargs": kwargs},
        )
        return stage_process._decode(returned(res)["result"])

    def align_dp(self, **kwargs):
        res = self._api.call(
            ref("resource.models", "invoke_worker", self._interface_version),
            {"handle": self._handle, "op": "align_dp", "kwargs": kwargs},
        )
        return stage_process._decode(returned(res)["result"])

    def align_dp_batch(self, **kwargs):
        res = self._api.call(
            ref("resource.models", "invoke_worker", self._interface_version),
            {"handle": self._handle, "op": "align_dp_batch", "kwargs": kwargs},
        )
        return stage_process._decode(returned(res)["result"])

    def transcribe(self, **kwargs):
        res = self._api.call(
            ref("resource.models", "invoke_worker", self._interface_version),
            {"handle": self._handle, "op": "transcribe", "kwargs": kwargs},
        )
        return stage_process._decode(returned(res)["result"])

    def close(self):
        if self._closed:
            return
        self._closed = True
        res = self._api.call(
            ref("resource.models", "release_worker", self._interface_version),
            {"handle": self._handle},
        )
        returned(res)


@contextlib.contextmanager
def managed_execution_lock(api, lock_path, timeout_seconds=600, interface_version=VERSION):
    """Acquire and release an execution_lock handle via resource.execution."""
    args = {"lock_path": str(lock_path), "timeout_seconds": timeout_seconds, "scope": "stage"}
    if api is not None and isinstance(getattr(api, "config_view", None), dict):
        legacy_root = api.config_view.get("entries", {}).get("legacy_root")
        if isinstance(legacy_root, str) and legacy_root:
            args["legacy_root"] = legacy_root
    res = api.call(ref("resource.execution", "acquire_lock", interface_version), args)
    data = dict(returned(res))
    data["released"] = False
    handle = data["handle"]
    try:
        yield data
    finally:
        rel = api.call(ref("resource.execution", "release_lock", interface_version), {"handle": handle})
        data["released"] = bool(returned(rel).get("released"))


def _validate_work_in_output(work_value, api):
    if not isinstance(work_value, str) or not work_value:
        raise ModuleError("InvalidConfig", "explicit work directory required")
    work = Path(work_value).resolve()
    output = host_output_root(api, _ROOT)
    if output is not None and (work == output or output not in work.parents):
        raise ModuleError("InvalidWorkDirectory", "work must be inside this Host output")


def _filter_media_config(role, config):
    keys = {"work", "media", "prepare_options"} if role == "prepare" else {"work", "enrollment", "weights", "device"}
    return {key: config[key] for key in keys if key in config}


def _run_media_worker(arguments, api):
    role = arguments.get("role")
    config = arguments.get("config")
    if role not in ("prepare", "speaker") or not isinstance(config, dict):
        raise ModuleError("InvalidConfig", "invalid media worker arguments")
    _validate_work_in_output(config.get("work"), api)
    filtered = _filter_media_config(role, config)
    env_overrides = arguments.get("env_overrides") or non_secret_env_overrides(api)
    options = {"env_overrides": env_overrides} if env_overrides else {}
    token = api.resource_create("stage_worker", "call", options)
    try:
        result = api.resource_borrow(token, "call", {"op": "media", "payload": {"role": role, "config": filtered}})
        api.resource_release(token)
        return {"report": result}, [
            effect({"id": token, "kind": "stage_worker"}, "write", "committed", f"ran isolated media worker for {role}")
        ]
    except BaseException:
        try:
            api.resource_release(token)
        except BaseException:
            pass
        raise


def _start_media_worker(arguments, api):
    role = arguments.get("role")
    config = arguments.get("config")
    if role not in ("prepare", "speaker") or not isinstance(config, dict):
        raise ModuleError("InvalidConfig", "invalid media worker arguments")
    _validate_work_in_output(config.get("work"), api)
    filtered = _filter_media_config(role, config)
    env_overrides = arguments.get("env_overrides") or non_secret_env_overrides(api)
    options = {"env_overrides": env_overrides} if env_overrides else {}
    token = api.resource_create("stage_worker", "run", options)
    try:
        started = api.resource_borrow(token, "call", {"op": "media_start", "payload": {"role": role, "config": filtered}})
        return {
            "handle": token,
            "pid": started.get("pid"),
            "started_unix_s": started.get("started_unix_s"),
        }, [
            effect({"id": token, "kind": "stage_worker"}, "write", "committed", f"started async media worker for {role}")
        ]
    except BaseException:
        try:
            api.resource_cancel(token)
        except BaseException:
            pass
        try:
            api.resource_release(token)
        except BaseException:
            pass
        raise


def _collect_media_worker(arguments, api):
    handle = arguments.get("handle")
    abort = bool(arguments.get("abort", False))
    if not isinstance(handle, str) or not handle:
        raise ModuleError("InvalidConfig", "collect_media_worker requires handle")
    if abort:
        try:
            api.resource_cancel(handle)
        except BaseException:
            pass
        try:
            api.resource_release(handle)
        except BaseException:
            pass
        return {"report": {"status": "aborted", "handle": handle}}, [
            effect({"id": handle, "kind": "stage_worker"}, "write", "committed", "aborted async media worker")
        ]
    try:
        collected = api.resource_borrow(handle, "call", {"op": "media_collect", "payload": {}})
        api.resource_release(handle)
    except BaseException:
        try:
            api.resource_cancel(handle)
        except BaseException:
            pass
        try:
            api.resource_release(handle)
        except BaseException:
            pass
        raise
    report = dict(collected["result"])
    report["worker_timing"] = {
        "started_unix_s": collected.get("worker_started_unix_s"),
        "finished_unix_s": collected.get("worker_finished_unix_s"),
        "worker_wall_seconds": collected.get("worker_wall_seconds"),
    }
    return {"report": report}, [
        effect({"id": handle, "kind": "stage_worker"}, "write", "committed", "collected async media worker")
    ]


def _acquire_worker(arguments, api):
    scope = arguments.get("scope", "stage")
    if scope not in ("stage", "run"):
        raise ModuleError("InvalidConfig", "worker scope must be stage or run")
    model = arguments.get("model")
    asr = arguments.get("asr")
    if not isinstance(model, dict) or type(asr) is not bool:
        raise ModuleError("InvalidConfig", "invalid acquire_worker payload")
    env_overrides = arguments.get("env_overrides") or non_secret_env_overrides(api)
    options = {"env_overrides": env_overrides} if env_overrides else {}
    token = api.resource_create("stage_worker", scope, options)
    try:
        api.resource_borrow(token, "call", {"op": "init", "payload": {"model": model, "asr": asr}})
    except BaseException:
        try:
            api.resource_release(token)
        except BaseException:
            pass
        raise
    return {"handle": token, "scope": scope, "exposes_instance": False}, [
        effect({"id": token, "kind": "stage_worker"}, "write", "committed", "initialized host-owned stage_worker")
    ]


def _invoke_worker(arguments, api):
    handle = arguments.get("handle")
    op = arguments.get("op")
    kwargs = arguments.get("kwargs", {})
    if not isinstance(handle, str) or op not in ("align", "align_dp", "align_dp_batch", "transcribe") or not isinstance(kwargs, dict):
        raise ModuleError("InvalidConfig", "invalid invoke_worker payload")
    result = api.resource_borrow(handle, "call", {"op": op, "payload": {"kwargs": kwargs}})
    return {"result": result}, []


def _release_worker(arguments, api):
    handle = arguments.get("handle")
    if not isinstance(handle, str) or not handle:
        raise ModuleError("InvalidConfig", "release_worker requires handle")
    record = api.resource_release(handle)
    return {"released": record.get("state") == "released", "handle": handle}, [
        effect({"id": handle, "kind": "stage_worker"}, "write", "committed", "released host-owned stage_worker")
    ]


def _acquire_lock(arguments, api):
    lock_path = arguments.get("lock_path")
    timeout_seconds = arguments.get("timeout_seconds", 30)
    scope = arguments.get("scope", "stage")
    if not isinstance(lock_path, str) or not lock_path or scope not in ("call", "stage", "run"):
        raise ModuleError("InvalidConfig", "invalid acquire_lock arguments")
    options = {"path": lock_path, "timeout_seconds": timeout_seconds}
    if isinstance(arguments.get("legacy_root"), str) and arguments["legacy_root"]:
        options["legacy_root"] = arguments["legacy_root"]
    token = api.resource_create("execution_lock", scope, options)
    status = api.resource_borrow(token, "status", {})
    return {
        "handle": token,
        "lock_path": status["path"],
        "acquired": bool(status["locked"]),
        "cooperative_only": True,
    }, [effect({"id": token, "kind": "execution_lock"}, "write", "committed", "execution lock acquired")]


def _release_lock(arguments, api):
    handle = arguments.get("handle")
    if not isinstance(handle, str) or not handle:
        raise ModuleError("InvalidConfig", "release_lock requires handle")
    record = api.resource_release(handle)
    return {"released": record.get("state") == "released", "handle": handle}, [
        effect({"id": handle, "kind": "execution_lock"}, "write", "committed", "execution lock released")
    ]


class Implementation:
    """Host module entrypoint for official `resource.models` and `resource.execution`."""

    def __init__(self, settings):
        self.role = settings["role"]

    def invoke(self, operation, arguments, api):
        if self.role == "resource_models":
            if operation == "run_media_worker":
                return _run_media_worker(arguments, api)
            if operation == "start_media_worker":
                return _start_media_worker(arguments, api)
            if operation == "collect_media_worker":
                return _collect_media_worker(arguments, api)
            if operation == "acquire_worker":
                return _acquire_worker(arguments, api)
            if operation == "invoke_worker":
                return _invoke_worker(arguments, api)
            if operation == "release_worker":
                return _release_worker(arguments, api)
            raise ModuleError("UnknownOperation", operation)
        if self.role == "resource_execution":
            if operation == "acquire_lock":
                return _acquire_lock(arguments, api)
            if operation == "release_lock":
                return _release_lock(arguments, api)
            raise ModuleError("UnknownOperation", operation)
        raise ModuleError("InvalidConfig", "unknown resource runtime role: " + str(self.role))
