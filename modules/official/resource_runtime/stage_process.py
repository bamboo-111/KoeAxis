"""Bounded JSON transport for isolated media and CPU model stages."""
from __future__ import annotations

import builtins
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

_LIMIT = 64 * 1024 * 1024
_WORKER = Path(__file__).with_name("stage_worker.py")


class WorkerDied(BaseException):
    """A worker disappeared or violated the transport protocol."""


def is_enabled() -> bool:
    """Return True when stage worker process isolation is enabled by environment."""
    value = os.environ.get("KOEAXIS_STAGE_ISOLATION", "1")
    if value not in ("0", "1"):
        raise ValueError("KOEAXIS_STAGE_ISOLATION must be 0 or 1")
    return value == "1"


_ALLOWED_ENV_KEYS = frozenset({
    "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "HOME",
    "USERPROFILE", "USERNAME", "USER", "LOGNAME", "TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "LANG",
    "LC_ALL", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "VIRTUAL_ENV",
    "PYTHONPATH", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
    "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "TORCH_HOME", "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "CUDA_VISIBLE_DEVICES", "KOEAXIS_CPU_THREADS", "KOEAXIS_ALIGN_BF16_STORAGE", "KOEAXIS_LEGACY_ROOT",
    "KOEAXIS_ALIGN_DECODER", "KOEAXIS_ALIGN_DP_ZERO_PENALTY", "KOEAXIS_ALIGN_SHIFT_ENSEMBLE", "KOEAXIS_ALIGN_SUBBIN",
    "OPT54_CONTENT_CONTEXT", "KOEAXIS_GLOSSARY", "KOEAXIS_PROMPT_VERSION", "KOEAXIS_CUSTOM_PROMPT",
})


def _environment(overrides=None):
    # Allowlist instead of inspecting or copying arbitrary credential variables.
    env = {name: os.environ[name] for name in _ALLOWED_ENV_KEYS if name in os.environ}
    if overrides is not None:
        if type(overrides) is not dict:
            raise ValueError("env_overrides must be a dict")
        for key, value in overrides.items():
            if type(key) is not str or type(value) is not str:
                raise ValueError("env_overrides must map str keys to str values")
            if any(word in key.upper() for word in ("API_KEY", "SECRET", "TOKEN", "PASSWORD")):
                raise ValueError("secret variable forbidden in worker env_overrides: " + key)
            if key not in _ALLOWED_ENV_KEYS:
                raise ValueError("undeclared worker env override: " + key)
            env[key] = value
    env.update(
        KOEAXIS_STAGE_ISOLATION="0",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        PYTHONIOENCODING="utf-8",
    )
    return env


def _decode(value):
    if isinstance(value, list):
        return [_decode(x) for x in value]
    if isinstance(value, dict):
        if set(value) == {"__stage_object__"}:
            return SimpleNamespace(**{k: _decode(v) for k, v in value["__stage_object__"].items()})
        return {k: _decode(v) for k, v in value.items()}
    return value


def _raise_remote(error):
    name, message = error.get("type", ""), error.get("message", "")
    if name == "ModuleError" and isinstance(error.get("error"), dict):
        from host.contracts import ModuleError

        err = error["error"]
        raise ModuleError(
            err.get("category"),
            message,
            partial=err.get("partial_result"),
            effects=err.get("effects"),
            causes=err.get("cause_chain"),
            legacy_identity=err.get("legacy_identity", "b00.controlled"),
        )
    cls = getattr(builtins, name, None) if error.get("module") == "builtins" else None
    if isinstance(cls, type) and issubclass(cls, BaseException):
        try:
            exc = cls(message)
        except Exception:
            exc = RuntimeError(name + ": " + message)
        raise exc
    raise RuntimeError(name + ": " + message)


class _Process:
    """Managed worker subprocess communicating over bounded newline-delimited JSON."""

    def __init__(self, env_overrides=None, worker_script=None):
        script = str(worker_script or _WORKER)
        self.proc = subprocess.Popen(
            [sys.executable, "-u", script, str(os.getpid())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            env=_environment(env_overrides),
            start_new_session=(os.name != "nt"),
            bufsize=0,
        )
        self.pid = None
        self.lock = threading.Lock()
        self.stopped = False
        self._pending = None
        try:
            hello = self._read()
            if not isinstance(hello, dict) or not isinstance(hello.get("pid"), int):
                raise WorkerDied("invalid worker startup response")
            self.pid = hello["pid"]
        except BaseException:
            self._stop()
            raise

    def _read(self):
        try:
            line = self.proc.stdout.readline(_LIMIT + 1)
            if not line or len(line) > _LIMIT or not line.endswith(b"\n"):
                raise WorkerDied("stage worker exited or exceeded protocol limit")
            return json.loads(line)
        except (OSError, ValueError) as exc:
            raise WorkerDied("stage worker transport failed") from exc

    def _start_media(self, **data):
        with self.lock:
            if self.stopped:
                raise WorkerDied("stage worker is stopped")
            if self._pending is not None:
                raise WorkerDied("stage worker already has pending media operation")
            started_monotonic = time.perf_counter()
            started_unix_s = time.time()
            pending = {
                "thread": None,
                "started_monotonic": started_monotonic,
                "started_unix_s": started_unix_s,
                "finished_monotonic": None,
                "finished_unix_s": None,
                "reply": None,
                "error": None,
            }

            def _reader():
                try:
                    pending["reply"] = self._read()
                except BaseException as exc:
                    pending["error"] = exc
                finally:
                    pending["finished_monotonic"] = time.perf_counter()
                    pending["finished_unix_s"] = time.time()

            try:
                payload = json.dumps({"op": "media", **data}, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
                if len(payload) > _LIMIT:
                    raise ValueError("stage request exceeds protocol limit")
                view = memoryview(payload)
                while view:
                    count = self.proc.stdin.write(view)
                    if not count:
                        raise WorkerDied("stage worker input closed")
                    view = view[count:]
                thread = threading.Thread(target=_reader, daemon=True)
                pending["thread"] = thread
                self._pending = pending
                thread.start()
            except (BrokenPipeError, ConnectionResetError) as exc:
                self._pending = None
                self._stop()
                raise WorkerDied("stage worker input closed") from exc
            except BaseException:
                self._pending = None
                self._stop()
                raise
            return {"started": True, "pid": self.pid, "started_unix_s": started_unix_s}

    def _collect_media(self):
        pending = self._pending
        if pending is None:
            raise WorkerDied("no pending media operation")
        thread = pending["thread"]
        if thread is not None:
            thread.join()
        self._pending = None
        if pending["error"] is not None:
            self._stop()
            err = pending["error"]
            if isinstance(err, WorkerDied):
                raise err
            raise WorkerDied("stage worker transport failed") from err
        reply = pending["reply"]
        if not isinstance(reply, dict) or type(reply.get("ok")) is not bool:
            self._stop()
            raise WorkerDied("invalid stage worker response")
        if not reply["ok"]:
            self._stop()
            _raise_remote(reply.get("error", {}))
        started_m = pending["started_monotonic"]
        finished_m = pending["finished_monotonic"] if pending["finished_monotonic"] is not None else time.perf_counter()
        return {
            "result": reply.get("result"),
            "worker_started_unix_s": pending["started_unix_s"],
            "worker_finished_unix_s": pending["finished_unix_s"],
            "worker_wall_seconds": round(max(0.0, finished_m - started_m), 6),
        }

    def call_raw(self, op, **data):
        if op == "media_start":
            return self._start_media(**data)
        if op == "media_collect":
            return self._collect_media()
        with self.lock:
            if self._pending is not None:
                raise WorkerDied("stage worker busy with pending media operation")
            try:
                payload = json.dumps({"op": op, **data}, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
                if len(payload) > _LIMIT:
                    raise ValueError("stage request exceeds protocol limit")
                view = memoryview(payload)
                while view:
                    count = self.proc.stdin.write(view)
                    if not count:
                        raise WorkerDied("stage worker input closed")
                    view = view[count:]
                reply = self._read()
                if not isinstance(reply, dict) or type(reply.get("ok")) is not bool:
                    raise WorkerDied("invalid stage worker response")
                result = reply
            except (BrokenPipeError, ConnectionResetError) as exc:
                self._stop()
                raise WorkerDied("stage worker input closed") from exc
            except BaseException:
                self._stop()
                raise
            if not result["ok"]:
                _raise_remote(result.get("error", {}))
            return result.get("result")

    def call(self, op, **data):
        return _decode(self.call_raw(op, **data))

    def _stop(self):
        if self.stopped:
            return
        self.stopped = True
        proc = self.proc
        if proc.stdin:
            try:
                proc.stdin.close()
            except OSError:
                pass
        # The venv launcher may be a different process from the real worker.
        if os.name == "nt" and self.pid:
            import ctypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
            kernel.TerminateProcess.argtypes = (ctypes.c_void_p, ctypes.c_uint)
            kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
            kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
            handle = kernel.OpenProcess(0x100001, False, self.pid)
            if handle:
                kernel.TerminateProcess(handle, 1)
                kernel.WaitForSingleObject(handle, 10000)
                kernel.CloseHandle(handle)
        elif os.name != "nt":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        pending = self._pending
        if pending is not None and pending["thread"] is not None and pending["thread"] is not threading.current_thread():
            pending["thread"].join(timeout=2)
        self._pending = None
        if proc.stdout:
            proc.stdout.close()

    def close(self):
        if self._pending is not None:
            self._stop()
            raise WorkerDied("stage worker closed while media operation pending")
        if self.proc.poll() is None:
            try:
                self.call("close")
                self.proc.wait(timeout=10)
                if self.proc.returncode:
                    raise WorkerDied("stage worker exited unexpectedly")
            except BaseException:
                self._stop()
                raise
        elif self.proc.returncode:
            self._stop()
            raise WorkerDied("stage worker exited unexpectedly")
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
        if self.proc.stdout and not self.proc.stdout.closed:
            self.proc.stdout.close()


def run_media(role, config):
    if role not in ("prepare", "speaker"):
        raise ValueError("unsupported media role")
    keys = {"work", "media", "prepare_options"} if role == "prepare" else {"work", "enrollment", "weights", "device"}
    config = {key: config[key] for key in keys if key in config}
    worker = _Process()
    try:
        result = worker.call("media", role=role, config=config)
        worker.close()
        return result
    except BaseException:
        worker._stop()
        raise


class ModelProxy:
    """Direct process-backed proxy compatible with local aligner/transcriber interfaces."""

    def __init__(self, model, asr=False, attn_implementation=None):
        fields = ("model_name", "model_cache_dir", "local_files_only", "batch_size", "max_new_tokens")
        values = {name: getattr(model, name, None) for name in fields}
        values["_stage_attn_implementation"] = attn_implementation
        for name in ("model_name", "model_cache_dir"):
            if isinstance(values[name], os.PathLike):
                values[name] = os.fspath(values[name])
        self._worker = _Process()
        try:
            self._worker.call("init", model=values, asr=bool(asr))
        except BaseException:
            self._worker._stop()
            raise

    def align(self, **kwargs):
        return self._worker.call("align", kwargs=kwargs)

    def align_dp(self, **kwargs):
        return self._worker.call("align_dp", kwargs=kwargs)

    def align_dp_batch(self, **kwargs):
        return self._worker.call("align_dp_batch", kwargs=kwargs)

    def transcribe(self, **kwargs):
        return self._worker.call("transcribe", kwargs=kwargs)

    def close(self):
        self._worker.close()
