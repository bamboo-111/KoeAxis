"""Private newline-JSON worker for official media and CPU model stages."""
from __future__ import annotations

import ctypes
import importlib
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

_LIMIT = 64 * 1024 * 1024
_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _lifetime(parent_pid: int):
    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)

        class BASIC(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_ulonglong)
                for name in (
                    "ReadOperationCount",
                    "WriteOperationCount",
                    "OtherOperationCount",
                    "ReadTransferCount",
                    "WriteTransferCount",
                    "OtherTransferCount",
                )
            ]

        class EXTENDED(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BASIC),
                ("IoInfo", IO),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        job = kernel.CreateJobObjectW(None, None)
        limits = EXTENDED()
        limits.BasicLimitInformation.LimitFlags = 0x2000
        if (
            not job
            or not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())
        ):
            raise OSError(ctypes.get_last_error(), "cannot establish stage worker job")
        parent = kernel.OpenProcess(0x100000, False, parent_pid)
        if not parent:
            raise OSError(ctypes.get_last_error(), "cannot monitor stage parent")

        def monitor():
            kernel.WaitForSingleObject(parent, 0xFFFFFFFF)
            os._exit(1)

        threading.Thread(target=monitor, daemon=True).start()
        return job, parent

    def monitor():
        import time

        while True:
            try:
                os.kill(parent_pid, 0)
            except ProcessLookupError:
                try:
                    os.killpg(os.getpgrp(), 9)
                finally:
                    os._exit(1)
            time.sleep(1)

    threading.Thread(target=monitor, daemon=True).start()
    return None


def _protect_legacy():
    from modules.official.common.stage_runtime import protect_legacy

    raw = os.environ.get("KOEAXIS_LEGACY_ROOT", "").strip()
    if raw:
        protect_legacy(Path(raw))


def _encode(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_encode(x) for x in value]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("stage result dictionary keys must be strings")
        return {k: _encode(v) for k, v in value.items()}
    fields = {
        name: _encode(getattr(value, name))
        for name in ("items", "text", "start_time", "end_time", "language")
        if hasattr(value, name) and not callable(getattr(value, name))
    }
    if not fields:
        raise TypeError("unsupported stage result type: " + type(value).__name__)
    return {"__stage_object__": fields}


def main():
    protocol = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    lifetime = _lifetime(int(sys.argv[1]))
    _protect_legacy()

    def send(value):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
        if len(data) > _LIMIT:
            raise ValueError("stage response exceeds protocol limit")
        view = memoryview(data)
        while view:
            count = protocol.write(view)
            if not count:
                raise BrokenPipeError("stage protocol closed")
            view = view[count:]

    send({"pid": os.getpid()})
    model = None
    kind = None
    while True:
        line = sys.stdin.buffer.readline(_LIMIT + 1)
        if not line:
            break
        op = None
        try:
            if len(line) > _LIMIT or not line.endswith(b"\n"):
                raise ValueError("stage request exceeds protocol limit")
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("invalid request")
            op = request.get("op")
            if op == "close" and set(request) == {"op"}:
                send({"ok": True, "result": None})
                break
            if (
                op == "media"
                and kind is None
                and set(request) == {"op", "role", "config"}
                and request["role"] in ("prepare", "speaker")
            ):
                kind = "media"
                if request["role"] == "prepare":
                    from modules.official.stage_prepare.operations import run_prepare

                    result = run_prepare(request["config"])
                else:
                    from modules.official.stage_speaker.operations import run_speaker

                    result = run_speaker(request["config"])
            elif op == "init" and kind is None and set(request) == {"op", "model", "asr"} and type(request["asr"]) is bool:
                fields = {
                    "model_name",
                    "model_cache_dir",
                    "local_files_only",
                    "batch_size",
                    "max_new_tokens",
                    "_stage_attn_implementation",
                }
                if not isinstance(request["model"], dict) or set(request["model"]) != fields:
                    raise ValueError("invalid model configuration")
                load_cpu_model = importlib.import_module("modules.official.stage_align.cpu_loader").load_cpu_model

                model = SimpleNamespace(**request["model"])
                load_cpu_model(model, asr=request["asr"])
                kind = "asr" if request["asr"] else "align"
                result = None
            elif (
                op in ("align", "align_dp", "align_dp_batch", "transcribe")
                and kind == ("asr" if op == "transcribe" else "align")
                and set(request) == {"op", "kwargs"}
                and isinstance(request["kwargs"], dict)
            ):
                if op == "align_dp":
                    align_dp_single_on_model = importlib.import_module(
                        "modules.official.stage_align.aligner"
                    ).align_dp_single_on_model

                    result = align_dp_single_on_model(model._model, **request["kwargs"])
                elif op == "align_dp_batch":
                    align_dp_batch_on_model = importlib.import_module(
                        "modules.official.stage_align.aligner"
                    ).align_dp_batch_on_model

                    result = align_dp_batch_on_model(model._model, **request["kwargs"])
                else:
                    result = getattr(model._model, op)(**request["kwargs"])
            else:
                raise ValueError("unsupported stage operation")
            send({"ok": True, "result": _encode(result)})
        except BaseException as exc:
            error = {"module": type(exc).__module__, "type": type(exc).__name__, "message": str(exc)}
            if isinstance(getattr(exc, "error", None), dict):
                error["error"] = exc.error
            try:
                send({"ok": False, "error": error})
            except BaseException:
                pass
            if not isinstance(exc, Exception) or op not in ("align", "align_dp", "align_dp_batch", "transcribe") or kind not in ("align", "asr"):
                break
    del lifetime


if __name__ == "__main__":
    main()
