"""Explicit, check-by-default official launcher for the fixed 3.12 Host candidate."""
import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import stat
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
SITE = ROOT / "module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages"
_ENTRIES = (
    "module-registry/real_chain_runner/plan-entry-312.json",
    "module-registry/real_chain_runner/plan-entry-312-linux.json",
)
_selected = os.environ.get("KOEAXIS_PLAN_ENTRY", _ENTRIES[0])
if _selected not in _ENTRIES:
    raise ValueError("KOEAXIS_PLAN_ENTRY must be one of the registered 3.12 plan entries")
REGISTRATION = ROOT / _selected
REQUIRED_ENV = ("GEMINI_API_KEY", "REAL_LLM_STAGES_ONLINE")
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class LaunchOptionError(ValueError):
    """A fixed, safe diagnostic (never contains credentials or provider text)."""


def setup_resources():
    if sys.version_info[:2] != (3, 12):
        raise ValueError("this resource profile requires Python 3.12")
    if "json_repair" in sys.modules:
        raise ValueError("json_repair was imported before isolated resource setup")
    if not SITE.is_dir():
        raise ValueError("isolated json-repair site is missing")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(SITE))
    importlib.invalidate_caches()
    dist = importlib.metadata.distribution("json-repair")
    spec = importlib.util.find_spec("json_repair")
    metadata = Path(dist.locate_file("")).resolve()
    origin = Path(spec.origin).resolve() if spec and spec.origin else None
    if (
        dist.version != "0.58.3"
        or metadata != SITE.resolve()
        or not origin
        or not origin.is_relative_to(SITE.resolve())
    ):
        raise ValueError("json-repair import and metadata must both resolve to isolated 0.58.3")
    from host.runtime import verify_resource_pack

    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    profile = json.loads((ROOT / registration["profile"]).read_text(encoding="utf-8"))
    _, evidence = verify_resource_pack(profile["resource_pack"])
    return registration, len(evidence)


def load_config(filename):
    data = json.loads(Path(filename).read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("plan_id") != "CHAIN-READY-001"
        or not isinstance(data.get("config"), dict)
    ):
        raise ValueError("expected CHAIN-READY-001 configuration object")
    if set(data) - {"plan_id", "config", "required_environment"}:
        raise ValueError("unknown top-level configuration fields")
    if data.get("required_environment", list(REQUIRED_ENV)) != list(REQUIRED_ENV):
        raise ValueError("required_environment must contain the documented environment variable names")
    config = data["config"]
    if type(config.get("short_window_asr", True)) is not bool:
        raise ValueError("short_window_asr must be boolean")
    if config.get("on_content_mismatch", "fail") not in ("fail", "keep_initial"):
        raise ValueError("invalid on_content_mismatch")
    if "allow_partial_audio_review" in config and type(config["allow_partial_audio_review"]) is not bool:
        raise ValueError("allow_partial_audio_review must be boolean")
    limit = config.get("overlap_rescan_limit", 3)
    if type(limit) is not int or not 0 <= limit <= 4:
        raise ValueError("overlap_rescan_limit must be an integer from 0 to 4")
    if config.get("retry", False) is not False:
        raise ValueError("launcher creates a new Host; retry requires the same live Host")
    cloud = config.get("cloud_asr")
    cloud_only = (
        isinstance(cloud, dict) and cloud.get("backend") == "cloud" and cloud.get("fallback") == "none"
    )
    required_files = ["media", "enrollment", "weights", "memory"]
    required_dirs = ["model_cache"]
    if not cloud_only or "model" in config:
        required_dirs.insert(0, "model")
    for name in required_files + required_dirs:
        value = config.get(name)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(name + " must be an absolute path")
        path = Path(value)
        if not (path.is_file() if name in required_files else path.is_dir()):
            raise ValueError(name + " path missing or wrong type")
    if config.get("ass_reference") is not None:
        reference = config["ass_reference"]
        if (
            not isinstance(reference, str)
            or not Path(reference).is_absolute()
            or not Path(reference).is_file()
        ):
            raise ValueError("ass_reference must be an existing absolute file")
    if not isinstance(config.get("device"), str) or not config["device"]:
        raise ValueError("device must be a nonempty string")
    if type(config.get("proofread_realign_device", "cuda")) is not str or config.get(
        "proofread_realign_device", "cuda"
    ) not in ("cpu", "cuda"):
        raise ValueError("invalid proofread_realign_device")
    resources = config.get("align_resources")
    kinds = {
        "cache": True,
        "asr_model": True,
        "align_model": True,
        "mfa_exe": False,
        "mfa_dictionary": False,
        "mfa_acoustic": False,
    }
    required_resources = set(kinds) - ({"asr_model"} if cloud_only else set())
    if (
        not isinstance(resources, dict)
        or not required_resources <= set(resources)
        or set(resources) - set(kinds) - {"device"}
    ):
        raise ValueError("align_resources must specify all six paths")
    if config.get("short_window_asr", True) and "asr_model" not in resources:
        raise LaunchOptionError("short_window_asr_requires_asr_model")
    if type(resources.get("device", "cuda")) is not str or resources.get("device", "cuda") not in (
        "cpu",
        "cuda",
    ):
        raise ValueError("invalid align_resources.device")
    for name, directory in kinds.items():
        if name not in resources:
            continue
        value = resources[name]
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError("align_resources." + name + " must be an absolute path")
        path = Path(value)
        if not (path.is_dir() if directory else path.is_file()):
            raise ValueError("align_resources." + name + " path missing or wrong type")
    for name in ("prepare_options", "transcribe_options"):
        values = config.get(name, [])
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise ValueError(name + " must be a list of strings")
    options = config.get("transcribe_options", [])
    if "--asr-context-file" in options:
        index = options.index("--asr-context-file")
        if (
            index + 1 == len(options)
            or not Path(options[index + 1]).is_absolute()
            or not Path(options[index + 1]).is_file()
        ):
            raise ValueError("ASR context file must be an existing absolute path")
    return data


def output_path(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"runs/experiments/[A-Za-z0-9][A-Za-z0-9._-]*", value
    ):
        raise ValueError("output must be a new runs/experiments/<id> directory")
    target = ROOT / value
    if target.exists() or target.is_symlink():
        raise ValueError("output already exists")
    return value


def logical_limit(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("CPU limit must be an integer from 1 to 12") from None
    if not 1 <= number <= 12:
        raise argparse.ArgumentTypeError("CPU limit must be from 1 to 12 (at most six physical cores)")
    return number


class WindowsCPU:
    """Single Windows processor group only; fail closed on ambiguous topology."""

    def __init__(self):
        if sys.platform != "win32":
            raise LaunchOptionError("cpu_limit_requires_windows")
        import ctypes
        from ctypes import wintypes

        if ctypes.sizeof(ctypes.c_size_t) != 8:
            raise LaunchOptionError("cpu_limit_requires_64_bit_python")
        self.ctypes = ctypes
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "GetCurrentProcess": ([], wintypes.HANDLE),
            "GetActiveProcessorGroupCount": ([], wintypes.WORD),
            "GetProcessAffinityMask": (
                [
                    wintypes.HANDLE,
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_size_t),
                ],
                wintypes.BOOL,
            ),
            "SetProcessAffinityMask": ([wintypes.HANDLE, ctypes.c_size_t], wintypes.BOOL),
            "GetLogicalProcessorInformationEx": (
                [wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)],
                wintypes.BOOL,
            ),
            "ResumeThread": ([wintypes.HANDLE], wintypes.DWORD),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.api, name)
            function.argtypes, function.restype = arguments, result
        if self.api.GetActiveProcessorGroupCount() != 1:
            raise LaunchOptionError("cpu_limit_requires_exactly_one_processor_group")

    def current(self):
        return self.api.GetCurrentProcess()

    def affinity(self, process):
        allowed, system = self.ctypes.c_size_t(), self.ctypes.c_size_t()
        if not self.api.GetProcessAffinityMask(
            process, self.ctypes.byref(allowed), self.ctypes.byref(system)
        ):
            raise LaunchOptionError("cpu_affinity_query_failed")
        if not allowed.value or allowed.value & ~system.value:
            raise LaunchOptionError("cpu_affinity_mask_unavailable")
        return allowed.value

    def cores(self):
        import struct

        size = self.ctypes.c_ulong()
        self.api.GetLogicalProcessorInformationEx(0, None, self.ctypes.byref(size))
        if not size.value:
            raise LaunchOptionError("cpu_topology_unavailable")
        buffer = self.ctypes.create_string_buffer(size.value)
        if not self.api.GetLogicalProcessorInformationEx(0, buffer, self.ctypes.byref(size)):
            raise LaunchOptionError("cpu_topology_query_failed")
        raw, offset, masks = buffer.raw[: size.value], 0, []
        pointer_size = self.ctypes.sizeof(self.ctypes.c_size_t)
        while offset < len(raw):
            if offset + 8 > len(raw):
                raise LaunchOptionError("cpu_topology_invalid")
            relation, length = struct.unpack_from("<II", raw, offset)
            if relation != 0 or length < 32 + pointer_size + 8 or offset + length > len(raw):
                raise LaunchOptionError("cpu_topology_invalid")
            count = struct.unpack_from("<H", raw, offset + 30)[0]
            mask = int.from_bytes(raw[offset + 32 : offset + 32 + pointer_size], "little")
            group = struct.unpack_from("<H", raw, offset + 32 + pointer_size)[0]
            if count != 1 or group != 0 or not mask:
                raise LaunchOptionError("cpu_topology_group_unsupported")
            masks.append(mask)
            offset += length
        return masks

    def set_affinity(self, process, mask):
        if not self.api.SetProcessAffinityMask(process, mask):
            raise LaunchOptionError("cpu_affinity_set_failed")
        if self.affinity(process) != mask:
            raise LaunchOptionError("cpu_affinity_verification_failed")

    def resume(self, thread):
        if self.api.ResumeThread(thread) != 1:
            raise LaunchOptionError("cpu_child_resume_failed")


def cpu_plan(limit, windows):
    allowed = windows.affinity(windows.current())
    bits = [1 << index for index in range(allowed.bit_length()) if allowed & (1 << index)]
    selected = sum(bits[:limit])
    cores, covered = 0, 0
    for mask in windows.cores():
        if mask & selected:
            if covered & mask & selected:
                raise LaunchOptionError("cpu_topology_overlapping_cores")
            covered |= mask & selected
            cores += 1
    if not selected or covered != selected:
        raise LaunchOptionError("cpu_topology_incomplete")
    if cores > 6:
        raise LaunchOptionError("first_allowed_logical_cpus_exceed_six_physical_cores")
    threads = selected.bit_count()
    return {
        "requested_logical": limit,
        "available_logical": len(bits),
        "logical_count": threads,
        "physical_core_count": cores,
        "available_mask": hex(allowed),
        "effective_mask": hex(selected),
        "processor_group": 0,
        "processor_group_count": 1,
        "reduced_to_available": threads < limit,
        "thread_environment": {name: str(threads) for name in (*THREAD_ENV, "KOEAXIS_CPU_THREADS")},
        "cuda_visible_devices": "-1",
        "config_device": "cpu",
        "scope": "business process affinity; descendants inherit, not a job-object hard cap",
        "thread_scope": "environment requests, not proof of every library thread-pool size",
        "status": "planned",
    }


def run_cpu_child(argv, plan, windows):
    """No Python/business instruction runs until the suspended child is constrained."""
    import _winapi
    import subprocess

    environment = dict(os.environ)
    environment.update(plan["thread_environment"])
    environment["CUDA_VISIBLE_DEVICES"] = "-1"
    code = (
        "import json,runpy,sys; m=runpy.run_path(sys.argv[1]); "
        'raise SystemExit(m["main"](sys.argv[3:], _cpu=json.loads(sys.argv[2])))'
    )
    command = subprocess.list2cmdline(
        [sys.executable, "-B", "-c", code, str(Path(__file__).resolve()), json.dumps(plan), *argv]
    )
    process, thread, _, _ = _winapi.CreateProcess(
        None,
        command,
        None,
        None,
        True,
        0x00000004,
        environment,
        str(ROOT),
        subprocess.STARTUPINFO(),
    )
    try:
        windows.set_affinity(process, int(plan["effective_mask"], 16))
        windows.resume(thread)
        _winapi.WaitForSingleObject(process, _winapi.INFINITE)
        return _winapi.GetExitCodeProcess(process)
    except BaseException:
        _winapi.TerminateProcess(process, 2)
        _winapi.WaitForSingleObject(process, _winapi.INFINITE)
        raise
    finally:
        _winapi.CloseHandle(thread)
        _winapi.CloseHandle(process)


def verify_cpu_child(plan):
    windows = WindowsCPU()
    actual = cpu_plan(plan["requested_logical"], windows)
    if (
        actual["effective_mask"] != plan["effective_mask"]
        or actual["physical_core_count"] != plan["physical_core_count"]
        or any(os.environ.get(name) != value for name, value in plan["thread_environment"].items())
        or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1"
    ):
        raise LaunchOptionError("cpu_child_limits_verification_failed")
    result = dict(plan)
    result.update(status="verified_before_host_import", pid=os.getpid())
    return result


def configure_torch_cpu(plan):
    import torch

    desired = plan["logical_count"]
    torch.set_num_threads(desired)
    actual = torch.get_num_threads()
    if actual != desired:
        raise LaunchOptionError("torch_cpu_threads_verification_failed")
    plan["torch_num_threads"] = actual


def configure_torch_cpu_isolated(plan):
    import subprocess

    desired = plan["logical_count"]
    code = "import sys,torch; n=int(sys.argv[1]); torch.set_num_threads(n); print(torch.get_num_threads())"
    environment = {
        key: os.environ[key]
        for key in os.environ
        if not any(word in key.upper() for word in ("API_KEY", "SECRET", "TOKEN", "PASSWORD"))
    }
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code, str(desired)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=environment,
        text=True,
        check=False,
    )
    try:
        actual = int(completed.stdout.strip())
    except (ValueError, TypeError):
        raise LaunchOptionError("torch_cpu_threads_verification_failed") from None
    if completed.returncode or actual != desired:
        raise LaunchOptionError("torch_cpu_threads_verification_failed")
    plan["torch_num_threads"] = actual


def stage_isolation_enabled():
    setting = os.environ.get("KOEAXIS_STAGE_ISOLATION", "1")
    if setting not in ("0", "1"):
        raise LaunchOptionError("stage_isolation_setting_invalid")
    return setting == "1"


def safe_ancestors(path):
    for part in (path, *path.parents):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise LaunchOptionError("seed_path_contains_link_or_reparse_point")


def valid_cache(raw):
    def invalid_constant(_):
        raise ValueError("nonfinite")

    value = json.loads(raw.decode("utf-8"), parse_constant=invalid_constant)
    if (
        not isinstance(value, dict)
        or set(value) - {"text", "words", "imputed"}
        or not isinstance(value.get("text"), str)
        or ("words" in value and not isinstance(value["words"], list))
        or ("imputed" in value and value["imputed"] != "service_no_words_failure")
    ):
        raise LaunchOptionError("seed_invalid_cache_schema")
    for word in value.get("words", []):
        if not isinstance(word, dict):
            raise LaunchOptionError("seed_invalid_cache_word")
        begin, end = word.get("begin_time"), word.get("end_time")
        if (
            type(begin) not in (int, float)
            or type(end) not in (int, float)
            or not math.isfinite(begin)
            or not math.isfinite(end)
            or begin < 0
            or end < begin
            or not isinstance(word.get("text", ""), str)
            or not isinstance(word.get("punctuation", ""), str)
        ):
            raise LaunchOptionError("seed_invalid_cache_word")


def read_cache_seed(directory, output=None):
    source = Path(os.path.abspath(directory))
    safe_ancestors(source)
    if not source.is_dir():
        raise LaunchOptionError("seed_not_a_directory")
    if output is not None:
        target = Path(os.path.abspath(output))
        if target.is_relative_to(source) or source.is_relative_to(target):
            raise LaunchOptionError("seed_and_output_overlap")
    names, snapshot = sorted(source.iterdir()), []
    for path in names:
        safe_ancestors(path)
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or not re.fullmatch(r"[0-9a-f]{64}\.json", path.name):
            raise LaunchOptionError("seed_requires_flat_sha256_json_cache_files")
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                raise LaunchOptionError("seed_changed_during_validation")
            raw = handle.read()
            after = os.fstat(handle.fileno())
        safe_ancestors(path)
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ino,
        ):
            raise LaunchOptionError("seed_changed_during_validation")
        try:
            valid_cache(raw)
        except (ValueError, UnicodeError):
            raise LaunchOptionError("seed_invalid_cache_json_or_schema") from None
        snapshot.append((path.name, raw))
    if sorted(source.iterdir()) != names:
        raise LaunchOptionError("seed_changed_during_validation")
    return source, snapshot


def copy_cache_seed(seed, output):
    source, snapshot = seed
    safe_ancestors(output)
    work = output / "work"
    work.mkdir(exist_ok=True)
    safe_ancestors(work)
    destination = work / "cloud-asr-cache"
    destination.mkdir(exist_ok=False)
    for name, raw in snapshot:
        with (destination / name).open("xb") as handle:
            handle.write(raw)
    manifest = hashlib.sha256()
    for name, raw in snapshot:
        manifest.update((name + ":" + hashlib.sha256(raw).hexdigest() + "\n").encode("ascii"))
    return {
        "status": "copied",
        "source": str(source),
        "destination": "work/cloud-asr-cache",
        "files": len(snapshot),
        "bytes": sum(len(raw) for _, raw in snapshot),
        "manifest_sha256": manifest.hexdigest(),
        "source_access": "read-only",
        "measurement": (
            "seeded warm cache; original ASR cache_hits/requests/miss accounting unchanged; "
            "copied files are not counted as hits and misses may still call the service"
        ),
    }


def read_resume_dir(directory, output=None):
    source = Path(os.path.abspath(directory))
    safe_ancestors(source)
    if not source.is_dir():
        raise LaunchOptionError("resume_not_a_directory")
    if output is not None:
        target = Path(os.path.abspath(output))
        if target.is_relative_to(source) or source.is_relative_to(target):
            raise LaunchOptionError("resume_and_output_overlap")
    if not (source / "fixed-chain-state.json").is_file():
        raise LaunchOptionError("resume_missing_chain_state")
    return source


def write_launch_options(output, metadata):
    with (output / "launch-options.json").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(metadata, allow_nan=False) + "\n")


def main(argv=None, *, _cpu=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="explicit JSON configuration")
    parser.add_argument("--output", help="new runs/experiments/<id>; required for --execute")
    parser.add_argument("--execute", action="store_true", help="explicitly permit real model, tool and network stages")
    parser.add_argument(
        "--cpu-limit-logical",
        type=logical_limit,
        metavar="N",
        help="Windows only: first N allowed logical CPUs (1..12, at most 6 physical cores); CPU devices",
    )
    parser.add_argument(
        "--seed-cloud-cache",
        metavar="DIR",
        help="read-only validated flat cloud ASR cache; copy exclusively into the new Host",
    )
    parser.add_argument(
        "--resume-from",
        metavar="DIR",
        help="read-only validated previous run directory for stage and batch resume",
    )
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    launch_started = time.perf_counter()
    assembly_seconds = None
    launch_output = None
    options = {}
    seed = None
    resume_source = None
    try:
        data = load_config(args.config)
        if args.output:
            output_path(args.output)
        if args.execute and not args.output:
            raise ValueError("--output is required with --execute")
        if args.cpu_limit_logical is not None:
            if _cpu is None:
                windows = WindowsCPU()
                plan = cpu_plan(args.cpu_limit_logical, windows)
                if args.execute:
                    return run_cpu_child(argv, plan, windows)
                options["cpu_limit"] = plan
            else:
                options["cpu_limit"] = verify_cpu_child(_cpu)
                (configure_torch_cpu_isolated if stage_isolation_enabled() else configure_torch_cpu)(
                    options["cpu_limit"]
                )
            data["config"]["device"] = "cpu"
            data["config"]["align_resources"]["device"] = "cpu"
            data["config"]["proofread_realign_device"] = "cpu"
            data["config"]["transcribe_options"] = [
                *data["config"].get("transcribe_options", []),
                "--device",
                "cpu",
            ]
        if args.resume_from is not None:
            resume_source = read_resume_dir(
                args.resume_from, ROOT / args.output if args.output else None
            )
            options["resume_from"] = {
                "source": str(resume_source),
                "status": "validated",
            }
            if args.seed_cloud_cache is None and (resume_source / "work" / "cloud-asr-cache").is_dir():
                seed = read_cache_seed(
                    resume_source / "work" / "cloud-asr-cache",
                    ROOT / args.output if args.output else None,
                )
                options["cloud_cache_seed"] = {
                    "status": "validated_not_copied",
                    "files": len(seed[1]),
                    "measurement": "seeded warm cache from resume_from; ASR cache accounting unchanged",
                }
        if args.seed_cloud_cache is not None:
            seed = read_cache_seed(
                args.seed_cloud_cache, ROOT / args.output if args.output else None
            )
            options["cloud_cache_seed"] = {
                "status": "validated_not_copied",
                "files": len(seed[1]),
                "measurement": "seeded warm cache; ASR cache accounting unchanged",
            }
        if args.execute:
            if not os.environ.get(REQUIRED_ENV[0]):
                raise ValueError("required API key environment variable GEMINI_API_KEY is missing")
            if os.environ.get(REQUIRED_ENV[1]) != "1":
                raise ValueError("documented online opt-in environment variable REAL_LLM_STAGES_ONLINE must equal 1")
            if resume_source is not None:
                data["config"]["_resume_from"] = str(resume_source)
        registration, count = setup_resources()
        if not args.execute:
            summary = {
                "mode": "check",
                "status": "ok",
                "resource_distributions": count,
                "json_repair": "0.58.3",
                "models_or_network_tested": False,
            }
            if options:
                summary["launch_options"] = options
            print(json.dumps(summary))
            return 0
        from host.runtime import Host

        assembly_started = time.perf_counter()
        host = Host(ROOT, args.output, registration)
        assembly_seconds = time.perf_counter() - assembly_started
        launch_output = ROOT / args.output
        try:
            if seed is not None:
                options["cloud_cache_seed"] = copy_cache_seed(seed, launch_output)
            if options:
                write_launch_options(launch_output, options)
            result = host.invoke(
                host.envelope(
                    {"run_id": "bootstrap-run", "binding_id": "bootstrap"},
                    registration["entry"],
                    {"plan_id": data["plan_id"], "config": data["config"]},
                )
            )
        finally:
            host.end_runs()
        report = (
            result.get("returned", {}).get("report", {})
            if result.get("outcome") == "returned"
            else {}
        )
        if result.get("outcome") != "returned" or report.get("status") != "completed":
            category = result.get("raised", {}).get("category", "IncompleteBusinessReport")
            print(json.dumps({"mode": "execute", "status": "failed", "category": category, "output": args.output}))
            return 1
        print(
            json.dumps(
                {
                    "mode": "execute",
                    "status": "completed",
                    "output": args.output,
                    "attempt": report.get("attempt"),
                }
            )
        )
        return 0
    except Exception as exc:
        failure = {"mode": "execute" if args.execute else "check", "status": "failed", "error_type": type(exc).__name__}
        if isinstance(exc, LaunchOptionError):
            failure["reason"] = str(exc)
        print(json.dumps(failure), file=sys.stderr)
        return 2
    finally:
        if launch_output is not None:
            try:
                payload = {
                    "schema": 1,
                    "wall_seconds": time.perf_counter() - launch_started,
                    "host_assembly_seconds": assembly_seconds,
                }
                (launch_output / "launch-performance.json").write_text(
                    json.dumps(payload, allow_nan=False) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
