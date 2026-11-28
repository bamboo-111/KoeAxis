"""Offline-friendly Linux /proc process-tree memory sampler; JSONL on stdout."""
import argparse
import json
import math
import sys
import time
from pathlib import Path


def _status(path):
    fields = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition(":")
            if sep and key in ("PPid", "VmRSS", "VmHWM", "Threads"):
                parts = value.split()
                if not parts:
                    continue
                number = int(parts[0])
                if number < 0:
                    continue
                if key in ("VmRSS", "VmHWM"):
                    if len(parts) != 2 or parts[1] != "kB":
                        continue
                    number *= 1024
                fields[key] = number
    except (OSError, ValueError, UnicodeError):
        return None
    return fields


def _read_number(path):
    try:
        value = int(path.read_text(encoding="utf-8").strip())
        return value if value >= 0 else None
    except (OSError, ValueError, UnicodeError):
        return None


def sample(pid, proc_root="/proc", cgroup_dir=None, stage_file=None, platform=None):
    """One snapshot. Totals are null when discovery/reading is incomplete.

    Per-process high-water marks are lifetime values, not stage peaks; RSS sums
    may double count shared pages and reads are not atomic.
    """
    result = {
        "monotonic_ns": time.monotonic_ns(),
        "pid": pid,
        "status": "unavailable",
        "reason": None,
        "stage": None,
        "stage_status": "not_requested",
        "processes": [],
        "rss_sum_bytes": None,
        "threads_sum": None,
        "cgroup": {
            "status": "not_requested",
            "memory_current_bytes": None,
            "memory_peak_bytes": None,
        },
    }
    if stage_file is not None:
        try:
            result["stage"] = Path(stage_file).read_text(encoding="utf-8").strip()
            result["stage_status"] = "available"
        except (OSError, UnicodeError):
            result["stage_status"] = "unavailable"
    if cgroup_dir is not None:
        current = _read_number(Path(cgroup_dir) / "memory.current")
        peak = _read_number(Path(cgroup_dir) / "memory.peak")
        result["cgroup"] = {
            "status": (
                "available"
                if current is not None and peak is not None
                else "partial"
                if current is not None or peak is not None
                else "unavailable"
            ),
            "memory_current_bytes": current,
            "memory_peak_bytes": peak,
        }
    if (sys.platform if platform is None else platform) != "linux":
        result["reason"] = "non_linux"
        return result
    root = Path(proc_root)
    try:
        entries = list(root.iterdir())
    except OSError:
        result["reason"] = "proc_unavailable"
        return result
    statuses = {}
    unreadable = []
    for entry in entries:
        if not entry.name.isascii() or not entry.name.isdigit():
            continue
        number = int(entry.name)
        info = _status(entry / "status")
        if info is None or "PPid" not in info:
            unreadable.append(number)
        else:
            statuses[number] = info
    if pid not in statuses:
        result["reason"] = "root_process_unavailable"
        return result
    selected = {pid}
    while True:
        children = {n for n, info in statuses.items() if info["PPid"] in selected}
        expanded = selected | children
        if expanded == selected:
            break
        selected = expanded
    processes = []
    for number in sorted(selected):
        info = statuses[number]
        processes.append(
            {
                "pid": number,
                "ppid": info["PPid"],
                "rss_bytes": info.get("VmRSS"),
                "hwm_bytes": info.get("VmHWM"),
                "threads": info.get("Threads"),
            }
        )
    result["processes"] = processes
    complete = not unreadable and all(
        p["rss_bytes"] is not None and p["threads"] is not None for p in processes
    )
    result["status"] = "available" if complete else "partial"
    result["reason"] = None if complete else "incomplete_proc_scan_or_fields"
    result["unreadable_pid_count"] = len(unreadable)
    if complete:
        result["rss_sum_bytes"] = sum(p["rss_bytes"] for p in processes)
        result["threads_sum"] = sum(p["threads"] for p in processes)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int, help="root process PID")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    parser.add_argument("--count", type=int, default=0, help="samples; 0 until root disappears")
    parser.add_argument("--stage-file", help="UTF-8 file containing the current stage label")
    parser.add_argument("--cgroup-dir", help="explicit cgroup v2 directory (may include other processes)")
    args = parser.parse_args(argv)
    if args.pid <= 0 or args.count < 0 or not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("pid and interval must be positive; count must be non-negative")
    count = 0
    try:
        while True:
            record = sample(args.pid, cgroup_dir=args.cgroup_dir, stage_file=args.stage_file)
            print(json.dumps(record, ensure_ascii=True), flush=True)
            count += 1
            if (args.count and count >= args.count) or record["status"] == "unavailable":
                break
            time.sleep(args.interval)
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
