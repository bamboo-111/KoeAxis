#!/usr/bin/env python3
"""Poll a KoeAxis run on a server over ssh and print one line per change.

Usage:
  python tools/server/watch_run.py --run SERVER-LINUX-RUN-9 [--unit koeaxis-run9]
      [--host user@server] [--root /opt/koeaxis] [--interval 20] [--once]

Read-only: runs `systemctl`, `cat` and `head` on the server. Exit code:
0 completed, 1 failed, 2 ssh/other error, 3 interrupted.
"""
import argparse
import json
import os
import subprocess
import sys
import time

REMOTE = (
    "cd {root}/runs/experiments/{run} 2>/dev/null || {{ echo NODIR; exit 0; }}; "
    "echo UNIT=$(systemctl is-active {unit} 2>&1); "
    "echo MEM=$(cat /sys/fs/cgroup/system.slice/{unit}.service/memory.current 2>/dev/null); "
    "echo PEAK=$(cat /sys/fs/cgroup/system.slice/{unit}.service/memory.peak 2>/dev/null); "
    "echo PROGRESS=$(tr -d '\\n' < work/progress.json 2>/dev/null); "
    "echo PERF=$(tr -d '\\n ' < performance.json 2>/dev/null)"
)


def poll(args):
    cmd = REMOTE.format(root=args.root, run=args.run, unit=args.unit)
    out = subprocess.run(["ssh", "-o", "ConnectTimeout=15", args.host, cmd],
                         capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or "ssh failed")
    fields = {}
    for line in out.stdout.splitlines():
        key, _, value = line.partition("=")
        fields[key] = value
    if "NODIR" in out.stdout:
        fields["NODIR"] = "1"
    return fields


def mib(text):
    return f"{int(text) / 1048576:.0f}M" if text.strip().isdigit() else "-"


def stage_times(perf):
    try:
        return {s["name"]: round(s["wall_seconds"]) for s in json.loads(perf)["stages"]}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--unit", default=None)
    ap.add_argument("--host", default=os.environ.get("KOEAXIS_SSH_HOST", ""))
    ap.add_argument("--root", default="/opt/koeaxis")
    ap.add_argument("--interval", type=int, default=20)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    if not args.host:
        raise SystemExit("--host or KOEAXIS_SSH_HOST is required")
    args.unit = args.unit or "koeaxis-" + args.run.lower().replace("server-linux-", "").replace("-", "")
    start = time.time()
    last = None
    errors = 0
    while True:
        try:
            f = poll(args)
            errors = 0
        except Exception as exc:
            errors += 1
            print(f"[{time.strftime('%H:%M:%S')}] poll error ({errors}): {exc}", flush=True)
            if errors >= 5:
                return 2
            time.sleep(args.interval)
            continue
        try:
            prog = json.loads(f.get("PROGRESS") or "{}")
        except ValueError:
            prog = {}
        unit = f.get("UNIT", "?")
        state = (prog.get("status", "-"), prog.get("done"), prog.get("current"), unit)
        mem = f"mem {mib(f.get('MEM', ''))} peak {mib(f.get('PEAK', ''))}"
        if f.get("NODIR"):
            line = "output directory not created yet"
        else:
            line = (f"{prog.get('done', '-')}/{prog.get('total', '-')} {prog.get('current') or '-'} "
                    f"status={prog.get('status', '-')} unit={unit} {mem} "
                    f"elapsed={int(time.time() - start)}s")
        if state != last or args.once:
            print(f"[{time.strftime('%H:%M:%S')}] {line}", flush=True)
            last = state
        status, finished = prog.get("status"), unit not in ("active", "activating")
        if status in ("completed", "failed") or (finished and not f.get("NODIR") and unit != "?"):
            times = stage_times(f.get("PERF", ""))
            if times:
                print("stage seconds: " + ", ".join(f"{k}={v}" for k, v in times.items()), flush=True)
            print(f"peak memory {mib(f.get('PEAK', ''))}; final status {status or unit}", flush=True)
            return 0 if status == "completed" else 1
        if args.once:
            return 0
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            return 3


if __name__ == "__main__":
    sys.exit(main())
