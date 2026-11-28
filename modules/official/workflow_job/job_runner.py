"""Run a fixed-chain job with bounded whole-job retries; never log child output."""
import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from modules.official.workflow_job.retry_policy import _last_report, _nonretryable, next_delay

ROOT = Path(__file__).resolve().parents[3]
LAUNCH = ROOT / "modules/official/workflow_job/launch.py"
OUTPUT = re.compile(r"runs/experiments/[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def _launch(argv):
    return subprocess.run(
        argv,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def run_job(
    config,
    output,
    retries=2,
    delay=1.0,
    launcher=None,
    sleeper=None,
    root=ROOT,
    python=sys.executable,
    launch_path=LAUNCH,
    retry_classifier=None,
):
    """Return a sanitized summary; launcher accepts an argv list and returns CompletedProcess."""
    if not isinstance(output, str) or not OUTPUT.fullmatch(output):
        return {"status": "failed", "reason": "invalid_output", "attempts": 0}
    if (
        type(retries) is not int
        or retries < 0
        or isinstance(delay, bool)
        or not isinstance(delay, (int, float))
        or not math.isfinite(delay)
        or delay < 0
    ):
        return {"status": "failed", "reason": "invalid_retry_options", "attempts": 0}
    launcher = launcher or _launch
    sleeper = sleeper or time.sleep
    previous_cache = None
    previous_run = None
    for index in range(retries + 1):
        target = output if index == 0 else f"{output}-a{index + 1}"
        path = Path(root) / target
        if path.exists() or path.is_symlink():
            return {"status": "failed", "reason": "output_exists", "attempts": index}
        argv = [str(python), str(launch_path), "--config", str(config), "--output", target, "--execute"]
        if previous_cache is not None:
            argv += ["--seed-cloud-cache", str(previous_cache)]
        if previous_run is not None:
            argv += ["--resume-from", str(previous_run)]
        try:
            result = launcher(argv)
        except Exception:
            return {"status": "failed", "reason": "launcher_unavailable", "attempts": index + 1}
        report = _last_report(result)
        if result.returncode == 0 and report.get("status") == "completed":
            return {"status": "completed", "attempts": index + 1}
        is_nonretryable = (
            retry_classifier(result.returncode, report)
            if retry_classifier is not None
            else _nonretryable(result, report)
        )
        if is_nonretryable:
            return {"status": "failed", "reason": "non_retryable", "attempts": index + 1}
        if index == retries:
            return {"status": "failed", "reason": "retry_limit", "attempts": index + 1}
        cache = path / "work" / "cloud-asr-cache"
        previous_cache = cache if cache.is_dir() and not cache.is_symlink() else None
        previous_run = path if (path / "fixed-chain-state.json").is_file() and not path.is_symlink() else None
        sleeper(next_delay(index, delay))
    raise AssertionError("unreachable")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, help="new runs/experiments/<id>")
    parser.add_argument("--retries", type=int, default=2, help="additional attempts; default 2")
    parser.add_argument("--delay", type=float, default=1.0, help="base seconds between retries")
    args = parser.parse_args(argv)
    result = run_job(args.config, args.output, args.retries, args.delay)
    print(json.dumps(result))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
