"""Build a progress snapshot (JSON) of a KoeAxis fixed-chain run for a web UI."""
import argparse
import datetime as dt
import heapq
import json
import math
import os
import statistics
import sys
import time
import wave
from pathlib import Path

STAGES = [
    "prepare",
    "transcribe",
    "correct",
    "align",
    "speaker",
    "split",
    "translate",
    "audio_review",
    "proofread_realign",
    "quality",
    "normalize",
    "export",
]
LABELS = {
    "prepare": "音频准备",
    "transcribe": "云端转写",
    "correct": "文本校正",
    "align": "强制对齐",
    "speaker": "说话人识别",
    "split": "断句",
    "translate": "翻译",
    "audio_review": "音频复核",
    "proofread_realign": "校对重对齐",
    "quality": "质量检查",
    "normalize": "规范化",
    "export": "导出",
}
DEFAULT_SECONDS = {
    "prepare": 76,
    "transcribe": 1,
    "correct": 1,
    "align": 358,
    "speaker": 766,
    "split": 122,
    "translate": 81,
    "audio_review": 243,
    "proofread_realign": 34,
    "quality": 5,
    "normalize": 5,
    "export": 13,
}
STAGE_WEIGHTS = {
    "prepare": 3.0,
    "transcribe": 14.0,
    "correct": 8.0,
    "align": 22.0,
    "speaker": 8.0,
    "split": 10.0,
    "translate": 16.0,
    "audio_review": 14.0,
    "proofread_realign": 1.0,
    "quality": 1.5,
    "normalize": 1.0,
    "export": 1.5,
}
STARTUP_SECONDS = 7


def _read_json_any(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _prior_stage_seconds(stage_name, duration, config=None):
    dur = positive(duration) or 180.0
    cfg = (config or {}).get("config", config or {})
    device = str((cfg if isinstance(cfg, dict) else {}).get("device") or "cpu").lower()
    is_gpu = device.startswith(("cuda", "gpu"))
    # Include realistic model-load / HTTP round-trip fixed overhead plus duration term.
    if stage_name == "align":
        return (12.0 if is_gpu else 36.0) + dur * (0.04 if is_gpu else 0.20)
    if stage_name == "speaker":
        return (8.0 if is_gpu else 22.0) + dur * (0.02 if is_gpu else 0.14)
    if stage_name in ("translate", "audio_review", "split", "correct"):
        return 14.0 + dur * 0.08
    if stage_name == "transcribe":
        return 12.0 + dur * 0.05
    if stage_name == "prepare":
        return 4.0 + dur * 0.02
    return 4.0 + dur * 0.01


def _detect_sub_progress(run, stage_name, work_prog, stage_elapsed):
    """Inspect stage-local progress artifacts and return intra-stage progress metrics."""
    run = Path(run)
    sub = {"done": None, "total": None, "fraction": None, "unit": "", "detail": ""}

    if isinstance(work_prog, dict) and work_prog.get("stage") == stage_name:
        total = work_prog.get("total")
        done = work_prog.get("done")
        if isinstance(total, int) and total > 0 and isinstance(done, int) and done >= 0:
            unit = "句" if stage_name in ("translate", "correct", "split") else "项"
            frac = min(0.96, max(0.0, done / float(total)))
            return {"done": done, "total": total, "fraction": frac, "unit": unit, "detail": f"{done}/{total} {unit}"}

    if stage_name == "align":
        align_prog = _read_json_any(run / "work/alignment/progress.json")
        if isinstance(align_prog, dict):
            steps = align_prog.get("steps") or []
            last_step = str(align_prog.get("last_step") or "")
            init_step = next((s for s in reversed(steps) if isinstance(s, dict) and s.get("step") == "initial-alignment"), None)
            if init_step and isinstance(init_step.get("total"), int) and init_step["total"] > 0:
                d = int(init_step.get("done") or 0)
                t = int(init_step["total"])
                frac = min(0.94, 0.22 + 0.70 * min(1.0, d / float(t)))
                return {"done": d, "total": t, "fraction": frac, "unit": "段", "detail": f"初始对齐 {d}/{t} 段"}
            if last_step in ("aligned", "postprocess"):
                return {"done": None, "total": None, "fraction": 0.94, "unit": "", "detail": "对齐后处理"}
            if steps:
                return {"done": None, "total": None, "fraction": 0.22, "unit": "", "detail": "模型加载完成"}
        if stage_elapsed > 3:
            sub["detail"] = "正在加载对齐模型"
        return sub

    stage_dir_map = {"correct": "stages/correct-a", "split": "stages/split-a", "translate": "stages/translate-a"}
    if stage_name in stage_dir_map:
        sp = _read_json_any(run / stage_dir_map[stage_name] / "progress.json")
        if isinstance(sp, dict):
            completed = sp.get("completed")
            total = sp.get("total")
            if sp.get("total_known") and isinstance(total, int) and total > 0 and isinstance(completed, int) and completed >= 0:
                frac = min(0.96, max(0.0, completed / float(total)))
                return {"done": completed, "total": total, "fraction": frac, "unit": "批", "detail": f"已完成 {completed}/{total} 批"}
            if sp.get("status") == "running":
                sub["detail"] = "大模型处理中"
        return sub

    if stage_name == "audio_review":
        for base in (run / "stages/audio-openai/experiments/mimo-proofread", run / "work/experiments/mimo-proofread"):
            s1 = _read_json_any(base / "mimo_stage1_text_suspect_report.json")
            s2 = _read_json_any(base / "mimo_stage2_nearby_audio_report.json")
            if isinstance(s2, list) and len(s2) > 0:
                suspects = sum(1 for r in s1 if isinstance(r, dict) and r.get("needs_audio_review")) if isinstance(s1, list) else len(s2)
                total = max(len(s2), suspects or len(s2))
                done = len(s2)
                frac = min(0.95, 0.32 + 0.63 * (done / float(max(1, total))))
                return {"done": done, "total": total, "fraction": frac, "unit": "条", "detail": f"音频复核 {done}/{total} 条"}
            if isinstance(s1, list) and len(s1) > 0:
                suspects = sum(1 for r in s1 if isinstance(r, dict) and r.get("needs_audio_review"))
                return {"done": None, "total": None, "fraction": 0.30, "unit": "", "detail": f"初筛完成 · 疑似 {suspects} 条"}
        return sub

    if stage_name == "speaker" and (run / "work/speaker_scores.npz").is_file():
        return {"done": 1, "total": 1, "fraction": 0.96, "unit": "", "detail": "声纹缓存已就绪"}

    return sub


def build_task_progress_snapshot(run_dir, *, started_at, now=None, run_state=None, duration=None, config=None):
    """Build progress snapshot driven by real pipeline + intra-stage task progress."""
    run = Path(run_dir)
    now = time.time() if now is None else float(now)
    root_prog = read_json(run / "progress.json")
    work_prog = read_json(run / "work/progress.json")
    fc_state = read_json(run / "fixed-chain-state.json")

    resumed_set = set()
    fc_done = 0
    attempts = fc_state.get("attempts") if isinstance(fc_state.get("attempts"), list) else []
    latest_attempt = next((a for a in reversed(attempts) if isinstance(a, dict)), None)
    if latest_attempt and isinstance(latest_attempt.get("stages"), dict):
        for sname in STAGES:
            info = latest_attempt["stages"].get("stage." + sname)
            if isinstance(info, dict) and info.get("status") == "completed":
                fc_done += 1
                if info.get("resumed"):
                    resumed_set.add(sname)
            else:
                break

    perf = read_json(run / "performance.json")
    for row in perf.get("stages") or []:
        if isinstance(row, dict) and row.get("wall_seconds") == 0.0:
            sname = str(row.get("name") or "").removeprefix("stage.")
            if sname in STAGE_WEIGHTS:
                resumed_set.add(sname)

    total = len(STAGES)
    if root_prog.get("stage") == "fixed-chain":
        prog_source = root_prog
    elif work_prog.get("stage") in (None, "", "fixed-chain") and work_prog.get("total") in (None, total):
        prog_source = work_prog
    else:
        prog_source = {"done": fc_done, "total": total, "status": "running", "updated_at": None}

    done = max(0, min(int(prog_source.get("done", fc_done)), total), fc_done)
    status = prog_source.get("status", "pending")
    if run_state in ("failed", "cancelled", "completed"):
        status = run_state
    finished = status == "completed" or (done >= total and status not in ("failed", "cancelled"))
    if not finished and done >= total:
        done = total - 1
    if finished:
        done = total
        if prog_source.get("updated_at"):
            now = min(now, parse_time(prog_source["updated_at"]))

    elapsed = max(0.0, now - float(started_at))
    found_dur, found_dev = media_info(run, config)
    dur = positive(duration) or found_dur
    device = found_dev or "cpu"

    if prog_source.get("updated_at") and done > 0:
        stage_start = parse_time(prog_source["updated_at"])
    elif not done:
        stage_start = float(started_at) + min(STARTUP_SECONDS, elapsed)
    else:
        stage_start = float(started_at)
    stage_elapsed = max(0.0, now - stage_start)

    stages = []
    for i, name in enumerate(STAGES):
        state = (
            "done"
            if i < done
            else (
                "running"
                if i == done and not finished and status not in ("failed", "cancelled")
                else "failed"
                if i == done and status in ("failed", "cancelled")
                else "pending"
            )
        )
        stages.append(
            {
                "name": name,
                "label": LABELS[name],
                "state": state,
                "resumed": name in resumed_set,
                "expected_s": round(_prior_stage_seconds(name, dur, config), 1),
            }
        )

    total_weight = sum(STAGE_WEIGHTS.values())
    done_weight = sum(STAGE_WEIGHTS[s] for s in STAGES[:done])
    active_stages = [s for s in STAGES if s not in resumed_set]
    active_weight = max(1.0, sum(STAGE_WEIGHTS[s] for s in active_stages))
    exec_done_weight = sum(STAGE_WEIGHTS[s] for s in STAGES[:done] if s not in resumed_set)

    current = None
    if finished:
        overall_percent = 100.0
        remaining = 0.0
    else:
        idx = done
        name = STAGES[idx]
        cur_weight = STAGE_WEIGHTS[name]
        sub = _detect_sub_progress(run, name, work_prog, stage_elapsed)
        prior_stage_s = _prior_stage_seconds(name, dur, config)
        if sub["fraction"] is not None:
            f_cur = float(sub["fraction"])
            stage_percent = round(min(98.0, max(1.0, f_cur * 100.0)), 1)
        else:
            tau = max(15.0, prior_stage_s * 0.75)
            f_cur = 0.88 * (1.0 - math.exp(-stage_elapsed / tau))
            stage_percent = round(min(88.0, max(0.0, f_cur * 100.0)), 1)

        if name not in resumed_set:
            exec_done_weight += cur_weight * f_cur
        p_exec = min(0.99, max(0.0, exec_done_weight / active_weight))

        # Cold-start Bayesian damping (only significant in the first few percent before observed pace settles).
        prior_total_active = sum(_prior_stage_seconds(s, dur, config) for s in active_stages)
        alpha = 0.04
        est_total_active = (elapsed + alpha * prior_total_active) / (p_exec + alpha)
        remaining = max(1.0, est_total_active * (1.0 - p_exec))

        if sub["done"] is not None and sub["total"] and sub["done"] > 0 and stage_elapsed >= 1.5 and sub["total"] > sub["done"]:
            pace_rem = stage_elapsed * (sub["total"] - sub["done"]) / float(sub["done"])
            stage_remaining = max(1.0, min(remaining, pace_rem))
        else:
            stage_remaining = max(2.0, est_total_active * (cur_weight / active_weight) * max(0.04, 1.0 - f_cur))
        stage_remaining = min(remaining, stage_remaining)

        overall_percent = round(min(99.5, 100.0 * (done_weight + cur_weight * f_cur) / total_weight), 1)
        current = {
            "name": name,
            "label": LABELS[name],
            "index": idx + 1,
            "total": total,
            "percent": stage_percent,
            "elapsed_s": round(stage_elapsed),
            "expected_s": round(stage_elapsed + stage_remaining),
            "remaining_s": None if status in ("failed", "cancelled") else round(stage_remaining),
            "overrun": False,
            "sub_progress": sub if (sub["done"] is not None or sub["detail"]) else None,
        }

    is_terminal_fail = status in ("failed", "cancelled")
    return {
        "schema": 2,
        "run_status": "completed" if finished else status,
        "stages": stages,
        "stage_done": done,
        "stage_total": total,
        "current": current,
        "overall": {
            "percent": overall_percent,
            "elapsed_s": round(elapsed),
            "remaining_s": None if is_terminal_fail else (0 if finished else round(remaining)),
            "eta_unix_s": None if (finished or is_terminal_fail) else round(now + remaining),
        },
        "estimate": {
            "duration_s": dur,
            "device": device,
            "progress_mode": "work_progress",
            "basis": "按当前任务实时进度与阶段权重测算",
            "resumed_stages": len(resumed_set),
        },
        "updated_at": prog_source.get("updated_at"),
        "now_unix_s": round(now),
    }


def parse_time(text):
    return dt.datetime.fromisoformat(text).timestamp()


def baseline_from_performance(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = dict(DEFAULT_SECONDS)
    for row in data.get("stages", []):
        name = row.get("name", "").removeprefix("stage.")
        if name in out and "wall_seconds" in row:
            out[name] = max(1.0, float(row["wall_seconds"]))
    return out


def read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def positive(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and n > 0 else None
    except (TypeError, ValueError):
        return None


def media_info(run, config=None):
    run = Path(run)
    source = read_json(run / "work/media-source.json")
    config = config or {}
    config = config.get("config", config)
    config = config if isinstance(config, dict) else {}
    device = str(source.get("device") or config.get("device") or "").lower()
    device = "cpu" if device == "cpu" else "gpu" if device.startswith(("cuda", "gpu")) else None
    duration = positive(source.get("duration_s"))
    if duration is None:
        try:
            with wave.open(str(run / "work/audio.wav"), "rb") as audio:
                duration = positive(audio.getnframes() / audio.getframerate())
        except (OSError, EOFError, ValueError, wave.Error, ZeroDivisionError):
            pass
    if duration is None:
        duration = positive(read_json(run / "work/cloud-asr-usage.json").get("audio_seconds"))
    return duration, device


def historical_baseline(run, started, duration=None, device=None, config=None):
    """Inspect at most 200 recent sibling runs; exclude current/future completions."""
    run = Path(run)
    found_duration, found_device = media_info(run, config)
    duration, device = duration or found_duration, device or found_device
    samples = {s: [] for s in STAGES}
    count = 0
    try:
        with os.scandir(run.parent) as entries:
            candidates = heapq.nlargest(
                200,
                (e for e in entries if e.is_dir(follow_symlinks=False)),
                key=lambda e: e.stat(follow_symlinks=False).st_mtime_ns,
            )
    except OSError:
        candidates = []
    for entry in candidates:
        try:
            other = Path(entry.path)
            if not entry.is_dir(follow_symlinks=False) or other.resolve() == run.resolve():
                continue
            prog = read_json(other / "work/progress.json")
            if prog.get("status") != "completed" or not prog.get("updated_at"):
                continue
            if parse_time(prog["updated_at"]) >= started:
                continue
            cfg = read_json(other / "job-config.json") or read_json(other / "launch-options.json")
            if other.name.startswith("WEBUI-"):
                cfg = read_json(run.parent.parent.parent / "webui/jobs" / (other.name[6:] + ".config.json")) or cfg
            seconds, kind = media_info(other, cfg)
            if not device or kind != device or not seconds:
                continue
            perf = read_json(other / "performance.json")
            rows = perf.get("stages", [])
            if not isinstance(rows, list):
                continue
            used = False
            for row in rows:
                if not isinstance(row, dict):
                    continue
                name = str(row.get("name", "")).removeprefix("stage.")
                value = positive(row.get("wall_seconds"))
                if name in samples and name != "transcribe" and value:
                    samples[name].append(value / seconds)
                    used = True
            count += int(used)
        except (OSError, ValueError, TypeError, OverflowError):
            continue
    scale = duration / 1560 if duration else 1.0
    expected = {s: max(1.0, DEFAULT_SECONDS[s] * scale) for s in STAGES}
    if duration:
        for name, values in samples.items():
            if values:
                expected[name] = max(1.0, statistics.median(values) * duration)
    usage = read_json(run / "work/cloud-asr-usage.json")
    cache = "unknown"
    if usage.get("status") == "completed" and usage.get("backend") != "local":
        requests = usage.get("requests")
        hits = usage.get("cache_hits")
        if isinstance(requests, int) and isinstance(hits, int):
            cache = "cold_or_mixed" if requests > 0 else "warm" if hits > 0 else "unknown"
    return expected, {
        "duration_s": duration,
        "device": device,
        "history_runs": count,
        "fallback_stages": [s for s in STAGES if s != "transcribe" and not samples[s]],
        "basis": (
            "same-device median per media second; missing stages use CPU reference"
            if count
            else "26-minute CPU reference scaled by duration (low confidence)"
        ),
        "asr_cache": cache,
    }


def build_snapshot(progress, expected, started_at, now, run_state=None, estimate=None):
    """progress: parsed progress.json (or None); run_state: optional 'failed' override."""
    total = len(STAGES)
    progress = progress or {}
    done = max(0, min(int(progress.get("done", 0)), total))
    status = progress.get("status", "pending")
    if run_state in ("failed", "cancelled", "completed"):
        status = run_state
    finished = status == "completed" or (done >= total and status not in ("failed", "cancelled"))
    if not finished and done == total:
        done = total - 1
    if finished:
        done = total
        if progress.get("updated_at"):
            now = min(now, parse_time(progress["updated_at"]))
    stage_start = (
        parse_time(progress["updated_at"])
        if progress.get("updated_at") and done
        else started_at + STARTUP_SECONDS
    )
    elapsed = max(0.0, now - started_at)

    done_expected = sum(expected[s] for s in STAGES[:done])
    speed = 1.0
    if estimate is None and done and done_expected > 0:
        speed = min(2.0, max(0.5, (stage_start - started_at - STARTUP_SECONDS) / done_expected))

    stages = []
    for i, name in enumerate(STAGES):
        state = (
            "done"
            if i < done
            else (
                "running"
                if i == done and not finished and status not in ("failed", "cancelled")
                else "failed"
                if i == done and status in ("failed", "cancelled")
                else "pending"
            )
        )
        stages.append(
            {
                "name": name,
                "label": LABELS[name],
                "state": state,
                "expected_s": round(expected[name] * (speed if state != "done" else 1.0), 1),
            }
        )

    current = None
    remaining = 0.0
    if finished:
        overall_percent = 100.0
    else:
        idx = done
        name = STAGES[idx]
        exp = expected[name] * speed
        stage_elapsed = max(0.0, now - stage_start)
        overrun = stage_elapsed >= exp
        stage_percent = 99.0 if overrun else round(100.0 * stage_elapsed / exp, 1)
        stage_remaining = max(exp * 0.05, exp - stage_elapsed) if not overrun else 0.0
        current = {
            "name": name,
            "label": LABELS[name],
            "index": idx + 1,
            "total": total,
            "percent": stage_percent,
            "elapsed_s": round(stage_elapsed),
            "expected_s": round(exp),
            "remaining_s": round(stage_remaining),
            "overrun": overrun,
        }
        later = sum(expected[s] for s in STAGES[idx + 1 :]) * speed
        remaining = stage_remaining + later
        total_expected = sum(expected[s] for s in STAGES[:idx]) + sum(expected[s] for s in STAGES[idx:])
        done_part = done_expected + expected[name] * min(0.99, stage_elapsed / exp)
        overall_percent = round(100.0 * done_part / total_expected, 1)
    uncertain = bool(estimate is not None and (not estimate.get("duration_s") or done < 2))
    if estimate is not None and estimate.get("device") != "cpu":
        uncertain = uncertain or any(s in estimate.get("fallback_stages", []) for s in STAGES[done:])
    uncertain = uncertain or bool(current and current["overrun"])
    if current and (uncertain or status in ("failed", "cancelled")):
        current["remaining_s"] = None

    return {
        "schema": 1,
        "run_status": "completed" if finished else status,
        "stages": stages,
        "stage_done": done,
        "stage_total": total,
        "current": current,
        "overall": {
            "percent": overall_percent,
            "elapsed_s": round(elapsed),
            "remaining_s": None if status in ("failed", "cancelled") or (uncertain and not finished) else round(remaining),
            "eta_unix_s": None if finished or status in ("failed", "cancelled") or uncertain else round(now + remaining),
        },
        "estimate": {
            **(estimate or {"basis": "baseline stage durations scaled by observed speed"}),
            "speed_factor": round(speed, 2),
            "stage_percent_is_time_based": True,
        },
        "updated_at": progress.get("updated_at"),
        "now_unix_s": round(now),
    }


def compute_run_snapshot(run_dir, started_at=None, state=None, baseline=None, now=None):
    run = Path(run_dir)
    try:
        progress = json.loads((run / "work" / "progress.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        progress = None
    if started_at:
        started = parse_time(started_at)
    else:
        marker = run / "launch-options.json"
        started = marker.stat().st_mtime if marker.exists() else time.time()
    config = read_json(run / "job-config.json") or read_json(run / "launch-options.json")
    expected, estimate = historical_baseline(run, started, config=config)
    if baseline:
        expected = baseline_from_performance(baseline)
        estimate["basis"] = "explicit performance baseline (unscaled)"
    return build_snapshot(progress, expected, started, time.time() if now is None else now, state, estimate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--started-at", default=None)
    ap.add_argument("--state", choices=["failed", "cancelled", "completed"], default=None)
    args = ap.parse_args()
    snap = compute_run_snapshot(args.run_dir, args.started_at, args.state, args.baseline)
    sys.stdout.write(json.dumps(snap, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
