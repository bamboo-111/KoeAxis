"""Official `stage.prepare` entrypoint and source video geometry probe."""
from __future__ import annotations

import json
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path

from host.contracts import ModuleError, ref, returned
from modules.official.common.models import WorkPaths
from modules.official.common.stage_runtime import (
    existing_path,
    has_declared_call,
    isolated_work,
    parse_stage_options,
    read_nonempty_segments,
    should_isolate_cpu_stage,
    validate_work_in_output,
)
from modules.official.stage_prepare import prepare_runner

VERSION = "0.1.0-real-chain-runner"
ROOT = Path(__file__).resolve().parents[3]


def source_metadata(media: str | Path, device: str) -> dict:
    """Probe once before prepare; retain original video geometry across audio stages."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,sample_aspect_ratio:stream_disposition=attached_pic:stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "json",
            str(media),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    data = json.loads(result.stdout)
    try:
        duration = float(data.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        duration = 0
    duration = duration if math.isfinite(duration) and duration > 0 else None
    video = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") != "video" or stream.get("disposition", {}).get("attached_pic"):
            continue
        width, height = int(stream["width"]), int(stream["height"])
        if width <= 0 or height <= 0:
            raise ValueError("invalid source video dimensions")
        sar = stream.get("sample_aspect_ratio") or "1:1"
        ratio = Fraction(sar.replace(":", "/")) if sar not in ("N/A", "0:1", "") else Fraction(1)
        if ratio <= 0:
            raise ValueError("invalid source sample aspect ratio")
        display_width = max(1, round(width * ratio))
        rotation = float(stream.get("tags", {}).get("rotate", 0))
        for side in stream.get("side_data_list", []):
            if "rotation" in side:
                rotation = float(side["rotation"])
        if not math.isfinite(rotation) or abs(rotation / 90 - round(rotation / 90)) > 0.01:
            raise ValueError("unsupported source video rotation")
        rotated = int(round(rotation / 90)) % 2
        video = {
            "width": height if rotated else display_width,
            "height": display_width if rotated else height,
            "coded_width": width,
            "coded_height": height,
            "sample_aspect_ratio": sar,
            "rotation": rotation,
        }
        break
    if video is None:
        sidecar = Path(media).resolve().with_name("video-meta.json")
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                w = meta.get("width") if isinstance(meta, dict) else None
                h = meta.get("height") if isinstance(meta, dict) else None
                if type(w) is int and type(h) is int and 0 < w <= 65536 and 0 < h <= 65536:
                    video = {"width": w, "height": h, "coded_width": w, "coded_height": h, "sample_aspect_ratio": "1:1", "rotation": 0.0}
            except (OSError, ValueError):
                pass
    return {
        "schema": 1,
        "media_path": str(Path(media).resolve()),
        "duration_s": duration,
        "device": device,
        "video": video,
    }


def run_prepare(config: dict, legacy_root: str | Path | None = None) -> dict:
    """Execute official audio preparation inside `config['work']` without legacy imports."""
    work = Path(config["work"]).resolve()
    media = existing_path(config["media"], "media")
    options = parse_stage_options(config.get("prepare_options", []), prepare_runner.PREPARE_ALLOWED_OPTIONS)
    with isolated_work(work, legacy_root=legacy_root):
        paths = WorkPaths.from_workdir(work)
        metadata = source_metadata(media, config.get("device", "cpu"))
        temporary = work / "media-source.json.tmp"
        temporary.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, work / "media-source.json")
        code = prepare_runner.run_prepare_command(work, media, options)
        if code != 0:
            raise RuntimeError("prepare returned nonzero")
        rows = read_nonempty_segments(paths.segments_manifest)
        existing_path(paths.audio_path, "prepared audio")
        return {
            "status": "completed",
            "count": len(rows),
            "artifact": str(paths.segments_manifest),
            "audio": str(paths.audio_path),
        }


class Implementation:
    """Host module entrypoint for official `stage.prepare`."""

    def __init__(self, settings: dict):
        self.settings = settings
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation: str, arguments: dict, api):
        if operation != "run_bound":
            raise ModuleError("UnknownOperation", operation)
        config, _work = validate_work_in_output(arguments, api, ROOT)
        try:
            if config.get("device", "cpu") == "cpu" and should_isolate_cpu_stage(api):
                if has_declared_call(api, "resource.models/run_media_worker"):
                    child = api.call(
                        ref("resource.models", "run_media_worker", self.interface_version),
                        {"role": "prepare", "config": config},
                    )
                    return {"report": returned(child)["report"]}, list(child.get("effects") or [])
            return {"report": run_prepare(config)}, []
        except ModuleError:
            raise
        except Exception as exc:
            raise ModuleError("MediaStageFailed", f"{type(exc).__name__}: {exc}") from exc
