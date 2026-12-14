"""Official `stage.speaker` entrypoint for isolated/in-process voiceprint scoring."""
from __future__ import annotations

from pathlib import Path

from host.contracts import ModuleError, ref, returned
from modules.official.common.models import WorkPaths
from modules.official.common.stage_runtime import (
    existing_path,
    has_declared_call,
    isolated_work,
    should_isolate_cpu_stage,
    validate_work_in_output,
)
from modules.official.stage_speaker import voiceprint

VERSION = "0.1.0-real-chain-runner"
ROOT = Path(__file__).resolve().parents[3]


def run_speaker(config: dict, legacy_root: str | Path | None = None) -> dict:
    """Execute voiceprint scoring inside `config['work']` without legacy repo imports."""
    work = Path(config["work"]).resolve()
    with isolated_work(work, legacy_root=legacy_root):
        paths = WorkPaths.from_workdir(work)
        audio = existing_path(paths.audio_path, "prepared audio")
        enrollment = existing_path(config["enrollment"], "speaker enrollment")
        weights = existing_path(config["weights"], "speaker weights")
        guest_spans = voiceprint.detect_guest_corner_spans(paths.segments_manifest.parent)
        track = voiceprint.ensure_speaker_track(
            audio,
            paths.segments_manifest.parent,
            enrollment,
            speakers=None,
            weights=weights,
            device=config.get("device", "cpu"),
            guest_spans=guest_spans or None,
        )
        artifact = paths.segments_manifest.parent / "speaker_scores.npz"
        existing_path(artifact, "speaker score cache")
        return {"status": "completed", "members": list(track.members), "artifact": str(artifact)}


class Implementation:
    """Host module entrypoint for official `stage.speaker`."""

    def __init__(self, settings: dict):
        self.settings = settings
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation: str, arguments: dict, api):
        if operation == "start_bound":
            config, _work = validate_work_in_output(arguments, api, ROOT)
            if not (
                config.get("device", "cpu") in ("cpu", "cuda", "auto")
                and should_isolate_cpu_stage(api)
                and has_declared_call(api, "resource.models/start_media_worker")
            ):
                raise ModuleError("InvalidConfig", "isolated media worker unavailable for speaker prefetch")
            try:
                child = api.call(
                    ref("resource.models", "start_media_worker", self.interface_version),
                    {"role": "speaker", "config": config},
                )
                return {"prefetch": returned(child)}, list(child.get("effects") or [])
            except ModuleError:
                raise
            except Exception as exc:
                raise ModuleError("MediaStageFailed", f"{type(exc).__name__}: {exc}") from exc
        if operation == "collect_bound":
            handle = arguments.get("handle")
            if not isinstance(handle, str) or not handle:
                raise ModuleError("InvalidConfig", "collect_bound requires handle")
            if not has_declared_call(api, "resource.models/collect_media_worker"):
                raise ModuleError("PermissionDenied", "undeclared resource.models/collect_media_worker")
            payload = {"handle": handle}
            if "abort" in arguments:
                payload["abort"] = bool(arguments["abort"])
            try:
                child = api.call(
                    ref("resource.models", "collect_media_worker", self.interface_version),
                    payload,
                )
                return {"report": returned(child)["report"]}, list(child.get("effects") or [])
            except ModuleError:
                raise
            except Exception as exc:
                raise ModuleError("MediaStageFailed", f"{type(exc).__name__}: {exc}") from exc
        if operation != "run_bound":
            raise ModuleError("UnknownOperation", operation)
        config, _work = validate_work_in_output(arguments, api, ROOT)
        try:
            if config.get("device", "cpu") == "cpu" and should_isolate_cpu_stage(api):
                if has_declared_call(api, "resource.models/run_media_worker"):
                    child = api.call(
                        ref("resource.models", "run_media_worker", self.interface_version),
                        {"role": "speaker", "config": config},
                    )
                    return {"report": returned(child)["report"]}, list(child.get("effects") or [])
            return {"report": run_speaker(config)}, []
        except ModuleError:
            raise
        except Exception as exc:
            raise ModuleError("MediaStageFailed", f"{type(exc).__name__}: {exc}") from exc
