"""Official `stage.transcribe` entrypoint with cloud-first routing and local ASR fallback."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from host.contracts import ModuleError, ref, returned
from modules.official.common.models import WorkPaths
from modules.official.common.stage_runtime import (
    existing_path,
    isolated_work,
    parse_stage_options,
    read_nonempty_segments,
    validate_work_in_output,
)
from modules.official.stage_transcribe import transcribe_runner

VERSION = "0.1.0-real-chain-runner"
ROOT = Path(__file__).resolve().parents[3]


def _write_usage_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def run_local_transcribe(config: dict, legacy_root: str | Path | None = None) -> dict:
    """Run local batched ASR transcription inside `config['work']` without legacy imports."""
    work = Path(config["work"]).resolve()
    model = existing_path(config["model"], "ASR model", directory=True)
    model_cache = existing_path(config["model_cache"], "model cache", directory=True)
    options = parse_stage_options(
        config.get("transcribe_options", []),
        transcribe_runner.TRANSCRIBE_ALLOWED_OPTIONS,
    )
    with isolated_work(work, legacy_root=legacy_root):
        paths = WorkPaths.from_workdir(work)
        code = transcribe_runner.run_transcribe_command(work, model, model_cache, options)
        if code != 0:
            raise RuntimeError("transcribe returned nonzero")
        segments = read_nonempty_segments(paths.segments_manifest)
        rows = read_nonempty_segments(paths.transcript_manifest)
        expected = [row["segment_id"] for row in segments]
        if [row["segment_id"] for row in rows] != expected or any(
            row.get("status") != "completed" for row in rows
        ):
            raise RuntimeError("ASR output incomplete or reordered")
        raw = paths.raw_transcript_manifest
        if raw.exists():
            raise RuntimeError("raw transcript already exists")
        with raw.open("xb") as target, paths.transcript_manifest.open("rb") as source:
            shutil.copyfileobj(source, target)
        return {"status": "completed", "count": len(rows), "artifact": str(raw)}


class Implementation:
    """Host module entrypoint for official `stage.transcribe`."""

    def __init__(self, settings: dict):
        self.settings = settings
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation: str, arguments: dict, api):
        if operation != "run_bound":
            raise ModuleError("UnknownOperation", operation)
        config, work = validate_work_in_output(arguments, api, ROOT)
        cloud_cfg = config.get("cloud_asr")
        try:
            if isinstance(cloud_cfg, dict) and cloud_cfg.get("backend") == "local":
                return {"report": run_local_transcribe(config)}, []
            child = api.call(
                ref("provider.asr.cloud", "transcribe_bound", self.interface_version),
                {"work": str(work), "cloud_asr": {} if cloud_cfg is None else cloud_cfg},
            )
            if child.get("outcome") == "raised":
                raise ModuleError("MediaStageFailed", "CloudError: " + child["raised"]["message"])
            cloud_report = dict(returned(child)["report"])
            effects = list(child.get("effects") or [])
            if cloud_report.get("status") == "fallback_requested":
                reason = cloud_report.pop("fallback_reason", "cloud_failed")
                cloud_report.pop("status", None)
                cloud_report.pop("error_code", None)
                report_path = work / "cloud-asr-usage.json"
                try:
                    local_report = run_local_transcribe(config)
                except Exception:
                    if not report_path.exists():
                        _write_usage_json(
                            report_path,
                            {
                                "status": "failed",
                                "error_code": reason,
                                "requests": cloud_report.get("requests", 0),
                                "http_requests": cloud_report.get("http_requests", 0),
                                "failed_block_index": cloud_report.get("failed_block_index"),
                            },
                        )
                    raise
                cloud_report.update(
                    {
                        "backend": "local",
                        "fallback": {"from": "cloud", "reason": reason},
                        "status": local_report["status"],
                        "count": local_report["count"],
                        "artifact": local_report["artifact"],
                    }
                )
                _write_usage_json(report_path, cloud_report)
                return {"report": {**cloud_report, "usage_artifact": str(report_path)}}, effects
            return {"report": cloud_report}, effects
        except ModuleError:
            raise
        except Exception as exc:
            raise ModuleError("MediaStageFailed", f"{type(exc).__name__}: {exc}") from exc
