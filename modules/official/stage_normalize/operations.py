"""Official Host entry for stage.normalize/run (deterministic timing & program memory, zero legacy imports)."""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from host.contracts import ModuleError
from modules.official.common.asr_data import ASRData, ASRDataSeg, load_normalize_source
from modules.official.common.config_helpers import ensure_work_inside_project
from modules.official.common.models import WorkPaths
from modules.official.common.storage import read_json, write_json_atomic, write_progress
from modules.official.quality.final_quality import require_quality_gate_before_formal_output
from modules.official.stage_normalize.normalize import NormalizeParams, normalize_asr_data
from modules.official.stage_normalize.program_memory import apply_to_work_paths

_BARE_INTERFM_SOURCE_RE = re.compile(
    r"(?<!アット)(?<![@A-Za-z0-9.])(?i:interfm)(?!\.[A-Za-z0-9-])(?=[\s、]*(?:トゲ|とげ|や))"
)
_BARE_INTERFM_ALONE_RE = re.compile(r"^(?i:interfm)$")
_BARE_INTERFM_TRANS_RE = re.compile(r"(?<![@A-Za-z0-9.])(?i:inter\s?fm)(?!\.[A-Za-z0-9-])")


def _normalize_bare_station_casing(paths: WorkPaths) -> int:
    """Normalize bare station callsign 'interfm' -> 'InterFM' without touching email addresses."""
    manifest = read_json(paths.normalized_manifest, default=None)
    if not isinstance(manifest, dict) or not manifest:
        return 0
    changed = 0
    for item in manifest.values():
        if not isinstance(item, dict):
            continue
        source = str(item.get("original_subtitle") or "")
        updated_source = _BARE_INTERFM_ALONE_RE.sub(
            "InterFM",
            _BARE_INTERFM_SOURCE_RE.sub("InterFM", source),
        )
        updated_trans = str(item.get("translated_subtitle") or "")
        if "InterFM" in updated_source:
            updated_trans = _BARE_INTERFM_TRANS_RE.sub("InterFM", updated_trans)
        if updated_source != source or updated_trans != str(item.get("translated_subtitle") or ""):
            item["original_subtitle"] = updated_source
            item["translated_subtitle"] = updated_trans
            changed += 1
    if changed:
        write_json_atomic(paths.normalized_manifest, manifest)
        paths.normalized_srt.write_text(ASRData.from_json(manifest).to_srt(), encoding="utf-8", newline="\n")
    return changed


class Implementation:
    def __init__(self, settings):
        self.role = settings.get("role", "normalize")
        self.settings = settings

    def invoke(self, operation, arguments, api):
        if operation != "run":
            raise ModuleError("UnknownOperation", operation)
        work = ensure_work_inside_project(arguments["work"])
        paths = WorkPaths.from_workdir(work)
        memory_arg = arguments.get("memory") or None

        code = require_quality_gate_before_formal_output(paths)
        if code == 0:
            source_asr_data = load_normalize_source("mimo", paths)
            if source_asr_data is None or not source_asr_data.segments:
                raise RuntimeError("No subtitle source available for normalize stage.")

            params = NormalizeParams(
                extend_ms=350,
                snap_gap_ms=200,
                min_blank_ms=300,
                join_fragments=False,
            )
            layout_events: list[dict[str, Any]] = []
            timing_tokens = [
                ASRDataSeg(
                    str(token["text"]),
                    round(float(token["start_time"]) * 1000),
                    round(float(token["end_time"]) * 1000),
                )
                for item in read_json(paths.aligned_manifest, default=[])
                if isinstance(item, dict) and item.get("status") == "completed"
                for token in item.get("tokens", [])
            ]
            result = normalize_asr_data(
                source_asr_data,
                params,
                timing_tokens=timing_tokens,
                layout_events=layout_events,
            )
            write_json_atomic(
                paths.workdir / "reports" / "normalize_layout.json",
                {
                    "input_cue_count": len(source_asr_data.segments),
                    "output_cue_count": len(result.segments),
                    "strip_display_punctuation": True,
                    "events": layout_events,
                },
            )
            write_json_atomic(paths.normalized_manifest, result.to_json())
            paths.normalized_srt.write_text(result.to_srt(), encoding="utf-8")

            before_pm = paths.workdir / "reports" / "normalized-before-program-memory.json"
            before_pm.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(paths.normalized_manifest, before_pm)
            _normalize_bare_station_casing(paths)
            if memory_arg:
                apply_to_work_paths(paths, Path(memory_arg))

            write_progress(
                paths,
                stage="normalize",
                status="running",
                done=len(result.segments),
                total=len(result.segments),
                summary=f"Normalized {len(result.segments)} subtitle segments",
            )

        result_path = paths.normalized_manifest
        if not result_path.is_file() or result_path.stat().st_size == 0:
            raise RuntimeError("normalize produced no business artifact")
        return {
            "report": {
                "stage": "normalize",
                "returncode": code,
                "artifact": str(result_path),
            }
        }, []
