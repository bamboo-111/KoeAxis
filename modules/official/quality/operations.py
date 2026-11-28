"""Official Host entry for quality/run (deterministic quality gate, zero legacy imports)."""
from __future__ import annotations

from modules.official.common.config_helpers import ensure_work_inside_project
from modules.official.common.models import WorkPaths
from modules.official.quality.final_quality import run_quality_gate

from host.contracts import ModuleError


class Implementation:
    def __init__(self, settings):
        self.role = settings.get("role", "quality")
        self.settings = settings

    def invoke(self, operation, arguments, api):
        if operation != "run":
            raise ModuleError("UnknownOperation", operation)
        work = ensure_work_inside_project(arguments["work"])
        paths = WorkPaths.from_workdir(work)
        code, report = run_quality_gate(paths, include_export=False, require_srt=False)
        result_path = paths.final_quality_report
        if not result_path.is_file() or result_path.stat().st_size == 0:
            raise RuntimeError("quality produced no business artifact")
        return {
            "report": {
                "stage": "quality",
                "returncode": code,
                "artifact": str(result_path),
                "business": report,
            }
        }, []
