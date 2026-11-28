"""Official Host entry for stage.correct/run_bound (rules mode, zero legacy imports)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from host.contracts import ModuleError, effect
from modules.official.common.config_helpers import is_under_root, resolve_legacy_root
from modules.official.common.models import TranscriptSegment, WorkPaths
from modules.official.common.storage import load_transcripts
from modules.official.stage_correct.rules import run_rules_correction

REPORT_KIND = "CorrectionReportItem"


class Implementation:
    def __init__(self, settings):
        self.settings = settings

    def invoke(self, operation, arguments, api):
        if operation != "run_bound":
            raise ModuleError("UnknownOperation", operation)
        if arguments["mode"] != "rules":
            raise ModuleError(
                "UnsupportedCoverage",
                "only mode=rules is covered; other modes including llm are refused",
            )
        source = Path(arguments["raw_source"])
        try:
            legacy_root = resolve_legacy_root(api)
            legacy = legacy_root.resolve() if legacy_root is not None else None
            resolved_source = source.resolve()
        except (OSError, ValueError) as exc:
            raise ModuleError("MissingInput", "raw path cannot be resolved") from exc
        if legacy is not None and is_under_root(resolved_source, legacy):
            raise ModuleError(
                "PermissionDenied",
                "refusing a legacy-repository path; baseline B is not an input",
            )
        if not source.is_file():
            raise ModuleError(
                "MissingInput",
                "explicit raw manifest is missing; refusing without reading baseline B",
            )
        locators = [
            arguments[name]["locator"]
            for name in ("raw_backup", "transcript_manifest", "report_manifest")
        ]
        if len(set(locators)) != 3:
            raise ModuleError("UnsupportedCoverage", "raw backup, transcript and report must be distinct")

        backup = api.path(arguments["raw_backup"], "write")
        transcript = api.path(arguments["transcript_manifest"], "write")
        report = api.path(arguments["report_manifest"], "write")

        before = source.read_bytes()
        backup.parent.mkdir(parents=True, exist_ok=True)
        with backup.open("xb") as stream:
            stream.write(before)
        if source.read_bytes() != before:
            raise ModuleError("InputOverwritten", "explicit raw changed while copying the backup")
        try:
            rows = json.loads(before.decode("utf-8-sig"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ModuleError("InvalidRaw", "raw manifest is not utf-8 json") from exc
        if type(rows) is not list:
            raise ModuleError("InvalidRaw", "raw manifest must be a JSON list")

        items = [TranscriptSegment(**row) for row in rows]
        work = WorkPaths.from_workdir(transcript.parent)
        work.raw_transcript_manifest = backup
        work.transcript_manifest = transcript
        work.corrected_manifest = report
        corrected, report_items = run_rules_correction(work, items)

        loaded = load_transcripts(transcript)
        load_ok = (
            [item.segment_id for item in loaded] == [item.segment_id for item in corrected]
            and [item.text for item in loaded] == [item.text for item in corrected]
            and [item.status for item in loaded] == [item.status for item in corrected]
        )
        report_names = {type(item).__name__ for item in report_items}
        if report_items and report_names != {REPORT_KIND}:
            raise ModuleError("UnexpectedReport", "corrected manifest items are not " + REPORT_KIND)

        value = {
            "mode": "rules",
            "report_kind": REPORT_KIND,
            "corrected_count": len(corrected),
            "report_count": len(report_items),
            "changed": sum(1 for item in report_items if item.changed),
            "failed": sum(1 for item in report_items if item.status != "completed"),
            "load_transcripts": load_ok,
            "input_sha256": hashlib.sha256(before).hexdigest(),
            "input_preserved": source.read_bytes() == before,
            "raw_backup_sha256": hashlib.sha256(backup.read_bytes()).hexdigest(),
            "transcript_sha256": hashlib.sha256(transcript.read_bytes()).hexdigest(),
            "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
            "audio_copied": False,
            "audio_references": sorted({row.get("audio_path", "") for row in rows}),
            "chain_passed": False,
        }
        effects = [
            effect(arguments["raw_backup"], "write", "committed", "exact raw backup; source not overwritten"),
            effect(
                arguments["transcript_manifest"],
                "write",
                "committed",
                "rules transcript_segments via official rules correction",
            ),
            effect(
                arguments["report_manifest"],
                "write",
                "committed",
                "CorrectionReportItem list; not TranscriptSegment",
            ),
        ]
        return {"report": value}, effects
