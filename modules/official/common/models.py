"""Canonical pipeline data models, workdir layout, and alignment/stage state helpers."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping


def _serialize_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return dataclass_to_dict(value)
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _serialize_value(item) for key, item in value.items()}
    return value


def dataclass_to_dict(instance: Any) -> dict[str, Any]:
    """Recursively convert a dataclass instance into JSON-safe primitives."""
    raw = asdict(instance)
    return {key: _serialize_value(value) for key, value in raw.items()}


ALIGN_STATES = ("completed_exact", "completed_coarse", "failed")
MUSIC_REGION_STATE = "SKIPPED_MUSIC_REGION"


def _field_value(item: Any, key: str, default: Any) -> Any:
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def _positive_token(token: Any) -> bool:
    try:
        return float(_field_value(token, "end_time", 0)) > float(_field_value(token, "start_time", 0))
    except (TypeError, ValueError):
        return False


def seconds_to_ms(value: Any) -> int | None:
    try:
        return round(float(value) * 1000)
    except (TypeError, ValueError):
        return None


def int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def derive_alignment_state(item: Any) -> str:
    """Derive canonical alignment state from segment metadata and token timings."""
    explicit = str(_field_value(item, "alignment_state", _field_value(item, "align_state", ""))).strip()
    if explicit in ALIGN_STATES:
        return explicit
    if str(_field_value(item, "status", "completed")) != "completed":
        return "failed"
    if str(_field_value(item, "alignment_unit", "token")) != "token":
        return "completed_coarse"
    tokens = _field_value(item, "tokens", [])
    if not isinstance(tokens, list) or not tokens:
        return "completed_coarse"
    if not any(_positive_token(token) for token in tokens):
        return "completed_coarse"
    return "completed_exact"


def compatibility_status(alignment_state: str) -> str:
    return "failed" if alignment_state == "failed" else "completed"


def overlaps_music_region(item: Any, intervals: list[dict[str, Any]]) -> dict[str, Any] | None:
    start_ms = seconds_to_ms(_field_value(item, "global_start_time", None))
    end_ms = seconds_to_ms(_field_value(item, "global_end_time", None))
    if start_ms is None or end_ms is None:
        return None
    for interval in intervals:
        if start_ms < interval["end_ms"] and end_ms > interval["start_ms"]:
            return interval
    return None


def _read_json_raw(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    return json.loads(raw.decode("utf-8-sig"))


def read_music_region_evidence(
    workdir: Path,
) -> tuple[list[dict[str, Any]], str | None, dict[str, Any], str | None]:
    """Read verified music-region intervals from reports directory if present."""
    reports_dir = workdir / "reports"
    if not reports_dir.is_dir():
        return [], None, {}, None
    errors = []
    for path in sorted(reports_dir.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            payload = _read_json_raw(path, default={})
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            continue
        if not isinstance(payload, dict):
            continue
        raw_intervals = payload.get("intervals")
        if not isinstance(raw_intervals, dict):
            continue
        intervals = []
        for name, value in raw_intervals.items():
            if not isinstance(value, dict):
                continue
            start_ms = int_or_none(value.get("start_ms"))
            end_ms = int_or_none(value.get("end_ms"))
            if start_ms is None or end_ms is None or end_ms <= start_ms:
                continue
            intervals.append({"name": str(name), "start_ms": start_ms, "end_ms": end_ms})
        if intervals:
            summary = {
                "alignment": payload.get("alignment", {}),
                "subtitle_cues": payload.get("subtitle_cues", {}),
                "postrepair_on_main_dialogue_failures": payload.get(
                    "postrepair_on_main_dialogue_failures", {}
                ),
            }
            return intervals, str(path), summary, None
    return [], None, {}, "; ".join(errors) if errors else None


@dataclass(slots=True)
class WorkPaths:
    workdir: Path
    audio_path: Path
    segments_dir: Path
    segments_manifest: Path
    transcript_manifest: Path
    transcript_events_path: Path
    transcript_checkpoint_path: Path
    raw_transcript_manifest: Path
    corrected_manifest: Path
    aligned_manifest: Path
    aligned_events_path: Path
    aligned_checkpoint_path: Path
    split_manifest: Path
    split_srt: Path
    translated_manifest: Path
    translated_srt: Path
    mimo_proofread_dir: Path
    mimo_proofread_manifest: Path
    mimo_proofread_report: Path
    mimo_proofread_srt: Path
    text_proofread_dir: Path
    text_proofread_manifest: Path
    text_proofread_report: Path
    text_proofread_srt: Path
    normalized_manifest: Path
    normalized_srt: Path
    transcript_text: Path
    subtitles_srt: Path
    subtitles_vtt: Path
    transcribe_profile_path: Path
    progress_path: Path
    logs_dir: Path
    project_metadata: Path
    content_quality_report: Path
    final_quality_report: Path

    @classmethod
    def from_workdir(cls, workdir: Path) -> "WorkPaths":
        workdir = Path(workdir).resolve()
        if workdir.parent.name == "workspaces":
            return cls(
                workdir=workdir,
                audio_path=workdir / "audio" / "source.wav",
                segments_dir=workdir / "audio" / "segments",
                segments_manifest=workdir / "manifests" / "segments.json",
                transcript_manifest=workdir / "manifests" / "transcript_segments.json",
                transcript_events_path=workdir / "manifests" / "transcript_events.jsonl",
                transcript_checkpoint_path=workdir / "manifests" / "transcript_checkpoint.json",
                raw_transcript_manifest=workdir / "manifests" / "transcript_segments.raw.json",
                corrected_manifest=workdir / "manifests" / "corrected_segments.json",
                aligned_manifest=workdir / "manifests" / "aligned_segments.json",
                aligned_events_path=workdir / "manifests" / "aligned_events.jsonl",
                aligned_checkpoint_path=workdir / "manifests" / "aligned_checkpoint.json",
                split_manifest=workdir / "manifests" / "split_segments.json",
                split_srt=workdir / "drafts" / "subtitles.split.srt",
                translated_manifest=workdir / "manifests" / "translated_segments.json",
                translated_srt=workdir / "drafts" / "subtitles.translated.srt",
                mimo_proofread_dir=workdir / "experiments" / "mimo-proofread",
                mimo_proofread_manifest=workdir / "experiments" / "mimo-proofread" / "mimo_proofread_segments.json",
                mimo_proofread_report=workdir / "experiments" / "mimo-proofread" / "mimo_proofread_report.json",
                mimo_proofread_srt=workdir / "experiments" / "mimo-proofread" / "subtitles.mimo-proofread.srt",
                text_proofread_dir=workdir / "experiments" / "text-proofread",
                text_proofread_manifest=workdir / "experiments" / "text-proofread" / "text_proofread_segments.json",
                text_proofread_report=workdir / "experiments" / "text-proofread" / "text_proofread_report.json",
                text_proofread_srt=workdir / "experiments" / "text-proofread" / "subtitles.text-proofread.srt",
                normalized_manifest=workdir / "manifests" / "normalized_segments.json",
                normalized_srt=workdir / "drafts" / "subtitles.normalized.srt",
                transcript_text=workdir / "drafts" / "transcript.txt",
                subtitles_srt=workdir / "export-cache" / "subtitles.srt",
                subtitles_vtt=workdir / "export-cache" / "subtitles.vtt",
                transcribe_profile_path=workdir / "transcribe.profile.json",
                progress_path=workdir / "progress.json",
                logs_dir=workdir / "logs",
                project_metadata=workdir / "project.json",
                content_quality_report=workdir / "reports" / "content_quality.json",
                final_quality_report=workdir / "reports" / "final_quality.json",
            )
        return cls(
            workdir=workdir,
            audio_path=workdir / "audio.wav",
            segments_dir=workdir / "segments",
            segments_manifest=workdir / "segments.json",
            transcript_manifest=workdir / "transcript_segments.json",
            transcript_events_path=workdir / "transcript_events.jsonl",
            transcript_checkpoint_path=workdir / "transcript_checkpoint.json",
            raw_transcript_manifest=workdir / "transcript_segments.raw.json",
            corrected_manifest=workdir / "corrected_segments.json",
            aligned_manifest=workdir / "aligned_segments.json",
            aligned_events_path=workdir / "aligned_events.jsonl",
            aligned_checkpoint_path=workdir / "aligned_checkpoint.json",
            split_manifest=workdir / "split_segments.json",
            split_srt=workdir / "subtitles.split.srt",
            translated_manifest=workdir / "translated_segments.json",
            translated_srt=workdir / "subtitles.translated.srt",
            mimo_proofread_dir=workdir / "experiments" / "mimo-proofread",
            mimo_proofread_manifest=workdir / "experiments" / "mimo-proofread" / "mimo_proofread_segments.json",
            mimo_proofread_report=workdir / "experiments" / "mimo-proofread" / "mimo_proofread_report.json",
            mimo_proofread_srt=workdir / "experiments" / "mimo-proofread" / "subtitles.mimo-proofread.srt",
            text_proofread_dir=workdir / "experiments" / "text-proofread",
            text_proofread_manifest=workdir / "experiments" / "text-proofread" / "text_proofread_segments.json",
            text_proofread_report=workdir / "experiments" / "text-proofread" / "text_proofread_report.json",
            text_proofread_srt=workdir / "experiments" / "text-proofread" / "subtitles.text-proofread.srt",
            normalized_manifest=workdir / "normalized_segments.json",
            normalized_srt=workdir / "subtitles.normalized.srt",
            transcript_text=workdir / "transcript.txt",
            subtitles_srt=workdir / "subtitles.srt",
            subtitles_vtt=workdir / "subtitles.vtt",
            transcribe_profile_path=workdir / "transcribe.profile.json",
            progress_path=workdir / "progress.json",
            logs_dir=workdir / "logs",
            project_metadata=workdir / "project.json",
            content_quality_report=workdir / "content_quality.json",
            final_quality_report=workdir / "final_quality.json",
        )


@dataclass(slots=True)
class SpeechRegion:
    start_time: float
    end_time: float


@dataclass(slots=True)
class SilenceRegion:
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    @property
    def midpoint(self) -> float:
        return self.start_time + (self.duration / 2.0)


@dataclass(slots=True)
class AudioSegment:
    segment_id: str
    audio_path: str
    source_audio_path: str
    global_start_time: float
    global_end_time: float
    duration: float
    logical_start_time: float | None = None
    logical_end_time: float | None = None
    status: str = "pending"
    error: str | None = None


@dataclass(slots=True)
class TranscriptSegment:
    segment_id: str
    audio_path: str
    global_start_time: float
    global_end_time: float
    text: str
    language: str | None = None
    raw_model_output: dict[str, Any] | list[Any] | str | None = None
    status: str = "completed"
    error: str | None = None


@dataclass(slots=True)
class AlignedToken:
    text: str
    start_time: float
    end_time: float


@dataclass(slots=True)
class AlignedSegment:
    segment_id: str
    audio_path: str
    global_start_time: float
    global_end_time: float
    text: str
    language: str | None = None
    tokens: list[AlignedToken] = field(default_factory=list)
    raw_model_output: dict[str, Any] | list[Any] | str | None = None
    status: str = "completed"
    error: str | None = None
    alignment_backend: str = "qwen"
    alignment_unit: str = "token"
    alignment_coverage: float | None = None
    alignment_unknown_count: int = 0
    alignment_failure_reason: str = ""
    alignment_state: str = ""
    recovery: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.alignment_state = derive_alignment_state(self)
        self.status = compatibility_status(self.alignment_state)


@dataclass(slots=True)
class CorrectionReportItem:
    segment_id: str
    original_text: str
    corrected_text: str
    changed: bool
    reason: str = ""
    status: str = "completed"
    error: str | None = None


STAGE_ORDER: tuple[str, ...] = (
    "prepare",
    "transcribe",
    "correct",
    "align",
    "split",
    "translate",
    "mimo-proofread",
    "proofread-realign",
    "text-proofread",
    "quality-gate",
    "normalize",
    "export",
)


class StageStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class StageResult:
    stage: str
    status: StageStatus
    return_code: int = 0
    summary: str = ""
    done: int | None = None
    total: int | None = None
    current: str = ""


@dataclass(frozen=True, slots=True)
class StageDefinition:
    name: str
    input_attrs: tuple[str, ...] = ()
    any_input_groups: tuple[tuple[str, ...], ...] = ()
    output_attrs: tuple[str, ...] = ()
    force_delete_attrs: tuple[str, ...] = ()
    downstream_stages: tuple[str, ...] = ()
    optional: bool = False


STAGE_DEFINITIONS: dict[str, StageDefinition] = {
    "prepare": StageDefinition(
        name="prepare",
        output_attrs=("audio_path", "segments_manifest"),
        force_delete_attrs=("audio_path", "segments_manifest"),
        downstream_stages=("transcribe", "correct", "align", "split", "translate", "mimo-proofread", "proofread-realign", "text-proofread", "quality-gate", "normalize", "export"),
    ),
    "transcribe": StageDefinition(
        name="transcribe",
        input_attrs=("segments_manifest",),
        output_attrs=("transcript_manifest", "transcript_text"),
        force_delete_attrs=("transcript_manifest", "raw_transcript_manifest", "corrected_manifest", "transcript_text"),
        downstream_stages=("correct", "align", "split", "translate", "mimo-proofread", "proofread-realign", "text-proofread", "quality-gate", "normalize", "export"),
    ),
    "correct": StageDefinition(
        name="correct",
        input_attrs=("transcript_manifest",),
        output_attrs=("corrected_manifest",),
        force_delete_attrs=("corrected_manifest",),
        downstream_stages=("align", "split", "translate", "mimo-proofread", "proofread-realign", "text-proofread", "quality-gate", "normalize", "export"),
        optional=True,
    ),
    "align": StageDefinition(
        name="align",
        input_attrs=("transcript_manifest",),
        output_attrs=("aligned_manifest",),
        force_delete_attrs=("aligned_manifest",),
        downstream_stages=("split", "translate", "mimo-proofread", "proofread-realign", "text-proofread", "quality-gate", "normalize", "export"),
    ),
    "split": StageDefinition(
        name="split",
        input_attrs=("aligned_manifest",),
        output_attrs=("split_manifest", "split_srt"),
        force_delete_attrs=("split_manifest", "split_srt"),
        downstream_stages=("translate", "mimo-proofread", "proofread-realign", "text-proofread", "quality-gate", "normalize", "export"),
    ),
    "translate": StageDefinition(
        name="translate",
        input_attrs=("split_manifest",),
        output_attrs=("translated_manifest", "translated_srt"),
        force_delete_attrs=("translated_manifest", "translated_srt"),
        downstream_stages=("mimo-proofread", "proofread-realign", "text-proofread", "quality-gate", "normalize", "export"),
    ),
    "mimo-proofread": StageDefinition(
        name="mimo-proofread",
        input_attrs=("translated_manifest", "segments_manifest"),
        output_attrs=("mimo_proofread_manifest", "mimo_proofread_report", "mimo_proofread_srt"),
        force_delete_attrs=("mimo_proofread_manifest", "mimo_proofread_report", "mimo_proofread_srt"),
        downstream_stages=("proofread-realign", "text-proofread", "quality-gate", "normalize", "export"),
        optional=True,
    ),
    "proofread-realign": StageDefinition(
        name="proofread-realign",
        input_attrs=("mimo_proofread_manifest",),
        output_attrs=("mimo_proofread_manifest",),
        downstream_stages=("text-proofread", "quality-gate", "normalize", "export"),
        optional=True,
    ),
    "text-proofread": StageDefinition(
        name="text-proofread",
        input_attrs=("segments_manifest",),
        any_input_groups=(("mimo_proofread_manifest", "translated_manifest"),),
        output_attrs=("text_proofread_manifest", "text_proofread_report", "text_proofread_srt"),
        force_delete_attrs=("text_proofread_manifest", "text_proofread_report", "text_proofread_srt"),
        downstream_stages=("quality-gate", "normalize", "export"),
        optional=True,
    ),
    "quality-gate": StageDefinition(
        name="quality-gate",
        any_input_groups=(("transcript_manifest", "split_manifest", "translated_manifest", "mimo_proofread_manifest", "text_proofread_manifest"),),
        output_attrs=("final_quality_report",),
        force_delete_attrs=("final_quality_report",),
        downstream_stages=("normalize", "export"),
        optional=True,
    ),
    "normalize": StageDefinition(
        name="normalize",
        any_input_groups=(("text_proofread_manifest", "mimo_proofread_manifest", "translated_manifest", "split_manifest", "transcript_manifest"),),
        output_attrs=("normalized_manifest", "normalized_srt"),
        force_delete_attrs=("normalized_manifest", "normalized_srt"),
        downstream_stages=("export",),
    ),
    "export": StageDefinition(
        name="export",
        any_input_groups=(("normalized_manifest", "text_proofread_manifest", "mimo_proofread_manifest", "translated_manifest", "split_manifest", "aligned_manifest", "transcript_manifest"),),
        output_attrs=("subtitles_srt", "subtitles_vtt"),
        force_delete_attrs=("subtitles_srt", "subtitles_vtt"),
    ),
}


def get_stage_definition(stage: str) -> StageDefinition:
    try:
        return STAGE_DEFINITIONS[stage]
    except KeyError as exc:
        raise ValueError(f"Unknown stage: {stage}") from exc


def downstream_stages(stage: str) -> tuple[str, ...]:
    return get_stage_definition(stage).downstream_stages


def stage_names_for_run(
    *,
    with_correct: bool = False,
    with_align: bool = False,
    with_split: bool = False,
    with_translate: bool = False,
    with_mimo_proofread: bool = False,
    with_text_proofread: bool = False,
    with_normalize: bool = False,
) -> tuple[str, ...]:
    stages = ["prepare", "transcribe"]
    if with_correct:
        stages.append("correct")
    if with_align:
        stages.append("align")
    if with_split:
        stages.append("split")
    if with_translate:
        stages.append("translate")
    if with_mimo_proofread:
        stages.append("mimo-proofread")
        stages.append("proofread-realign")
    if with_text_proofread:
        stages.append("text-proofread")
    stages.append("quality-gate")
    if with_normalize:
        stages.append("normalize")
    stages.append("export")
    return tuple(stages)


class ArtifactState:
    """Inspect completeness and staleness of stage artifacts in WorkPaths."""

    def __init__(self, work_paths: WorkPaths) -> None:
        self.work_paths = work_paths

    def is_complete(self, stage: str) -> bool:
        method = getattr(self, f"_is_{stage.replace('-', '_')}_complete", None)
        if method is not None:
            return bool(method())
        definition = get_stage_definition(stage)
        return bool(definition.output_attrs) and all(self._path(attr).exists() for attr in definition.output_attrs)

    def missing_inputs(self, stage: str) -> list[str]:
        definition = get_stage_definition(stage)
        missing = [attr for attr in definition.input_attrs if not self._path(attr).exists()]
        for group in definition.any_input_groups:
            if not any(self._path(attr).exists() for attr in group):
                missing.append("|".join(group))
        return missing

    def downstream_outputs(self, stage: str) -> list[Path]:
        paths: list[Path] = []
        for downstream in get_stage_definition(stage).downstream_stages:
            definition = get_stage_definition(downstream)
            paths.extend(self._path(attr) for attr in definition.force_delete_attrs)
        return paths

    def downstream_existing_outputs(self, stage: str) -> list[Path]:
        return [path for path in self.downstream_outputs(stage) if path.exists()]

    def is_outdated(self, stage: str) -> bool:
        definition = get_stage_definition(stage)
        inputs = [self._path(attr) for attr in definition.input_attrs]
        for group in definition.any_input_groups:
            inputs.extend(self._path(attr) for attr in group if self._path(attr).exists())
        outputs = [self._path(attr) for attr in definition.output_attrs if self._path(attr).exists()]
        if stage in {"quality-gate", "normalize", "export"} and outputs and _review_draft_is_dirty(self.work_paths):
            return True
        if not inputs or not outputs:
            return False
        existing_inputs = [path for path in inputs if path.exists()]
        if not existing_inputs:
            return False
        oldest_output = min(path.stat().st_mtime for path in outputs)
        newest_input = max(path.stat().st_mtime for path in existing_inputs)
        return newest_input > oldest_output

    def force_delete_paths(self, stage: str) -> list[Path]:
        definition = get_stage_definition(stage)
        return [self._path(attr) for attr in definition.force_delete_attrs]

    def delete_stage_outputs(self, stage: str) -> None:
        for path in self.force_delete_paths(stage):
            path.unlink(missing_ok=True)

    def delete_downstream_outputs(self, stage: str) -> None:
        for path in self.downstream_existing_outputs(stage):
            path.unlink(missing_ok=True)

    def _path(self, attr: str) -> Path:
        return getattr(self.work_paths, attr)

    def _is_prepare_complete(self) -> bool:
        return self.work_paths.audio_path.exists() and _json_list_count(self.work_paths.segments_manifest) > 0

    def _is_transcribe_complete(self) -> bool:
        segments = _read_list(self.work_paths.segments_manifest)
        transcripts = _read_list(self.work_paths.transcript_manifest)
        if not segments or not transcripts:
            return False
        completed = {
            str(item.get("segment_id"))
            for item in transcripts
            if item.get("status", "completed") == "completed" and str(item.get("text", "")).strip()
        }
        return all(str(item.get("segment_id")) in completed for item in segments)

    def _is_correct_complete(self) -> bool:
        transcripts = _read_list(self.work_paths.transcript_manifest)
        report = _read_list(self.work_paths.corrected_manifest)
        eligible = [
            item for item in transcripts
            if item.get("status", "completed") == "completed" and str(item.get("text", "")).strip()
        ]
        completed = [item for item in report if item.get("status", "completed") == "completed"]
        return bool(eligible) and len(completed) >= len(eligible)

    def _is_align_complete(self) -> bool:
        transcripts = _read_list(self.work_paths.transcript_manifest)
        aligned = _read_list(self.work_paths.aligned_manifest)
        eligible = [
            str(item.get("segment_id"))
            for item in transcripts
            if item.get("status", "completed") == "completed" and str(item.get("text", "")).strip()
        ]
        completed = {
            str(item.get("segment_id"))
            for item in aligned
            if derive_alignment_state(item) in {"completed_exact", "completed_coarse"}
        }
        return bool(eligible) and all(segment_id in completed for segment_id in eligible)

    def _is_split_complete(self) -> bool:
        return _json_dict_count(self.work_paths.split_manifest) > 0

    def _is_translate_complete(self) -> bool:
        payload = _read_json_raw(self.work_paths.translated_manifest, default={})
        if not isinstance(payload, dict) or not payload:
            return False
        split_payload = _read_json_raw(self.work_paths.split_manifest, default={})
        if isinstance(split_payload, dict) and split_payload:
            expected_keys = {str(key) for key in split_payload.keys()}
            if not expected_keys.issubset({str(key) for key in payload.keys()}):
                return False
            valid_items = [payload.get(key) for key in expected_keys]
        else:
            valid_items = [item for item in payload.values() if isinstance(item, dict)]
        if not valid_items or not all(isinstance(item, dict) for item in valid_items):
            return False
        return all(str(item.get("translated_subtitle", "")).strip() for item in valid_items)

    def _is_normalize_complete(self) -> bool:
        return _quality_gate_allows_formal_outputs(self.work_paths) and _json_dict_count(self.work_paths.normalized_manifest) > 0

    def _is_mimo_proofread_complete(self) -> bool:
        if not self.work_paths.mimo_proofread_manifest.exists() or not self.work_paths.mimo_proofread_report.exists():
            return False
        report = _read_json_raw(self.work_paths.mimo_proofread_report, default=None)
        if isinstance(report, list):
            return bool(report) and all(item.get("status") == "completed" for item in report if isinstance(item, dict))
        if not isinstance(report, dict):
            return False
        if report.get("mode") == "two-stage-nearby":
            if int(report.get("stage1_failed", 0) or 0) > 0:
                return False
            if int(report.get("stage2_failed", 0) or 0) > 0:
                return False
            candidate_count = int(report.get("audio_review_candidate_count", report.get("stage1_suspect_count", 0)) or 0)
            completed = int(report.get("stage2_completed", 0) or 0)
            return completed >= candidate_count
        return True

    def _is_text_proofread_complete(self) -> bool:
        if not self.work_paths.text_proofread_manifest.exists():
            return False
        report = _read_json_raw(self.work_paths.text_proofread_report, default=None)
        return isinstance(report, dict) and str(report.get("status", "")).upper() in {"PASS", "WARN"}

    def _is_export_complete(self) -> bool:
        return _quality_gate_allows_formal_outputs(self.work_paths) and (
            self.work_paths.subtitles_srt.exists() or self.work_paths.subtitles_vtt.exists()
        )

    def _is_quality_gate_complete(self) -> bool:
        if not self.work_paths.final_quality_report.exists():
            return False
        report = _read_json_raw(self.work_paths.final_quality_report, default={})
        return isinstance(report, dict) and str(report.get("status", "")).upper() != "FAIL"


def stage_statuses(work_paths: WorkPaths) -> dict[str, dict[str, Any]]:
    state = ArtifactState(work_paths)
    return {
        stage: {
            "complete": state.is_complete(stage),
            "missing_inputs": state.missing_inputs(stage),
            "outdated": state.is_outdated(stage),
        }
        for stage in STAGE_DEFINITIONS
    }


def _read_list(path: Path) -> list[dict[str, Any]]:
    payload = _read_json_raw(path, default=[])
    return payload if isinstance(payload, list) else []


def _json_list_count(path: Path) -> int:
    return len(_read_list(path))


def _json_dict_count(path: Path) -> int:
    payload = _read_json_raw(path, default={})
    return len(payload) if isinstance(payload, dict) else 0


def _quality_gate_allows_formal_outputs(work_paths: WorkPaths) -> bool:
    if not work_paths.final_quality_report.exists():
        return True
    report = _read_json_raw(work_paths.final_quality_report, default={})
    if not isinstance(report, dict):
        return False
    return str(report.get("status", "")).upper() != "FAIL"


def _review_draft_is_dirty(work_paths: WorkPaths) -> bool:
    path = work_paths.workdir / "drafts" / "web-review.json"
    try:
        payload = _read_json_raw(path, default={})
    except (OSError, UnicodeError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("schema_version") == 1 and bool(payload.get("dirty"))
