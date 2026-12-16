"""Program memory rule application with native cross-cue email boundary protection."""
from __future__ import annotations

import difflib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from modules.official.common.program_rules import ProgramRules, memory_owner

from modules.official.common.asr_data import ASRData
from modules.official.common.models import WorkPaths
from modules.official.common.storage import (
    program_memory_report_path,
    read_json,
    write_json_atomic,
)

LOGGER = logging.getLogger(__name__)

FIELDS = ("source", "translation")
_ADDRESS = re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+\s*@\s*[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_LEADING_EMAIL_RE = re.compile(r"^\s*[A-Za-z0-9._+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_MASK = {i: 0xF0000 + i for i in range(128)}
_UNMASK = {value: key for key, value in _MASK.items()}


@dataclass(frozen=True)
class MemoryRule:
    rule_id: str
    field: str
    pattern: re.Pattern[str]
    replace: str
    when_source: re.Pattern[str] | None = None


@dataclass(frozen=True)
class MemoryFlag:
    flag_id: str
    message: str
    source: re.Pattern[str] | None = None
    translation: re.Pattern[str] | None = None
    translation_not: re.Pattern[str] | None = None

    def matches(self, source: str, translation: str) -> bool:
        if self.source is None and self.translation is None and self.translation_not is None:
            return False
        if self.source is not None and not self.source.search(source):
            return False
        if self.translation is not None and not self.translation.search(translation):
            return False
        if self.translation_not is not None and self.translation_not.search(translation):
            return False
        return True


@dataclass(frozen=True)
class ProgramMemory:
    rules: tuple[MemoryRule, ...] = ()
    flags: tuple[MemoryFlag, ...] = ()
    protect_cross_cue_addresses: bool = False


@dataclass
class CueResult:
    source: str
    translation: str
    hits: list[dict[str, str]] = field(default_factory=list)
    flags: list[dict[str, str]] = field(default_factory=list)


def _compile(value: Any, where: str) -> re.Pattern[str] | None:
    if value in (None, ""):
        return None
    try:
        return re.compile(str(value))
    except re.error as exc:
        raise ValueError(f"invalid regex in {where}: {exc}") from exc


def parse_program_memory(data: dict[str, Any]) -> ProgramMemory:
    rules = []
    for index, raw in enumerate(data.get("rules") or []):
        rule_id = str(raw.get("id") or f"rule-{index + 1}")
        field_name = str(raw.get("field") or "")
        if field_name not in FIELDS:
            raise ValueError(f"rule {rule_id}: field must be one of {FIELDS}")
        pattern = _compile(raw.get("pattern"), f"rule {rule_id}")
        if pattern is None:
            raise ValueError(f"rule {rule_id}: pattern is required")
        rules.append(
            MemoryRule(
                rule_id=rule_id,
                field=field_name,
                pattern=pattern,
                replace=str(raw.get("replace", "")),
                when_source=_compile(raw.get("when_source"), f"rule {rule_id}"),
            )
        )
    flags = []
    for index, raw in enumerate(data.get("flags") or []):
        flag_id = str(raw.get("id") or f"flag-{index + 1}")
        flags.append(
            MemoryFlag(
                flag_id=flag_id,
                message=str(raw.get("message") or flag_id),
                source=_compile(raw.get("source"), f"flag {flag_id}"),
                translation=_compile(raw.get("translation"), f"flag {flag_id}"),
                translation_not=_compile(raw.get("translation_not"), f"flag {flag_id}"),
            )
        )
    return ProgramMemory(
        rules=tuple(rules),
        flags=tuple(flags),
        protect_cross_cue_addresses=bool(data.get("protect_cross_cue_addresses", False)),
    )


def load_program_memory(path: str | Path, *, program: ProgramRules | None = None) -> ProgramMemory:
    """Load an explicit file for inspection, or scope it to a production task's preset."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"program memory file must contain a JSON object: {path}")
    if program is not None:
        owner = memory_owner(data)
        if owner and owner != program.name:
            return ProgramMemory()
        if owner:
            data["rules"] = [rule for rule in data.get("rules") or []
                             if not str(rule.get("id", "")).startswith(program.prompt_only_rules)]
    return parse_program_memory(data)


def apply_to_cue(source: str, translation: str, memory: ProgramMemory) -> CueResult:
    result = CueResult(source=source, translation=translation)
    for wanted in FIELDS:
        for rule in memory.rules:
            if rule.field != wanted:
                continue
            if rule.when_source is not None and not rule.when_source.search(result.source):
                continue
            before = getattr(result, wanted)
            after = rule.pattern.sub(rule.replace, before)
            if after != before:
                setattr(result, wanted, after)
                result.hits.append({"rule": rule.rule_id, "field": wanted, "before": before, "after": after})
    for flag in memory.flags:
        if flag.matches(result.source, result.translation):
            result.flags.append({"flag": flag.flag_id, "message": flag.message})
    return result


def _apply_core(manifest: dict[str, Any], memory: ProgramMemory) -> dict[str, Any]:
    changes: dict[str, dict[str, Any]] = {}
    flagged: list[dict[str, Any]] = []
    items = [(str(key), item) for key, item in manifest.items() if isinstance(item, dict)]
    for key, item in items:
        result = apply_to_cue(
            str(item.get("original_subtitle") or ""),
            str(item.get("translated_subtitle") or ""),
            memory,
        )
        if result.hits:
            item["original_subtitle"] = result.source
            item["translated_subtitle"] = result.translation
            changes[key] = {"id": key, "hits": result.hits}
        if result.flags:
            flagged.append({"id": key, "source": result.source, "translation": result.translation, "flags": result.flags})
    for (left_key, left), (right_key, right) in zip(items, items[1:], strict=False):
        _apply_across_boundary(left_key, left, right_key, right, memory, changes)
    return build_report(list(changes.values()), flagged)


def apply_to_manifest(manifest: dict[str, Any], memory: ProgramMemory) -> dict[str, Any]:
    """Fix normalized manifest cues in place, natively applying cross-cue address protection when enabled."""
    if not memory.protect_cross_cue_addresses:
        return _apply_core(manifest, memory)

    items = [(str(k), v) for k, v in manifest.items() if isinstance(v, dict)]
    fields = ("original_subtitle", "translated_subtitle")
    if any(
        any(0xF0000 <= ord(c) < 0xF0080 for c in str(item.get(field) or ""))
        for _, item in items
        for field in fields
    ):
        raise ValueError("reserved program-memory mask characters in input")
    protected: dict[tuple[str, str], set[int]] = {}
    for (lk, left), (rk, right) in zip(items, items[1:]):
        for field_name in fields:
            a, b = str(left.get(field_name) or ""), str(right.get(field_name) or "")
            for match in _ADDRESS.finditer(a + b):
                if match.start() < len(a) < match.end():
                    protected.setdefault((lk, field_name), set()).update(range(match.start(), len(a)))
                    protected.setdefault((rk, field_name), set()).update(range(0, match.end() - len(a)))
    for key, item in items:
        for field_name in fields:
            indexes = protected.get((key, field_name), set())
            if indexes:
                value = str(item.get(field_name) or "")
                item[field_name] = "".join(
                    chr(_MASK[ord(c)]) if i in indexes and ord(c) < 128 else c
                    for i, c in enumerate(value)
                )

    def unmask(value: Any) -> Any:
        if isinstance(value, str):
            return value.translate(_UNMASK)
        if isinstance(value, list):
            return [unmask(v) for v in value]
        if isinstance(value, dict):
            return {k: unmask(v) for k, v in value.items()}
        return value

    try:
        report = _apply_core(manifest, memory)
    finally:
        for _, item in items:
            for field_name in fields:
                if field_name in item and isinstance(item[field_name], str):
                    item[field_name] = unmask(item[field_name])
    report = unmask(report)
    report["protected_cross_cue_addresses"] = [
        {"id": key, "field": field_name} for key, field_name in sorted(protected)
    ]
    return report


def _apply_across_boundary(
    left_key: str,
    left: dict[str, Any],
    right_key: str,
    right: dict[str, Any],
    memory: ProgramMemory,
    changes: dict[str, dict[str, Any]],
) -> None:
    fields = {"source": "original_subtitle", "translation": "translated_subtitle"}
    old = {name: (str(left.get(attr) or ""), str(right.get(attr) or "")) for name, attr in fields.items()}
    result = apply_to_cue(old["source"][0] + old["source"][1], old["translation"][0] + old["translation"][1], memory)
    if not result.hits:
        return
    rules = "+".join(dict.fromkeys(hit["rule"] for hit in result.hits))
    for name, attr in fields.items():
        before_left, before_right = old[name]
        joined_after = getattr(result, name)
        cut = _map_boundary(before_left + before_right, joined_after, len(before_left))
        after_left, after_right = joined_after[:cut], joined_after[cut:]
        if (before_left.strip() and not after_left.strip()) or (before_right.strip() and not after_right.strip()):
            continue
        if _LEADING_EMAIL_RE.match(before_right) and after_right.lstrip().startswith("@"):
            continue
        for key, item, before, after, partner in (
            (left_key, left, before_left, after_left, right_key),
            (right_key, right, before_right, after_right, left_key),
        ):
            if after == before:
                continue
            item[attr] = after
            changes.setdefault(key, {"id": key, "hits": []})["hits"].append(
                {"rule": rules, "field": name, "before": before, "after": after, "across_cue": partner}
            )


def _map_boundary(old: str, new: str, boundary: int) -> int:
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal" and i1 <= boundary <= i2:
            return j1 + (boundary - i1)
        if i1 <= boundary < i2 or (i1 == i2 == boundary):
            return j2 if i1 < boundary else j1
    return len(new)


def build_report(changes: list[dict[str, Any]], flagged: list[dict[str, Any]]) -> dict[str, Any]:
    rule_counts: dict[str, int] = {}
    for change in changes:
        for hit in change["hits"]:
            rule_counts[hit["rule"]] = rule_counts.get(hit["rule"], 0) + 1
    return {
        "changed_cue_count": len(changes),
        "flagged_cue_count": len(flagged),
        "rule_hit_counts": rule_counts,
        "changes": changes,
        "flagged": flagged,
    }


def apply_to_work_paths(work_paths: WorkPaths, memory_file: Path, *, program: ProgramRules | None = None) -> dict[str, Any]:
    memory = load_program_memory(memory_file, program=program)
    path = work_paths.normalized_manifest
    manifest = read_json(path, default=None) if path.exists() else None
    report: dict[str, Any] = {"memory_file": str(memory_file), "manifest": None, **build_report([], [])}
    if program is not None:
        report.update(content_context=program.name, active_rule_count=len(memory.rules))
    if isinstance(manifest, dict) and manifest:
        report.update(apply_to_manifest(manifest, memory))
        report["manifest"] = str(path)
        if report["changed_cue_count"]:
            write_json_atomic(path, manifest)
            work_paths.normalized_srt.write_text(ASRData.from_json(manifest).to_srt(), encoding="utf-8")
            for stale in (work_paths.subtitles_srt, work_paths.subtitles_vtt):
                stale.unlink(missing_ok=True)
    report_file = program_memory_report_path(work_paths)
    previous = read_json(report_file, default={}) if report_file.exists() else {}
    report["source_reverts"] = _merge_source_reverts(previous, report, manifest if isinstance(manifest, dict) else {})
    write_json_atomic(report_file, report)
    return report


def _merge_source_reverts(
    previous: dict[str, Any],
    report: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, dict[str, str]]:
    reverts: dict[str, dict[str, str]] = {}
    for key, value in (previous.get("source_reverts") or {}).items():
        item = manifest.get(str(key))
        if isinstance(value, dict) and isinstance(item, dict) and item.get("original_subtitle") == value.get("after"):
            reverts[str(key)] = {"before": str(value["before"]), "after": str(value["after"])}
    for change in report.get("changes", []):
        source_hits = [hit for hit in change.get("hits", []) if hit.get("field") == "source"]
        if source_hits:
            key = str(change["id"])
            before = reverts.get(key, {}).get("before", source_hits[0]["before"])
            reverts[key] = {"before": before, "after": source_hits[-1]["after"]}
    return reverts
