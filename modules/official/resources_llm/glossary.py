"""Glossary loading (CSV and XLSX), prompt formatting, and path resolution."""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import unicodedata
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from xml.sax.saxutils import escape

LOGGER = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
DEFAULT_GLOSSARY_CSV = HERE / "default_glossary.csv"

NS_MAIN = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SHEET_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

SOURCE_HEADER_KEYWORDS = (
    "日文",
    "通用日语",
    "广播用",
    "劇中成员名（日文）",
    "剧中成员名（日文）",
)
TARGET_HEADER_KEYWORDS = ("中文",)
NOTE_HEADER_KEYWORDS = ("注释", "备注", "角色")
MAX_LOOKAHEAD_COLUMNS = 6
MAX_PROMPT_ENTRIES = 300


@dataclass(frozen=True)
class GlossaryEntry:
    group: str
    source: str
    target: str
    note: str = ""


@dataclass(frozen=True)
class NormalizedGlossaryResult:
    output_path: Path
    entry_count: int


_INVALID_GLOSSARY_TARGETS = frozenset({
    "n/a",
    "na",
    "none",
    "tbd",
    "(未定)",
    "（未定）",
    "未定",
    "中文",
    "日文原文",
})
DEFAULT_DYNAMIC_GLOSSARY_GROUPS = frozenset({"日文"})


def is_valid_glossary_entry(entry: GlossaryEntry) -> bool:
    """Reject placeholder rows, section headers, pure digits, and single-ASCII targets."""
    source = unicodedata.normalize("NFKC", entry.source).strip()
    target = unicodedata.normalize("NFKC", entry.target).strip()
    if not source or not target:
        return False
    if source.isdigit():
        return False
    if target.casefold() in _INVALID_GLOSSARY_TARGETS:
        return False
    if len(target) == 1 and target.isascii():
        return False
    return True


def filter_entries_for_text(
    entries: list[GlossaryEntry],
    text: str,
    *,
    dynamic_groups: frozenset[str] = DEFAULT_DYNAMIC_GLOSSARY_GROUPS,
) -> list[GlossaryEntry]:
    """Keep core glossary groups always and retain rare dynamic groups only when present in `text`."""
    haystack = unicodedata.normalize("NFKC", str(text or "")).casefold()
    filtered: list[GlossaryEntry] = []
    for entry in entries:
        if entry.group not in dynamic_groups:
            filtered.append(entry)
            continue
        needle = unicodedata.normalize("NFKC", entry.source).strip().casefold()
        if needle and needle in haystack:
            filtered.append(entry)
    return filtered


def format_glossary_prompt(entries: list[GlossaryEntry]) -> str:
    """Render validated glossary entries into prompt terminology text."""
    if not entries:
        return ""
    lines = [
        "Use the following translation glossary when applicable.",
        "Prefer these terms for names, titles, fixed phrases, and role labels.",
        "If an entry contains notes, use them as contextual guidance.",
    ]
    current_group = None
    for entry in entries[:MAX_PROMPT_ENTRIES]:
        if entry.group != current_group:
            current_group = entry.group
            lines.append(f"\n[{current_group}]")
        line = f"- {entry.source} => {entry.target}"
        if entry.note:
            line += f"; 说明：{entry.note}"
        lines.append(line)

    if len(entries) > MAX_PROMPT_ENTRIES:
        lines.append(f"\nOnly the first {MAX_PROMPT_ENTRIES} glossary entries are shown.")

    return "\n".join(lines).strip()


def filter_glossary_prompt_for_text(
    prompt_text: str,
    text: str,
    *,
    dynamic_groups: frozenset[str] = DEFAULT_DYNAMIC_GLOSSARY_GROUPS,
) -> str:
    """Prune unreferenced entries in rare dynamic groups from a pre-rendered glossary prompt."""
    raw = str(prompt_text or "").strip()
    if not raw or not text:
        return raw
    haystack = unicodedata.normalize("NFKC", str(text or "")).casefold()
    lines = raw.splitlines()
    out: list[str] = []
    current_group: str | None = None
    group_header: str | None = None
    group_lines: list[str] = []

    def _flush_group() -> None:
        nonlocal group_header, group_lines
        if group_header is not None and group_lines:
            out.append("")
            out.append(group_header)
            out.extend(group_lines)
        group_header = None
        group_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            _flush_group()
            current_group = stripped[1:-1]
            group_header = stripped
            continue
        if group_header is None:
            if stripped or (out and out[-1]):
                out.append(line)
            continue
        if not stripped:
            continue
        if current_group in dynamic_groups and stripped.startswith("- "):
            source = stripped[2:].split(" => ", 1)[0].strip()
            needle = unicodedata.normalize("NFKC", source).casefold()
            if needle and needle not in haystack:
                continue
        group_lines.append(line)
    _flush_group()
    return "\n".join(out).strip()


def read_csv_glossary(csv_path: str | Path) -> list[GlossaryEntry]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Glossary csv not found: {path}")
    out: list[GlossaryEntry] = []
    seen: set[tuple[str, str, str]] = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            entry = GlossaryEntry(
                group=(row.get("group") or "").strip(),
                source=(row.get("source") or "").strip(),
                target=(row.get("target") or "").strip(),
                note=(row.get("note") or "").strip(),
            )
            key = (entry.group, entry.source, entry.target)
            if is_valid_glossary_entry(entry) and key not in seen:
                seen.add(key)
                out.append(entry)
    return out


def read_glossary(path: str | Path) -> list[GlossaryEntry]:
    target = Path(path)
    if target.suffix.lower() == ".csv":
        return read_csv_glossary(target)
    return read_xlsx_glossary(target)


def resolve_glossary_path(
    override: str | Path | None = None,
    config_entries: dict[str, Any] | None = None,
) -> Path:
    """Resolve an explicit glossary first; only a selected program supplies a built-in CSV."""
    if override is not None:
        value = str(override).strip()
    elif isinstance(config_entries, dict) and "glossary" in config_entries:
        value = str(config_entries["glossary"] or "").strip()
    else:
        value = str(os.environ.get("KOEAXIS_GLOSSARY", "")).strip()
    if value.lower() == "none":
        return Path("/nonexistent-glossary")
    if value:
        return Path(value)
    from modules.official.common.program_rules import program_rules

    selected = (config_entries or {}).get("content_context", "")
    return program_rules(selected).glossary or Path("/nonexistent-glossary")


def write_canonical_glossary_xlsx(
    entries: list[GlossaryEntry],
    output_path: str | Path,
) -> NormalizedGlossaryResult:
    target_path = Path(output_path)
    if target_path.suffix.lower() != ".xlsx":
        raise ValueError(f"Canonical glossary output must be .xlsx: {target_path}")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [["group", "source", "target", "note"]]
    seen: set[tuple[str, str, str, str]] = set()
    for entry in entries:
        normalized = GlossaryEntry(
            group=_clean_cell(entry.group),
            source=_clean_cell(entry.source),
            target=_clean_cell(entry.target),
            note=_clean_cell(entry.note),
        )
        if not normalized.source or not normalized.target:
            continue
        key = (normalized.group, normalized.source, normalized.target, normalized.note)
        if key in seen:
            continue
        seen.add(key)
        rows.append([normalized.group, normalized.source, normalized.target, normalized.note])

    _write_single_sheet_xlsx(target_path, "Glossary", rows)
    return NormalizedGlossaryResult(output_path=target_path, entry_count=len(rows) - 1)


def build_glossary_prompt(glossary_path: str | Path) -> str:
    """Read a CSV or XLSX glossary and render prompt text."""
    return format_glossary_prompt(read_glossary(glossary_path))


def read_xlsx_glossary(xlsx_path: str | Path) -> list[GlossaryEntry]:
    path = Path(xlsx_path)
    if not path.exists():
        raise FileNotFoundError(f"Glossary xlsx not found: {path}")
    if path.suffix.lower() != ".xlsx":
        raise ValueError(f"Glossary file must be .xlsx: {path}")

    rows_by_sheet = _read_xlsx_rows(path)
    entries: list[GlossaryEntry] = []
    seen: set[tuple[str, str, str]] = set()
    for sheet_name, rows in rows_by_sheet:
        if not rows:
            continue
        headers = [_clean_cell(value) for value in rows[0]]
        canonical_columns = _detect_canonical_columns(headers)
        if canonical_columns is not None:
            group_col, source_col, target_col, note_col = canonical_columns
            for row in rows[1:]:
                source = _get_cell(row, source_col)
                target = _get_cell(row, target_col)
                if not source or not target:
                    continue
                group = _get_cell(row, group_col) or sheet_name
                note = _get_cell(row, note_col) if note_col is not None else ""
                key = (group, source, target)
                entry = GlossaryEntry(group=group, source=source, target=target, note=note)
                if not is_valid_glossary_entry(entry) or key in seen:
                    continue
                seen.add(key)
                entries.append(entry)
            continue
        pairs = _detect_column_pairs(headers)
        used_columns = {col for pair in pairs for col in pair}
        for source_col, target_col in pairs:
            note_cols = _detect_note_columns(headers, source_col, target_col)
            group = headers[source_col] or sheet_name
            for row in rows[1:]:
                source = _get_cell(row, source_col)
                target = _get_cell(row, target_col)
                if not source or not target:
                    continue
                note = "；".join(
                    value
                    for value in (_get_cell(row, col) for col in note_cols)
                    if value and value not in {source, target}
                )
                key = (group, source, target)
                entry = GlossaryEntry(
                    group=group,
                    source=source,
                    target=target,
                    note=note,
                )
                if not is_valid_glossary_entry(entry) or key in seen:
                    continue
                seen.add(key)
                entries.append(entry)
        entries.extend(_reading_entries(sheet_name, headers, rows, used_columns, seen))
    return entries


_NAME_WITH_READING = re.compile(r"^(?P<name>[^()（）]+?)\s*[（(]\s*(?P<reading>[ぁ-ゖァ-ヺー・]+)\s*[)）]$")


def _reading_entries(
    sheet_name: str,
    headers: list[str],
    rows: list[list[str]],
    used_columns: set[int],
    seen: set[tuple[str, str, str]],
) -> list[GlossaryEntry]:
    entries: list[GlossaryEntry] = []
    for col, header in enumerate(headers):
        if col in used_columns or "名" not in header or not _is_target_header(header):
            continue
        note_cols = []
        for next_col in range(col + 1, len(headers)):
            if not any(keyword in headers[next_col] for keyword in NOTE_HEADER_KEYWORDS):
                break
            note_cols.append(next_col)
        for row in rows[1:]:
            match = _NAME_WITH_READING.match(_get_cell(row, col))
            if not match:
                continue
            name = match.group("name").strip()
            reading = match.group("reading")
            note = "；".join(value for value in (_get_cell(row, c) for c in note_cols) if value)
            for source in dict.fromkeys((_to_hiragana(reading), _to_katakana(reading))):
                key = (header, source, name)
                if key in seen:
                    continue
                seen.add(key)
                entries.append(GlossaryEntry(group=header, source=source, target=name, note=note))
    return entries


def _to_katakana(text: str) -> str:
    return "".join(chr(ord(char) + 0x60) if "ぁ" <= char <= "ゖ" else char for char in text)


def _to_hiragana(text: str) -> str:
    return "".join(chr(ord(char) - 0x60) if "ァ" <= char <= "ヶ" else char for char in text)


def write_normalized_glossary_xlsx(
    input_path: str | Path,
    output_path: str | Path | None = None,
) -> NormalizedGlossaryResult:
    source_path = Path(input_path)
    entries = read_xlsx_glossary(source_path)
    if not entries:
        raise ValueError(f"No usable glossary entries found: {source_path}")

    target_path = Path(output_path) if output_path is not None else _default_normalized_xlsx_path(source_path)
    if target_path.resolve() == source_path.resolve():
        raise ValueError("Normalized glossary output must not overwrite the source xlsx.")
    if target_path.suffix.lower() != ".xlsx":
        raise ValueError(f"Normalized glossary output must be .xlsx: {target_path}")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [["group", "source", "target", "note"]]
    rows.extend(
        [
            _clean_cell(entry.group),
            _clean_cell(entry.source),
            _clean_cell(entry.target),
            _clean_cell(entry.note),
        ]
        for entry in entries
    )
    _write_single_sheet_xlsx(target_path, "Glossary", rows)
    return NormalizedGlossaryResult(output_path=target_path, entry_count=len(entries))


def _read_xlsx_rows(path: Path) -> list[tuple[str, list[list[str]]]]:
    with zipfile.ZipFile(path) as archive:
        shared_strings = _load_shared_strings(archive)
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        rels = _load_workbook_relationships(archive)
        result: list[tuple[str, list[list[str]]]] = []
        for sheet in workbook.findall("m:sheets/m:sheet", NS_MAIN):
            name = sheet.attrib.get("name", "Sheet")
            rel_id = sheet.attrib.get(f"{{{SHEET_REL_NS}}}id")
            target = rels.get(rel_id or "")
            if not target:
                continue
            target = target.lstrip("/")
            sheet_path = target if target.startswith("xl/") else "xl/" + target
            rows = _load_sheet_rows(archive, sheet_path, shared_strings)
            result.append((name, rows))
        return result


def _load_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    strings: list[str] = []
    for item in root.findall("m:si", NS_MAIN):
        parts = [node.text or "" for node in item.findall(".//m:t", NS_MAIN)]
        strings.append("".join(parts))
    return strings


def _load_workbook_relationships(archive: zipfile.ZipFile) -> dict[str, str]:
    root = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    rels: dict[str, str] = {}
    for rel in root.findall(f"{{{PACKAGE_REL_NS}}}Relationship"):
        rel_id = rel.attrib.get("Id")
        target = rel.attrib.get("Target")
        if rel_id and target:
            rels[rel_id] = target
    return rels


def _load_sheet_rows(
    archive: zipfile.ZipFile,
    sheet_path: str,
    shared_strings: list[str],
) -> list[list[str]]:
    root = ElementTree.fromstring(archive.read(sheet_path))
    rows: list[list[str]] = []
    for row in root.findall("m:sheetData/m:row", NS_MAIN):
        values: dict[int, str] = {}
        max_col = -1
        for cell in row.findall("m:c", NS_MAIN):
            col_index = _cell_ref_to_col_index(cell.attrib.get("r", ""))
            if col_index is None:
                continue
            max_col = max(max_col, col_index)
            values[col_index] = _read_cell(cell, shared_strings)
        if max_col < 0:
            rows.append([])
            continue
        rows.append([values.get(index, "") for index in range(max_col + 1)])
    return rows


def _read_cell(cell: ElementTree.Element, shared_strings: list[str]) -> str:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return _clean_cell("".join(node.text or "" for node in cell.findall(".//m:t", NS_MAIN)))

    value_node = cell.find("m:v", NS_MAIN)
    raw_value = value_node.text if value_node is not None else ""
    if cell_type == "s" and raw_value:
        try:
            return _clean_cell(shared_strings[int(raw_value)])
        except (IndexError, ValueError):
            return ""
    return _clean_cell(raw_value)


def _detect_column_pairs(headers: list[str]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for source_col, header in enumerate(headers):
        if not _is_source_header(header):
            continue
        for target_col in range(source_col + 1, min(len(headers), source_col + MAX_LOOKAHEAD_COLUMNS + 1)):
            if _is_target_header(headers[target_col]):
                pairs.append((source_col, target_col))
                break
    return pairs


def _detect_canonical_columns(headers: list[str]) -> tuple[int, int, int, int | None] | None:
    normalized = [_clean_cell(header).lower() for header in headers]
    try:
        source_col = normalized.index("source")
        target_col = normalized.index("target")
    except ValueError:
        return None
    group_col = normalized.index("group") if "group" in normalized else source_col
    note_col = normalized.index("note") if "note" in normalized else None
    return group_col, source_col, target_col, note_col


def _detect_note_columns(headers: list[str], source_col: int, target_col: int) -> list[int]:
    note_cols: list[int] = []
    end = min(len(headers), target_col + MAX_LOOKAHEAD_COLUMNS + 1)
    for col in range(target_col + 1, end):
        if _is_source_header(headers[col]):
            end = col
            break
    for col in range(source_col + 1, end):
        if col == target_col:
            continue
        if any(keyword in headers[col] for keyword in NOTE_HEADER_KEYWORDS):
            note_cols.append(col)
    return note_cols


def _is_source_header(header: str) -> bool:
    return bool(header) and any(keyword in header for keyword in SOURCE_HEADER_KEYWORDS)


def _is_target_header(header: str) -> bool:
    return bool(header) and any(keyword in header for keyword in TARGET_HEADER_KEYWORDS)


def _get_cell(row: list[str], index: int) -> str:
    if index >= len(row):
        return ""
    return _clean_cell(row[index])


def _clean_cell(value: object) -> str:
    text = "" if value is None else str(value)
    return re.sub(r"\s+", " ", text).strip()


def _cell_ref_to_col_index(cell_ref: str) -> int | None:
    match = re.match(r"([A-Z]+)", cell_ref)
    if not match:
        return None
    index = 0
    for char in match.group(1):
        index = index * 26 + ord(char) - ord("A") + 1
    return index - 1


def _default_normalized_xlsx_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}.normalized{path.suffix}")


def _write_single_sheet_xlsx(path: Path, sheet_name: str, rows: list[list[str]]) -> None:
    sheet_xml = _build_sheet_xml(rows)
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{escape(sheet_name)}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types_xml)
        archive.writestr("_rels/.rels", root_rels_xml)
        archive.writestr("xl/workbook.xml", workbook_xml)
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        archive.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def _build_sheet_xml(rows: list[list[str]]) -> str:
    row_xml: list[str] = []
    for row_index, row in enumerate(rows, start=1):
        cells = []
        for col_index, value in enumerate(row, start=1):
            cell_ref = f"{_column_name(col_index)}{row_index}"
            text = escape(_clean_cell(value))
            cells.append(f'<c r="{cell_ref}" t="inlineStr"><is><t>{text}</t></is></c>')
        row_xml.append(f'<row r="{row_index}">{"".join(cells)}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_xml)}</sheetData>'
        "</worksheet>"
    )


def _column_name(index: int) -> str:
    name = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(ord("A") + remainder) + name
    return name


_AUTO_GLOSSARY_QUOTED_RE = re.compile(r"[『「《]([^』」》\n]{2,24})[』」》]")
_AUTO_GLOSSARY_HONORIFIC_RE = re.compile(r"([ァ-ヴー]{2,12}|[一-龥]{2,6})(?=さん|ちゃん|くん|先生|監督)")
_AUTO_GLOSSARY_KATAKANA_RE = re.compile(r"[ァ-ヴー]{3,16}")
_AUTO_GLOSSARY_SONG_MARKER_RE = re.compile(r"(?:お聴き|お送り|お届け|聴いて|デビュー|アルバム|リリース|曲は)")
_AUTO_GLOSSARY_ALLOWED_GROUPS = frozenset({"人名", "艺人/乐队", "曲名/作品", "术语"})

_AUTO_GLOSSARY_SYSTEM_PROMPT = (
    "You are an expert Japanese-to-Simplified-Chinese subtitle terminologist.\n"
    "Given excerpts from a single Japanese radio/TV episode transcript, extract ONLY proper nouns "
    "that are clearly grounded in the transcript and need consistent Simplified Chinese rendering:\n"
    "- 人名: hosts, guests, commentators, real people\n"
    "- 艺人/乐队: bands, singers, music groups, voice actors\n"
    "- 曲名/作品: song titles, albums, anime/TV/radio show titles\n"
    "- 术语: recurring program-specific proper nouns or foreign loanwords\n\n"
    "Rules:\n"
    "1. Do NOT invent names or facts unsupported by the transcript.\n"
    "2. Do NOT include common everyday Japanese words, greetings, or generic adjectives.\n"
    "3. Keep canonical Japanese/English spelling in `source` (fix obvious minor ASR kana splits only if unambiguous from context), "
    "and provide a natural, standard Simplified Chinese translation in `target` (keep official English/romanized band or song names when standard in Chinese).\n"
    "4. Return strict JSON: {\"entries\": [{\"group\": \"人名|艺人/乐队|曲名/作品|术语\", \"source\": \"...\", \"target\": \"...\", \"note\": \"...\"}]}.\n"
    "5. Maximum 35 high-value entries. If none are clearly identifiable, return {\"entries\": []}."
)


def extract_episode_glossary_digest(
    split_manifest_path: Path,
    *,
    opening_seconds: float = 210.0,
    max_lines: int = 95,
) -> str:
    """Build a compact transcript digest (opening + recurring proper-noun cues) for 1-call Auto-Glossary."""
    if not split_manifest_path.is_file():
        return ""
    try:
        raw = json.loads(split_manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ""
    if not isinstance(raw, dict) or len(raw) < 10:
        return ""

    ordered: list[tuple[int, int, str]] = []
    for key, item in raw.items():
        if not isinstance(item, dict):
            continue
        text = str(item.get("original_subtitle") or item.get("text") or "").strip()
        if not text:
            continue
        try:
            idx = int(key) if str(key).isdigit() else len(ordered) + 1
            s_ms = int(item.get("start_time", 0) or 0)
        except (TypeError, ValueError):
            continue
        ordered.append((idx, s_ms, text))
    if len(ordered) < 10:
        return ""
    ordered.sort(key=lambda row: (row[1], row[0]))

    opening_limit_ms = int(opening_seconds * 1000)
    chosen_ids: set[int] = set()
    opening_cap = max(20, int(max_lines * 0.6))
    for idx, s_ms, _ in ordered:
        if s_ms <= opening_limit_ms and len(chosen_ids) < opening_cap:
            chosen_ids.add(idx)

    # Gather recurring katakana / honorific / quoted tokens across the whole episode
    katakana_counts: Counter[str] = Counter()
    for _, _, text in ordered:
        for tok in _AUTO_GLOSSARY_KATAKANA_RE.findall(text):
            katakana_counts[tok] += 1
    recurring_katakana = {tok for tok, cnt in katakana_counts.items() if cnt >= 3}

    extra_candidates: list[tuple[int, int, int]] = []
    for pos, (idx, s_ms, text) in enumerate(ordered):
        if idx in chosen_ids:
            continue
        score = 0
        if _AUTO_GLOSSARY_SONG_MARKER_RE.search(text):
            score += 4
        if _AUTO_GLOSSARY_QUOTED_RE.search(text):
            score += 3
        if _AUTO_GLOSSARY_HONORIFIC_RE.search(text):
            score += 2
        if any(tok in recurring_katakana for tok in _AUTO_GLOSSARY_KATAKANA_RE.findall(text)):
            score += 1
        if score >= 2:
            extra_candidates.append((score, pos, idx))

    extra_candidates.sort(key=lambda row: (-row[0], row[1]))
    seen_terms: set[str] = set()
    for _, pos, idx in extra_candidates:
        if len(chosen_ids) >= max_lines:
            break
        text = ordered[pos][2]
        sig_terms = set(_AUTO_GLOSSARY_QUOTED_RE.findall(text)) | set(_AUTO_GLOSSARY_HONORIFIC_RE.findall(text))
        if sig_terms and sig_terms.issubset(seen_terms) and not _AUTO_GLOSSARY_SONG_MARKER_RE.search(text):
            continue
        seen_terms.update(sig_terms)
        chosen_ids.add(idx)

    lines: list[str] = []
    for idx, s_ms, text in ordered:
        if idx not in chosen_ids:
            continue
        mins = max(0, s_ms // 60000)
        secs = max(0, (s_ms % 60000) // 1000)
        lines.append(f"[{mins:02d}:{secs:02d}] {text}")
    return "\n".join(lines)


def parse_auto_glossary_response(raw_text: str, *, max_entries: int = 35) -> list[GlossaryEntry]:
    """Parse and validate strict JSON entries returned by the Auto-Glossary LLM call."""
    text = str(raw_text or "").strip()
    if not text:
        return []
    md_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?\s*```", text)
    if md_match:
        text = md_match.group(1).strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace == -1 or last_brace <= first_brace:
            return []
        try:
            parsed = json.loads(text[first_brace : last_brace + 1])
        except ValueError:
            return []

    raw_items = parsed.get("entries") if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
    if not isinstance(raw_items, list):
        return []

    out: list[GlossaryEntry] = []
    seen_sources: set[str] = set()
    for row in raw_items:
        if not isinstance(row, dict):
            continue
        group = str(row.get("group") or "术语").strip() or "术语"
        if group not in _AUTO_GLOSSARY_ALLOWED_GROUPS:
            group = "术语"
        source = unicodedata.normalize("NFKC", str(row.get("source") or "")).strip()
        target = unicodedata.normalize("NFKC", str(row.get("target") or "")).strip()
        note = unicodedata.normalize("NFKC", str(row.get("note") or "")).strip()[:80]
        if len(source) < 2:
            continue
        entry = GlossaryEntry(group=group, source=source, target=target, note=note)
        if not is_valid_glossary_entry(entry):
            continue
        key = source.casefold()
        if key in seen_sources:
            continue
        seen_sources.add(key)
        out.append(entry)
        if len(out) >= max_entries:
            break
    return out


def write_auto_glossary_csv(path: Path, entries: list[GlossaryEntry]) -> Path:
    """Atomically write validated Auto-Glossary entries as UTF-8 LF CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("group", "source", "target", "note"))
        for entry in entries:
            writer.writerow((entry.group, entry.source, entry.target, entry.note))
    os.replace(tmp, path)
    return path


def maybe_build_auto_glossary(
    *,
    split_manifest_path: Path,
    output_csv_path: Path,
    model: str,
    base_url: str,
    api_key: str,
    slot_pool: Any = None,
    source_mirror_path: Path | None = None,
    llm_caller: Any = None,
    timeout: float = 90.0,
) -> tuple[list[GlossaryEntry], str]:
    """Generate or reuse episode-specific Auto-Glossary CSV for generic (glossary=none) runs.

    Degrades safely to `([], "")` on any error so the pipeline never fails due to Auto-Glossary.
    """
    if os.environ.get("KOEAXIS_AUTO_GLOSSARY", "1").strip() == "0":
        return [], ""

    for existing in (output_csv_path, source_mirror_path):
        if existing is not None and existing.is_file():
            try:
                entries = read_csv_glossary(existing)
                if entries:
                    if existing != output_csv_path:
                        write_auto_glossary_csv(output_csv_path, entries)
                    if source_mirror_path is not None and existing != source_mirror_path and source_mirror_path.parent.is_dir():
                        write_auto_glossary_csv(source_mirror_path, entries)
                    return entries, format_glossary_prompt(entries)
            except Exception:
                pass

    digest = extract_episode_glossary_digest(split_manifest_path)
    if not digest:
        return [], ""

    try:
        caller = llm_caller
        if caller is None:
            from modules.official.provider_text_llm.llm_client import call_llm as caller
        extra_body = {"reasoning_effort": "low"} if str(model or "").startswith(("gemini-4-", "gemini-helium")) else None
        response = caller(
            messages=[
                {"role": "system", "content": _AUTO_GLOSSARY_SYSTEM_PROMPT},
                {"role": "user", "content": f"Episode transcript excerpts:\n\n{digest}"},
            ],
            model=model,
            temperature=0.1,
            base_url=base_url,
            api_key=api_key,
            disable_thinking=False,
            require_json=True,
            llm_extra_body=extra_body,
            timeout=timeout,
            slot_pool=slot_pool,
        )
        content = ""
        if response and getattr(response, "choices", None):
            msg = getattr(response.choices[0], "message", None)
            content = str(getattr(msg, "content", "") or "")
        entries = parse_auto_glossary_response(content)
        if not entries:
            return [], ""
        write_auto_glossary_csv(output_csv_path, entries)
        if source_mirror_path is not None and source_mirror_path.parent.is_dir():
            try:
                write_auto_glossary_csv(source_mirror_path, entries)
            except OSError:
                pass
        LOGGER.info("Auto-Glossary extracted %d entries -> %s", len(entries), output_csv_path)
        return entries, format_glossary_prompt(entries)
    except Exception as exc:  # noqa: BLE001 - optional enhancement must never break translation
        LOGGER.warning("Auto-Glossary skipped due to error: %s", exc)
        return [], ""


__all__ = [
    "DEFAULT_DYNAMIC_GLOSSARY_GROUPS",
    "DEFAULT_GLOSSARY_CSV",
    "GlossaryEntry",
    "NormalizedGlossaryResult",
    "build_glossary_prompt",
    "extract_episode_glossary_digest",
    "filter_entries_for_text",
    "filter_glossary_prompt_for_text",
    "format_glossary_prompt",
    "is_valid_glossary_entry",
    "maybe_build_auto_glossary",
    "parse_auto_glossary_response",
    "read_csv_glossary",
    "read_glossary",
    "read_xlsx_glossary",
    "resolve_glossary_path",
    "write_auto_glossary_csv",
    "write_canonical_glossary_xlsx",
    "write_normalized_glossary_xlsx",
]
