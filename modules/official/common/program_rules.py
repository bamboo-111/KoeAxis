"""Immutable, per-task program settings for deterministic stages. No environment fallback."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from modules.official.common.config_helpers import config_entry

REGISTRY = Path(__file__).resolve().parents[1] / "resources_llm/program_content_v1.json"


@dataclass(frozen=True)
class ProgramRules:
    name: str = ""
    glossary: Path | None = None
    aliases: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: MappingProxyType({}))
    signoffs: tuple[str, ...] = ()
    openings: tuple[str, ...] = ()
    bumpers: tuple[str, ...] = ()
    jingle_parts: tuple[str, ...] = ()
    jingle_anchors: tuple[str, ...] = ()
    solo_continuations: tuple[str, ...] = ()
    compound_pairs: tuple[tuple[str, str], ...] = ()
    mail_locals: tuple[str, ...] = ()
    mail_domains: tuple[str, ...] = ()
    spoken_domains: tuple[str, ...] = ()
    unison_hints: tuple[str, ...] = ()
    entity_exclusions: tuple[str, ...] = ()
    prompt_only_rules: tuple[str, ...] = ()
    review_terms: tuple[tuple[str, str, str], ...] = ()
    cheer_unison: bool = False

    def names_for(self, member: str) -> tuple[str, ...]:
        return (member, *self.aliases.get(member, ()))


GENERIC = ProgramRules()


def registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))["programs"]


def _strings(values: list) -> tuple[str, ...]:
    if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError("program rules require nonempty literal strings")
    return tuple(values)


def program_rules(selected: str | None) -> ProgramRules:
    if not selected:
        return GENERIC
    binding = registry().get(selected)
    if binding is None:
        raise ValueError("unknown content_context")
    raw = dict(binding.get("rules", {}))
    aliases = {name: _strings(values) for name, values in raw.pop("aliases", {}).items()}
    pairs = tuple(_strings(pair) for pair in raw.pop("compound_pairs", []))
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("program compound_pairs must be pairs")
    terms = tuple(_strings(term) for term in raw.pop("review_terms", []))
    if any(len(term) != 3 for term in terms):
        raise ValueError("review_terms require ASR, reference and translated forms")
    cheer_unison = bool(raw.pop("cheer_unison", False))
    glossary = REGISTRY.parent / binding["glossary"] if binding.get("glossary") else None
    return ProgramRules(name=selected, aliases=MappingProxyType(aliases), compound_pairs=pairs,
                        glossary=glossary, review_terms=terms, cheer_unison=cheer_unison,
                        **{key: _strings(values) for key, values in raw.items()})


def task_program(api) -> ProgramRules:
    return program_rules(config_entry(api, "content_context", ""))


def memory_owner(data: dict) -> str:
    """Recognize declared profiles and exact legacy snapshots even when renamed memory.json."""
    if "program_context" in data:
        return str(data["program_context"])
    return legacy_owner(data, "legacy_memory_digests")


def legacy_owner(data: object, digest_key: str) -> str:
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    for name, binding in registry().items():
        if digest in binding.get(digest_key, []):
            return name
    return ""
