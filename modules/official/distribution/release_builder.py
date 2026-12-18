"""Build a deterministic, catalog-verified pure official release candidate (zero legacy/exceptions)."""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
CATALOG = "module-registry/real_chain_runner/catalog-real-chain-runner-312.json"
PROFILE = "module-registry/real_chain_runner/contracts-real-chain-runner-312.json"
OPS_CATALOG = "module-registry/ops/catalog-ops.json"
OPS_PROFILE = "module-registry/ops/contracts-ops.json"
SYNC_CATALOGS = (
    "module-registry/real_chain_runner/catalog-real-chain-runner.json",
    "module-registry/real_chain_runner/catalog-real-chain-runner-312.json",
    "module-registry/real_chain_runner/catalog-real-chain-runner-312-linux.json",
    "module-registry/ops/catalog-ops.json",
)
_TEXT_EOL_SUFFIXES = (".py", ".json", ".md", ".csv", ".txt", ".yml", ".yaml", ".sh")
EXCLUDED = {"runs", "ledger", "docs", "experiments", "verify-out", "tests", "verification_gold54", "temporary"}
WORKSPACE_EXCEPTIONS = frozenset()
LEGACY_EXCEPTIONS = frozenset()
RELEASE_PLANS_SOURCE = "module-registry/real_chain_runner/plans-release-312.json"
RUNTIME = (
    "modules/official/workflow_job/launch.py",
    "modules/official/workflow_job/config.server.cloud.cpu.json",
    "module-registry/real_chain_runner/plan-entry-312.json",
    "module-registry/real_chain_runner/plan-real-chain-runner.json",
    "module-registry/real_chain_runner/resource-pack-312.json",
    "module-registry/real_chain_runner/plans-release-312.json",
    "module-registry/real_chain_runner/plan-entry-312-linux.json",
    "module-registry/real_chain_runner/resource-pack-312-linux.json",
    "module-registry/real_chain_runner/contracts-real-chain-runner-312-linux.json",
    "module-registry/real_chain_runner/catalog-real-chain-runner-312-linux.json",
    "module-registry/ops/contracts-ops.json",
    "module-registry/ops/catalog-ops.json",
    "module-registry/ops/plan-entry-ops.json",
    "module-registry/ops/plan-ops-v020.json",
)


def excluded(path):
    parts = PurePosixPath(path).parts
    return any(p in EXCLUDED or re.match(r"^(?:b\d|e2e_|seam_|h07)", p, re.I) for p in parts)


def safe(root, rel):
    p = PurePosixPath(rel)
    if p.is_absolute() or not p.parts or any(x in ("..", ".") for x in p.parts) or "\\" in rel:
        raise ValueError("unsafe relative path: " + rel)
    current = Path(root)
    for part in p.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink path refused: " + rel)
    return current


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_catalog_expected(
    root: Path,
    catalog_rel: str,
    expected: dict,
    errors: list,
    *,
    strict_hash: bool = False,
) -> None:
    cat = json.loads(safe(root, catalog_rel).read_text(encoding="utf-8"))
    for impl in cat.get("implementations", []):
        for item in impl.get("content_files", []):
            path, sha = item["path"], item.get("sha256", "")
            if strict_hash and path in expected and expected[path] != sha:
                errors.append({"kind": "conflicting_catalog_hash", "path": path})
            expected[path] = sha


def analyze(
    root,
    catalog=CATALOG,
    profile=PROFILE,
    legacy_root=None,
    *,
    ops_catalog=None,
    ops_profile=None,
    strict_hash=False,
):
    root = Path(root)
    prof = json.loads(safe(root, profile).read_text(encoding="utf-8"))
    expected, errors = {}, []
    _collect_catalog_expected(root, catalog, expected, errors, strict_hash=strict_hash)

    extra_runtime = []
    if ops_catalog is None and ops_profile is None and catalog == CATALOG and (root / OPS_CATALOG).is_file():
        ops_catalog, ops_profile = OPS_CATALOG, OPS_PROFILE
    if ops_catalog:
        _collect_catalog_expected(root, ops_catalog, expected, errors, strict_hash=strict_hash)
        extra_runtime.append(ops_catalog)
        if ops_profile:
            try:
                ops_prof_path = safe(root, ops_profile)
                if ops_prof_path.is_file():
                    json.loads(ops_prof_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                errors.append({"kind": "runtime_unreadable_or_unsafe", "path": ops_profile})
            extra_runtime.append(ops_profile)

    files = {}
    for path, sha in sorted(expected.items()):
        try:
            f = safe(root, path)
            if not f.is_file():
                errors.append({"kind": "catalog_missing", "path": path})
            elif strict_hash and digest(f) != sha:
                errors.append({"kind": "catalog_hash_mismatch", "path": path})
            else:
                files[path] = f
        except (OSError, ValueError):
            errors.append({"kind": "catalog_unreadable_or_unsafe", "path": path})

    conflicts = [
        {"kind": "excluded_catalog_dependency", "path": path}
        for path in sorted(expected)
        if excluded(path) and path not in WORKSPACE_EXCEPTIONS
    ]

    for rel in (catalog, profile, *extra_runtime, *RUNTIME):
        try:
            f = safe(root, rel)
            if not f.is_file():
                errors.append({"kind": "runtime_missing", "path": rel})
            else:
                files[rel] = f
        except (OSError, ValueError):
            errors.append({"kind": "runtime_unreadable_or_unsafe", "path": rel})

    for directory in ("host", "modules/official", "module-registry/real_chain_runner/resources/json-repair-0.58.3"):
        base = safe(root, directory)
        if not base.is_dir():
            errors.append({"kind": "runtime_missing", "path": directory})
            continue
        for f in sorted(base.rglob("*")):
            rel = f.relative_to(root).as_posix()
            if f.is_symlink():
                errors.append({"kind": "symlink_refused", "path": rel})
            elif (
                f.is_file()
                and not excluded(rel)
                and not (directory in ("host", "modules/official") and ("__pycache__" in f.parts or f.suffix == ".pyc"))
                and not (directory == "modules/official" and rel == "modules/official/README.md")
            ):
                files[rel] = f

    for item in prof.get("legacy_sources", {}).get("files", []):
        rel = item["path"]
        conflicts.append({"kind": "legacy_sources_forbidden_in_official_release", "path": rel})

    imports, dynamic, parse_errors = set(), [], []
    for label, f in sorted(files.items()):
        if f.suffix != ".py":
            continue
        try:
            tree = ast.parse(f.read_bytes(), filename=label)
        except (OSError, SyntaxError, UnicodeError, ValueError):
            parse_errors.append(label)
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports.add(node.module)
            elif isinstance(node, ast.Call):
                fun = node.func
                if (isinstance(fun, ast.Name) and fun.id == "__import__") or (
                    isinstance(fun, ast.Attribute)
                    and fun.attr in ("import_module", "spec_from_file_location", "SourceFileLoader", "exec_module")
                ):
                    dynamic.append({"path": label, "line": node.lineno})

    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    local = {"qwen_asr", "optimizer", "host", "modules", "tools", "json_repair", "experiments"}
    third_party = sorted(
        {
            s.split(".")[0]
            for s in imports
            if s.split(".")[0] not in stdlib and s.split(".")[0] not in local and not s.startswith("__future__")
        }
    )

    requirements = []
    req_candidates = []
    if legacy_root is not None:
        req_candidates.append(Path(legacy_root) / "requirements.txt")
    req_candidates.append(root / "deploy/server/requirements-server.txt")
    for req_file in req_candidates:
        if req_file.is_file():
            requirements = [
                line.strip()
                for line in req_file.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            break

    aliases = {
        "silero-vad": "silero_vad",
        "audio-separator": "audio_separator",
        "pyannote-onnx": "pyannote_onnx",
        "json-repair": "json_repair",
        "qwen-asr": "qwen_asr",
        "typing-extensions": "typing_extensions",
        "unidic-lite": "unidic_lite",
        "pyyaml": "yaml",
        "onnx2torch-py313": "onnx2torch",
    }

    def _dist_name(spec):
        head = spec.split(";", 1)[0].split("@", 1)[0].strip()
        head = head.split("[", 1)[0].strip()
        return re.split(r"\s*(?:===|==|!=|<=|>=|~=|==|<|>)", head, maxsplit=1)[0].strip()

    observed = {s.split(".")[0] for s in imports}
    comparison = []
    for req in requirements:
        dist = _dist_name(req)
        mapped = aliases.get(dist.lower(), dist.lower().replace("-", "_"))
        comparison.append(
            {
                "requirement": req,
                "mapped_import": mapped,
                "direct_import_observed": mapped in observed,
            }
        )
    entries = [
        {"path": key, "bytes": f.stat().st_size, "sha256": digest(f), "scope": "workspace"}
        for key, f in sorted(files.items())
    ]
    return {
        "schema": 1,
        "kind": "release_candidate",
        "catalog_files": len(expected),
        "candidate_files": len(entries),
        "candidate_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
        "catalog_errors": errors,
        "policy_conflicts": conflicts,
        "legacy_qwen_imports": sorted(x for x in imports if x == "qwen_asr" or x.startswith("qwen_asr.")),
        "third_party_top_level_candidates": third_party,
        "requirements_comparison": comparison,
        "dynamic_import_sites_require_review": dynamic,
        "parse_errors": parse_errors,
        "exact_exceptions": {"workspace": sorted(WORKSPACE_EXCEPTIONS), "legacy": sorted(LEGACY_EXCEPTIONS)},
        "limitations": [
            "dynamic imports, resources, and distribution mapping require review",
            "Linux execution and installed third-party resource identities are unverified until server check",
        ],
    }


def _relative_destination(entry):
    if entry["path"] == RELEASE_PLANS_SOURCE and entry.get("scope") == "workspace":
        return "module-registry/plans.json"  # host/__init__.py requires this registry path
    return entry["path"]


def create_stage(result, root, legacy_root=None, stage=None, archive=None):
    """Copy verified bytes to a new staging tree; never modify source trees."""
    if stage is None:
        raise ValueError("stage directory is required")
    if result["catalog_errors"] or result["policy_conflicts"] or result["parse_errors"]:
        raise ValueError("candidate verification failed")
    stage = Path(stage).absolute()
    source_roots = [Path(root).resolve()]
    if legacy_root is not None:
        source_roots.append(Path(legacy_root).resolve())
    resolved_stage = stage.resolve()
    if any(
        resolved_stage == src or resolved_stage.is_relative_to(src) or src.is_relative_to(resolved_stage)
        for src in source_roots
    ):
        raise ValueError("stage overlaps source tree")
    if archive is not None:
        archive_path = Path(archive).absolute()
        dest = archive_path.resolve()
        if (
            dest == resolved_stage
            or dest.is_relative_to(resolved_stage)
            or any(dest == src or dest.is_relative_to(src) for src in source_roots)
        ):
            raise ValueError("archive overlaps stage or source tree")
        if archive_path.exists() or archive_path.is_symlink():
            raise FileExistsError("archive exists")
    stage.mkdir(parents=True, exist_ok=False)
    records = []
    used = set()
    for entry in result["files"]:
        name = _relative_destination(entry)
        if name == "manifest.json" or name in used:
            raise ValueError("duplicate stage path")
        used.add(name)
        base = legacy_root if entry["scope"] == "legacy_profile" else root
        if base is None:
            raise ValueError("legacy_root required for legacy_profile entry")
        source = safe(base, entry["path"])
        raw = source.read_bytes()
        if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("source changed after audit")
        target = safe(stage, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(raw)
        records.append(
            {"path": name, "bytes": len(raw), "sha256": entry["sha256"], "source_scope": entry["scope"]}
        )
    manifest = dict(result)
    manifest["files"] = sorted(records, key=lambda x: x["path"])
    manifest["manifest_self_hash"] = "omitted; hash manifest.json separately"
    payload = (json.dumps(manifest, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with (stage / "manifest.json").open("xb") as handle:
        handle.write(payload)
    if archive is not None:
        paths = [(r["path"], r["sha256"]) for r in records]
        paths.append(("manifest.json", hashlib.sha256(payload).hexdigest()))
        with archive_path.open("xb") as output:
            with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar:
                    for name, sha in sorted(paths):
                        raw = safe(stage, name).read_bytes()
                        if hashlib.sha256(raw).hexdigest() != sha:
                            raise ValueError("staging changed during archive")
                        info = tarfile.TarInfo(name)
                        info.size = len(raw)
                        info.mtime = info.uid = info.gid = 0
                        info.uname = info.gname = ""
                        info.mode = 0o644
                        tar.addfile(info, io.BytesIO(raw))
    return manifest


def sync_catalogs(root: str | Path, catalogs: tuple[str, ...] | list[str] = SYNC_CATALOGS) -> dict[str, Any]:
    """Recompute content_files[].sha256 & record content_digest across official catalogs and check LF."""
    from host.contracts import digest as canonical_digest

    root_path = Path(root)
    counts: dict[str, int] = {}
    crlf_seen: set[str] = set()
    checked_paths: set[str] = set()

    for rel_cat in catalogs:
        cat_path = safe(root_path, rel_cat)
        if not cat_path.is_file():
            continue
        data = json.loads(cat_path.read_text(encoding="utf-8"))
        impls = data.get("implementations") if isinstance(data, dict) else None
        if not isinstance(impls, list):
            raise ValueError(f"Invalid implementations list in {rel_cat}")
        updated = 0
        for rec in impls:
            if not isinstance(rec, dict):
                continue
            changed = False
            for item in rec.get("content_files") or []:
                rel = item.get("path") if isinstance(item, dict) else None
                if not rel:
                    continue
                target = safe(root_path, rel)
                if not target.is_file():
                    continue
                if rel not in checked_paths:
                    checked_paths.add(rel)
                    if rel.endswith(_TEXT_EOL_SUFFIXES) and b"\r\n" in target.read_bytes():
                        crlf_seen.add(rel)
                new_sha = digest(target)
                if item.get("sha256") != new_sha:
                    item["sha256"] = new_sha
                    changed = True
            if changed:
                rec["content_digest"] = canonical_digest({k: v for k, v in rec.items() if k != "content_digest"})
                updated += 1
        if updated:
            cat_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        counts[rel_cat] = updated

    crlf_files = sorted(crlf_seen)
    return {"catalogs": counts, "crlf_files": crlf_files, "ok": not crlf_files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--catalog", default=CATALOG)
    parser.add_argument("--profile", default=PROFILE)
    parser.add_argument("--legacy-root", default=None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="read-only; emit audit JSON")
    group.add_argument("--audit-output", help="write audit JSON only")
    group.add_argument("--stage", help="create a new staging directory")
    group.add_argument("--sync-catalogs", action="store_true", help="sync catalog sha256/content_digest and check LF")
    parser.add_argument("--strict-hash", action="store_true", help="also require static catalog sha256 entries to match disk bytes")
    parser.add_argument("--archive", help="optional new deterministic tar.gz path, requires --stage")
    args = parser.parse_args(argv)
    try:
        if args.archive and not args.stage:
            raise ValueError("archive requires stage")
        if args.sync_catalogs:
            result = sync_catalogs(args.root)
            sys.stdout.write(json.dumps(result, ensure_ascii=True, sort_keys=True, indent=2) + "\n")
            return 0 if result["ok"] else 1
        result = analyze(args.root, args.catalog, args.profile, args.legacy_root, strict_hash=args.strict_hash)
        failed = bool(result["catalog_errors"] or result["policy_conflicts"] or result["parse_errors"])
        if args.stage and not failed:
            result = create_stage(result, args.root, args.legacy_root, args.stage, args.archive)
        payload = json.dumps(result, ensure_ascii=True, sort_keys=True, indent=2) + "\n"
        if args.audit_output:
            with Path(args.audit_output).open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
        else:
            sys.stdout.write(payload)
        return 1 if failed else 0
    except Exception as exc:
        print("build_release failed:", str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
