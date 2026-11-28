"""Deterministic catalog builder for modules/management/ (Host 0.2.0)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILE = "module-registry/management/contracts-management.json"
PLAN = "experiments/specifications/management-v020.json"
CATALOG = "module-registry/management/catalog-management.json"


def _file_sha256(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def _json_digest(value):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_record(module_id, impl_id, version, source, extra_files=()):
    paths = [
        "host/__main__.py",
        "host/contracts.py",
        "host/runtime.py",
        PROFILE,
        source,
        *extra_files,
    ]
    record = {
        "module_id": module_id,
        "implementation_id": impl_id,
        "version": version,
        "admission": "management",
        "source": source,
        "content_files": [{"path": p, "sha256": _file_sha256(p)} for p in paths],
        "settings": {},
        "update_level": "restart_required",
    }
    record["content_digest"] = _json_digest(record)
    return record


def build_catalog():
    implementations = [
        build_record(
            "module.registry",
            "mgmt-module-registry",
            "0.2.0",
            "modules/management/registry/operations.py",
        ),
        build_record(
            "assembly",
            "mgmt-assembly",
            "0.2.0",
            "modules/management/assembly/operations.py",
            extra_files=(PLAN,),
        ),
        build_record(
            "storage.artifacts",
            "mgmt-storage-artifacts",
            "0.2.0",
            "modules/management/storage/operations.py",
        ),
    ]
    catalog = {
        "profile": "management-v020",
        "admission": "management",
        "exemptions": [
            "mgmt-module-registry",
            "mgmt-assembly",
            "mgmt-storage-artifacts",
        ],
        "bootstrap": [
            ["mgmt-module-registry", "0.2.0"],
            ["mgmt-assembly", "0.2.0"],
            ["mgmt-storage-artifacts", "0.2.0"],
        ],
        "implementations": implementations,
    }
    out = ROOT / CATALOG
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(catalog, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return catalog


if __name__ == "__main__":
    build_catalog()
