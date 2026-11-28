"""Derive the Linux profile/catalog/plan-entry from the Windows 3.12 ones."""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from host.contracts import digest  # noqa: E402

D = "module-registry/real_chain_runner/"
WIN_PROFILE, WIN_CATALOG = (
    D + "contracts-real-chain-runner-312.json",
    D + "catalog-real-chain-runner-312.json",
)
PACK, PROFILE = (
    D + "resource-pack-312-linux.json",
    D + "contracts-real-chain-runner-312-linux.json",
)
CATALOG, ENTRY = (
    D + "catalog-real-chain-runner-312-linux.json",
    D + "plan-entry-312-linux.json",
)


def read(path: str, root: Path = ROOT):
    return json.loads((root / path).read_text(encoding="utf-8"))


def write(path: str, value, ascii_only: bool = False, root: Path = ROOT):
    text = json.dumps(value, ensure_ascii=ascii_only, indent=2) + "\n"
    (root / path).write_text(text, encoding="utf-8", newline="\n")


def sha(path: str, root: Path = ROOT) -> str:
    return hashlib.sha256((root / path).read_bytes()).hexdigest()


def generate_linux_resource_pack(items: list[dict], *, root: Path = ROOT) -> list[dict]:
    """Generate a Linux resource pack from installed distribution RECORDs."""
    site = root / "module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages"
    for entry in (str(site), str(root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    from host.runtime import marker_environment, verify_resource_pack

    profile = marker_environment()
    pack = []
    for item in items:
        try:
            dist = metadata.distribution(item["name"])
        except metadata.PackageNotFoundError:
            print("skipped (not installed): " + item["name"], file=sys.stderr)
            continue
        files = []
        for path in dist.files or []:
            file = Path(dist.locate_file(path))
            if not file.is_file():
                raise RuntimeError("missing installed distribution file: " + str(file))
            files.append(
                {
                    "path": str(path).replace("\\", "/"),
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                }
            )
        if not files:
            raise RuntimeError("empty installed RECORD: " + item["name"])
        pack.append(
            {
                "name": item["name"],
                "version": dist.version,
                "modules": item["modules"],
                "files": files,
                "marker_profile": profile,
            }
        )
    verify_resource_pack(pack)
    return pack


def derive_linux_profile(pack_file: str | Path, *, root: Path = ROOT) -> int:
    pack = json.loads(Path(pack_file).read_text(encoding="utf-8"))
    if not isinstance(pack, list) or not pack:
        raise ValueError("empty Linux pack")
    write(PACK, pack, True, root=root)
    profile = read(WIN_PROFILE, root=root)
    profile["resource_pack"] = pack
    write(PROFILE, profile, root=root)
    catalog = read(WIN_CATALOG, root=root)
    for record in catalog["implementations"]:
        for item in record["content_files"]:
            if item["path"] == WIN_PROFILE:
                item["path"], item["sha256"] = PROFILE, sha(PROFILE, root=root)
        record["content_files"].sort(key=lambda item: item["path"])
        record["content_digest"] = digest({k: v for k, v in record.items() if k != "content_digest"})
    write(CATALOG, catalog, root=root)
    entry = read(D + "plan-entry-312.json", root=root)
    entry["profile"], entry["catalog"] = PROFILE, CATALOG
    write(ENTRY, entry, root=root)
    return len(pack)


def main(pack_file: str | None = None):
    target = pack_file if pack_file is not None else sys.argv[1]
    count = derive_linux_profile(target)
    print("linux profile written;", count, "distributions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
