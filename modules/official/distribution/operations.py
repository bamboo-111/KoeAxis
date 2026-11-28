"""Official Host entrypoint for `distribution` (`0.2.0-ops`)."""
from __future__ import annotations

from host.contracts import ModuleError, effect
from modules.official.distribution import linux_profile, release_builder

VERSION = "0.2.0-ops"


class Implementation:
    """Host module providing official release audit, staging, and Linux profile derivation."""

    def __init__(self, settings):
        self.settings = settings
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation, arguments, api):
        if operation == "audit_release":
            root = arguments.get("root", str(release_builder.ROOT))
            catalog = arguments.get("catalog", release_builder.CATALOG)
            profile = arguments.get("profile", release_builder.PROFILE)
            legacy_root = arguments.get("legacy_root")
            try:
                report = release_builder.analyze(root, catalog, profile, legacy_root)
            except (OSError, ValueError) as exc:
                raise ModuleError("ReleaseAuditFailed", str(exc)) from None
            return {"report": report}, []

        if operation == "stage_release":
            root = arguments.get("root", str(release_builder.ROOT))
            catalog = arguments.get("catalog", release_builder.CATALOG)
            profile = arguments.get("profile", release_builder.PROFILE)
            legacy_root = arguments.get("legacy_root")
            stage = arguments.get("stage")
            archive = arguments.get("archive")
            if not isinstance(stage, str) or not stage:
                raise ModuleError("InvalidConfig", "stage directory is required")
            try:
                audit = release_builder.analyze(root, catalog, profile, legacy_root)
                manifest = release_builder.create_stage(audit, root, legacy_root, stage, archive)
            except (OSError, ValueError) as exc:
                raise ModuleError("ReleaseStageFailed", str(exc)) from None
            return {"manifest": manifest}, [
                effect(
                    {"path": stage, "kind": "release_stage"},
                    "write",
                    "committed",
                    f"staged {len(manifest['files'])} release files",
                )
            ]

        if operation == "build_linux_profile":
            pack_file = arguments.get("pack_file")
            if not isinstance(pack_file, str) or not pack_file:
                raise ModuleError("InvalidConfig", "pack_file is required")
            root = arguments.get("root")
            try:
                count = linux_profile.derive_linux_profile(
                    pack_file,
                    root=linux_profile.ROOT if not root else linux_profile.Path(root),
                )
            except (OSError, ValueError) as exc:
                raise ModuleError("InvalidConfig", str(exc)) from None
            return {"distributions": count}, []

        raise ModuleError("UnknownOperation", operation)
