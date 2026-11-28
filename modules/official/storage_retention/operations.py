"""Official Host entrypoint for `storage.retention` (`0.2.0-ops`)."""
from __future__ import annotations

import math

from host.contracts import ModuleError, effect
from modules.official.storage_retention import purge_audio

VERSION = "0.2.0-ops"


class Implementation:
    """Host module for fail-closed expired audio retention cleanup."""

    def __init__(self, settings):
        self.settings = settings
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation, arguments, api):
        if operation != "purge_audio":
            raise ModuleError("UnknownOperation", operation)
        root = arguments.get("root")
        if not isinstance(root, str) or not root:
            raise ModuleError("InvalidConfig", "root must be a non-empty string")
        ttl_raw = arguments.get("ttl_hours")
        if ttl_raw is None:
            return {
                "report": {
                    "deleted_files": 0,
                    "deleted_bytes": 0,
                    "errors": [],
                    "skipped": True,
                    "reason": "ttl_unset",
                }
            }, []
        try:
            ttl = float(ttl_raw)
        except (TypeError, ValueError):
            raise ModuleError("InvalidConfig", "TTL must be finite and nonnegative") from None
        if not math.isfinite(ttl) or ttl < 0:
            raise ModuleError("InvalidConfig", "TTL must be finite and nonnegative")
        dry_run = bool(arguments.get("dry_run", False))
        exclusive_tree = bool(arguments.get("exclusive_tree", False))
        try:
            deleted, deleted_bytes, errors = purge_audio.purge(
                root,
                ttl,
                dry_run=dry_run,
                exclusive_tree=exclusive_tree,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            raise ModuleError("PurgeFailed", str(exc)) from None
        effects = []
        if not dry_run and deleted > 0:
            effects.append(
                effect(
                    {"path": root, "kind": "audio_retention"},
                    "write",
                    "committed",
                    f"purged {deleted} expired audio files",
                )
            )
        return {
            "report": {
                "deleted_files": deleted,
                "deleted_bytes": deleted_bytes,
                "errors": errors,
                "skipped": False,
                "reason": None,
            }
        }, effects
