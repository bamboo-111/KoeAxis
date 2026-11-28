"""Official Host entrypoint for `observe` (`0.2.0-ops`)."""
from __future__ import annotations

from host.contracts import ModuleError
from modules.official.observe import mem_sampler, progress_snapshot

VERSION = "0.2.0-ops"


class Implementation:
    """Host module providing process memory sampling and run progress snapshots."""

    def __init__(self, settings):
        self.settings = settings
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation, arguments, api):
        if operation == "sample_memory":
            pid = arguments.get("pid")
            if type(pid) is not int or pid <= 0:
                raise ModuleError("InvalidConfig", "pid must be a positive integer")
            snapshot = mem_sampler.sample(
                pid,
                proc_root=arguments.get("proc_root", "/proc"),
                cgroup_dir=arguments.get("cgroup_dir"),
                stage_file=arguments.get("stage_file"),
                platform=arguments.get("platform"),
            )
            return {"snapshot": snapshot}, []
        if operation == "progress_snapshot":
            run_dir = arguments.get("run_dir")
            if not isinstance(run_dir, str) or not run_dir:
                raise ModuleError("InvalidConfig", "run_dir must be a non-empty string")
            snapshot = progress_snapshot.compute_run_snapshot(
                run_dir,
                started_at=arguments.get("started_at"),
                state=arguments.get("state"),
                baseline=arguments.get("baseline"),
            )
            return {"snapshot": snapshot}, []
        raise ModuleError("UnknownOperation", operation)
