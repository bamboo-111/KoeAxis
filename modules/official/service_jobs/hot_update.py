"""Official task-boundary hot-update coordinator (STD-21 ~ STD-23)."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

from host.contracts import ModuleError, clone, ref, returned

UPDATE_LEVEL_ORDER = (
    "version_coexist",
    "drain_then_switch",
    "replace_worker",
    "restart_required",
)
UPDATE_LEVEL_RANK = {lvl: idx for idx, lvl in enumerate(UPDATE_LEVEL_ORDER)}


def _has_active_usage(host: Any, binding_id: str | None) -> bool:
    if not binding_id:
        return False
    status = host.binding_status(binding_id)
    if status.get("active_count", 0) > 0:
        return True
    active_calls = getattr(host, "_active_run_calls", {}) or {}
    if any(
        active_calls.get(rid, 0) > 0
        for rid, bid in getattr(host, "tasks", {}).items()
        if bid == binding_id
    ):
        return True
    resources = getattr(getattr(host, "resources", None), "records", {}) or {}
    return any(
        rec.get("state") != "released" and host.tasks.get(rec.get("run_id")) == binding_id
        for rec in resources.values()
    )


class HotUpdateCoordinator:
    """Coordinate versioned combination registration, task-boundary switching, safe unload, and rollback."""

    def __init__(
        self,
        host: Any,
        mgmt_task: dict[str, str],
        *,
        mgmt_interface_version: str = "0.2.0-mgmt",
        worker_replacer: Callable[[str | None, str], Any] | None = None,
    ) -> None:
        self.host = host
        self.mgmt_task = clone(mgmt_task)
        self.mgmt_interface_version = mgmt_interface_version
        self.worker_replacer = worker_replacer
        self._lock = threading.RLock()
        self._combinations: dict[str, dict[str, Any]] = {}
        self._rollback_seq = 0
        self._worker_epoch = 1
        self.switch_events: list[dict[str, Any]] = []

    def _call_mgmt(self, module_id: str, operation_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            env = self.host.envelope(
                self.mgmt_task,
                ref(module_id, operation_id, self.mgmt_interface_version),
                arguments,
            )
        res = self.host.invoke(env)
        return returned(res)

    def register_and_install(
        self,
        records: list[dict[str, Any]],
        manifest: dict[str, Any],
        *,
        validate: bool = True,
    ) -> dict[str, Any]:
        """Register implementation records with `module.registry` and install combination via `assembly`."""
        cloned_records = clone(records)
        cloned_manifest = clone(manifest)
        for record in cloned_records:
            self._call_mgmt("module.registry", "register_implementation", {"record": record})
        if validate:
            self._call_mgmt("assembly", "validate_manifest", {"manifest": cloned_manifest})
        loaded = self._call_mgmt("assembly", "load_combination", {"manifest": cloned_manifest})
        binding = loaded["binding"]
        binding_id = binding["binding_id"]
        with self._lock:
            self._combinations[binding_id] = {
                "manifest": cloned_manifest,
                "records": cloned_records,
                "record_map": {rec["module_id"]: rec for rec in cloned_records},
            }
        return binding

    def active_binding_id(self) -> str | None:
        return self._call_mgmt("assembly", "query_active", {})["active_binding_id"]

    def activation_history(self) -> list[dict[str, Any]]:
        return self._call_mgmt("assembly", "query_active", {})["history"]

    def effective_update_level(self, target_binding_id: str, prev_binding_id: str | None = None) -> str:
        """Compute highest STD-22 update_level among modules that changed between combinations."""
        if prev_binding_id is None:
            return "version_coexist"
        with self._lock:
            prev_meta = self._combinations.get(prev_binding_id)
            target_meta = self._combinations.get(target_binding_id)
        if prev_meta is None or target_meta is None:
            return "version_coexist"

        prev_map = prev_meta["record_map"]
        target_map = target_meta["record_map"]
        highest_rank = 0
        for mod_id in set(prev_map) | set(target_map):
            old_rec = prev_map.get(mod_id)
            new_rec = target_map.get(mod_id)
            if old_rec is not None and new_rec is not None:
                if old_rec["content_digest"] == new_rec["content_digest"]:
                    continue
            for rec in (old_rec, new_rec):
                if rec is None:
                    continue
                lvl = rec.get("update_level", "version_coexist")
                if lvl not in UPDATE_LEVEL_RANK:
                    raise ModuleError("InvalidConfig", f"unknown update_level: {lvl}")
                highest_rank = max(highest_rank, UPDATE_LEVEL_RANK[lvl])
        return UPDATE_LEVEL_ORDER[highest_rank]

    def _wait_until_drained(self, binding_id: str, wait_timeout: float, poll_interval: float) -> bool:
        deadline = time.monotonic() + max(0.0, wait_timeout)
        while _has_active_usage(self.host, binding_id):
            if time.monotonic() >= deadline:
                return False
            time.sleep(max(0.001, poll_interval))
        return True

    def switch_to(
        self,
        binding_id: str,
        *,
        wait_timeout: float = 0.0,
        poll_interval: float = 0.005,
        worker_replaced: bool = False,
    ) -> dict[str, Any]:
        """Switch active combination at task boundary while enforcing STD-22 update levels."""
        status = self.host.binding_status(binding_id)
        if not status["installed"] or status["unloaded"]:
            raise ModuleError("BindingMismatch", f"cannot activate uninstalled binding: {binding_id}")

        prev = self.active_binding_id()
        level = self.effective_update_level(binding_id, prev)

        if level == "restart_required":
            raise ModuleError("RestartRequired", "update_level=restart_required forbids in-process hot switch")

        if level == "drain_then_switch" and prev is not None:
            if not self._wait_until_drained(prev, wait_timeout, poll_interval):
                raise ModuleError("DrainRequired", f"active runs or resources still bound to {prev}")

        if level == "replace_worker":
            if prev is not None and not self._wait_until_drained(prev, wait_timeout, poll_interval):
                raise ModuleError("DrainRequired", f"active runs still bound to {prev} before worker replace")
            if not worker_replaced:
                if self.worker_replacer is None:
                    raise ModuleError(
                        "WorkerReplaceRequired",
                        "update_level=replace_worker requires worker_replacer or worker_replaced=True",
                    )
                self.worker_replacer(prev, binding_id)
            with self._lock:
                self._worker_epoch += 1

        activated = self._call_mgmt("assembly", "activate_combination", {"binding_id": binding_id})
        with self._lock:
            event = {
                "previous_binding_id": prev,
                "active_binding_id": activated["active_binding_id"],
                "update_level": level,
                "worker_epoch": self._worker_epoch,
            }
            self.switch_events.append(event)
            epoch = self._worker_epoch
        return {
            "active_binding_id": activated["active_binding_id"],
            "previous_binding_id": prev,
            "update_level": level,
            "worker_epoch": epoch,
            "history": activated["history"],
        }

    def start_task(self, run_id: str) -> dict[str, Any]:
        """Bind a new task to the currently active combination so it cannot drift mid-flight."""
        with self._lock:
            active = self.active_binding_id()
            if not active:
                raise ModuleError("BindingMismatch", "no active combination")
            return self.host.new_task(run_id, active)

    def invoke_in_task(
        self,
        task: dict[str, Any],
        target: dict[str, str],
        arguments: dict[str, Any],
        *,
        artifact_refs: list[dict[str, Any]] | None = None,
        resources: list[str] | None = None,
        config_view: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Dispatch a call bound to `task['binding_id']` regardless of subsequent global switches."""
        with self._lock:
            env = self.host.envelope(
                task,
                target,
                arguments,
                artifact_refs=artifact_refs,
                resources=resources,
                config_view=config_view,
            )
        return self.host.invoke(env)

    def active_resource_handles(self, run_id: str) -> list[dict[str, Any]]:
        resources = getattr(getattr(self.host, "resources", None), "records", {}) or {}
        return [
            clone(rec)
            for rec in resources.values()
            if rec.get("run_id") == run_id and rec.get("state") != "released"
        ]

    def finish_task(self, run_id: str) -> dict[str, Any]:
        """End a task only after all run-scoped resource handles are explicitly released."""
        held = self.active_resource_handles(run_id)
        if held:
            raise ModuleError(
                "ResourceBusy",
                f"run {run_id} still holds unreleased resource handles: {[r['id'] for r in held]}",
            )
        with self._lock:
            self.host.end_run(run_id)
        return {"run_id": run_id, "closed": True}

    def unload(self, binding_id: str) -> dict[str, Any]:
        """Safely unload an inactive combination once zero active runs, calls, or handles remain."""
        res = self._call_mgmt("assembly", "unload_combination", {"binding_id": binding_id})
        return {"binding_id": binding_id, "unloaded": bool(res["unloaded"])}

    def rollback_to(
        self,
        target_binding_id: str,
        *,
        new_binding_id: str | None = None,
        wait_timeout: float = 0.0,
        worker_replaced: bool = False,
    ) -> dict[str, Any]:
        """Roll back future task bindings to an earlier combination without touching disk artifacts (STD-23)."""
        status = self.host.binding_status(target_binding_id)
        if status["installed"] and not status["unloaded"]:
            switched = self.switch_to(
                target_binding_id,
                wait_timeout=wait_timeout,
                worker_replaced=worker_replaced,
            )
            return {
                **switched,
                "rolled_back_to": target_binding_id,
                "reinstalled": False,
                "artifacts_untouched": True,
            }

        with self._lock:
            meta = self._combinations.get(target_binding_id)
            if meta is None:
                raise ModuleError("BindingMismatch", f"unknown combination history: {target_binding_id}")
            self._rollback_seq += 1
            rb_id = new_binding_id or f"{target_binding_id}-rollback-{self._rollback_seq}"
            rb_manifest = clone(meta["manifest"])
            rb_manifest["binding_id"] = rb_id
            rb_records = clone(meta["records"])

        self.register_and_install(rb_records, rb_manifest, validate=True)
        switched = self.switch_to(
            rb_id,
            wait_timeout=wait_timeout,
            worker_replaced=worker_replaced,
        )
        return {
            **switched,
            "rolled_back_to": target_binding_id,
            "reinstalled": True,
            "artifacts_untouched": True,
        }

    def make_host_runner(
        self,
        execute_task_fn: Callable[["HotUpdateCoordinator", dict[str, Any], dict[str, Any], Any, Any], int],
    ) -> Callable[[dict[str, Any], Any, Any], int]:
        """Build a `host_runner` callback compatible with `modules.official.service_jobs.jobs_service.App`."""

        def _runner(job: dict[str, Any], config_path: Any, out_dir: Any) -> int:
            run_id = f"job-{job['id']}"
            task = self.start_task(run_id)
            try:
                return int(execute_task_fn(self, task, job, config_path, out_dir))
            finally:
                self.finish_task(run_id)

        return _runner
