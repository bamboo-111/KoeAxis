"""Official Host entrypoints for `service.jobs` and `entry.web_api` (`0.2.0-ops`)."""
from __future__ import annotations

from host.contracts import ModuleError, effect
from modules.official.service_jobs import jobconfig as jc
from modules.official.service_jobs.jobs_service import App

VERSION = "0.2.0-ops"
_OPS_MODULES = [
    "entry.web_api",
    "service.jobs",
    "observe",
    "storage.retention",
    "control.retry",
    "workflow.job",
    "distribution",
]


def _make_app(arguments) -> App:
    root = arguments.get("root")
    if not isinstance(root, str) or not root:
        raise ModuleError("InvalidConfig", "root must be a non-empty string")
    token = arguments.get("token", "sync-host-service-jobs-token")
    if not isinstance(token, str) or not token:
        raise ModuleError("InvalidConfig", "token must be a non-empty string")
    return App(
        root,
        token,
        ttl_hours=arguments.get("ttl_hours", 24),
        keep=arguments.get("keep", 5),
        start_worker=bool(arguments.get("start_worker", False)),
    )


class Implementation:
    """Host module entrypoint supporting `service_jobs` and `entry_web_api` roles."""

    def __init__(self, settings):
        self.role = settings.get("role", "service_jobs")
        self.settings = settings
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation, arguments, api):
        if self.role == "entry_web_api":
            if operation == "status":
                plan_id = arguments.get("plan_id")
                if plan_id is not None and plan_id != "OPS-V020-001":
                    raise ModuleError("InvalidPlan", str(plan_id))
                return {
                    "status": "ready",
                    "version": self.interface_version,
                    "official_ops_modules": list(_OPS_MODULES),
                    "stdlib_only_webui": True,
                }, []
            if operation == "validate_bind":
                host = arguments.get("host", "127.0.0.1")
                port = arguments.get("port", 8787)
                token = arguments.get("token", "")
                tls_cert = arguments.get("tls_cert")
                tls_key = arguments.get("tls_key")
                if not isinstance(token, str) or len(token) < 24:
                    raise ModuleError("InvalidConfig", "token too short")
                if type(port) is not int or not 0 <= port <= 65535:
                    raise ModuleError("InvalidConfig", "invalid port")
                loopback = host in ("127.0.0.1", "::1", "localhost")
                if not loopback and not (tls_cert and tls_key):
                    raise ModuleError("InvalidConfig", "non-loopback bind requires tls_cert and tls_key")
                return {"valid": True, "tls_required": not loopback}, []
            raise ModuleError("UnknownOperation", operation)

        if self.role == "service_jobs":
            app = _make_app(arguments)
            try:
                if operation == "options":
                    return {"options": app.options()}, []
                if operation == "list_jobs":
                    jobs = sorted(app.all_jobs(), key=lambda j: j["created"], reverse=True)
                    return {"jobs": [app.view(j) for j in jobs]}, []
                if operation == "create_job":
                    body = arguments.get("body")
                    if not isinstance(body, dict):
                        raise ModuleError("InvalidConfig", "body must be an object")
                    job = app.create_job(body)
                    return {"job": app.view(job)}, [
                        effect(
                            {"job_id": job["id"], "kind": "service_job"},
                            "write",
                            "committed",
                            f"queued job {job['id']}",
                        )
                    ]
                if operation == "get_job":
                    job = app.load(arguments.get("job_id", ""))
                    return {"job": app.view(job) if job is not None else None}, []
                if operation == "job_progress":
                    job = app.load(arguments.get("job_id", ""))
                    return {"progress": app.progress(job) if job is not None else None}, []
                if operation == "cancel_job":
                    job = app.cancel(arguments.get("job_id", ""))
                    return {"job": app.view(job) if job is not None else None}, []
                if operation == "retry_job":
                    job = app.retry(arguments.get("job_id", ""))
                    return {"job": app.view(job) if job is not None else None}, []
                if operation == "delete_job":
                    return {"deleted": bool(app.delete(arguments.get("job_id", "")))}, []
                if operation == "cleanup":
                    app.cleanup()
                    return {"cleaned": True}, []
            except (jc.OptionError, OSError, ValueError) as exc:
                raise ModuleError("InvalidConfig", str(exc)) from None
            raise ModuleError("UnknownOperation", operation)

        raise ModuleError("InvalidConfig", "unknown service_jobs role: " + str(self.role))
