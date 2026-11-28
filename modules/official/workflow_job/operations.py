"""Official Host entrypoints for `control.retry` and `workflow.job` (`0.2.0-ops`)."""
from __future__ import annotations

import math

from host.contracts import ModuleError, ref, returned
from modules.official.common.stage_runtime import has_declared_call
from modules.official.workflow_job import job_runner, retry_policy

VERSION = "0.2.0-ops"


class Implementation:
    """Host module entrypoint supporting `control_retry` and `workflow_job` roles."""

    def __init__(self, settings):
        self.role = settings.get("role", "workflow_job")
        self.settings = settings
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation, arguments, api):
        if self.role == "control_retry":
            if operation == "classify_failure":
                code = arguments.get("returncode")
                if type(code) is not int:
                    raise ModuleError("InvalidConfig", "returncode must be an integer")
                report = arguments.get("report")
                if report is not None and not isinstance(report, dict):
                    raise ModuleError("InvalidConfig", "report must be a dict or null")
                return retry_policy.classify_failure(code, report), []
            if operation == "next_delay":
                try:
                    delay_seconds = retry_policy.next_delay(
                        arguments.get("attempt_index"),
                        arguments.get("base_delay"),
                    )
                except ValueError as exc:
                    raise ModuleError("InvalidConfig", str(exc)) from None
                return {"delay_seconds": delay_seconds}, []
            raise ModuleError("UnknownOperation", operation)

        if self.role == "workflow_job":
            if operation != "run_job":
                raise ModuleError("UnknownOperation", operation)
            config = arguments.get("config")
            output = arguments.get("output")
            retries = arguments.get("retries", 2)
            delay = arguments.get("delay", 1.0)
            dry_run = bool(arguments.get("dry_run", False))
            if not isinstance(config, str) or not config:
                raise ModuleError("InvalidConfig", "config must be a non-empty string")
            if dry_run:
                if not isinstance(output, str) or not job_runner.OUTPUT.fullmatch(output):
                    return {"summary": {"status": "failed", "reason": "invalid_output", "attempts": 0}}, []
                if (
                    type(retries) is not int
                    or retries < 0
                    or isinstance(delay, bool)
                    or not isinstance(delay, (int, float))
                    or not math.isfinite(delay)
                    or delay < 0
                ):
                    return {"summary": {"status": "failed", "reason": "invalid_retry_options", "attempts": 0}}, []
                return {
                    "summary": {
                        "status": "validated",
                        "reason": "dry_run",
                        "attempts": 0,
                        "launch": str(job_runner.LAUNCH),
                    }
                }, []

            classifier = None
            if has_declared_call(api, "control.retry/classify_failure"):
                def _call_classifier(returncode, report):
                    res = api.call(
                        ref("control.retry", "classify_failure", self.interface_version),
                        {"returncode": returncode, "report": report},
                    )
                    return returned(res)["reason"] == "non_retryable"

                classifier = _call_classifier

            summary = job_runner.run_job(
                config,
                output,
                retries=retries,
                delay=delay,
                retry_classifier=classifier,
            )
            return {"summary": summary}, []

        raise ModuleError("InvalidConfig", "unknown workflow_job role: " + str(self.role))
