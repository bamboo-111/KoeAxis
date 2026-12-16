"""Build `module-registry/ops/*` official contracts, catalog, plan-entry, and plan."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _digest(payload: dict) -> str:
    spec = importlib.util.spec_from_file_location("_host_contracts", ROOT / "host/contracts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.digest(payload)

OPS_DIR = "module-registry/ops/"
PROFILE_REL = OPS_DIR + "contracts-ops.json"
CATALOG_REL = OPS_DIR + "catalog-ops.json"
ENTRY_REL = OPS_DIR + "plan-entry-ops.json"
PLAN_REL = OPS_DIR + "plan-ops-v020.json"
VERSION = "0.2.0-ops"


def _write(rel: str, payload: dict) -> None:
    target = ROOT / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def _pkg_files(pkg: str) -> list[str]:
    base = ROOT / "modules/official" / pkg
    return sorted(
        p.relative_to(ROOT).as_posix()
        for p in base.iterdir()
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )


def build_ops_registry() -> dict:
    plan_doc = {
        "id": "OPS-V020-001",
        "version": "1",
        "entry": {"module_id": "entry.web_api", "operation_id": "status", "interface_version": VERSION},
        "profile": "ops-v020",
        "owner": "entry.web_api",
        "purpose": "Official operational runtime modules (WebUI, jobs, retry, retention, observe, distribution).",
    }
    _write(PLAN_REL, plan_doc)

    profile = {
        "profile": "ops-v020",
        "protocol_version": "0.1.0-draft",
        "interface_version": VERSION,
        "schema_dialect": "closed-object-v1: named types; JSON payloads on closed boundaries",
        "types": {
            "OperationRef": {"object": {"module_id": "id", "operation_id": "id", "interface_version": "id"}},
            "Identity": {"object": {"module_id": "id", "implementation_id": "id", "version": "id", "content_digest": "sha256"}},
            "ContentFile": {"object": {"path": "text", "sha256": "sha256"}},
            "Admission": {"enum": ["management", "temporary", "official", "retired"]},
            "UpdateLevel": {"enum": ["version_coexist", "drain_then_switch", "replace_worker", "restart_required"]},
            "ImplementationRecord": {
                "union": [
                    {
                        "object": {
                            "module_id": "id",
                            "implementation_id": "id",
                            "version": "id",
                            "content_digest": "sha256",
                            "admission": "Admission",
                            "source": "text",
                            "content_files": {"array": "ContentFile"},
                            "settings": "json",
                        }
                    },
                    {
                        "object": {
                            "module_id": "id",
                            "implementation_id": "id",
                            "version": "id",
                            "content_digest": "sha256",
                            "admission": "Admission",
                            "source": "text",
                            "content_files": {"array": "ContentFile"},
                            "settings": "json",
                            "update_level": "UpdateLevel",
                        }
                    },
                ]
            },
            "AssemblyManifest": {
                "union": [
                    {
                        "object": {
                            "binding_id": "id",
                            "implementations": {"array": "Identity"},
                            "root_operations": {"array": "OperationRef"},
                        }
                    },
                    {
                        "object": {
                            "binding_id": "id",
                            "implementations": {"array": "Identity"},
                            "root_operations": {"array": "OperationRef"},
                            "combination_status": {"enum": ["temporary", "official"]},
                        }
                    },
                ]
            },
            "ArtifactRef": {
                "object": {
                    "artifact_id": "id",
                    "locator": "text",
                    "representation": {"const": "application/json; charset=utf-8"},
                    "permissions": {"array": {"enum": ["read", "write"]}},
                    "content_identity": {"union": ["sha256", "null"]},
                    "state_owner": "id",
                    "writer_operation": "OperationRef",
                    "lifetime": {"const": "run"},
                }
            },
            "CallContext": {
                "object": {
                    "run_id": "id",
                    "call_id": "id",
                    "parent_call_id": {"union": ["id", "null"]},
                    "binding_id": "id",
                    "cancellation_ref": "null",
                    "trace_ref": "id",
                    "resource_scope_id": "id",
                }
            },
            "ConfigView": {"object": {"entries": "json", "provenance": {"array": "json"}, "evaluation_records": {"array": "json"}}},
            "CallEnvelope": {
                "object": {
                    "protocol_version": {"const": "0.1.0-draft"},
                    "target": "OperationRef",
                    "context": "CallContext",
                    "arguments": "json",
                    "config_view": "ConfigView",
                    "artifact_refs": {"array": "ArtifactRef"},
                    "resource_handles": {"array": "json"},
                }
            },
            "SideEffectRecord": {
                "object": {
                    "resource_ref": "json",
                    "operation": {"enum": ["read", "write"]},
                    "commit_state": {"enum": ["not_started", "committed", "partial", "unknown"]},
                    "observation": "text",
                    "evidence_ref": {"union": ["text", "null"]},
                }
            },
            "BusinessError": {
                "object": {
                    "category": "id",
                    "legacy_identity": "text",
                    "message": "text",
                    "cause_chain": {"array": "json"},
                    "partial_result": "json",
                    "effects": {"array": "SideEffectRecord"},
                }
            },
            "HostRejection": {
                "object": {
                    "code": {
                        "enum": [
                            "UNKNOWN_MODULE",
                            "UNKNOWN_OPERATION",
                            "VERSION_MISMATCH",
                            "BINDING_MISMATCH",
                            "UNDECLARED_DEPENDENCY",
                            "INVALID_ENVELOPE",
                            "CAPABILITY_DENIED",
                            "STALE_HANDLE",
                            "ADMISSION_MISMATCH",
                        ]
                    },
                    "execution_started": {"const": False},
                    "detail": "text",
                    "external_mapping": {"const": None},
                }
            },
        },
        "modules": {
            "entry.web_api": {
                "interface_version": VERSION,
                "operations": {
                    "status": {
                        "input": {"union": [{"object": {}}, {"object": {"plan_id": "text"}}]},
                        "output": {
                            "object": {
                                "status": "text",
                                "version": "id",
                                "official_ops_modules": {"array": "text"},
                                "stdlib_only_webui": {"enum": [True, False]},
                            }
                        },
                        "calls": [],
                        "files": {},
                        "host_capabilities": [],
                    },
                    "validate_bind": {
                        "input": {
                            "union": [
                                {"object": {"token": "text"}},
                                {
                                    "object": {
                                        "host": "text",
                                        "port": "json",
                                        "token": "text",
                                        "tls_cert": {"union": ["text", "null"]},
                                        "tls_key": {"union": ["text", "null"]},
                                    }
                                },
                            ]
                        },
                        "output": {"object": {"valid": {"enum": [True, False]}, "tls_required": {"enum": [True, False]}}},
                        "calls": [],
                        "files": {},
                        "host_capabilities": [],
                    },
                },
            },
            "service.jobs": {
                "interface_version": VERSION,
                "operations": {
                    "options": {"input": {"object": {"root": "text"}}, "output": {"object": {"options": "json"}}, "calls": [], "files": {}, "host_capabilities": []},
                    "list_jobs": {"input": {"object": {"root": "text"}}, "output": {"object": {"jobs": {"array": "json"}}}, "calls": [], "files": {}, "host_capabilities": []},
                    "create_job": {"input": {"object": {"root": "text", "body": "json"}}, "output": {"object": {"job": "json"}}, "calls": [], "files": {}, "host_capabilities": []},
                    "get_job": {"input": {"object": {"root": "text", "job_id": "text"}}, "output": {"object": {"job": "json"}}, "calls": [], "files": {}, "host_capabilities": []},
                    "job_progress": {"input": {"object": {"root": "text", "job_id": "text"}}, "output": {"object": {"progress": "json"}}, "calls": [], "files": {}, "host_capabilities": []},
                    "cancel_job": {"input": {"object": {"root": "text", "job_id": "text"}}, "output": {"object": {"job": "json"}}, "calls": [], "files": {}, "host_capabilities": []},
                    "retry_job": {"input": {"object": {"root": "text", "job_id": "text"}}, "output": {"object": {"job": "json"}}, "calls": [], "files": {}, "host_capabilities": []},
                    "delete_job": {"input": {"object": {"root": "text", "job_id": "text"}}, "output": {"object": {"deleted": {"enum": [True, False]}}}, "calls": [], "files": {}, "host_capabilities": []},
                    "cleanup": {"input": {"object": {"root": "text"}}, "output": {"object": {"cleaned": {"enum": [True, False]}}}, "calls": [], "files": {}, "host_capabilities": []},
                },
            },
            "observe": {
                "interface_version": VERSION,
                "operations": {
                    "sample_memory": {
                        "input": {
                            "union": [
                                {"object": {"pid": "json"}},
                                {"object": {"pid": "json", "proc_root": "text", "platform": "text"}},
                                {
                                    "object": {
                                        "pid": "json",
                                        "proc_root": "text",
                                        "cgroup_dir": {"union": ["text", "null"]},
                                        "stage_file": {"union": ["text", "null"]},
                                        "platform": {"union": ["text", "null"]},
                                    }
                                },
                            ]
                        },
                        "output": {"object": {"snapshot": "json"}},
                        "calls": [],
                        "files": {},
                        "host_capabilities": [],
                    },
                    "progress_snapshot": {
                        "input": {
                            "union": [
                                {"object": {"run_dir": "text"}},
                                {
                                    "object": {
                                        "run_dir": "text",
                                        "started_at": {"union": ["text", "null"]},
                                        "state": {"union": ["text", "null"]},
                                        "baseline": {"union": ["text", "null"]},
                                    }
                                },
                            ]
                        },
                        "output": {"object": {"snapshot": "json"}},
                        "calls": [],
                        "files": {},
                        "host_capabilities": [],
                    },
                },
            },
            "storage.retention": {
                "interface_version": VERSION,
                "operations": {
                    "purge_audio": {
                        "input": {
                            "union": [
                                {"object": {"root": "text"}},
                                {
                                    "object": {
                                        "root": "text",
                                        "ttl_hours": "json",
                                        "dry_run": {"enum": [True, False]},
                                        "exclusive_tree": {"enum": [True, False]},
                                    }
                                },
                            ]
                        },
                        "output": {"object": {"report": "json"}},
                        "calls": [],
                        "files": {},
                        "host_capabilities": [],
                    },
                },
            },
            "control.retry": {
                "interface_version": VERSION,
                "operations": {
                    "classify_failure": {
                        "input": {"object": {"returncode": "json", "report": "json"}},
                        "output": {"object": {"retryable": {"enum": [True, False]}, "reason": "text"}},
                        "calls": [],
                        "files": {},
                        "host_capabilities": [],
                    },
                    "next_delay": {
                        "input": {"object": {"attempt_index": "json", "base_delay": "json"}},
                        "output": {"object": {"delay_seconds": "json"}},
                        "calls": [],
                        "files": {},
                        "host_capabilities": [],
                    },
                },
            },
            "workflow.job": {
                "interface_version": VERSION,
                "operations": {
                    "run_job": {
                        "input": {
                            "union": [
                                {"object": {"config": "text", "output": "text", "dry_run": {"enum": [True, False]}}},
                                {"object": {"config": "text", "output": "text", "retries": "json", "delay": "json", "dry_run": {"enum": [True, False]}}},
                            ]
                        },
                        "output": {"object": {"summary": "json"}},
                        "calls": [f"control.retry/classify_failure@{VERSION}"],
                        "files": {},
                        "host_capabilities": [],
                    },
                },
            },
            "distribution": {
                "interface_version": VERSION,
                "operations": {
                    "audit_release": {
                        "input": {
                            "union": [
                                {"object": {}},
                                {"object": {"root": "text"}},
                                {"object": {"root": "text", "catalog": "text", "profile": "text", "legacy_root": {"union": ["text", "null"]}}},
                            ]
                        },
                        "output": {"object": {"report": "json"}},
                        "calls": [],
                        "files": {},
                        "host_capabilities": [],
                    },
                    "stage_release": {
                        "input": {
                            "union": [
                                {"object": {"stage": "text"}},
                                {"object": {"root": "text", "stage": "text", "archive": {"union": ["text", "null"]}}},
                                {"object": {"root": "text", "catalog": "text", "profile": "text", "legacy_root": {"union": ["text", "null"]}, "stage": "text", "archive": {"union": ["text", "null"]}}},
                            ]
                        },
                        "output": {"object": {"manifest": "json"}},
                        "calls": [],
                        "files": {},
                        "host_capabilities": [],
                    },
                    "build_linux_profile": {
                        "input": {
                            "union": [
                                {"object": {"pack_file": "text"}},
                                {"object": {"pack_file": "text", "root": "text"}},
                            ]
                        },
                        "output": {"object": {"distributions": "json"}},
                        "calls": [],
                        "files": {},
                        "host_capabilities": [],
                    },
                },
            },
        },
    }
    _write(PROFILE_REL, profile)

    common_base = [
        "host/__main__.py",
        "host/contracts.py",
        "host/runtime.py",
        PROFILE_REL,
        "modules/official/__init__.py",
        "modules/official/common/__init__.py",
        "modules/official/common/stage_runtime.py",
    ]

    download_files = [
        "modules/official/common/" + name + ".py"
        for name in ("config_helpers", "program_rules", "asr_data", "models", "storage", "text_utils")
    ] + [
        "modules/official/stage_export/review_bundle.py",
        "modules/official/stage_export/reference_diagnostic.py",
        "modules/official/resources_llm/program_content_v1.json",
        "modules/official/resources_llm/default_glossary.csv",
        "modules/official/resources_llm/glossary.py",
    ]
    specs = [
        (
            "entry.web_api",
            "official-entry-web-api",
            "entry_web_api",
            "modules/official/service_jobs/operations.py",
            [*_pkg_files("service_jobs"), *_pkg_files("observe"), *download_files, PLAN_REL],
        ),
        (
            "service.jobs",
            "official-service-jobs",
            "service_jobs",
            "modules/official/service_jobs/operations.py",
            [*_pkg_files("service_jobs"), *_pkg_files("observe"), *download_files],
        ),
        (
            "observe",
            "official-observe",
            "observe",
            "modules/official/observe/operations.py",
            _pkg_files("observe"),
        ),
        (
            "storage.retention",
            "official-storage-retention",
            "storage_retention",
            "modules/official/storage_retention/operations.py",
            _pkg_files("storage_retention"),
        ),
        (
            "control.retry",
            "official-control-retry",
            "control_retry",
            "modules/official/workflow_job/operations.py",
            _pkg_files("workflow_job"),
        ),
        (
            "workflow.job",
            "official-workflow-job",
            "workflow_job",
            "modules/official/workflow_job/operations.py",
            _pkg_files("workflow_job"),
        ),
        (
            "distribution",
            "official-distribution",
            "distribution",
            "modules/official/distribution/operations.py",
            _pkg_files("distribution"),
        ),
    ]

    records = []
    for module_id, impl_id, role, source, extra in specs:
        paths = sorted(set(common_base + [source] + extra))
        record = {
            "module_id": module_id,
            "implementation_id": impl_id,
            "version": VERSION,
            "admission": "official",
            "source": source,
            "content_files": [{"path": rel, "sha256": _sha(rel)} for rel in paths],
            "settings": {"role": role, "interface_version": VERSION},
        }
        record["content_digest"] = _digest({k: v for k, v in record.items() if k != "content_digest"})
        records.append(record)

    catalog = {
        "profile": "ops-v020",
        "admission": "official",
        "exemptions": [],
        "bootstrap": [[r["implementation_id"], VERSION] for r in records],
        "trusted_bootstrap": {
            "path": "host/__init__.py",
            "sha256": _sha("host/__init__.py"),
            "scope": "trusted interpreter entry",
        },
        "implementations": records,
    }
    _write(CATALOG_REL, catalog)
    _write(
        ENTRY_REL,
        {
            "plan": PLAN_REL,
            "profile": PROFILE_REL,
            "catalog": CATALOG_REL,
            "entry": {"module_id": "entry.web_api", "operation_id": "status", "interface_version": VERSION},
        },
    )
    return catalog


def main() -> int:
    catalog = build_ops_registry()
    print("official ops records:", len(catalog["implementations"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
