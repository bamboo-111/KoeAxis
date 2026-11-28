"""Phase 5 verification: controlled versioned hot-update closed loop (STD-21 ~ STD-23)."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ISO_SITE = ROOT / "module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages"
for p in (str(ISO_SITE), str(ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import host as _host  # noqa: E402, F401  (requires python -B)
from host.contracts import ModuleError, identity, ref, returned  # noqa: E402
from host.runtime import Host  # noqa: E402
from modules.official.resources_llm.prompts import resolve_translate_prompt  # noqa: E402
from modules.official.service_jobs.hot_update import HotUpdateCoordinator  # noqa: E402
from modules.official.service_jobs.jobs_service import App  # noqa: E402

MGMT_VER = "0.2.0-mgmt"
HOT_VER = "0.2.0-hot"
FORBIDDEN_STATIC = ("qwen_asr", "optimizer", "modules.temporary")


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_digest(record: dict) -> str:
    encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class _BarrierRegistry:
    """Thread barriers indexed by test token so Host-executed module code can pause mid-flight."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._barriers: dict[str, tuple[threading.Event, threading.Event]] = {}

    def register(self, key: str) -> tuple[threading.Event, threading.Event]:
        started = threading.Event()
        release = threading.Event()
        with self._lock:
            self._barriers[key] = (started, release)
        return started, release

    def get(self, key: str) -> tuple[threading.Event, threading.Event] | None:
        with self._lock:
            return self._barriers.get(key)

    def clear(self) -> None:
        with self._lock:
            self._barriers.clear()


_existing_mod = sys.modules.get("tests.test_phase5_hot_update") or sys.modules.get("test_phase5_hot_update")
_BARRIERS = getattr(_existing_mod, "_BARRIERS", None) or _BarrierRegistry()


class Phase5HotUpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        _BARRIERS.clear()
        self.tmp = tempfile.TemporaryDirectory(prefix="kax-phase5-", dir=os.environ.get("PI_SCRATCH_DIR"))
        self.project = Path(self.tmp.name)
        for rel in ("host/__init__.py", "host/__main__.py", "host/contracts.py", "host/runtime.py"):
            dest = self.project / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dest)
        shutil.copytree(ROOT / "modules/management", self.project / "modules/management")
        shutil.copytree(ROOT / "modules/official/resource_runtime", self.project / "modules/official/resource_runtime")
        shutil.copy2(ROOT / "modules/official/__init__.py", self.project / "modules/official/__init__.py")
        shutil.copytree(ROOT / "modules/official/common", self.project / "modules/official/common")
        shutil.copytree(ROOT / "modules/official/config_runtime", self.project / "modules/official/config_runtime")
        shutil.copytree(ROOT / "modules/official/resources_llm", self.project / "modules/official/resources_llm")

        self.plan_rel = "module-registry/ops/plan-hot-update-test.json"
        self.profile_rel = "module-registry/management/contracts-hot-update-test.json"
        self.catalog_rel = "module-registry/management/catalog-hot-update-test.json"
        self._prepare_host()

    def tearDown(self) -> None:
        _BARRIERS.clear()
        try:
            self.host.end_runs()
        finally:
            self.tmp.cleanup()

    def _write_text(self, rel: str, text: str) -> None:
        p = self.project / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")

    def _write_json(self, rel: str, data: dict) -> None:
        p = self.project / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="\n") as s:
            json.dump(data, s, ensure_ascii=False, indent=2)
            s.write("\n")

    def _make_record(
        self,
        module_id: str,
        impl_id: str,
        version: str,
        admission: str,
        source: str,
        *,
        settings: dict | None = None,
        update_level: str = "version_coexist",
        extra_files: tuple[str, ...] = (),
    ) -> dict:
        files = [
            "host/__main__.py",
            "host/contracts.py",
            "host/runtime.py",
            self.profile_rel,
            source,
            *extra_files,
        ]
        rec = {
            "module_id": module_id,
            "implementation_id": impl_id,
            "version": version,
            "admission": admission,
            "source": source,
            "content_files": [
                {"path": p, "sha256": _sha_bytes((self.project / p).read_bytes())}
                for p in files
            ],
            "settings": {} if settings is None else settings,
            "update_level": update_level,
        }
        rec["content_digest"] = _json_digest(rec)
        return rec

    def _prepare_host(self) -> None:
        profile = json.loads((ROOT / "module-registry/management/contracts-management.json").read_text("utf-8"))
        profile["profile"] = "hot-update-phase5-v1"
        profile["modules"]["prompt.translate"] = {
            "interface_version": HOT_VER,
            "operations": {
                "resolve": {
                    "input": {"object": {"target_language": "text"}},
                    "output": {"object": {"version": "text", "prompt_path": "text", "sha256": "sha256", "marker": "text"}},
                    "calls": [],
                    "files": {},
                    "host_capabilities": [],
                    "resource_handles": [],
                }
            },
        }
        profile["modules"]["workflow.translate_job"] = {
            "interface_version": HOT_VER,
            "operations": {
                "execute": {
                    "input": {
                        "object": {
                            "job_tag": "text",
                            "barrier_key": "text",
                            "artifact_rel": "text",
                        }
                    },
                    "output": {
                        "object": {
                            "impl_version": "text",
                            "step1_sha256": "sha256",
                            "step2_sha256": "sha256",
                            "step1_version": "text",
                            "step2_version": "text",
                            "artifact_path": "text",
                        }
                    },
                    "calls": [f"prompt.translate/resolve@{HOT_VER}"],
                    "files": {},
                    "host_capabilities": [],
                    "resource_handles": [],
                }
            },
        }
        profile["modules"]["resource.execution"] = {
            "interface_version": HOT_VER,
            "operations": {
                "acquire_lock": {
                    "input": {"object": {"lock_rel": "text"}},
                    "output": {"object": {"token": "text", "lock_path": "text"}},
                    "calls": [],
                    "files": {},
                    "host_capabilities": [],
                    "resource_handles": [
                        {
                            "access": "resource_handle",
                            "owner": "resource.execution",
                            "kind": "execution_lock",
                            "scopes": ["run"],
                            "actions": ["create", "release"],
                        }
                    ],
                },
                "release_lock": {
                    "input": {"object": {"token": "text"}},
                    "output": {"object": {"released": "json"}},
                    "calls": [],
                    "files": {},
                    "host_capabilities": [],
                    "resource_handles": [
                        {
                            "access": "resource_handle",
                            "owner": "resource.execution",
                            "kind": "execution_lock",
                            "scopes": ["run"],
                            "actions": ["release"],
                        }
                    ],
                },
            },
        }
        profile["modules"]["resource.models"] = {
            "interface_version": HOT_VER,
            "operations": {
                "acquire_worker": {
                    "input": {"object": {}},
                    "output": {"object": {"token": "text"}},
                    "calls": [],
                    "files": {},
                    "host_capabilities": [],
                    "resource_handles": [
                        {
                            "access": "resource_handle",
                            "owner": "resource.models",
                            "kind": "stage_worker",
                            "scopes": ["run"],
                            "actions": ["create", "release"],
                        }
                    ],
                },
                "release_worker": {
                    "input": {"object": {"token": "text"}},
                    "output": {"object": {"released": "json"}},
                    "calls": [],
                    "files": {},
                    "host_capabilities": [],
                    "resource_handles": [
                        {
                            "access": "resource_handle",
                            "owner": "resource.models",
                            "kind": "stage_worker",
                            "scopes": ["run"],
                            "actions": ["release"],
                        }
                    ],
                },
            },
        }

        self.entry = ref("assembly", "query_active", MGMT_VER)
        self._write_json(self.plan_rel, {"id": "HOT-UPDATE-PHASE5", "entry": self.entry})
        self._write_json(self.profile_rel, profile)

        self._write_text(
            "modules/official/prompt_hot/operations.py",
            "from modules.official.resources_llm.prompts import resolve_translate_prompt\n"
            "\n"
            "class Implementation:\n"
            "    def __init__(self, settings):\n"
            "        self.version = settings['prompt_version']\n"
            "        self.marker = settings.get('marker', self.version)\n"
            "\n"
            "    def invoke(self, operation, arguments, api):\n"
            "        resolved = resolve_translate_prompt(\n"
            "            version=self.version,\n"
            "            target_language=arguments['target_language'],\n"
            "        )\n"
            "        return {\n"
            "            'version': resolved['version'],\n"
            "            'prompt_path': resolved['prompt_path'],\n"
            "            'sha256': resolved['sha256'],\n"
            "            'marker': self.marker,\n"
            "        }, []\n",
        )

        self._write_text(
            "modules/official/workflow_hot/operations.py",
            "import json\n"
            "from pathlib import Path\n"
            "from host.contracts import effect, ref, returned\n"
            "import sys\n"
            "_mod = sys.modules.get('test_phase5_hot_update') or sys.modules.get('tests.test_phase5_hot_update')\n"
            "if _mod is None:\n"
            "    from tests import test_phase5_hot_update as _mod\n"
            "_BARRIERS = _mod._BARRIERS\n"
            "\n"
            "class Implementation:\n"
            "    def __init__(self, settings):\n"
            "        self.impl_version = settings['impl_version']\n"
            "\n"
            "    def invoke(self, operation, arguments, api):\n"
            "        target = ref('prompt.translate', 'resolve', '0.2.0-hot')\n"
            "        step1 = returned(api.call(target, {'target_language': '简体中文'}))\n"
            "        barrier_key = arguments['barrier_key']\n"
            "        pair = _BARRIERS.get(barrier_key)\n"
            "        if pair is not None:\n"
            "            started, release = pair\n"
            "            started.set()\n"
            "            release.wait(timeout=10.0)\n"
            "        step2 = returned(api.call(target, {'target_language': '简体中文'}))\n"
            "        out_path = api._host.output / arguments['artifact_rel']\n"
            "        out_path.parent.mkdir(parents=True, exist_ok=True)\n"
            "        payload = {\n"
            "            'job_tag': arguments['job_tag'],\n"
            "            'binding_id': api.context['binding_id'],\n"
            "            'impl_version': self.impl_version,\n"
            "            'step1_version': step1['version'],\n"
            "            'step2_version': step2['version'],\n"
            "            'step1_sha256': step1['sha256'],\n"
            "            'step2_sha256': step2['sha256'],\n"
            "            'marker': step2['marker'],\n"
            "        }\n"
            "        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\\n', encoding='utf-8', newline='\\n')\n"
            "        eff = effect({'artifact': arguments['artifact_rel']}, 'write', 'committed', f\"wrote {arguments['artifact_rel']}\")\n"
            "        return {\n"
            "            'impl_version': self.impl_version,\n"
            "            'step1_sha256': step1['sha256'],\n"
            "            'step2_sha256': step2['sha256'],\n"
            "            'step1_version': step1['version'],\n"
            "            'step2_version': step2['version'],\n"
            "            'artifact_path': str(out_path),\n"
            "        }, [eff]\n",
        )

        self._write_text(
            "modules/official/resource_hot/operations.py",
            "class Implementation:\n"
            "    def __init__(self, settings):\n"
            "        self.role = settings['role']\n"
            "\n"
            "    def invoke(self, operation, arguments, api):\n"
            "        if self.role == 'execution':\n"
            "            if operation == 'acquire_lock':\n"
            "                token = api.resource_create('execution_lock', 'run', {'path': arguments['lock_rel'], 'timeout_seconds': 5})\n"
            "                status = api._host.resources.records[token]['id']\n"
            "                return {'token': status, 'lock_path': arguments['lock_rel']}, []\n"
            "            if operation == 'release_lock':\n"
            "                rec = api.resource_release(arguments['token'])\n"
            "                return {'released': rec['state'] == 'released'}, []\n"
            "        if self.role == 'models':\n"
            "            if operation == 'acquire_worker':\n"
            "                token = api.resource_create('stage_worker', 'run', {})\n"
            "                return {'token': token}, []\n"
            "            if operation == 'release_worker':\n"
            "                rec = api.resource_release(arguments['token'])\n"
            "                return {'released': rec['state'] == 'released'}, []\n"
            "        raise RuntimeError('unknown role/operation')\n",
        )

        rec_reg = self._make_record(
            "module.registry",
            "mgmt-module-registry",
            "0.2.0",
            "management",
            "modules/management/registry/operations.py",
            update_level="restart_required",
        )
        rec_asm = self._make_record(
            "assembly",
            "mgmt-assembly",
            "0.2.0",
            "management",
            "modules/management/assembly/operations.py",
            update_level="restart_required",
            extra_files=(self.plan_rel,),
        )
        rec_sto = self._make_record(
            "storage.artifacts",
            "mgmt-storage-artifacts",
            "0.2.0",
            "management",
            "modules/management/storage/operations.py",
            update_level="restart_required",
        )
        self.mgmt_records = [rec_reg, rec_asm, rec_sto]
        self._write_json(
            self.catalog_rel,
            {
                "profile": "hot-update-phase5-v1",
                "admission": "management",
                "bootstrap": [
                    ["mgmt-module-registry", "0.2.0"],
                    ["mgmt-assembly", "0.2.0"],
                    ["mgmt-storage-artifacts", "0.2.0"],
                ],
                "implementations": self.mgmt_records,
            },
        )
        self._write_json(
            "module-registry/plans.json",
            {
                "plans": [
                    {
                        "plan": self.plan_rel,
                        "profile": self.profile_rel,
                        "catalog": self.catalog_rel,
                        "entry": self.entry,
                    }
                ]
            },
        )

        self.host = Host(
            self.project,
            "runs/experiments/PHASE5-HOT-01",
            {
                "plan": self.plan_rel,
                "profile": self.profile_rel,
                "catalog": self.catalog_rel,
                "entry": self.entry,
            },
        )
        mgmt_roots = [
            ref("module.registry", op, MGMT_VER)
            for op in ("register_implementation", "query_binding", "promote_implementation", "retire_implementation")
        ] + [
            ref("assembly", op, MGMT_VER)
            for op in ("validate_manifest", "load_combination", "activate_combination", "query_active", "unload_combination")
        ]
        self.host.bindings["bootstrap"]["root_operations"].extend(mgmt_roots)
        self.coordinator = HotUpdateCoordinator(self.host, {"run_id": "bootstrap-run", "binding_id": "bootstrap"})
        # Seed storage.artifacts in module.registry so manifests remain self-contained if needed.
        self.coordinator._call_mgmt("module.registry", "register_implementation", {"record": rec_sto})

    def _build_combo(
        self,
        binding_id: str,
        prompt_ver: str,
        impl_ver_tag: str,
        *,
        prompt_update_level: str = "version_coexist",
        workflow_update_level: str = "version_coexist",
    ) -> tuple[list[dict], dict]:
        rec_prompt = self._make_record(
            "prompt.translate",
            "official-prompt-translate",
            f"1.{prompt_ver[-1]}.0-{binding_id}",
            "official",
            "modules/official/prompt_hot/operations.py",
            settings={"prompt_version": prompt_ver, "marker": f"prompt-{prompt_ver}"},
            update_level=prompt_update_level,
        )
        rec_workflow = self._make_record(
            "workflow.translate_job",
            "official-workflow-translate-job",
            f"1.{prompt_ver[-1]}.0-{binding_id}",
            "official",
            "modules/official/workflow_hot/operations.py",
            settings={"impl_version": impl_ver_tag},
            update_level=workflow_update_level,
        )
        rec_exec = self._make_record(
            "resource.execution",
            "official-resource-execution-hot",
            "1.0.0",
            "official",
            "modules/official/resource_hot/operations.py",
            settings={"role": "execution"},
            update_level="version_coexist",
        )
        rec_models = self._make_record(
            "resource.models",
            "official-resource-models-hot",
            "1.0.0",
            "official",
            "modules/official/resource_hot/operations.py",
            settings={"role": "models"},
            update_level="version_coexist",
        )
        records = [rec_prompt, rec_workflow, rec_exec, rec_models]
        manifest = {
            "binding_id": binding_id,
            "combination_status": "official",
            "implementations": [identity(r) for r in records],
            "root_operations": [
                ref("workflow.translate_job", "execute", HOT_VER),
                ref("resource.execution", "acquire_lock", HOT_VER),
                ref("resource.execution", "release_lock", HOT_VER),
                ref("resource.models", "acquire_worker", HOT_VER),
                ref("resource.models", "release_worker", HOT_VER),
            ],
        }
        return records, manifest

    def test_task_boundary_hot_swap_concurrent_no_drift_unload_and_non_destructive_rollback(self) -> None:
        v1_sha = resolve_translate_prompt("v1", target_language="简体中文")["sha256"]
        v2_sha = resolve_translate_prompt("v2", target_language="简体中文")["sha256"]
        self.assertNotEqual(v1_sha, v2_sha)

        recs_v1, man_v1 = self._build_combo("combo-v1", "v1", "workflow-v1")
        recs_v2, man_v2 = self._build_combo("combo-v2", "v2", "workflow-v2")
        self.coordinator.register_and_install(recs_v1, man_v1)
        self.coordinator.switch_to("combo-v1")

        task_a = self.coordinator.start_task("task-a")
        started_a, release_a = _BARRIERS.register("barrier-task-a")
        task_a_result: list[dict] = []
        task_a_errors: list[BaseException] = []

        def _run_task_a() -> None:
            try:
                res = self.coordinator.invoke_in_task(
                    task_a,
                    ref("workflow.translate_job", "execute", HOT_VER),
                    {"job_tag": "job-A", "barrier_key": "barrier-task-a", "artifact_rel": "outputs/task_a.json"},
                )
                task_a_result.append(res)
            except BaseException as exc:  # pragma: no cover - defensive test collector
                task_a_errors.append(exc)

        thread_a = threading.Thread(target=_run_task_a, daemon=True)
        thread_a.start()
        self.assertTrue(started_a.wait(timeout=5.0), "Task A did not reach mid-flight barrier")

        # While Task A is actively inside step 1 -> step 2 gap on V1, management loads & activates V2.
        try:
            self.coordinator.register_and_install(recs_v2, man_v2)
            switched = self.coordinator.switch_to("combo-v2")
            self.assertEqual(switched["active_binding_id"], "combo-v2")
            self.assertEqual(switched["previous_binding_id"], "combo-v1")
            self.assertEqual(self.coordinator.active_binding_id(), "combo-v2")

            # Unload of V1 while Task A is mid-call MUST be rejected.
            with self.assertRaises(ModuleError) as unload_err1:
                self.coordinator.unload("combo-v1")
            self.assertEqual(unload_err1.exception.error["category"], "PermissionDenied")

            # New Task B binds automatically to V2 and finishes end-to-end.
            task_b = self.coordinator.start_task("task-b")
            self.assertEqual(task_b["binding_id"], "combo-v2")
            res_b = returned(
                self.coordinator.invoke_in_task(
                    task_b,
                    ref("workflow.translate_job", "execute", HOT_VER),
                    {"job_tag": "job-B", "barrier_key": "none", "artifact_rel": "outputs/task_b.json"},
                )
            )
            self.assertEqual(res_b["impl_version"], "workflow-v2")
            self.assertEqual(res_b["step1_version"], "v2")
            self.assertEqual(res_b["step2_version"], "v2")
            self.assertEqual(res_b["step1_sha256"], v2_sha)
            self.assertEqual(res_b["step2_sha256"], v2_sha)
            self.coordinator.finish_task("task-b")
        finally:
            release_a.set()

        thread_a.join(timeout=5.0)
        self.assertFalse(thread_a.is_alive())
        self.assertEqual(task_a_errors, [])
        res_a = returned(task_a_result[0])
        self.assertEqual(res_a["impl_version"], "workflow-v1")
        self.assertEqual(res_a["step1_version"], "v1")
        self.assertEqual(res_a["step2_version"], "v1")
        self.assertEqual(res_a["step1_sha256"], v1_sha)
        self.assertEqual(res_a["step2_sha256"], v1_sha)

        # Even after Task A's call returns, end_run has not yet closed Task A -> unload MUST still fail.
        with self.assertRaises(ModuleError) as unload_err2:
            self.coordinator.unload("combo-v1")
        self.assertEqual(unload_err2.exception.error["category"], "PermissionDenied")

        # Once Task A finishes cleanly, unloading V1 succeeds and evicts V1-only instances.
        v1_only_digests = {r["content_digest"] for r in recs_v1[:2]}
        self.assertTrue(v1_only_digests.issubset(set(self.host.instances)))
        self.coordinator.finish_task("task-a")
        unloaded = self.coordinator.unload("combo-v1")
        self.assertTrue(unloaded["unloaded"])
        self.assertTrue(self.host.binding_status("combo-v1")["unloaded"])
        self.assertEqual(v1_only_digests & set(self.host.instances), set())

        # Capture exact bytes of Task A and Task B on-disk artifacts before rollback (STD-23).
        art_a = Path(res_a["artifact_path"])
        art_b = Path(res_b["artifact_path"])
        bytes_a_before = art_a.read_bytes()
        bytes_b_before = art_b.read_bytes()

        # Roll back to V1: future Task C runs on V1 while Task A/B artifacts stay untouched.
        rb = self.coordinator.rollback_to("combo-v1")
        self.assertTrue(rb["reinstalled"])
        self.assertTrue(rb["artifacts_untouched"])
        self.assertEqual(rb["rolled_back_to"], "combo-v1")
        self.assertEqual(rb["active_binding_id"], "combo-v1-rollback-1")

        task_c = self.coordinator.start_task("task-c")
        self.assertEqual(task_c["binding_id"], "combo-v1-rollback-1")
        res_c = returned(
            self.coordinator.invoke_in_task(
                task_c,
                ref("workflow.translate_job", "execute", HOT_VER),
                {"job_tag": "job-C", "barrier_key": "none", "artifact_rel": "outputs/task_c.json"},
            )
        )
        self.assertEqual(res_c["impl_version"], "workflow-v1")
        self.assertEqual(res_c["step1_sha256"], v1_sha)
        self.assertEqual(res_c["step2_sha256"], v1_sha)
        self.coordinator.finish_task("task-c")

        self.assertEqual(art_a.read_bytes(), bytes_a_before)
        self.assertEqual(art_b.read_bytes(), bytes_b_before)

    def test_resource_handle_retention_blocks_finish_and_unload(self) -> None:
        recs_v1, man_v1 = self._build_combo("combo-res-v1", "v1", "workflow-v1")
        recs_v2, man_v2 = self._build_combo("combo-res-v2", "v2", "workflow-v2")
        self.coordinator.register_and_install(recs_v1, man_v1)
        self.coordinator.switch_to("combo-res-v1")
        self.coordinator.register_and_install(recs_v2, man_v2)

        task = self.coordinator.start_task("task-res-1")
        lock_out = returned(
            self.coordinator.invoke_in_task(
                task,
                ref("resource.execution", "acquire_lock", HOT_VER),
                {"lock_rel": "locks/task-res-1.lock"},
            )
        )
        worker_out = returned(
            self.coordinator.invoke_in_task(
                task,
                ref("resource.models", "acquire_worker", HOT_VER),
                {},
            )
        )
        self.assertEqual(len(self.coordinator.active_resource_handles("task-res-1")), 2)

        # Switch active combination to V2 while Task 1 still holds run-scoped lock + worker handles.
        self.coordinator.switch_to("combo-res-v2")
        with self.assertRaises(ModuleError) as busy_err:
            self.coordinator.finish_task("task-res-1")
        self.assertEqual(busy_err.exception.error["category"], "ResourceBusy")
        with self.assertRaises(ModuleError) as unload_err:
            self.coordinator.unload("combo-res-v1")
        self.assertEqual(unload_err.exception.error["category"], "PermissionDenied")

        # Release both handles -> finish_task and unload now succeed cleanly.
        self.assertTrue(
            returned(
                self.coordinator.invoke_in_task(
                    task,
                    ref("resource.execution", "release_lock", HOT_VER),
                    {"token": lock_out["token"]},
                )
            )["released"]
        )
        self.assertTrue(
            returned(
                self.coordinator.invoke_in_task(
                    task,
                    ref("resource.models", "release_worker", HOT_VER),
                    {"token": worker_out["token"]},
                )
            )["released"]
        )
        self.assertEqual(self.coordinator.active_resource_handles("task-res-1"), [])
        self.coordinator.finish_task("task-res-1")
        self.assertTrue(self.coordinator.unload("combo-res-v1")["unloaded"])

    def test_std22_four_update_levels(self) -> None:
        # 1. version_coexist
        recs_v1, man_v1 = self._build_combo("lvl-v1", "v1", "w-v1", prompt_update_level="version_coexist")
        recs_co, man_co = self._build_combo("lvl-coexist", "v2", "w-co", prompt_update_level="version_coexist")
        self.coordinator.register_and_install(recs_v1, man_v1)
        self.coordinator.switch_to("lvl-v1")
        self.coordinator.register_and_install(recs_co, man_co)

        t1 = self.coordinator.start_task("lvl-run-1")
        sw_co = self.coordinator.switch_to("lvl-coexist")
        self.assertEqual(sw_co["update_level"], "version_coexist")
        self.coordinator.finish_task("lvl-run-1")

        # 2. drain_then_switch: refuses while active run exists, succeeds after drain (with background release)
        recs_dr, man_dr = self._build_combo("lvl-drain", "v1", "w-dr", prompt_update_level="drain_then_switch")
        self.coordinator.register_and_install(recs_dr, man_dr)
        self.coordinator.start_task("lvl-run-2")
        with self.assertRaises(ModuleError) as drain_err:
            self.coordinator.switch_to("lvl-drain", wait_timeout=0.0)
        self.assertEqual(drain_err.exception.error["category"], "DrainRequired")

        def _finish_soon() -> None:
            threading.Event().wait(0.05)
            self.coordinator.finish_task("lvl-run-2")

        finisher = threading.Thread(target=_finish_soon, daemon=True)
        finisher.start()
        sw_dr = self.coordinator.switch_to("lvl-drain", wait_timeout=2.0)
        finisher.join(timeout=2.0)
        self.assertEqual(sw_dr["update_level"], "drain_then_switch")

        # 3. replace_worker: requires worker replacement callback / flag
        recs_rw, man_rw = self._build_combo("lvl-worker", "v2", "w-rw", prompt_update_level="replace_worker")
        self.coordinator.register_and_install(recs_rw, man_rw)
        with self.assertRaises(ModuleError) as rw_err:
            self.coordinator.switch_to("lvl-worker")
        self.assertEqual(rw_err.exception.error["category"], "WorkerReplaceRequired")

        replacements: list[tuple[str | None, str]] = []
        self.coordinator.worker_replacer = lambda prev, nxt: replacements.append((prev, nxt))
        sw_rw = self.coordinator.switch_to("lvl-worker")
        self.assertEqual(sw_rw["update_level"], "replace_worker")
        self.assertEqual(sw_rw["worker_epoch"], 2)
        self.assertEqual(replacements, [("lvl-drain", "lvl-worker")])

        # 4. restart_required: forbids in-process hot switch even when idle
        recs_rr, man_rr = self._build_combo("lvl-restart", "v1", "w-rr", prompt_update_level="restart_required")
        self.coordinator.register_and_install(recs_rr, man_rr)
        with self.assertRaises(ModuleError) as rr_err:
            self.coordinator.switch_to("lvl-restart")
        self.assertEqual(rr_err.exception.error["category"], "RestartRequired")

    def test_service_jobs_app_host_runner_live_hot_update_and_rollback(self) -> None:
        recs_v1, man_v1 = self._build_combo("srv-v1", "v1", "service-v1")
        recs_v2, man_v2 = self._build_combo("srv-v2", "v2", "service-v2")
        self.coordinator.register_and_install(recs_v1, man_v1)
        self.coordinator.switch_to("srv-v1")

        web_root = self.project / "webui-workspace"
        (web_root / "input").mkdir(parents=True)
        enroll = web_root / "input/e.json"
        enroll.write_text(
            json.dumps({"model": "r", "weights": "w", "hop": 0.4, "members": {"A": [1.0, 0.0]}}),
            encoding="utf-8",
            newline="\n",
        )
        (web_root / "job-config.json").write_text(
            json.dumps({"plan_id": "CHAIN-READY-001", "config": {"media": "/m", "enrollment": str(enroll)}}),
            encoding="utf-8",
            newline="\n",
        )

        def _execute_service_job(coord: HotUpdateCoordinator, task: dict, job: dict, config_path: Path, out_dir: Path) -> int:
            res = returned(
                coord.invoke_in_task(
                    task,
                    ref("workflow.translate_job", "execute", HOT_VER),
                    {
                        "job_tag": job["id"],
                        "barrier_key": job["media_upload"],
                        "artifact_rel": f"jobs/{job['id']}.json",
                    },
                )
            )
            srt = out_dir / "work/export/subtitles.srt"
            srt.parent.mkdir(parents=True, exist_ok=True)
            srt.write_text(
                f"1\n00:00:00,000 --> 00:00:01,000\n{res['impl_version']}:{res['step2_version']}:{res['step2_sha256']}\n",
                encoding="utf-8",
                newline="\n",
            )
            return 0

        app = App(
            web_root,
            "t" * 32,
            host_runner=self.coordinator.make_host_runner(_execute_service_job),
            start_worker=False,
        )

        upload_seq = 0

        def _make_upload() -> str:
            nonlocal upload_seq
            upload_seq += 1
            up_id = f"20261125-00000{upload_seq}-abcdef"
            up_dir = app.uploads / up_id
            up_dir.mkdir(parents=True, exist_ok=True)
            (up_dir / "media.wav").write_bytes(b"RIFF0000")
            return up_id

        up_a = _make_upload()
        job_a = app.create_job(
            {
                "media_upload": up_a,
                "speaker_mode": "preset",
                "preset_speakers": "理名",
                "prompt_version": "v1",
                "confirm_cost": True,
            }
        )
        started_a, release_a = _BARRIERS.register(up_a)
        thread_a = threading.Thread(target=app.run, args=(job_a,), daemon=True)
        thread_a.start()
        self.assertTrue(started_a.wait(timeout=5.0))

        try:
            self.coordinator.register_and_install(recs_v2, man_v2)
            self.coordinator.switch_to("srv-v2")
            job_b = app.create_job(
                {
                    "media_upload": _make_upload(),
                    "speaker_mode": "preset",
                    "preset_speakers": "理名",
                    "prompt_version": "v2",
                    "confirm_cost": True,
                }
            )
            app.run(job_b)
        finally:
            release_a.set()

        thread_a.join(timeout=5.0)
        self.assertFalse(thread_a.is_alive())

        loaded_a = app.load(job_a["id"])
        loaded_b = app.load(job_b["id"])
        self.assertEqual(loaded_a["state"], "completed")
        self.assertEqual(loaded_b["state"], "completed")

        srt_a = web_root / loaded_a["run_dir"] / "work/export/subtitles.srt"
        srt_b = web_root / loaded_b["run_dir"] / "work/export/subtitles.srt"
        self.assertIn("service-v1:v1:", srt_a.read_text(encoding="utf-8"))
        self.assertIn("service-v2:v2:", srt_b.read_text(encoding="utf-8"))
        srt_a_bytes = srt_a.read_bytes()
        srt_b_bytes = srt_b.read_bytes()

        self.assertTrue(self.coordinator.unload("srv-v1")["unloaded"])
        self.coordinator.rollback_to("srv-v1")

        job_c = app.create_job(
            {
                "media_upload": _make_upload(),
                "speaker_mode": "preset",
                "preset_speakers": "理名",
                "prompt_version": "v1",
                "confirm_cost": True,
            }
        )
        app.run(job_c)
        loaded_c = app.load(job_c["id"])
        self.assertEqual(loaded_c["state"], "completed")
        srt_c = web_root / loaded_c["run_dir"] / "work/export/subtitles.srt"
        self.assertIn("service-v1:v1:", srt_c.read_text(encoding="utf-8"))
        self.assertEqual(srt_a.read_bytes(), srt_a_bytes)
        self.assertEqual(srt_b.read_bytes(), srt_b_bytes)

    def test_official_hot_update_module_purity(self) -> None:
        hot_py = ROOT / "modules/official/service_jobs/hot_update.py"
        self.assertTrue(hot_py.is_file())
        tree = ast.parse(hot_py.read_text(encoding="utf-8-sig"), filename=str(hot_py))
        hits: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == r or alias.name.startswith(r + ".") for r in FORBIDDEN_STATIC):
                        hits.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if any(node.module == r or node.module.startswith(r + ".") for r in FORBIDDEN_STATIC):
                    hits.append(node.module)
        self.assertEqual(hits, [])

        ops_cat = json.loads((ROOT / "module-registry/ops/catalog-ops.json").read_text(encoding="utf-8"))
        self.assertEqual(ops_cat["admission"], "official")
        by_id = {rec["module_id"]: rec for rec in ops_cat["implementations"]}
        hot_sha = _sha_bytes(hot_py.read_bytes())
        for mod_id in ("entry.web_api", "service.jobs"):
            files = {cf["path"]: cf["sha256"] for cf in by_id[mod_id]["content_files"]}
            self.assertEqual(files.get("modules/official/service_jobs/hot_update.py"), hot_sha)


if __name__ == "__main__":
    unittest.main()
