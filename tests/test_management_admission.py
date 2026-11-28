"""End-to-end management tests via Host 0.2.0: STD-18 promotion, task-boundary hot swap, and STD-19 retirement."""
import hashlib
import json
import os
import pathlib
import shutil
import tempfile
import unittest

import host as _host  # noqa: E402  (requires python -B)
from host.contracts import EMPTY_CONFIG, identity, ref, returned
from host.runtime import Host

ROOT = pathlib.Path(__file__).resolve().parents[1]
MGMT_VER = "0.2.0-mgmt"
SVC_VER = "0.1.0-svc"


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _json_digest(record):
    encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ManagementAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="kax-mgmt-", dir=os.environ.get("PI_SCRATCH_DIR"))
        self.project = pathlib.Path(self.tmp.name)
        for rel in ("host/__init__.py", "host/__main__.py", "host/contracts.py", "host/runtime.py"):
            dest = self.project / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dest)
        shutil.copytree(ROOT / "modules/management", self.project / "modules/management")
        self.plan_rel = "experiments/specifications/mgmt-admission-test.json"
        self.profile_rel = "module-registry/management/contracts-test-mgmt.json"
        self.catalog_rel = "module-registry/management/catalog-test-mgmt.json"
        self._prepare_contracts_and_sources()

    def tearDown(self):
        self.tmp.cleanup()

    def _write_text(self, rel, text):
        p = self.project / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")

    def _write_json(self, rel, data):
        p = self.project / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="\n") as s:
            json.dump(data, s, ensure_ascii=False, indent=2)
            s.write("\n")

    def _make_record(self, module_id, impl_id, version, admission, source, *,
                     settings=None, update_level="version_coexist", extra_files=()):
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
                {"path": p, "sha256": _sha_bytes((self.project / p).read_bytes())} for p in files
            ],
            "settings": {} if settings is None else settings,
            "update_level": update_level,
        }
        rec["content_digest"] = _json_digest(rec)
        return rec

    def _prepare_contracts_and_sources(self):
        profile = json.loads((ROOT / "module-registry/management/contracts-management.json").read_text("utf-8"))
        profile["profile"] = "test-mgmt-admission-v1"
        profile["modules"]["svc.demo"] = {
            "interface_version": SVC_VER,
            "operations": {
                "run": {
                    "input": {"object": {"x": "text"}},
                    "output": {"object": {"tag": "text", "x": "text", "cfg": "json"}},
                    "calls": [],
                    "files": {},
                    "host_capabilities": [],
                }
            },
        }
        # Allow management driver/bootstrap root operations to inspect/register/switch combinations
        self.entry = ref("assembly", "query_active", MGMT_VER)
        self._write_json(self.plan_rel, {"id": "MGMT-TEST-001", "entry": self.entry})
        self._write_json(self.profile_rel, profile)

        # Write demo temporary & official candidate implementations
        self._write_text(
            "modules/temporary/svc_demo/operations.py",
            "class Implementation:\n"
            "    def __init__(self, settings): self.tag = settings['tag']\n"
            "    def invoke(self, op, args, api): return {'tag': self.tag, 'x': args['x'], 'cfg': api.config_view}, []\n",
        )
        self._write_text(
            "modules/official/svc_demo/operations.py",
            "class Implementation:\n"
            "    def __init__(self, settings): self.tag = settings['tag']\n"
            "    def invoke(self, op, args, api): return {'tag': self.tag, 'x': args['x'], 'cfg': api.config_view}, []\n",
        )

        rec_reg = self._make_record("module.registry", "mgmt-module-registry", "0.2.0", "management",
                                    "modules/management/registry/operations.py", update_level="restart_required")
        rec_asm = self._make_record("assembly", "mgmt-assembly", "0.2.0", "management",
                                    "modules/management/assembly/operations.py",
                                    update_level="restart_required", extra_files=(self.plan_rel,))
        rec_sto = self._make_record("storage.artifacts", "mgmt-storage-artifacts", "0.2.0", "management",
                                    "modules/management/storage/operations.py", update_level="restart_required")
        self.mgmt_recs = {"registry": rec_reg, "assembly": rec_asm, "storage": rec_sto}
        self._write_json(self.catalog_rel, {
            "profile": "test-mgmt-admission-v1",
            "admission": "management",
            "bootstrap": [
                ["mgmt-module-registry", "0.2.0"],
                ["mgmt-assembly", "0.2.0"],
                ["mgmt-storage-artifacts", "0.2.0"],
            ],
            "implementations": [rec_reg, rec_asm, rec_sto],
        })

        # Add root operations authorized in bootstrap for testing management workflow directly through Host
        reg_info = {"plan": self.plan_rel, "profile": self.profile_rel,
                    "catalog": self.catalog_rel, "entry": self.entry}
        self.host = Host(self.project, "runs/experiments/MGMT-RUN-01", reg_info)
        # Authorize bootstrap root operations for management ops cleanly via binding setup in test
        mgmt_roots = [
            ref("module.registry", op, MGMT_VER)
            for op in ("register_implementation", "query_binding", "promote_implementation", "retire_implementation")
        ] + [
            ref("assembly", op, MGMT_VER)
            for op in ("validate_manifest", "load_combination", "activate_combination", "query_active", "unload_combination")
        ]
        self.host.bindings["bootstrap"]["root_operations"].extend(mgmt_roots)

    def _boot(self, module, op, args):
        task = {"run_id": "bootstrap-run", "binding_id": "bootstrap"}
        return self.host.invoke(self.host.envelope(task, ref(module, op, MGMT_VER), args))

    def test_promotion_gate_task_boundary_hot_swap_unload_and_retire(self):
        rec_v1 = self._make_record("svc.demo", "svc-demo-temp", "0.1.0", "temporary",
                                   "modules/temporary/svc_demo/operations.py", settings={"tag": "v1-temp"})
        rec_off = self._make_record("svc.demo", "svc-demo-official", "1.0.0", "official",
                                    "modules/official/svc_demo/operations.py", settings={"tag": "v2-official"})

        # Register temporary and management dependencies into registry
        for rec in (self.mgmt_recs["storage"], rec_v1):
            r = self._boot("module.registry", "register_implementation", {"record": rec})
            self.assertEqual(r["outcome"], "returned", r)

        # Gate rejection: incomplete blockers, wrong digest, wrong dir
        bad_ev = {"evidence_ref": "runs/experiments/E1/report.json", "verified_digest": "0" * 64,
                  "blockers": [], "behavior_coverage": "complete"}
        r_bad1 = self._boot("module.registry", "promote_implementation", {
            "source_identity": identity(rec_v1), "target_record": rec_off, "evidence": bad_ev,
        })
        self.assertEqual(r_bad1["outcome"], "raised")
        self.assertEqual(r_bad1["raised"]["category"], "AdmissionMismatch")

        bad_ev2 = {"evidence_ref": "runs/experiments/E1/report.json", "verified_digest": rec_off["content_digest"],
                   "blockers": ["open-gap"], "behavior_coverage": "complete"}
        r_bad2 = self._boot("module.registry", "promote_implementation", {
            "source_identity": identity(rec_v1), "target_record": rec_off, "evidence": bad_ev2,
        })
        self.assertEqual(r_bad2["outcome"], "raised")
        self.assertEqual(r_bad2["raised"]["category"], "AdmissionMismatch")

        bad_target = self._make_record("svc.demo", "svc-demo-badpath", "1.0.0", "official",
                                       "modules/temporary/svc_demo/operations.py", settings={"tag": "bad"})
        good_ev = {"evidence_ref": "runs/experiments/E1/report.json", "verified_digest": rec_off["content_digest"],
                   "blockers": [], "behavior_coverage": "complete"}
        r_bad3 = self._boot("module.registry", "promote_implementation", {
            "source_identity": identity(rec_v1),
            "target_record": bad_target,
            "evidence": {**good_ev, "verified_digest": bad_target["content_digest"]},
        })
        self.assertEqual(r_bad3["outcome"], "raised")
        self.assertEqual(r_bad3["raised"]["category"], "AdmissionMismatch")

        # Valid STD-18 promotion
        r_ok = self._boot("module.registry", "promote_implementation", {
            "source_identity": identity(rec_v1), "target_record": rec_off, "evidence": good_ev,
        })
        self.assertEqual(r_ok["outcome"], "returned", r_ok)
        self.assertEqual(r_ok["returned"]["promoted"], identity(rec_off))
        audit_file = self.host.output / r_ok["returned"]["audit_artifact"]
        self.assertTrue(audit_file.is_file())

        # Load combo V1 (temporary) and combo V2 (pure official)
        svc_root = [ref("svc.demo", "run", SVC_VER)]
        m1 = {"binding_id": "combo-v1", "combination_status": "temporary",
              "implementations": [identity(rec_v1)], "root_operations": svc_root}
        m2 = {"binding_id": "combo-v2", "combination_status": "official",
              "implementations": [identity(rec_off)], "root_operations": svc_root}
        self.assertEqual(self._boot("assembly", "load_combination", {"manifest": m1})["outcome"], "returned")
        self.assertEqual(self._boot("assembly", "load_combination", {"manifest": m2})["outcome"], "returned")

        # Activate V1 and start Task A
        self.assertEqual(self._boot("assembly", "activate_combination", {"binding_id": "combo-v1"})["outcome"], "returned")
        active_1 = returned(self._boot("assembly", "query_active", {}))["active_binding_id"]
        task_a = self.host.new_task("task-a", active_1)
        cfg_a = {"entries": {"run": "A"}, "provenance": [], "evaluation_records": []}
        res_a1 = returned(self.host.invoke(self.host.envelope(task_a, svc_root[0], {"x": "one"}, config_view=cfg_a)))
        self.assertEqual(res_a1["tag"], "v1-temp")

        # Switch active combination to V2 while Task A is alive
        self.assertEqual(self._boot("assembly", "activate_combination", {"binding_id": "combo-v2"})["outcome"], "returned")
        active_2 = returned(self._boot("assembly", "query_active", {}))["active_binding_id"]
        self.assertEqual(active_2, "combo-v2")

        # New Task B gets V2; Task A continues on V1 without drift
        task_b = self.host.new_task("task-b", active_2)
        res_b = returned(self.host.invoke(self.host.envelope(task_b, svc_root[0], {"x": "two"}, config_view=EMPTY_CONFIG)))
        res_a2 = returned(self.host.invoke(self.host.envelope(task_a, svc_root[0], {"x": "still-a"}, config_view=cfg_a)))
        self.assertEqual(res_b["tag"], "v2-official")
        self.assertEqual(res_a2["tag"], "v1-temp")

        # Unload V2 while active -> rejected; unload V1 while Task A alive -> rejected
        u_active = self._boot("assembly", "unload_combination", {"binding_id": "combo-v2"})
        self.assertEqual(u_active["outcome"], "raised")
        self.assertEqual(u_active["raised"]["category"], "PermissionDenied")

        u_busy = self._boot("assembly", "unload_combination", {"binding_id": "combo-v1"})
        self.assertEqual(u_busy["outcome"], "raised")
        self.assertEqual(u_busy["raised"]["category"], "PermissionDenied")

        # Finish Task A, then unload V1 succeeds
        self.host.end_run("task-a")
        u_ok = self._boot("assembly", "unload_combination", {"binding_id": "combo-v1"})
        self.assertEqual(u_ok["outcome"], "returned", u_ok)
        self.assertTrue(u_ok["returned"]["unloaded"])

        # STD-19 Retire V1 implementation -> cannot validate new manifest using it, V2 Task B unaffected
        ret = self._boot("module.registry", "retire_implementation", {
            "identity": identity(rec_v1), "reason": "replaced by official v2",
        })
        self.assertEqual(ret["outcome"], "returned", ret)
        self.assertTrue((self.host.output / ret["returned"]["audit_artifact"]).is_file())

        m_retired = {"binding_id": "combo-retired", "combination_status": "temporary",
                     "implementations": [identity(rec_v1)], "root_operations": svc_root}
        val_ret = self._boot("assembly", "validate_manifest", {"manifest": m_retired})
        self.assertEqual(val_ret["outcome"], "raised")
        self.assertEqual(val_ret["raised"]["category"], "AdmissionMismatch")

        res_b2 = returned(self.host.invoke(self.host.envelope(task_b, svc_root[0], {"x": "still-b"}, config_view=EMPTY_CONFIG)))
        self.assertEqual(res_b2["tag"], "v2-official")


if __name__ == "__main__":
    unittest.main()
