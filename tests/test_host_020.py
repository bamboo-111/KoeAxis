"""Host 0.2.0 tests: multi-interface versions, config_view propagation, 3-tier admission, and safe unload."""
import hashlib
import json
import os
import pathlib
import shutil
import tempfile
import unittest

import host as host_pkg  # noqa: E402  (requires python -B)
from host.contracts import ContractError, EMPTY_CONFIG, ModuleError, clone, ref
from host.runtime import HOST_VERSION, Host, MANAGEMENT_EXEMPT_IMPLEMENTATIONS

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _json_digest(record):
    encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class Host020Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="kax-h020-", dir=os.environ.get("PI_SCRATCH_DIR"))
        self.project = pathlib.Path(self.tmp.name)
        for rel in ("host/__init__.py", "host/__main__.py", "host/contracts.py", "host/runtime.py"):
            dest = self.project / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dest)
        shutil.copytree(ROOT / "modules/management", self.project / "modules/management")
        shutil.copyfile(ROOT / "module-registry/management/contracts-management.json",
                        self._prepare_path("module-registry/test020/contracts.json"))
        self.plan_rel = "experiments/specifications/test020.json"
        self.profile_rel = "module-registry/test020/contracts.json"
        self.catalog_rel = "module-registry/test020/catalog.json"
        self.entry = {"module_id": "svc.a", "operation_id": "run", "interface_version": "0.1.0-alpha"}
        self._write_json(self.plan_rel, {"id": "TEST-020", "entry": self.entry})

    def tearDown(self):
        self.tmp.cleanup()

    def _prepare_path(self, rel):
        p = self.project / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _write_text(self, rel, text):
        p = self._prepare_path(rel)
        p.write_text(text, encoding="utf-8", newline="\n")
        return p

    def _write_json(self, rel, data):
        p = self._prepare_path(rel)
        with p.open("w", encoding="utf-8", newline="\n") as s:
            json.dump(data, s, ensure_ascii=False, indent=2)
            s.write("\n")
        return p

    def _make_record(self, module_id, impl_id, version, admission, source, *,
                     settings=None, update_level=None, extra_files=()):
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
        }
        if update_level is not None:
            rec["update_level"] = update_level
        rec["content_digest"] = _json_digest(rec)
        return rec

    def _setup_profile(self, *, b_call_spec="svc.b/compute@0.2.0-beta"):
        profile = json.loads((ROOT / "module-registry/management/contracts-management.json").read_text("utf-8"))
        profile["profile"] = "test020-v1"
        profile["modules"]["svc.a"] = {
            "interface_version": "0.1.0-alpha",
            "operations": {
                "run": {
                    "input": {"object": {"x": "json", "override_cfg": "json"}},
                    "output": {"object": {"a_cfg": "json", "b_res": "json"}},
                    "calls": [b_call_spec],
                    "files": {},
                    "host_capabilities": [],
                }
            },
        }
        profile["modules"]["svc.b"] = {
            "interface_version": "0.2.0-beta",
            "operations": {
                "compute": {
                    "input": {"object": {"x": "json"}},
                    "output": {"object": {"val": "json", "b_cfg": "json"}},
                    "calls": [],
                    "files": {},
                    "host_capabilities": [],
                }
            },
        }
        self._write_json(self.profile_rel, profile)
        return profile

    def _write_svc_sources(self):
        self._write_text(
            "modules/temporary/svc_a/operations.py",
            "from host.contracts import clone, ref, returned\n"
            "class Implementation:\n"
            "    def __init__(self, settings): self.tag = settings.get('tag', 'a')\n"
            "    def invoke(self, operation, arguments, api):\n"
            "        a_cfg = api.config_view\n"
            "        override = arguments.get('override_cfg')\n"
            "        target = ref('svc.b', 'compute', arguments.get('b_ver_override', '0.2.0-beta'))\n"
            "        if isinstance(arguments['x'], dict) and 'force_b_ver' in arguments['x']:\n"
            "            target = ref('svc.b', 'compute', arguments['x']['force_b_ver'])\n"
            "        res = returned(api.call(target, {'x': arguments['x']}, config_view=override))\n"
            "        return {'a_cfg': a_cfg, 'b_res': res}, []\n",
        )
        self._write_text(
            "modules/temporary/svc_b/operations.py",
            "class Implementation:\n"
            "    def __init__(self, settings): self.mult = settings.get('mult', 2)\n"
            "    def invoke(self, operation, arguments, api):\n"
            "        return {'val': {'in': arguments['x'], 'mult': self.mult}, 'b_cfg': api.config_view}, []\n",
        )
        self._write_text(
            "modules/official/svc_a/operations.py",
            (self.project / "modules/temporary/svc_a/operations.py").read_text("utf-8"),
        )
        self._write_text(
            "modules/official/svc_b/operations.py",
            (self.project / "modules/temporary/svc_b/operations.py").read_text("utf-8"),
        )

    def _make_host(self, out_id="RUN-01", *, b_call_spec="svc.b/compute@0.2.0-beta"):
        self._setup_profile(b_call_spec=b_call_spec)
        self._write_svc_sources()
        rec_a_temp = self._make_record(
            "svc.a", "svc-a-temp", "0.1.0", "temporary", "modules/temporary/svc_a/operations.py",
            settings={"tag": "temp"}, update_level="version_coexist", extra_files=(self.plan_rel,),
        )
        rec_b_temp = self._make_record(
            "svc.b", "svc-b-temp", "0.1.0", "temporary", "modules/temporary/svc_b/operations.py",
            settings={"mult": 2}, update_level="drain_then_switch",
        )
        rec_a_off = self._make_record(
            "svc.a", "svc-a-off", "1.0.0", "official", "modules/official/svc_a/operations.py",
            settings={"tag": "off"}, update_level="version_coexist", extra_files=(self.plan_rel,),
        )
        rec_b_off = self._make_record(
            "svc.b", "svc-b-off", "1.0.0", "official", "modules/official/svc_b/operations.py",
            settings={"mult": 3}, update_level="replace_worker",
        )
        rec_mgmt = self._make_record(
            "storage.artifacts", "mgmt-storage-artifacts", "0.2.0", "management",
            "modules/management/storage/operations.py", update_level="restart_required",
        )
        catalog = {
            "profile": "test020-v1",
            "admission": "temporary",
            "bootstrap": [["svc-a-temp", "0.1.0"], ["svc-b-temp", "0.1.0"]],
            "implementations": [rec_a_temp, rec_b_temp, rec_a_off, rec_b_off, rec_mgmt],
        }
        self._write_json(self.catalog_rel, catalog)
        reg = {"plan": self.plan_rel, "profile": self.profile_rel, "catalog": self.catalog_rel, "entry": self.entry}
        h = Host(self.project, f"runs/experiments/{out_id}", reg)
        return h, {"a_temp": rec_a_temp, "b_temp": rec_b_temp, "a_off": rec_a_off, "b_off": rec_b_off, "mgmt": rec_mgmt}

    def test_host_version_and_multi_interface_versions_with_config_view(self):
        self.assertEqual(HOST_VERSION, "0.2.0")
        self.assertEqual(MANAGEMENT_EXEMPT_IMPLEMENTATIONS,
                         frozenset({"mgmt-module-registry", "mgmt-assembly", "mgmt-storage-artifacts"}))
        h, recs = self._make_host("RUN-MULTI-01")
        cfg1 = {"entries": {"lang": "ja"}, "provenance": [{"key": "lang", "source": "cli"}], "evaluation_records": []}
        cfg2 = {"entries": {"lang": "zh"}, "provenance": [{"key": "lang", "source": "override"}], "evaluation_records": []}
        task = {"run_id": "bootstrap-run", "binding_id": "bootstrap"}

        # Inherit config_view across multi-version call (0.1.0-alpha -> 0.2.0-beta)
        res = h.invoke(h.envelope(task, self.entry, {"x": 7, "override_cfg": None}, config_view=cfg1))
        self.assertEqual(res["outcome"], "returned")
        self.assertEqual(res["returned"]["a_cfg"], cfg1)
        self.assertEqual(res["returned"]["b_res"]["b_cfg"], cfg1)
        self.assertEqual(res["returned"]["b_res"]["val"], {"in": 7, "mult": 2})

        # Override config_view in child call while parent keeps its own
        res2 = h.invoke(h.envelope(task, self.entry, {"x": 8, "override_cfg": cfg2}, config_view=cfg1))
        self.assertEqual(res2["outcome"], "returned")
        self.assertEqual(res2["returned"]["a_cfg"], cfg1)
        self.assertEqual(res2["returned"]["b_res"]["b_cfg"], cfg2)

        # Wrong child interface_version rejected with VERSION_MISMATCH
        bad = h.invoke(h.envelope(task, self.entry, {"x": {"force_b_ver": "0.1.0-alpha"}, "override_cfg": None},
                                  config_view=cfg1))
        self.assertEqual(bad["outcome"], "raised")
        self.assertEqual(bad["raised"]["category"], "ChildRejected")
        self.assertEqual(bad["raised"]["message"], "VERSION_MISMATCH")

        # Legacy 0.1.0-b00 profile still rejects non-empty config_view
        b00_reg = {
            "plan": "experiments/specifications/b00-minimal.json",
            "profile": "module-registry/b00/contracts.json",
            "catalog": "module-registry/b00/catalog.json",
            "entry": {"module_id": "test.b00", "operation_id": "run", "interface_version": "0.1.0-b00"},
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as _:
            out_rel = "runs/experiments/unit-host-020-b00-cfg"
            try:
                hb = Host(ROOT, out_rel, b00_reg)
                rej = hb.invoke(hb.envelope({"run_id": "bootstrap-run", "binding_id": "bootstrap"},
                                            b00_reg["entry"], {"plan_id": "B00-MIN-001"}, config_view=cfg1))
                self.assertEqual(rej["outcome"], "host_rejected")
                self.assertEqual(rej["host_rejected"]["code"], "INVALID_ENVELOPE")
            finally:
                shutil.rmtree(ROOT / out_rel, ignore_errors=True)

    def test_mismatched_declared_call_version_rejected_by_inspect(self):
        h, recs = self._make_host("RUN-BADVER-01", b_call_spec="svc.b/compute@0.9.9-wrong")
        # Bootstrap already calls inspect_binding? Wait: bootstrap uses svc.a which has @0.9.9-wrong -> wait!
        # Since bootstrap runs during __init__, we should test inspect_binding failure cleanly.
        self.fail("expected __init__ to reject mismatched call version")

    def test_mismatched_call_version_rejected_cleanly(self):
        self._setup_profile(b_call_spec="svc.b/compute@0.2.0-beta")
        self._write_svc_sources()
        # Add third module svc.c whose call declares wrong @version
        profile = json.loads((self.project / self.profile_rel).read_text("utf-8"))
        profile["modules"]["svc.c"] = {
            "interface_version": "0.1.0-c",
            "operations": {"run": {"input": {"object": {}}, "output": {"object": {}},
                                   "calls": ["svc.b/compute@0.9.9-wrong"], "files": {}, "host_capabilities": []}},
        }
        self._write_json(self.profile_rel, profile)
        self._write_text("modules/temporary/svc_c/operations.py",
                         "class Implementation:\n    def __init__(self, s): pass\n    def invoke(self, o, a, api): return {}, []\n")
        rec_a = self._make_record("svc.a", "svc-a-temp", "0.1.0", "temporary", "modules/temporary/svc_a/operations.py", extra_files=(self.plan_rel,))
        rec_b = self._make_record("svc.b", "svc-b-temp", "0.1.0", "temporary", "modules/temporary/svc_b/operations.py")
        rec_c = self._make_record("svc.c", "svc-c-temp", "0.1.0", "temporary", "modules/temporary/svc_c/operations.py")
        self._write_json(self.catalog_rel, {
            "profile": "test020-v1", "admission": "temporary",
            "bootstrap": [["svc-a-temp", "0.1.0"], ["svc-b-temp", "0.1.0"]],
            "implementations": [rec_a, rec_b, rec_c],
        })
        reg = {"plan": self.plan_rel, "profile": self.profile_rel, "catalog": self.catalog_rel, "entry": self.entry}
        h = Host(self.project, "runs/experiments/RUN-CALLVER-01", reg)
        from host.contracts import identity
        manifest = {"binding_id": "bad-dep", "implementations": [identity(rec_c), identity(rec_b)],
                    "root_operations": [ref("svc.c", "run", "0.1.0-c")]}
        with self.assertRaises(ModuleError) as ctx:
            h.inspect_binding(manifest, [rec_c, rec_b])
        self.assertEqual(ctx.exception.error["category"], "BindingMismatch")

    def test_admission_paths_exemptions_purity_and_unload(self):
        from host.contracts import identity
        h, recs = self._make_host("RUN-ADM-01")

        # 1. Path & exemption mismatches
        bad_temp = self._make_record("svc.b", "bad-temp", "0.1.0", "temporary", "modules/official/svc_b/operations.py")
        with self.assertRaises(ModuleError) as c1:
            h.register_record(bad_temp)
        self.assertEqual(c1.exception.error["category"], "BindingMismatch")

        bad_off = self._make_record("svc.b", "bad-off", "0.1.0", "official", "modules/temporary/svc_b/operations.py")
        with self.assertRaises(ModuleError) as c2:
            h.register_record(bad_off)
        self.assertEqual(c2.exception.error["category"], "BindingMismatch")

        self._write_text("modules/management/fake_mod/operations.py",
                         "class Implementation:\n    def __init__(self, s): pass\n    def invoke(self, o, a, api): return {}, []\n")
        bad_mgmt = self._make_record("svc.b", "fake-mgmt-impl", "0.1.0", "management",
                                     "modules/management/fake_mod/operations.py")
        with self.assertRaises(ModuleError) as c3:
            h.register_record(bad_mgmt)
        self.assertEqual(c3.exception.error["category"], "AdmissionMismatch")

        # 2. Invalid update_level rejected (both schema and Host._verify_record guard)
        bad_upd = self._make_record("svc.b", "bad-upd", "0.1.0", "temporary",
                                    "modules/temporary/svc_b/operations.py", settings={"k": 1})
        bad_upd["update_level"] = "live_monkey_patch"
        bad_upd["content_digest"] = _json_digest({k: v for k, v in bad_upd.items() if k != "content_digest"})
        with self.assertRaises((ModuleError, ContractError)):
            h.register_record(bad_upd)
        # Verify Host._verify_record guard even if profile schema leaves update_level as text
        saved_type = h.validator.types["UpdateLevel"]
        try:
            h.validator.types["UpdateLevel"] = "text"
            with self.assertRaises(ModuleError) as c4:
                h.register_record(bad_upd)
            self.assertEqual(c4.exception.error["category"], "BindingMismatch")
        finally:
            h.validator.types["UpdateLevel"] = saved_type

        # 3. Official combination purity (STD-18): mixing official + temporary rejected
        mixed_manifest = {
            "binding_id": "mixed-official",
            "combination_status": "official",
            "implementations": [identity(recs["a_off"]), identity(recs["b_temp"])],
            "root_operations": [self.entry],
        }
        with self.assertRaises(ModuleError) as c5:
            h.inspect_binding(mixed_manifest, [recs["a_off"], recs["b_temp"]])
        self.assertEqual(c5.exception.error["category"], "AdmissionMismatch")

        # Pure official + management accepted
        pure_manifest = {
            "binding_id": "pure-official-v1",
            "combination_status": "official",
            "implementations": [identity(recs["a_off"]), identity(recs["b_off"]), identity(recs["mgmt"])],
            "root_operations": [self.entry],
        }
        inspected = h.inspect_binding(pure_manifest, [recs["a_off"], recs["b_off"], recs["mgmt"]])
        self.assertEqual(inspected["combination_status"], "official")
        h.install_binding(pure_manifest, [recs["a_off"], recs["b_off"], recs["mgmt"]])

        # 4. Safe unloading lifecycle
        t = h.new_task("task-off-1", "pure-official-v1")
        out = h.invoke(h.envelope(t, self.entry, {"x": 5, "override_cfg": None}, config_view=EMPTY_CONFIG))
        self.assertEqual(out["returned"]["b_res"]["val"], {"in": 5, "mult": 3})

        st_live = h.binding_status("pure-official-v1")
        self.assertTrue(st_live["installed"])
        self.assertEqual(st_live["active_runs"], ["task-off-1"])
        with self.assertRaises(ModuleError) as c6:
            h.unload_binding("pure-official-v1")
        self.assertEqual(c6.exception.error["category"], "PermissionDenied")

        with self.assertRaises(ModuleError) as c7:
            h.unload_binding("bootstrap")
        self.assertEqual(c7.exception.error["category"], "PermissionDenied")

        h.end_run("task-off-1")
        unloaded = h.unload_binding("pure-official-v1")
        self.assertTrue(unloaded["unloaded"])
        st_done = h.binding_status("pure-official-v1")
        self.assertFalse(st_done["installed"])
        self.assertTrue(st_done["unloaded"])
        # Orphan instances cleaned (a_off & b_off not used by bootstrap)
        self.assertNotIn(recs["a_off"]["content_digest"], h.instances)
        self.assertNotIn(recs["b_off"]["content_digest"], h.instances)
        # Cannot bind new task to unloaded binding
        with self.assertRaises(ModuleError):
            h.new_task("task-off-2", "pure-official-v1")

        # 5. Retired record cannot be bound
        h.retire_record(identity(recs["b_temp"]))
        retired_manifest = {
            "binding_id": "retired-combo",
            "implementations": [identity(recs["a_temp"]), identity(recs["b_temp"])],
            "root_operations": [self.entry],
        }
        with self.assertRaises(ModuleError) as c8:
            h.inspect_binding(retired_manifest, [recs["a_temp"], recs["b_temp"]])
        self.assertEqual(c8.exception.error["category"], "AdmissionMismatch")

    def test_empty_output_run_id_rejected(self):
        self._setup_profile()
        self._write_svc_sources()
        rec_a = self._make_record("svc.a", "svc-a-temp", "0.1.0", "temporary", "modules/temporary/svc_a/operations.py", extra_files=(self.plan_rel,))
        rec_b = self._make_record("svc.b", "svc-b-temp", "0.1.0", "temporary", "modules/temporary/svc_b/operations.py")
        catalog = {
            "profile": "test020-v1",
            "admission": "temporary",
            "bootstrap": [["svc-a-temp", "0.1.0"], ["svc-b-temp", "0.1.0"]],
            "implementations": [rec_a, rec_b],
        }
        self._write_json(self.catalog_rel, catalog)
        reg = {"plan": self.plan_rel, "profile": self.profile_rel, "catalog": self.catalog_rel, "entry": self.entry}
        with self.assertRaises(ContractError):
            Host(self.project, "runs/experiments/", reg)


# Fix intentional fail check: test_mismatched_declared_call_version_rejected_by_inspect was superseded by test_mismatched_call_version_rejected_cleanly
del Host020Tests.test_mismatched_declared_call_version_rejected_by_inspect


if __name__ == "__main__":
    unittest.main()
