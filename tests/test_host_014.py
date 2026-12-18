"""Host 0.1.4 regressions (plan registry dispatch, legacy verified-bytes closure).

Run from the project root: python -B -m unittest discover -s tests -p test_host_014.py
All fixtures live in the system temporary directory and are removed.
"""
import hashlib
import importlib.util
import json
import marshal
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import host  # noqa: E402  (trusted bootstrap; requires python -B)
from host.contracts import ModuleError  # noqa: E402
from host.runtime import capture_legacy_sources, legacy_closure  # noqa: E402


def sha(data):
    return hashlib.sha256(data).hexdigest()


class LegacyClosureTests(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="kax-host014-"))
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "pkg").mkdir()

    def spec(self, files):
        entries = []
        for module, relative, text in files:
            data = text.encode("utf-8")
            (self.root / relative).write_bytes(data)
            entries.append({"module": module, "path": relative, "sha256": sha(data)})
        return {"root": str(self.root), "package": "pkg", "files": entries}

    def test_sha_mismatch_is_binding_error(self):
        spec = self.spec([("pkg", "pkg/__init__.py", "VALUE = 1\n")])
        spec["files"][0]["sha256"] = "0" * 64
        with self.assertRaises(ModuleError) as caught:
            capture_legacy_sources(spec)
        self.assertEqual(caught.exception.error["category"], "BindingMismatch")

    def test_stale_pyc_is_never_used(self):
        source, stale = b"VALUE = 'source'\n", b"VALUE = 'cached'\n"
        spec = self.spec([("pkg", "pkg/__init__.py", source.decode())])
        path = self.root / "pkg/__init__.py"
        cache = pathlib.Path(importlib.util.cache_from_source(str(path)))
        cache.parent.mkdir()
        header = importlib.util.MAGIC_NUMBER + struct.pack("<III", 0, int(path.stat().st_mtime), len(source))
        cache.write_bytes(header + marshal.dumps(compile(stale, str(path), "exec")))
        probe = importlib.util.spec_from_file_location("_kax_stale_probe", path)
        module = importlib.util.module_from_spec(probe)
        probe.loader.exec_module(module)
        self.assertEqual(module.VALUE, "cached")  # negative control: path loader reads pyc
        self.assertEqual(legacy_closure(capture_legacy_sources(spec), "pkg")["pkg"].VALUE, "source")

    def test_closure_imports_are_declared_or_stdlib(self):
        spec = self.spec([("pkg", "pkg/__init__.py", ""),
                          ("pkg.a", "pkg/a.py", "import re\nfrom pkg.b import B\nA = B + 1\n"
                           "try:\n    import langdetect_absent_x\n    OPT = True\nexcept ImportError:\n    OPT = False\n"),
                          ("pkg.b", "pkg/b.py", "B = 1\n")])
        closure = legacy_closure(capture_legacy_sources(spec), "pkg")
        self.assertEqual(closure["pkg.a"].A, 2)
        self.assertFalse(closure["pkg.a"].OPT)
        self.assertIs(closure["pkg"].a, closure["pkg.a"])
        self.assertNotIn("pkg", sys.modules)
        other = legacy_closure(capture_legacy_sources(spec), "pkg")
        self.assertIsNot(other["pkg.a"], closure["pkg.a"])

    def test_undeclared_package_module_and_relative_import_rejected(self):
        for body in ("from pkg.missing import X\n", "from . import b\n", "import json_not_stdlib_x\n"):
            spec = self.spec([("pkg", "pkg/__init__.py", ""), ("pkg.a", "pkg/a.py", body)])
            with self.assertRaises(ImportError):
                legacy_closure(capture_legacy_sources(spec), "pkg")


class CliRegistryTests(unittest.TestCase):
    def run_cli(self, cwd, plan, output, extra_env=None):
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONPATH")}
        if extra_env:
            env.update(extra_env)
        return subprocess.run([sys.executable, "-B", "-m", "host", "--plan", plan, "--output", output],
                              cwd=cwd, env=env, capture_output=True, timeout=60)

    def copy_project(self):
        root = pathlib.Path(tempfile.mkdtemp(prefix="kax-host014-cli-"))
        self.addCleanup(shutil.rmtree, root)
        for tree in ("host", "modules", "module-registry", "experiments/specifications"):
            shutil.copytree(PROJECT / tree, root / tree)
        return root

    def test_unregistered_plan_rejected_without_output(self):
        root = self.copy_project()
        done = self.run_cli(root, "experiments/specifications/unregistered.json", "runs/experiments/X")
        self.assertEqual(done.returncode, 2)
        self.assertIn(b"not registered", done.stderr)
        self.assertFalse((root / "runs").exists())

    def test_plan_entry_must_match_registration(self):
        root = self.copy_project()
        registry = json.loads((root / host.PLAN_REGISTRY).read_text("utf-8"))
        registry["plans"][1]["entry"]["operation_id"] = "other"
        (root / host.PLAN_REGISTRY).write_text(json.dumps(registry), encoding="utf-8")
        done = self.run_cli(root, registry["plans"][1]["plan"], "runs/experiments/X")
        self.assertEqual(done.returncode, 2)
        self.assertEqual(json.loads(done.stderr.decode("ascii"))["startup_error"], "ContractError")
        self.assertFalse((root / "runs").exists())

    def test_bootstrap_rejects_inconsistent_host_identity_or_unregistered_layout(self):
        root = self.copy_project()
        catalog_path = root / "module-registry/management/catalog-management.json"
        original = catalog_path.read_text("utf-8")
        catalog = json.loads(original)
        host_entry = next(
            cf for cf in catalog["implementations"][0]["content_files"]
            if cf["path"].startswith("host/")
        )
        host_entry["sha256"] = "0" * 64
        catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
        # Default mode tolerates stale catalog sha256 so routine code edits need no hash churn.
        default_done = self.run_cli(root, "experiments/specifications/management-v020.json", "runs/experiments/X-default")
        self.assertEqual(default_done.returncode, 0, default_done.stderr)
        shutil.rmtree(root / "runs")
        # Opt-in strict mode still rejects inconsistent host source identities.
        done = self.run_cli(
            root,
            "experiments/specifications/management-v020.json",
            "runs/experiments/X",
            extra_env={"KOEAXIS_STRICT_CATALOG_HASH": "1"},
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(b"inconsistent host source identities", done.stderr)
        catalog_path.write_text(original, encoding="utf-8")
        registry = json.loads((root / host.PLAN_REGISTRY).read_text("utf-8"))
        registry["plans"][1]["profile"] = "experiments/specifications/management-v020.json"
        (root / host.PLAN_REGISTRY).write_text(json.dumps(registry), encoding="utf-8")
        done = self.run_cli(root, "experiments/specifications/management-v020.json", "runs/experiments/X")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(b"module-registry/<pkg>/<file>.json", done.stderr)
        self.assertFalse((root / "runs").exists())


if __name__ == "__main__":
    unittest.main()
