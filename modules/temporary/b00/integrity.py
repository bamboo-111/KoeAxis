"""Declared, isolated regressions for source identity, bytecode and link rejection."""
import hashlib
import importlib.util
import json
import marshal
import os
import pathlib
import struct
import subprocess
import sys

from host.contracts import ModuleError, artifact, clone, digest, effect, ref


class Implementation:
    def __init__(self, settings):
        pass

    def invoke(self, operation, arguments, api):
        checks, unverified, effects = [], [], []
        area = api.fixture_directory()

        def check(name, condition, observed=None):
            checks.append({"id": name, "passed": bool(condition), "observed": clone(observed)})
            if not condition:
                raise ModuleError("VerificationFailed", name, partial={"checks": checks, "unverified": unverified}, effects=effects)

        def legacy_load(path):
            # Negative control only, never used to load a registered implementation.
            spec = importlib.util.spec_from_file_location("_b00_legacy_probe", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.PROBE_VALUE

        source = b"PROBE_VALUE = 'source'\n"
        stale = b"PROBE_VALUE = 'cached'\n"
        changed = b"PROBE_VALUE = 'change'\n"
        path = area / "cache_probe.py"
        path.write_bytes(source)
        cache = pathlib.Path(importlib.util.cache_from_source(str(path)))
        cache.parent.mkdir()
        header = importlib.util.MAGIC_NUMBER + struct.pack("<III", 0, int(path.stat().st_mtime), len(source))
        cache.write_bytes(header + marshal.dumps(compile(stale, str(path), "exec")))
        token = api.capture_fixture_source(path.name, hashlib.sha256(source).hexdigest())
        old_value = legacy_load(path)
        new_value = api.inspect_fixture_source(token)
        check("verified-source-ignores-stale-pyc", len(source) == len(stale) and old_value == "cached" and new_value == "source",
              {"legacy_path_loader": old_value, "verified_bytes_loader": new_value, "mtime_header": int(path.stat().st_mtime), "size": len(source), "cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest()})
        cache.unlink()
        cache.parent.rmdir()

        path = area / "replace_probe.py"
        path.write_bytes(source)
        token = api.capture_fixture_source(path.name, hashlib.sha256(source).hexdigest())
        path.write_bytes(changed)
        old_value = legacy_load(path)
        new_value = api.inspect_fixture_source(token)
        check("verified-source-survives-post-check-replacement", old_value == "change" and new_value == "source",
              {"legacy_path_loader": old_value, "verified_bytes_loader": new_value, "captured_sha256": hashlib.sha256(source).hexdigest(), "replaced_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        check("source-probes-did-not-create-bytecode", not list(area.rglob("*.pyc")))
        effects.append(effect({"scope": "fixtures/integrity"}, "write", "committed", "controlled source replacement and stale-pyc fixtures; injected pyc removed"))

        sandbox, targets = area / "sandbox", area / "targets"
        sandbox.mkdir()
        targets.mkdir()
        sentinel = targets / "sentinel.json"
        sentinel.write_bytes(b'{"unchanged":true}\n')

        def target_snapshot():
            return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in targets.iterdir() if p.is_file()}

        def probe_link(kind, target, directory=False, junction=False):
            link = sandbox / kind
            before = target_snapshot()
            creation = None
            try:
                if junction:
                    if os.name != "nt":
                        unverified.append({"id": kind, "status": "unverified", "reason": "Windows junction unavailable on this platform"})
                        return
                    completed = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, timeout=10)
                    creation = {"returncode": completed.returncode, "stdout": completed.stdout.decode(errors="replace"), "stderr": completed.stderr.decode(errors="replace")}
                    if completed.returncode != 0:
                        unverified.append({"id": kind, "status": "unverified", "reason": "junction creation failed", "creation": creation})
                        return
                else:
                    os.symlink(target, link, target_is_directory=directory)
            except (OSError, subprocess.TimeoutExpired) as exc:
                unverified.append({"id": kind, "status": "unverified", "reason": type(exc).__name__ + ": " + str(exc)})
                return
            try:
                read_path = link / "sentinel.json" if directory else link
                write_path = link / "new.json" if directory else link
                read_ref = artifact("fixtures/integrity/sandbox/" + read_path.relative_to(sandbox).as_posix())
                write_ref = artifact("fixtures/integrity/sandbox/" + write_path.relative_to(sandbox).as_posix())
                guard = api.inspect_fixture_path(read_ref["locator"])
                read_result = api.call(ref("verification", "compare_exact"), {"baseline": read_ref, "candidate": read_ref, "exemptions": []}, [read_ref])
                write_result = api.call(ref("storage.artifacts", "write_fixture_json"), {"path": write_ref, "payload": {"forbidden": True}}, [write_ref])
                effects.extend(read_result["effects"] + write_result["effects"])
                rejected = all(r["outcome"] == "host_rejected" and r["host_rejected"]["code"] == "CAPABILITY_DENIED" and r["host_rejected"]["execution_started"] is False for r in (read_result, write_result))
                check(kind + "-rejected-before-read-write", guard["rejected"] and "links/reparse" in guard["reason"] and rejected and target_snapshot() == before,
                      {"guard": guard, "read": read_result, "write": write_result, "target_before": before, "target_after": target_snapshot(), "target_scope": "outside sandbox, inside this fresh experiment", "creation": creation})
            finally:
                if junction:
                    os.rmdir(link)
                else:
                    link.unlink()

        probe_link("file-link", sentinel)
        probe_link("parent-directory-link", targets, directory=True)
        probe_link("dangling-link", targets / "absent.json")
        probe_link("directory-junction", targets, directory=True, junction=True)
        check("link-targets-unchanged", target_snapshot() == {"sentinel.json": hashlib.sha256(b'{"unchanged":true}\n').hexdigest()}, target_snapshot())
        effects.append(effect({"scope": "fixtures/integrity"}, "write", "committed", "link fixtures constructed where permitted, tested and removed; sentinel retained"))
        startup_cli_probes(api, area, check, unverified)
        effects.append(effect({"scope": "fixtures/integrity"}, "write", "committed", "isolated source-tree copy, startup link audit and CLI console fixtures; links removed; copy and child evidence retained"))
        snap = api.source_tree_snapshot()
        check("startup-and-runtime-bytecode-disabled", snap["startup_B"] and snap["dont_write_bytecode"], {"startup_B": snap["startup_B"], "dont_write_bytecode": snap["dont_write_bytecode"]})
        check("outside-run-source-trees-unchanged", snap["before"] == snap["after"], snap)
        return {"checks": checks, "unverified": unverified}, effects


def startup_cli_probes(api, area, check, unverified):
    project = api.copy_startup_fixture()
    targets = area / "startup-targets"
    targets.mkdir()
    runtime_bytes = (project / "host/runtime.py").read_bytes()
    (targets / "runtime.py").write_bytes(runtime_bytes)
    (targets / "sentinel.json").write_bytes(b'{"must_not_read":true}\n')
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in targets.iterdir()}
    env = dict(os.environ)
    env.pop("PYTHONIOENCODING", None)
    env.pop("PYTHONPATH", None)
    # Installs the audit hook BEFORE importing the actual copied bootstrap.
    # A forbidden read/traversal attempt is recorded and blocked before it happens.
    audit_program = '''import importlib, json, os, pathlib, sys
link, targets, probe = map(os.path.abspath, sys.argv[1:])
attempts = []
def audit(event, args):
    if event not in ("open", "os.scandir") or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
    if any(path == os.path.normcase(p) or path.startswith(os.path.normcase(p) + os.sep) for p in (link, targets)):
        attempts.append({"event": event, "path": path})
        raise RuntimeError("AUDIT_BLOCKED_TARGET_ACCESS")
sys.addaudithook(audit)
try:
    importlib.import_module("host")
    observed = {"rejected": False, "reason": None}
except Exception as exc:
    observed = {"rejected": True, "reason": str(exc)}
observed["startup_target_access_attempts"] = list(attempts)
attempts.clear()
try:
    pathlib.Path(probe).read_bytes()
except RuntimeError:
    pass
observed["unguarded_read_negative_control"] = list(attempts)
print(json.dumps(observed, ensure_ascii=True))
'''
    cases = [("startup-source-file-link", "host/runtime.py", targets / "runtime.py", False, False),
             ("startup-snapshot-file-link", "modules/foreign.json", targets / "sentinel.json", False, False),
             ("startup-snapshot-directory-link", "modules/foreign-dir", targets, True, False),
             ("startup-snapshot-junction", "module-registry/foreign-junction", targets, True, True)]
    for name, relative, target, directory, junction in cases:
        link = project / relative
        original = link.read_bytes() if link.is_file() else None
        if original is not None:
            link.unlink()
        created = False
        try:
            try:
                if junction:
                    if os.name != "nt":
                        raise OSError("Windows junction unavailable")
                    made = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, timeout=10)
                    if made.returncode:
                        raise OSError("junction creation failed: " + repr(made.stderr))
                else:
                    os.symlink(target, link, target_is_directory=directory)
                created = True
            except (OSError, subprocess.TimeoutExpired) as exc:
                unverified.append({"id": name, "status": "unverified", "reason": str(exc)})
                continue
            probe = link / "sentinel.json" if directory else link
            child = subprocess.run([sys.executable, "-B", "-c", audit_program, str(link), str(targets), str(probe)], cwd=project, env=env, capture_output=True, timeout=30)
            observed = json.loads(child.stdout.decode("ascii"))
            after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in targets.iterdir()}
            observed.update({"process_exit_code": child.returncode, "target_before": before, "target_after": after,
                             "layer": "actual copied host/__init__.py including source reads and initial snapshot; before CLI dispatch"})
            check(name, child.returncode == 0 and observed["rejected"] and "links/reparse" in observed["reason"] and
                  observed["startup_target_access_attempts"] == [] and len(observed["unguarded_read_negative_control"]) == 1 and before == after, observed)
        finally:
            if created:
                os.rmdir(link) if junction else link.unlink()
            if original is not None:
                link.write_bytes(original)

    # A declared test-only implementation in the COPY avoids recursive suite runs.
    # The production CLI/host sources remain byte-identical, with their real hashes.
    fixture_source = '''from host.contracts import ModuleError, artifact, ref
class Implementation:
    def __init__(self, settings): self.settings = settings
    def invoke(self, operation, arguments, api):
        report = {"probe": "\\u03aa", "status": "failed" if self.settings.get("fail") else "passed"}
        target = artifact("evidence/report.json")
        saved = api.call(ref("storage.artifacts", "write_fixture_json"), {"path": target, "payload": report}, [target])
        if saved["outcome"] != "returned": raise ModuleError("FixtureFailed", "cannot save fixture report")
        if self.settings.get("fail"): raise ModuleError("InjectedFailure", report["probe"], effects=saved["effects"])
        return {"report": report}, saved["effects"]
'''
    (project / "modules/temporary/b00/suite.py").write_text(fixture_source, encoding="utf-8")
    catalog_path = project / "module-registry/b00/catalog.json"
    catalog = json.loads(catalog_path.read_text("utf-8"))
    suite = next(r for r in catalog["implementations"] if r["module_id"] == "test.b00")
    old_key = [suite["implementation_id"], suite["version"]]
    suite["implementation_id"] = "b00-cli-encoding-fixture"
    catalog["bootstrap"] = [[suite["implementation_id"], suite["version"]] if k == old_key else k for k in catalog["bootstrap"]]
    for row in suite["content_files"]:
        row["sha256"] = hashlib.sha256((project / row["path"]).read_bytes()).hexdigest()

    negative = '''import json, sys
try:
    print(json.dumps({"probe": "\\u03aa"}, ensure_ascii=False))
except (OSError, ValueError):
    sys.exit(2)
'''
    child = subprocess.run([sys.executable, "-B", "-c", negative], env={**env, "PYTHONIOENCODING": "gbk:strict"}, capture_output=True, timeout=30)
    check("cli-legacy-gbk-print-negative-control", child.returncode == 2, {"legacy_print_exit_code": child.returncode, "encoding": "gbk:strict", "probe": "\u03aa"})
    for name, encoding, fail, broken in [("cli-gbk", "gbk", False, None), ("cli-ascii", "ascii", False, None),
                                         ("cli-gbk-failed-run", "gbk", True, None),
                                         ("cli-output-write-failure", "gbk", False, "write"),
                                         ("cli-output-flush-failure", "gbk", False, "flush")]:
        suite["settings"] = {"fail": fail}
        suite["content_digest"] = digest({k: v for k, v in suite.items() if k != "content_digest"})
        catalog_path.write_text(json.dumps(catalog, ensure_ascii=True), encoding="utf-8")
        args = ["--plan", "experiments/specifications/b00-minimal.json", "--output", "runs/experiments/" + name]
        if broken:
            program = '''import runpy, sys
class Broken:
    def write(self, text):
        if MODE == "write": raise OSError("injected stdout write failure")
        return len(text)
    def flush(self):
        if MODE == "flush": raise OSError("injected stdout flush failure")
MODE = ''' + repr(broken) + '''
sys.stdout = Broken()
sys.argv = ["host", *sys.argv[1:]]
runpy.run_module("host", run_name="__main__")
'''
            command = [sys.executable, "-B", "-c", program, *args]
        else:
            command = [sys.executable, "-B", "-m", "host", *args]
        child = subprocess.run(command, cwd=project, env={**env, "PYTHONIOENCODING": encoding + ":strict"}, capture_output=True, timeout=30)
        saved = json.loads((project / "runs/experiments" / name / "evidence/report.json").read_text("utf-8"))
        expected = 1 if fail else 0
        if broken:
            diagnostic = json.loads(child.stderr.decode("ascii"))
            consistent = diagnostic.get("run_exit_code") == expected and "result_output_error" in diagnostic and "startup_error" not in diagnostic
            output = diagnostic
        else:
            output = json.loads(child.stdout.decode("ascii"))
            consistent = output["outcome"] == ("raised" if fail else "returned") and not child.stderr
        check(name, child.returncode == expected and consistent and saved == {"probe": "\u03aa", "status": "failed" if fail else "passed"},
              {"process_exit_code": child.returncode, "expected_exit_code": expected, "stdout_encoding": encoding + ":strict",
               "wire_encoding": "ASCII escaped JSON", "result": output, "saved_report": saved,
               "fixture": "real CLI/host with declared minimal Unicode test implementation in isolated copy"})
