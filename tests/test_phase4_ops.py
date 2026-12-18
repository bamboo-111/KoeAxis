"""Phase 4A verification: official ops modules, STD-20 shims, pure release closure, and reference_diagnostic."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import tarfile
import tempfile
import unittest
import uuid
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
ISO_SITE = ROOT / "module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages"
for p in (str(ISO_SITE), str(ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

from host.runtime import Host  # noqa: E402
from modules.official.distribution import release_builder  # noqa: E402
from modules.official.service_jobs.jobs_service import App  # noqa: E402
from modules.official.stage_export.operations import human_reference_diagnostic  # noqa: E402

OPS_MODULES = (
    "entry.web_api",
    "service.jobs",
    "observe",
    "storage.retention",
    "control.retry",
    "workflow.job",
    "distribution",
)
FORBIDDEN_STATIC = ("qwen_asr", "optimizer", "modules.temporary")
SHIMS = (
    "tools/server/mem_sampler.py",
    "tools/server/progress_snapshot.py",
    "tools/server/purge_audio.py",
    "tools/server/run_job.py",
    "tools/server/build_release.py",
    "tools/server/build_linux_profile.py",
    "tools/server/webui/jobconfig.py",
    "tools/server/webui/server.py",
)


def _forbidden_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name == r or alias.name.startswith(r + ".") for r in FORBIDDEN_STATIC):
                    hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if any(node.module == r or node.module.startswith(r + ".") for r in FORBIDDEN_STATIC):
                hits.append(node.module)
    return hits


class Phase4OpsTests(unittest.TestCase):
    def test_ops_catalog_and_full_official_ast_purity(self):
        ops_cat = json.loads((ROOT / "module-registry/ops/catalog-ops.json").read_text(encoding="utf-8"))
        self.assertEqual(ops_cat.get("admission"), "official")
        impls = ops_cat["implementations"]
        self.assertEqual(len(impls), 7)
        self.assertEqual({r["module_id"] for r in impls}, set(OPS_MODULES))
        self.assertTrue(all(r["admission"] == "official" for r in impls))

        for suffix in ("", "-312", "-312-linux"):
            cat = json.loads(
                (ROOT / f"module-registry/real_chain_runner/catalog-real-chain-runner{suffix}.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(cat.get("admission"), "official")
            self.assertEqual(len(cat["implementations"]), 24)
            for rec in cat["implementations"]:
                self.assertEqual(rec["admission"], "official")
                for cf in rec["content_files"]:
                    p = cf["path"]
                    self.assertFalse(p.startswith("modules/temporary/"), p)
                    self.assertFalse(p.startswith("experiments/"), p)

        official_root = ROOT / "modules/official"
        for py in sorted(official_root.rglob("*.py")):
            rel = py.relative_to(official_root)
            self.assertLessEqual(len(rel.parts), 2, str(rel))
            self.assertEqual(_forbidden_imports(py), [], f"Forbidden import in {py}")

    def test_host_executes_all_official_ops_modules(self):
        reg = json.loads((ROOT / "module-registry/ops/plan-entry-ops.json").read_text(encoding="utf-8"))
        out_rel = "runs/experiments/OPS-HOST-" + uuid.uuid4().hex
        self.addCleanup(shutil.rmtree, ROOT / out_rel, True)
        host = Host(ROOT, out_rel, reg)
        self.addCleanup(host.end_runs)

        # Install binding covering all 7 official ops modules.
        from host.contracts import identity

        binding_id = "ops-all"
        root_ops = [
            {"module_id": rec["module_id"], "operation_id": op_name, "interface_version": "0.2.0-ops"}
            for rec in host.catalog["implementations"]
            for op_name in host.profile["modules"][rec["module_id"]]["operations"]
        ]
        host.install_binding(
            {
                "binding_id": binding_id,
                "implementations": [identity(r) for r in host.catalog["implementations"]],
                "root_operations": root_ops,
            },
            host.catalog["implementations"],
        )
        host.new_task("ops-run", binding_id)

        def call(mod: str, op: str, args: dict) -> dict:
            res = host.invoke(
                host.envelope(
                    {"run_id": "ops-run", "binding_id": binding_id},
                    {"module_id": mod, "operation_id": op, "interface_version": "0.2.0-ops"},
                    args,
                )
            )
            self.assertEqual(res["outcome"], "returned", res)
            return res["returned"]

        status = call("entry.web_api", "status", {"plan_id": "OPS-V020-001"})
        self.assertEqual(status["status"], "ready")
        self.assertEqual(status["official_ops_modules"], list(OPS_MODULES))

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            tmp_path = Path(tmp)
            proc = tmp_path / "proc"
            (proc / "42").mkdir(parents=True)
            (proc / "42/status").write_text("Name:\tt\nPPid:\t1\nVmRSS:\t8 kB\nThreads:\t2\n", encoding="utf-8")
            mem = call("observe", "sample_memory", {"pid": 42, "proc_root": str(proc), "platform": "linux"})
            self.assertEqual(mem["snapshot"]["rss_sum_bytes"], 8192)

            run_dir = tmp_path / "run"
            (run_dir / "work").mkdir(parents=True)
            (run_dir / "work/progress.json").write_text(
                json.dumps({"done": 3, "total": 12, "status": "running", "updated_at": "2026-01-01T00:00:10+00:00"}),
                encoding="utf-8",
            )
            snap = call("observe", "progress_snapshot", {"run_dir": str(run_dir)})
            self.assertEqual(snap["snapshot"]["stage_done"], 3)

            purge_skip = call("storage.retention", "purge_audio", {"root": str(tmp_path)})
            self.assertTrue(purge_skip["report"]["skipped"])

            classified = call(
                "control.retry",
                "classify_failure",
                {"returncode": 1, "report": {"status": "failed", "category": "transport_error"}},
            )
            self.assertTrue(classified["retryable"])

            job_dry = call(
                "workflow.job",
                "run_job",
                {"config": "cfg.json", "output": "runs/experiments/ops-dry-1", "dry_run": True},
            )
            self.assertEqual(job_dry["summary"]["status"], "validated")

            web_root = tmp_path / "webroot"
            web_root.mkdir()
            enroll = tmp_path / "enroll.json"
            enroll.write_text(json.dumps({"model": "r", "weights": "w", "hop": 0.4, "members": {"A": [1.0, 0.0]}}), encoding="utf-8")
            (web_root / "job-config.json").write_text(
                json.dumps({"plan_id": "CHAIN-READY-001", "config": {"enrollment": str(enroll)}}),
                encoding="utf-8",
            )
            opts = call("service.jobs", "options", {"root": str(web_root)})
            self.assertEqual(opts["options"]["prompt_versions"][1]["name"], "v2")
            jobs = call("service.jobs", "list_jobs", {"root": str(web_root)})
            self.assertEqual(jobs["jobs"], [])

        audit = call("distribution", "audit_release", {"root": str(ROOT)})
        self.assertEqual(audit["report"]["catalog_errors"], [])
        self.assertEqual(audit["report"]["policy_conflicts"], [])
        self.assertEqual(audit["report"]["legacy_qwen_imports"], [])

    def test_pure_official_release_audit_and_staging_without_legacy_root(self):
        report = release_builder.analyze(ROOT, legacy_root=None)
        self.assertEqual(report["catalog_errors"], [])
        self.assertEqual(report["policy_conflicts"], [])
        self.assertEqual(report["parse_errors"], [])
        self.assertEqual(report["legacy_qwen_imports"], [])
        self.assertEqual(report["exact_exceptions"], {"workspace": [], "legacy": []})
        self.assertEqual([e for e in report["files"] if e["scope"] != "workspace"], [])

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            base = Path(tmp)
            s1, s2 = base / "stage1", base / "stage2"
            a1, a2 = base / "r1.tar.gz", base / "r2.tar.gz"
            m1 = release_builder.create_stage(report, ROOT, None, s1, a1)
            release_builder.create_stage(report, ROOT, None, s2, a2)
            self.assertEqual(a1.read_bytes(), a2.read_bytes())
            self.assertEqual(len(m1["files"]), report["candidate_files"])
            for entry in m1["files"]:
                target = s1 / entry["path"]
                self.assertTrue(target.is_file(), entry["path"])
                self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), entry["sha256"])
            with tarfile.open(a1, "r:gz") as tf:
                names = set(tf.getnames())
                self.assertIn("module-registry/plans.json", names)
                self.assertIn("module-registry/ops/catalog-ops.json", names)
                self.assertFalse(any(n.startswith(("legacy/", "modules/temporary/", "experiments/", "tools/server/")) for n in names))

    def test_std20_tools_server_shims_and_deploy_templates(self):
        for rel in SHIMS:
            p = ROOT / rel
            lines = p.read_text(encoding="utf-8").splitlines()
            self.assertLessEqual(len(lines), 30, rel)
            self.assertIn("modules.official.", "\n".join(lines), rel)
            self.assertNotIn("modules.temporary", "\n".join(lines), rel)

        for rel in (
            "deploy/server/Dockerfile",
            "deploy/server/koeaxis-job.service.example",
            "deploy/server/koeaxis-purge.service.example",
            "deploy/server/koeaxis-webui.service.example",
            "deploy/server/docker-compose.example.yml",
        ):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("tools/server/", txt, rel)
            self.assertNotIn("modules/temporary/", txt, rel)
            self.assertIn("modules", txt, rel)

    def test_stage_export_official_reference_diagnostic_equivalence(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            root = Path(tmp)
            ref = root / "ref.ass"
            ref.write_text(
                "[Script Info]\n[Events]\nDialogue: 0,0:00:01.00,0:00:02.00,理名,,0,0,0,,こんにちは\n",
                encoding="utf-8",
            )
            work = root / "work"
            (work / "export").mkdir(parents=True)
            row = [{"start_time": 1000, "end_time": 2000, "speaker": "理名", "original_subtitle": "こんにちは"}]
            (work / "split_segments.json").write_text(json.dumps(row), encoding="utf-8")
            (work / "normalized_segments.json").write_text(json.dumps(row), encoding="utf-8")
            (work / "export/subtitles.ass").write_text(ref.read_text(encoding="utf-8"), encoding="utf-8")

            diag = human_reference_diagnostic(work, ref)
            self.assertEqual(diag["schema"], "gold54-human-reference-diagnostic/v2")
            self.assertEqual(diag["stages"]["normalized"]["content"]["edits"], 0)
            self.assertEqual(diag["stages"]["split"]["content"]["reference_rows"], 1)

    def test_webui_app_direct_host_runner_hook(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            root = Path(tmp)
            (root / "input").mkdir()
            (root / "input/e.json").write_text(
                json.dumps({"model": "r", "weights": "w", "hop": 0.4, "members": {"A": [1.0, 0.0]}}),
                encoding="utf-8",
            )
            (root / "job-config.json").write_text(
                json.dumps({"plan_id": "CHAIN-READY-001", "config": {"media": "/m", "enrollment": str(root / "input/e.json")}}),
                encoding="utf-8",
            )
            calls: list[str] = []

            def direct_runner(job, config_path, out_dir):
                calls.append(job["id"])
                (out_dir / "work/export").mkdir(parents=True)
                (out_dir / "work/export/subtitles.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nok\n", encoding="utf-8")
                return 0

            app = App(root, "t" * 32, host_runner=direct_runner, start_worker=False)
            self.assertEqual(app.launch, "modules/official/workflow_job/launch.py")
            up_dir = app.uploads / "20261125-000001-abcdef"
            up_dir.mkdir(parents=True)
            (up_dir / "media.wav").write_bytes(b"wav")
            job = app.create_job({"media_upload": up_dir.name, "confirm_cost": True})
            app.run(job)
            self.assertEqual(calls, [job["id"]])
            saved = app.load(job["id"])
            self.assertEqual(saved["state"], "completed")

    def test_sync_catalogs_recomputes_sha_and_digest(self):
        from host.contracts import digest as canonical_digest

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            root = Path(tmp)
            src = root / "modules/official/demo.py"
            src.parent.mkdir(parents=True)
            src.write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
            cat_rel = "module-registry/real_chain_runner/catalog-demo.json"
            cat_path = root / cat_rel
            cat_path.parent.mkdir(parents=True)
            rec = {
                "module_id": "demo.mod",
                "implementation_id": "official-demo",
                "version": "0.1.0",
                "content_files": [{"path": "modules/official/demo.py", "sha256": "0" * 64}],
            }
            rec["content_digest"] = "1" * 64
            cat_path.write_text(
                json.dumps({"implementations": [rec]}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )

            res = release_builder.sync_catalogs(root, catalogs=[cat_rel])
            self.assertTrue(res["ok"])
            self.assertEqual(res["crlf_files"], [])
            self.assertEqual(res["catalogs"], {cat_rel: 1})

            synced = json.loads(cat_path.read_text(encoding="utf-8"))["implementations"][0]
            expected_sha = hashlib.sha256(src.read_bytes()).hexdigest()
            self.assertEqual(synced["content_files"][0]["sha256"], expected_sha)
            self.assertEqual(
                synced["content_digest"],
                canonical_digest({k: v for k, v in synced.items() if k != "content_digest"}),
            )
            self.assertNotIn(b"\r\n", cat_path.read_bytes())

    def test_release_candidate_parses_pinned_requirements_and_host_has_no_temporary_import(self):
        import ast

        cand = release_builder.analyze(ROOT)
        by_req = {row["mapped_import"]: row for row in cand["requirements_comparison"]}
        for pkg in ("numpy", "httpx", "soundfile", "requests", "orjson", "filelock"):
            self.assertIn(pkg, by_req)
            self.assertTrue(by_req[pkg]["direct_import_observed"], f"expected {pkg} observed")
        self.assertIn("yaml", by_req)

        tree = ast.parse((ROOT / "host/runtime.py").read_text(encoding="utf-8"))
        temp_imports = [
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("modules.temporary")
        ]
        self.assertEqual(temp_imports, [])

    def test_release_analyze_reports_corrupt_or_missing_ops_profile_without_crashing(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            root = Path(tmp)
            cat_dir = root / "module-registry/real_chain_runner"
            ops_dir = root / "module-registry/ops"
            cat_dir.mkdir(parents=True)
            ops_dir.mkdir(parents=True)
            (cat_dir / "contracts-real-chain-runner-312.json").write_text("{}", encoding="utf-8", newline="\n")
            (cat_dir / "catalog-real-chain-runner-312.json").write_text('{"implementations":[]}', encoding="utf-8", newline="\n")
            (ops_dir / "catalog-ops.json").write_text('{"implementations":[]}', encoding="utf-8", newline="\n")
            # Missing ops_profile should be reported in catalog_errors, not raise FileNotFoundError.
            missing = release_builder.analyze(root)
            self.assertTrue(any(e["path"] == release_builder.OPS_PROFILE and e["kind"] == "runtime_missing" for e in missing["catalog_errors"]))
            # Invalid JSON ops_profile should also be reported in catalog_errors.
            (ops_dir / "contracts-ops.json").write_text("{broken", encoding="utf-8", newline="\n")
            corrupt = release_builder.analyze(root)
            self.assertTrue(any(e["path"] == release_builder.OPS_PROFILE and e["kind"] == "runtime_unreadable_or_unsafe" for e in corrupt["catalog_errors"]))


if __name__ == "__main__":
    unittest.main()
