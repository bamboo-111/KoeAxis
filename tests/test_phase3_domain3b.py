"""Phase 3 Domain 3B verification: 24/24 official admission, runtime/MFA/align/realign/workflow, release Option A."""
from __future__ import annotations

import ast
import contextlib
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ISO_SITE = ROOT / "module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages"
for p in (str(ISO_SITE), str(ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def _ensure_isolated_json_repair() -> None:
    import importlib
    iso_str = str(ISO_SITE)
    if iso_str in sys.path:
        sys.path.remove(iso_str)
    sys.path.insert(0, iso_str)
    for k in list(sys.modules):
        if k == "json_repair" or k.startswith("json_repair."):
            sys.modules.pop(k, None)
    importlib.invalidate_caches()

from host import runtime as host_runtime  # noqa: E402
from host.contracts import ModuleError  # noqa: E402
from host.contracts import identity, ref  # noqa: E402
import time  # noqa: E402
from modules.official.common.alignment_state import (  # noqa: E402
    MUSIC_REGION_STATE,
    compatibility_status,
    derive_alignment_state,
    overlaps_music_region,
    read_music_region_evidence,
    seconds_to_ms,
)
from modules.official.common.models import AlignedToken  # noqa: E402
from modules.official.provider_mfa import mfa_environment, mfa_guards, mfa_lab, mfa_words  # noqa: E402
from modules.official.provider_mfa import operations as mfa_ops  # noqa: E402
from modules.official.resource_runtime import operations as resource_ops  # noqa: E402
from modules.official.resource_runtime import stage_process  # noqa: E402
from modules.official.stage_align import aligner, cpu_loader, fallback  # noqa: E402
from modules.official.stage_proofread_realign import operations as realign_ops  # noqa: E402
from modules.official.workflow_pipeline import operations as workflow_ops  # noqa: E402
from tools.server import build_release as release  # noqa: E402

RUNNER_PROFILES = ("", "-312", "-312-linux")
DOMAIN3B_MODULES = (
    "stage.align",
    "provider.mfa",
    "stage.proofread_realign",
    "resource.models",
    "resource.execution",
    "workflow.pipeline",
)
FORBIDDEN_STATIC_ROOTS = ("qwen_asr", "optimizer", "modules.temporary")


def _static_forbidden_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if any(name == root or name.startswith(root + ".") for root in FORBIDDEN_STATIC_ROOTS):
                    hits.append(name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module
            if any(mod == root or mod.startswith(root + ".") for root in FORBIDDEN_STATIC_ROOTS):
                hits.append(mod)
    return hits


@contextlib.contextmanager
def _block_network():
    def _deny(*args, **kwargs):
        raise AssertionError("network socket access is forbidden in offline tests")

    with mock.patch.object(socket.socket, "connect", side_effect=_deny):
        with mock.patch.object(socket.socket, "connect_ex", side_effect=_deny):
            with mock.patch.object(socket, "create_connection", side_effect=_deny):
                yield


class Domain3BVerificationTests(unittest.TestCase):
    def test_three_runner_catalogs_full_official_and_ast_purity(self):
        for suffix in RUNNER_PROFILES:
            profile_path = ROOT / f"module-registry/real_chain_runner/contracts-real-chain-runner{suffix}.json"
            catalog_path = ROOT / f"module-registry/real_chain_runner/catalog-real-chain-runner{suffix}.json"
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

            self.assertEqual(catalog.get("admission"), "official", catalog_path.name)
            self.assertNotIn("legacy_sources", profile, profile_path.name)
            self.assertNotIn("legacy_sources", catalog, catalog_path.name)

            impls = catalog["implementations"]
            self.assertEqual(len(impls), 24, catalog_path.name)
            self.assertTrue(all(r["admission"] == "official" for r in impls), catalog_path.name)
            by_mod = {r["module_id"]: r for r in impls}
            for mod in DOMAIN3B_MODULES:
                rec = by_mod[mod]
                self.assertRegex(rec["source"], r"^modules/official/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.py$")
                content_paths = {item["path"] for item in rec["content_files"]}
                self.assertIn(rec["source"], content_paths)

            self.assertIn(
                "modules/official/resource_runtime/stage_worker.py",
                {item["path"] for item in by_mod["resource.models"]["content_files"]},
            )
            self.assertEqual(by_mod["workflow.pipeline"]["implementation_id"], "official-workflow-pipeline")

        official_root = ROOT / "modules/official"
        py_files = sorted(official_root.rglob("*.py"))
        self.assertGreater(len(py_files), 0)
        for py_file in py_files:
            rel = py_file.relative_to(official_root)
            self.assertLessEqual(
                len(rel.parts),
                2,
                f"Official Python file violates single-subdir Host depth: {py_file}",
            )
            hits = _static_forbidden_imports(py_file)
            self.assertEqual(hits, [], f"Forbidden static import in {py_file}: {hits}")

    def test_official_resource_runtime_and_host_worker_resolution(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            root = Path(tmp)
            lock_path = root / "test.lock"
            created: list[dict] = []

            class _FakeApi:
                config_view = {
                    "entries": {
                        "legacy_root": str(root / "legacy"),
                        "align_bf16_storage": "0",
                        "cpu_threads": "2",
                        "prompt_version": "v2",
                    }
                }

                def resource_create(self, kind, scope, options):
                    created.append({"kind": kind, "scope": scope, "options": options})
                    return "handle-1"

                def resource_borrow(self, handle, action, payload):
                    return {"path": str(lock_path), "locked": True}

                def resource_release(self, handle):
                    return {"state": "released", "handle": handle}

            api = _FakeApi()
            overrides = resource_ops.non_secret_env_overrides(api)
            self.assertEqual(overrides["KOEAXIS_ALIGN_BF16_STORAGE"], "0")
            self.assertEqual(overrides["KOEAXIS_CPU_THREADS"], "2")
            self.assertEqual(overrides["KOEAXIS_PROMPT_VERSION"], "v2")

            exec_impl = resource_ops.Implementation({"role": "resource_execution"})
            out, effects = exec_impl.invoke("acquire_lock", {"lock_path": str(lock_path), "timeout_seconds": 5}, api)
            self.assertTrue(out["acquired"])
            self.assertTrue(out["cooperative_only"])
            self.assertEqual(len(effects), 1)
            self.assertEqual(created[0]["kind"], "execution_lock")

            rel_out, rel_effects = exec_impl.invoke("release_lock", {"handle": "handle-1"}, api)
            self.assertTrue(rel_out["released"])
            self.assertEqual(len(rel_effects), 1)

            with self.assertRaises(ModuleError):
                resource_ops.Implementation({"role": "resource_models"}).invoke("acquire_worker", {"scope": "bad"}, api)

            self.assertTrue((ROOT / "modules/official/resource_runtime/stage_worker.py").is_file())
            self.assertTrue(hasattr(host_runtime.Host, "_create_stage_worker"))
            fake_proc = mock.MagicMock()
            with mock.patch.object(stage_process, "_Process", return_value=fake_proc) as patched:
                worker = host_runtime.Host._create_stage_worker(
                    SimpleNamespace(project=ROOT),
                    {"env_overrides": {"K": "V"}},
                )
                self.assertIs(worker, fake_proc)
                patched.assert_called_once()
                _, kwargs = patched.call_args
                self.assertEqual(
                    Path(kwargs["worker_script"]).resolve(),
                    (ROOT / "modules/official/resource_runtime/stage_worker.py").resolve(),
                )

    def test_official_provider_mfa_helpers_and_guards(self):
        self.assertEqual(mfa_lab.clean_mfa_lab_text("「ええ、はい！」\n"), "ええ はい")
        self.assertEqual(mfa_lab.normalize_mfa_candidate_lab_text("え はい"), "はい")
        self.assertTrue(mfa_lab.needs_manifest_lab_fallback(""))

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            grid = Path(tmp) / "words.json"
            grid.write_text(
                json.dumps({"tiers": {"words": {"entries": [[0.1, 0.5, "テスト"], [0.6, 0.9, "<unk>"]]}}}),
                encoding="utf-8",
            )
            words = mfa_words.read_mfa_words(grid)
            self.assertEqual(len(words), 2)
            global_words = mfa_words.globalize_mfa_words(words, clip_start_ms=1000)
            self.assertEqual(global_words[0]["start_ms"], 1100)
            quality = mfa_words.evaluate_mfa_words(global_words)
            self.assertTrue(quality["usable"])
            self.assertEqual(quality["unknown_count"], 1)

            guard = mfa_guards.local_mfa_ass_guard(
                {"start_ms": 1000, "end_ms": 2000, "text": "テスト"},
                "テスト",
                [global_words[0]],
                {"usable": True, "unknown_count": 0},
            )
            self.assertEqual(guard["status"], "PASS")
            self.assertTrue(guard["time_overlaps_candidate"])

        with mock.patch.dict(os.environ, {"MFA_ROOT_DIR": "", "CONDA_EXE": ""}, clear=False):
            info = mfa_environment.detect_mfa_environment()
            self.assertIn("executable", info)
            self.assertIn("available", info)

        with self.assertRaises(ModuleError):
            mfa_ops.Implementation({"role": "mfa"}).invoke("unknown_op", {}, None)

    def test_official_stage_align_helpers_and_alignment_state(self):
        self.assertEqual(seconds_to_ms(1.25), 1250)
        self.assertEqual(derive_alignment_state({"status": "completed", "alignment_unit": "token", "tokens": [{"start_time": 0.1, "end_time": 0.4}]}), "completed_exact")
        self.assertEqual(derive_alignment_state({"status": "failed"}), "failed")
        self.assertEqual(compatibility_status("failed"), "failed")
        self.assertEqual(MUSIC_REGION_STATE, "SKIPPED_MUSIC_REGION")
        self.assertIsNotNone(overlaps_music_region({"global_start_time": 1.0, "global_end_time": 2.0}, [{"name": "m", "start_ms": 1500, "end_ms": 2500}]))

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            work = Path(tmp)
            reports = work / "reports"
            reports.mkdir()
            (reports / "music.json").write_text(
                json.dumps({"intervals": {"intro": {"start_ms": 0, "end_ms": 1000}}}),
                encoding="utf-8",
            )
            intervals, report_path, _, err = read_music_region_evidence(work)
            self.assertIsNone(err)
            self.assertTrue(report_path)
            self.assertEqual(len(intervals), 1)

            self.assertEqual(cpu_loader.resource_device({"device": "cpu"}), "cpu")
            with self.assertRaises(ModuleError):
                cpu_loader.resource_device({"device": "tpu"})
            self.assertEqual(cpu_loader.model_options("cpu")["dtype"], "float32")
            with self.assertRaises(ValueError):
                cpu_loader.validate_align_resources({})

            row = {
                "segment_id": "seg-1",
                "audio_path": str(work / "a.wav"),
                "global_start_time": 1.0,
                "global_end_time": 3.0,
                "text": "あいうえ",
                "status": "completed",
            }
            coarse = fallback.coarse_row(row, {"status": "failed"}, "test_reason")
            self.assertEqual(coarse["alignment_state"], "completed_coarse")
            self.assertEqual(len(coarse["tokens"]), 4)
            self.assertEqual(coarse["align_degraded"], "test_reason")

        cfg = aligner.AlignTimingValidationConfig()
        self.assertEqual(
            aligner.validate_aligned_token_timing([], 0.0, 2.0, config=cfg),
            "alignment returned no tokens",
        )
        issue = aligner.validate_aligned_token_timing(
            [AlignedToken("あい", 0.0, 1.0), AlignedToken("うえ", 1.0, 2.0)],
            0.0,
            2.0,
            config=cfg,
        )
        self.assertIsNone(issue)

    def test_official_proofread_realign_and_workflow_pipeline(self):
        self.assertEqual(realign_ops.realign_device("cpu"), "cpu")
        with self.assertRaises(ModuleError):
            realign_ops.realign_device("tpu")
        self.assertIsNone(realign_ops.realign_resources(None))

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            root = Path(tmp)
            work = root / "work"
            work.mkdir()
            model_dir = root / "align"
            model_dir.mkdir()
            res = {"align_model": str(model_dir)}
            for k in ("mfa_exe", "mfa_dictionary", "mfa_acoustic"):
                p = root / k
                p.write_bytes(k.encode())
                res[k] = str(p)
            validated = realign_ops.realign_resources(res)
            self.assertEqual(validated["align_model"], model_dir)

            before_root = mfa_environment.find_project_mfa_root
            before_cmd = mfa_environment.build_project_mfa_command
            before_env = dict(os.environ)
            with realign_ops.mfa_externalized(work, validated):
                self.assertEqual(mfa_environment.build_project_mfa_command()[1], res["mfa_exe"])
                self.assertTrue((work / "mfa-root/pretrained_models/dictionary/japanese_mfa.dict").is_file())
            self.assertIs(mfa_environment.find_project_mfa_root, before_root)
            self.assertIs(mfa_environment.build_project_mfa_command, before_cmd)
            self.assertEqual(dict(os.environ), before_env)

            # 0-pending offline execution writes reports/proofread_realign.json inside workdir.
            with mock.patch.object(realign_ops, "PROJECT", root):
                (work / "experiments/mimo-proofread").mkdir(parents=True)
                (work / "experiments/mimo-proofread/mimo_proofread_segments.json").write_text("{}", encoding="utf-8")
                out = realign_ops.run_proofread_realign(work, device="cpu")
                self.assertEqual(out["returncode"], 0)
                self.assertEqual(out["business"]["pending_count"], 0)

            sample = root / "sample.bin"
            sample.write_bytes(b"abc")
            cfg_res = {
                "media": str(sample),
                "model": str(model_dir),
                "model_cache": str(model_dir),
                "enrollment": str(sample),
                "weights": str(sample),
                "memory": str(sample),
                "proofread_realign_device": "cpu",
                "align_resources": res,
            }
            fin = workflow_ops._finish_arguments(cfg_res, work, "stage.proofread_realign")
            self.assertEqual(fin["device"], "cpu")
            self.assertEqual(fin["align_resources"], res)
            sig1 = workflow_ops._input_signature(cfg_res)
            sig2 = workflow_ops._input_signature(cfg_res)
            self.assertEqual(sig1, sig2)

            with workflow_ops._content_environment({"content_context": "togeradi-v1"}):
                self.assertEqual(os.environ.get("OPT54_CONTENT_CONTEXT"), "togeradi-v1")
            with self.assertRaises(ModuleError):
                with workflow_ops._content_environment({"content_context": "invalid-ctx"}):
                    pass

        wf_impl = workflow_ops.Implementation({"role": "root"})
        with self.assertRaises(ModuleError):
            wf_impl.invoke("run", {"plan_id": "WRONG-PLAN"}, None)
        with self.assertRaises(ModuleError):
            workflow_ops.Implementation({"role": "other"}).invoke("run", {"plan_id": "CHAIN-READY-001"}, None)

    def test_async_media_worker_overlap_and_host_abort(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            root = Path(tmp)
            script = root / "fake_media_worker.py"
            script.write_text(
                "import json, os, sys, time\n"
                "proto = os.fdopen(os.dup(1), 'wb', buffering=0)\n"
                "def send(v): proto.write(json.dumps(v).encode('utf-8') + b'\\n')\n"
                "send({'pid': os.getpid()})\n"
                "for line in sys.stdin.buffer:\n"
                "    req = json.loads(line)\n"
                "    op = req.get('op')\n"
                "    if op == 'close':\n"
                "        send({'ok': True, 'result': None})\n"
                "        break\n"
                "    if op == 'media':\n"
                "        time.sleep(0.35)\n"
                "        send({'ok': True, 'result': {'status': 'completed', 'role': req['role']}})\n"
                "    else:\n"
                "        send({'ok': False, 'error': {'module': 'builtins', 'type': 'ValueError', 'message': 'bad'}})\n",
                encoding="utf-8",
                newline="\n",
            )
            proc = stage_process._Process(worker_script=script)
            try:
                t0 = time.perf_counter()
                started = proc.call_raw("media_start", role="speaker", config={"work": str(root)})
                self.assertTrue(started["started"])
                start_elapsed = time.perf_counter() - t0
                self.assertLess(start_elapsed, 0.25)

                time.sleep(0.35)
                collected = proc.call_raw("media_collect")
                total_elapsed = time.perf_counter() - t0
                self.assertEqual(collected["result"]["status"], "completed")
                self.assertGreaterEqual(collected["worker_wall_seconds"], 0.25)
                self.assertLess(total_elapsed, 0.62)
            finally:
                proc._stop()

        # Verify real Host `resource.models/{start,collect}_media_worker` lifecycle and failure abort cleanup.
        out_name = "runs/experiments/D3B-ASYNC-" + os.urandom(6).hex()
        out_dir = (ROOT / out_name).resolve()
        self.addCleanup(lambda: __import__("shutil").rmtree(out_dir, True))
        catalog = "module-registry/real_chain_runner/catalog-real-chain-runner-312.json"
        cat_data = json.loads((ROOT / catalog).read_text(encoding="utf-8"))
        rec_rm = next(r for r in cat_data["implementations"] if r["module_id"] == "resource.models")
        plan_reg = json.loads((ROOT / "module-registry/real_chain_runner/plan-entry-312.json").read_text(encoding="utf-8"))
        _ensure_isolated_json_repair()
        host = host_runtime.Host(str(ROOT), out_name, plan_reg)
        host.install_binding(
            {
                "binding_id": "d3b-async",
                "implementations": [identity(rec_rm)],
                "root_operations": [
                    ref("resource.models", "start_media_worker", "0.1.0-real-chain-runner"),
                    ref("resource.models", "collect_media_worker", "0.1.0-real-chain-runner"),
                ],
            },
            [rec_rm],
        )
        task = host.new_task("d3b-async-run", "d3b-async")
        work = out_dir / "work"
        work.mkdir(parents=True, exist_ok=True)
        env = host.envelope(task, ref("resource.models", "start_media_worker", "0.1.0-real-chain-runner"), {"role": "speaker", "config": {"work": str(work)}})
        started_res = host.invoke(env)["returned"]
        handle = started_res["handle"]
        env_abort = host.envelope(task, ref("resource.models", "collect_media_worker", "0.1.0-real-chain-runner"), {"handle": handle, "abort": True})
        aborted = host.invoke(env_abort)["returned"]["report"]
        self.assertEqual(aborted["status"], "aborted")
        host.end_run("d3b-async-run")
        recs = [r for r in host.resources.snapshot() if r["id"] == handle]
        self.assertEqual(recs[0]["state"], "released")

    def test_workflow_pipeline_parallel_speaker_prefetch_and_abort(self):
        from tests.test_real_chain_root_contract import STAGES, make_config

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            cfg["cloud_asr"] = {"backend": "cloud", "fallback": "none"}

            # Policy matrix checks
            class _DeclApi:
                def __init__(self, calls):
                    self.declaration = {"calls": calls}

            decl_api = _DeclApi(["stage.speaker/start_bound", "stage.speaker/collect_bound"])
            with mock.patch.dict(os.environ, {"KOEAXIS_STAGE_ISOLATION": "1", "QIANWEN_API_KEY": ""}, clear=False):
                self.assertFalse(workflow_ops._should_prefetch_speaker(cfg, None, decl_api))
                self.assertTrue(workflow_ops._should_prefetch_speaker(dict(cfg, parallel_speaker="force"), None, decl_api))
                self.assertFalse(workflow_ops._should_prefetch_speaker(dict(cfg, parallel_speaker=False), None, decl_api))
            with mock.patch.dict(os.environ, {"KOEAXIS_STAGE_ISOLATION": "1", "QIANWEN_API_KEY": "sk-test"}, clear=False):
                self.assertTrue(workflow_ops._should_prefetch_speaker(cfg, None, decl_api))
                self.assertTrue(workflow_ops._should_prefetch_speaker(dict(cfg, device="cuda"), None, decl_api))
                self.assertTrue(workflow_ops._should_prefetch_speaker(dict(cfg, device="auto"), None, decl_api))
                self.assertFalse(workflow_ops._should_prefetch_speaker(dict(cfg, cloud_asr={"backend": "local"}), None, decl_api))

            class ParallelRecordingApi:
                def __init__(self, out_dir, fail_transcribe=False):
                    self.out = Path(out_dir)
                    self.work = self.out / "work"
                    self.fail_transcribe = fail_transcribe
                    self.events = []
                    self.declaration = {
                        "calls": [
                            "stage.prepare/run_bound",
                            "stage.transcribe/run_bound",
                            "stage.correct/run_bound",
                            "stage.align/run_bound",
                            "stage.speaker/run_bound",
                            "stage.speaker/start_bound",
                            "stage.speaker/collect_bound",
                            "stage.split/run_bound",
                            "stage.translate/run_bound",
                            "stage.audio_review/run_bound",
                            "stage.proofread_realign/run",
                            "quality/run",
                            "stage.normalize/run",
                            "stage.export/run",
                        ]
                    }

                def snapshot(self):
                    return {"environment": {"output": self.out.relative_to(ROOT).as_posix()}}

                def _w(self, path, text="ok"):
                    p = Path(path)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(text, encoding="utf-8", newline="\n")
                    return str(p)

                def call(self, target, args, artifacts=None):
                    mod = target["module_id"]
                    op = target["operation_id"]
                    self.events.append((mod, op, dict(args)))
                    w = self.work
                    if mod == "stage.prepare":
                        return {"outcome": "returned", "returned": {"report": {
                            "status": "completed", "artifact": self._w(w / "segments.json"), "audio": self._w(w / "audio.wav")
                        }}}
                    if mod == "stage.speaker" and op == "start_bound":
                        return {"outcome": "returned", "returned": {"prefetch": {"handle": "res-sp-1", "pid": 9999, "started_unix_s": 1.0}}}
                    if mod == "stage.speaker" and op == "collect_bound":
                        if args.get("abort"):
                            return {"outcome": "returned", "returned": {"report": {"status": "aborted", "handle": args["handle"]}}}
                        return {"outcome": "returned", "returned": {"report": {
                            "status": "completed",
                            "artifact": self._w(w / "speaker_scores.npz", "sp"),
                            "worker_timing": {"started_unix_s": 1.0, "finished_unix_s": 1.4, "worker_wall_seconds": 0.4},
                        }}}
                    if mod == "stage.transcribe":
                        if self.fail_transcribe:
                            return {"outcome": "returned", "returned": {"report": {"status": "failed", "artifact": self._w(w / "transcript_segments.raw.json")}}}
                        return {"outcome": "returned", "returned": {"report": {"status": "completed", "artifact": self._w(w / "transcript_segments.raw.json")}}}
                    if mod == "stage.correct":
                        for item in artifacts:
                            self._w(self.out / item["locator"], "corrected")
                        return {"outcome": "returned", "returned": {"report": {"failed": 0, "load_transcripts": True, "input_preserved": True, "corrected_count": 1}}}
                    if mod == "stage.align":
                        assert (w / "speaker_scores.npz").is_file()
                        return {"outcome": "returned", "returned": {"report": {"failed": 0, "count": 1, "aligned_path": self._w(w / "alignment/aligned_segments.json")}}}
                    if mod == "stage.split":
                        return {"outcome": "returned", "returned": {"report": {"status": "partial", "business_complete": True, "artifact": self._w(self.out / "stages/split-a/split_segments.json")}}}
                    if mod == "stage.translate":
                        return {"outcome": "returned", "returned": {"report": {"status": "partial", "business_complete": True, "artifact": self._w(self.out / "stages/translate-a/translated_segments.json")}}}
                    if mod == "stage.audio_review":
                        mdir = self.out / "stages/audio-openai/experiments/mimo-proofread"
                        for n in ("mimo_proofread_segments.json", "mimo_proofread_report.json", "mimo_stage1_text_suspect_report.json", "mimo_stage2_nearby_audio_report.json"):
                            self._w(mdir / n)
                        return {"outcome": "returned", "returned": {"report": {"status": "partial", "phase": "full", "business_ok": True, "artifact": str(mdir / "mimo_proofread_segments.json")}}}
                    rep = {"returncode": 0, "business": {"status": "PASS"}, "artifact": self._w(w / ("art-" + mod))}
                    if mod == "stage.export":
                        self._w(w / "export/subtitles.ass")
                        self._w(w / "final_quality.json")
                        rep["post_export_quality"] = {"status": "PASS"}
                    return {"outcome": "returned", "returned": {"report": rep}}

            exp_dir = ROOT / ("runs/experiments/D3B-PAR-" + os.urandom(6).hex())
            exp_fail = ROOT / ("runs/experiments/D3B-PARF-" + os.urandom(6).hex())
            self.addCleanup(lambda: __import__("shutil").rmtree(exp_dir, True))
            self.addCleanup(lambda: __import__("shutil").rmtree(exp_fail, True))
            with mock.patch.dict(os.environ, {"KOEAXIS_STAGE_ISOLATION": "1"}, clear=False):
                api_ok = ParallelRecordingApi(exp_dir)
                res, _ = workflow_ops.Implementation({"role": "root"}).invoke(
                    "run", {"plan_id": "CHAIN-READY-001", "config": dict(cfg, parallel_speaker="force")}, api_ok
                )
                report_stages = [s["stage"] for s in res["report"]["stages"]]
                self.assertEqual(tuple(report_stages), STAGES)
                sp_report = res["report"]["stages"][4]["report"]
                self.assertTrue(sp_report["parallel_prefetch"]["enabled"])
                self.assertTrue(sp_report["parallel_prefetch"]["released_before_align"])
                ops_seq = [(m, o) for m, o, _ in api_ok.events]
                self.assertLess(ops_seq.index(("stage.speaker", "start_bound")), ops_seq.index(("stage.transcribe", "run_bound")))
                self.assertLess(ops_seq.index(("stage.speaker", "collect_bound")), ops_seq.index(("stage.align", "run_bound")))
                self.assertNotIn(("stage.speaker", "run_bound"), ops_seq)

                api_fail = ParallelRecordingApi(exp_fail, fail_transcribe=True)
                with self.assertRaises(ModuleError):
                    workflow_ops.Implementation({"role": "root"}).invoke(
                        "run", {"plan_id": "CHAIN-READY-001", "config": dict(cfg, parallel_speaker="force")}, api_fail
                    )
                aborts = [a for m, o, a in api_fail.events if (m, o) == ("stage.speaker", "collect_bound") and a.get("abort") is True]
                self.assertEqual(len(aborts), 1)

    def test_release_audit_pure_official_phase4_boundary(self):
        with _block_network():
            report = release.analyze(ROOT)
        self.assertEqual(report["catalog_errors"], [])
        self.assertEqual(report["policy_conflicts"], [])
        self.assertEqual(report["parse_errors"], [])
        self.assertEqual(release.WORKSPACE_EXCEPTIONS, frozenset())
        self.assertEqual(release.LEGACY_EXCEPTIONS, frozenset())
        self.assertEqual(report["legacy_qwen_imports"], [])
        self.assertEqual([f for f in report["files"] if f["scope"] != "workspace"], [])

        for item in report["files"]:
            path = item["path"]
            self.assertFalse(path.startswith("modules/temporary/"), path)
            self.assertFalse(path.startswith("experiments/"), path)
            self.assertFalse(path.startswith("tools/server/"), path)

        runner_catalog = json.loads(
            (ROOT / "module-registry/real_chain_runner/catalog-real-chain-runner-312.json").read_text(encoding="utf-8")
        )
        for rec in runner_catalog["implementations"]:
            for entry in rec["content_files"]:
                rel = entry["path"]
                self.assertFalse(
                    rel.startswith("modules/temporary/"),
                    f"Official catalog must not package temporary file: {rel}",
                )
                if rel.endswith(".py") and (ROOT / rel).is_file():
                    hits = _static_forbidden_imports(ROOT / rel)
                    if rel.startswith("host/"):
                        hits = [h for h in hits if not h.startswith("modules.temporary.")]
                    self.assertEqual(hits, [], f"Catalog workspace file {rel} statically imports forbidden {hits}")


class StageAlignDPDecoderTests(unittest.TestCase):
    def test_dp_monotonic_decode_bins_global_monotonic_and_penalty_rules(self):
        import numpy as np

        # Independent argmax picks [1, 8, 2, 9] (backjumps at slot 2).
        # Global monotonic DP picks the second-best monotonic peak at [1, 2, 2, 9]
        # instead of hard-copying slot 2 to 8.
        logits = np.full((4, 12), -20.0, dtype=np.float32)
        logits[0, 1] = 8.0
        logits[1, 8] = 5.0
        logits[1, 2] = 4.5
        logits[2, 2] = 8.0
        logits[3, 9] = 8.0

        bins_p0 = aligner.dp_monotonic_decode_bins(logits, zero_dur_penalty=0.0)
        self.assertEqual(bins_p0, [1, 2, 2, 9])
        self.assertTrue(all(a <= b for a, b in zip(bins_p0, bins_p0[1:])))
        self.assertTrue(all(0 <= b < 12 for b in bins_p0))

        # Word 0 has overwhelming zero-duration peak at bin 3 (margin > penalty),
        # while word 1 has close bins (3 vs 4, margin 0.2 < penalty 0.5) and adjacent touching (3 == 3) is NEVER penalized.
        logits2 = np.full((4, 8), -20.0, dtype=np.float32)
        logits2[0, 3] = 10.0
        logits2[1, 3] = 10.0
        logits2[1, 4] = 2.0
        logits2[2, 3] = 9.0
        logits2[3, 3] = 6.0
        logits2[3, 4] = 5.8

        self.assertEqual(aligner.dp_monotonic_decode_bins(logits2, zero_dur_penalty=0.0), [3, 3, 3, 3])
        self.assertEqual(aligner.dp_monotonic_decode_bins(logits2, zero_dur_penalty=0.5), [3, 3, 3, 4])

    def test_run_segment_decoder_dispatch_and_inference_mode(self):
        import numpy as np
        import torch
        from modules.official.common.models import TranscriptSegment

        class _Inputs(dict):
            def to(self, *_args, **_kwargs):
                return self

        class _FakeThinker:
            def __init__(self, logits_tensor):
                self.logits_tensor = logits_tensor
                self.saw_inference_mode = False

            def __call__(self, **_inputs):
                self.saw_inference_mode = torch.is_inference_mode_enabled()
                return SimpleNamespace(logits=self.logits_tensor)

        class _FakeInnerModel:
            def __init__(self, logits_tensor):
                self.thinker = _FakeThinker(logits_tensor)
                self.device = torch.device("cpu")
                self.dtype = torch.float32

        class _FakeProcessor:
            def __call__(self, *, text, audio, return_tensors="pt", padding=True):
                del text, audio, return_tensors, padding
                return _Inputs(input_ids=torch.tensor([[10, 99, 99, 11, 99, 99]], dtype=torch.long))

        class _FakeAlignerProcessor:
            def encode_timestamp(self, text, language):
                del text, language
                return ["はい", "世界"], "encoded"

        # 1.6s audio -> max_bin = min(T-1, ceil(1600/80)+1) = 21; put an out-of-range trap peak at bin 40
        logits_arr = torch.full((1, 6, 50), -20.0, dtype=torch.float32)
        logits_arr[0, 1, 2] = 9.0
        logits_arr[0, 2, 6] = 9.0
        logits_arr[0, 4, 7] = 9.0
        logits_arr[0, 5, 40] = 20.0
        logits_arr[0, 5, 18] = 8.0

        class _FakeQwenModel:
            def __init__(self):
                self.model = _FakeInnerModel(logits_arr)
                self.processor = _FakeProcessor()
                self.aligner_processor = _FakeAlignerProcessor()
                self.timestamp_token_id = 99
                self.timestamp_segment_time = 80.0
                self.align_called = 0

            def align(self, *, audio, text, language):
                del audio, text, language
                self.align_called += 1
                return {"tokens": [{"text": "はい", "start": 0.1, "end": 0.5}, {"text": "世界", "start": 0.5, "end": 1.2}]}

        # Attach normalize_audios on the module of _FakeQwenModel
        fake_mod = sys.modules[_FakeQwenModel.__module__]
        fake_wav = np.zeros(25600, dtype=np.float32)  # 1.6s @ 16kHz
        seg = TranscriptSegment("seg_001", "ignored.wav", 10.0, 11.6, "はい世界", "Japanese")

        with mock.patch.object(fake_mod, "normalize_audios", return_value=[fake_wav], create=True):
            # Default DP mode uses thinker inside inference_mode and clips bins beyond audio duration
            wrapper = aligner.QwenForcedAligner("m", dtype="fp16", device="cpu")
            wrapper._model = _FakeQwenModel()
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("KOEAXIS_ALIGN_DECODER", None)
                os.environ.pop("KOEAXIS_ALIGN_DP_ZERO_PENALTY", None)
                os.environ.pop("KOEAXIS_ALIGN_SHIFT_ENSEMBLE", None)
                os.environ.pop("KOEAXIS_ALIGN_SUBBIN", None)
                res_dp = wrapper.run_segment(seg, cleanup=False)
            self.assertEqual(res_dp.status, "completed")
            self.assertTrue(wrapper._model.model.thinker.saw_inference_mode)
            self.assertEqual(wrapper._model.align_called, 0)
            self.assertEqual([(t.start_time, t.end_time) for t in res_dp.tokens], [(10.16, 10.48), (10.56, 11.44)])

            # KOEAXIS_ALIGN_DECODER=argmax falls back to model.align()
            wrapper._model.align_called = 0
            with mock.patch.dict(os.environ, {"KOEAXIS_ALIGN_DECODER": "argmax"}):
                res_arg = wrapper.run_segment(seg, cleanup=False)
            self.assertEqual(res_arg.status, "completed")
            self.assertEqual(wrapper._model.align_called, 1)

        # Pure mock without model.thinker falls back cleanly to .align() even under DP default
        class _PlainMockModel:
            def __init__(self):
                self.align_called = 0

            def align(self, *, audio, text, language):
                del audio, text, language
                self.align_called += 1
                return {"tokens": [{"text": "はい", "start": 0.1, "end": 0.5}, {"text": "世界", "start": 0.5, "end": 1.2}]}

        plain_wrapper = aligner.QwenForcedAligner("m", dtype="fp16", device="cpu")
        plain_wrapper._model = _PlainMockModel()
        res_plain = plain_wrapper.run_segment(seg, cleanup=False)
        self.assertEqual(res_plain.status, "completed")
        self.assertEqual(plain_wrapper._model.align_called, 1)

    def test_word_zero_penalties_interleave_and_subbin_refinement(self):
        import numpy as np

        # Per-word penalty: word 0 has penalty 0.0 (stays 0-dur [2,2]), word 1 has penalty 2.0 (pushes [2,3]).
        logits = np.full((4, 6), -20.0, dtype=np.float32)
        logits[0, 2] = 10.0
        logits[1, 2] = 6.0
        logits[1, 3] = 5.5
        logits[2, 2] = 10.0
        logits[3, 2] = 6.0
        logits[3, 3] = 5.5
        bins = aligner.dp_monotonic_decode_bins(logits, word_zero_penalties=[0.0, 2.0])
        self.assertEqual(bins, [2, 2, 2, 3])

        # interleave_shifted_log_probs interleaves base (even cols) and shifted[1:] (odd cols).
        base = np.full((2, 4), -10.0, dtype=np.float32)
        shifted = np.full((2, 4), -10.0, dtype=np.float32)
        base[0, 1] = 8.0
        shifted[0, 2] = 12.0  # odd grid col 3 -> 120ms
        base[1, 2] = 12.0     # even grid col 4 -> 160ms
        grid = aligner.interleave_shifted_log_probs(base, shifted)
        self.assertEqual(grid.shape, (2, 7))
        grid_bins = aligner.dp_monotonic_decode_bins(grid, zero_dur_penalty=0.0)
        self.assertEqual(grid_bins, [3, 4])

        # refine_subbin_times_ms(mode="zero") preserves non-zero words bit-for-bit and rescues contiguous zero-bin runs.
        sub_logits = np.full((6, 8), -20.0, dtype=np.float64)
        sub_logits[0, 1] = 5.0
        sub_logits[0, 2] = 4.0  # non-zero word 0 start skew right, MUST stay untouched at 80.0ms
        sub_logits[1, 5] = 5.0  # non-zero word 0 end MUST stay untouched at 400.0ms
        # word 1 (slots 2,3) is zero-bin at bin 6 (480ms), slot 2 has mass at bin 5, slot 3 at bin 7
        sub_logits[2, 5] = 4.5
        sub_logits[2, 6] = 5.5
        sub_logits[3, 6] = 5.5
        sub_logits[3, 7] = 4.5
        # word 2 (slots 4,5) is also zero-bin at bin 6 right next to word 1
        sub_logits[4, 6] = 5.5
        sub_logits[4, 7] = 4.5
        sub_logits[5, 6] = 4.0
        sub_logits[5, 7] = 4.0

        test_bins = [1, 5, 6, 6, 6, 6]
        zero_times = aligner.refine_subbin_times_ms(
            test_bins, sub_logits, seg_time_ms=80.0, max_ms=560.0, mode="zero", radius=1
        )
        self.assertEqual(zero_times[0], 80.0)
        self.assertEqual(zero_times[1], 400.0)
        self.assertGreater(zero_times[3], zero_times[2])
        self.assertTrue(all(a <= b for a, b in zip(zero_times, zero_times[1:])))
        self.assertLessEqual(zero_times[-1], 560.0)

        off_times = aligner.refine_subbin_times_ms(
            test_bins, sub_logits, seg_time_ms=80.0, max_ms=560.0, mode="off", radius=1
        )
        self.assertEqual(off_times, [80.0, 400.0, 480.0, 480.0, 480.0, 480.0])

        all_times = aligner.refine_subbin_times_ms(
            test_bins, sub_logits, seg_time_ms=80.0, max_ms=560.0, mode="all", radius=1
        )
        self.assertGreater(all_times[0], 80.0)
        self.assertTrue(all(a <= b for a, b in zip(all_times, all_times[1:])))

    def test_shift_ensemble_env_and_validation(self):
        import numpy as np
        import torch
        from modules.official.common.models import TranscriptSegment

        class _Inputs(dict):
            def to(self, *_args, **_kwargs):
                return self

        class _CaptureProcessor:
            def __init__(self):
                self.audio_lengths = []

            def __call__(self, *, text, audio, return_tensors="pt", padding=True):
                del text, return_tensors, padding
                self.audio_lengths.append(len(audio[0]))
                return _Inputs(input_ids=torch.tensor([[10, 99, 99, 11, 99, 99]], dtype=torch.long))

        class _SeqThinker:
            def __init__(self, logits_list):
                self.logits_list = logits_list
                self.calls = 0

            def __call__(self, **_inputs):
                out = self.logits_list[self.calls]
                self.calls += 1
                return SimpleNamespace(logits=out)

        base_logits = torch.full((1, 6, 30), -20.0, dtype=torch.float32)
        base_logits[0, 1, 2] = 9.0
        base_logits[0, 2, 5] = 9.0
        base_logits[0, 4, 6] = 9.0
        base_logits[0, 5, 10] = 9.0

        shift_logits = torch.full((1, 6, 30), -20.0, dtype=torch.float32)
        shift_logits[0, 1, 3] = 10.0  # 3*80 - 40 = 200ms
        shift_logits[0, 2, 5] = 7.0
        shift_logits[0, 4, 7] = 10.0  # 7*80 - 40 = 520ms
        shift_logits[0, 5, 10] = 7.0

        class _FakeAlignerProcessor:
            def encode_timestamp(self, text, language):
                del text, language
                return ["ん", "世界"], "encoded"

        class _Model:
            def __init__(self, device_type="cpu"):
                self.model = SimpleNamespace(
                    thinker=_SeqThinker([base_logits, shift_logits]),
                    device=torch.device(device_type),
                    dtype=torch.float32,
                )
                self.processor = _CaptureProcessor()
                self.aligner_processor = _FakeAlignerProcessor()
                self.timestamp_token_id = 99
                self.timestamp_segment_time = 80.0

        fake_wav = np.ones(25600, dtype=np.float32)  # 1.6s @ 16kHz
        seg = TranscriptSegment("seg_002", "ignored.wav", 0.0, 1.6, "ん世界", "Japanese")
        fake_mod = sys.modules[_Model.__module__]

        with mock.patch.object(fake_mod, "normalize_audios", return_value=[fake_wav], create=True):
            # auto on CPU -> 1 pass; auto on cuda -> shift40 enabled
            wrapper = aligner.QwenForcedAligner("m", dtype="fp16", device="cpu")
            wrapper._model = _Model("cpu")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("KOEAXIS_ALIGN_SHIFT_ENSEMBLE", None)
                os.environ.pop("KOEAXIS_ALIGN_DP_ZERO_PENALTY", None)
                os.environ.pop("KOEAXIS_ALIGN_SUBBIN", None)
                res_cpu = wrapper.run_segment(seg, cleanup=False)
                self.assertFalse(aligner._resolve_shift_ensemble(_Model("cpu")))
                self.assertTrue(aligner._resolve_shift_ensemble(_Model("cuda")))
            self.assertEqual(res_cpu.status, "completed")
            self.assertEqual(wrapper._model.model.thinker.calls, 1)
            self.assertEqual(wrapper._model.processor.audio_lengths, [25600])

            wrapper = aligner.QwenForcedAligner("m", dtype="fp16", device="cpu")
            wrapper._model = _Model("cpu")
            with mock.patch.dict(os.environ, {"KOEAXIS_ALIGN_SHIFT_ENSEMBLE": "1"}):
                os.environ.pop("KOEAXIS_ALIGN_DP_ZERO_PENALTY", None)
                os.environ.pop("KOEAXIS_ALIGN_SUBBIN", None)
                res = wrapper.run_segment(seg, cleanup=False)
            self.assertEqual(res.status, "completed")
            self.assertEqual(wrapper._model.model.thinker.calls, 2)
            self.assertEqual(wrapper._model.processor.audio_lengths, [25600, 26240])
            self.assertGreater(res.tokens[0].start_time, 0.16)

            wrapper._model = _Model("cpu")
            with mock.patch.dict(os.environ, {"KOEAXIS_ALIGN_SHIFT_ENSEMBLE": "invalid"}):
                res_bad = wrapper.run_segment(seg, cleanup=False)
            self.assertEqual(res_bad.status, "failed")

            wrapper._model = _Model("cpu")
            with mock.patch.dict(os.environ, {"KOEAXIS_ALIGN_SUBBIN": "bogus"}):
                res_bad2 = wrapper.run_segment(seg, cleanup=False)
            self.assertEqual(res_bad2.status, "failed")

    def test_shift_ensemble_multi_char_penalty_and_leading_vad_bias(self):
        import numpy as np
        import torch
        from modules.official.common.models import TranscriptSegment

        # Default word penalties apply multi-char=2.0 and single-char=0.0 uniformly,
        # while an explicit override applies to every word.
        self.assertEqual(aligner._default_dp_word_penalties(["と", "サイズ", "a"], None), [0.0, 2.0, 0.0])
        self.assertEqual(aligner._default_dp_word_penalties(["と", "サイズ"], 0.5), [0.5, 0.5])

        # Verify shift_ensemble path no longer hardcodes [0.0] penalties when env override is unset.
        class _Inputs(dict):
            def to(self, *_args, **_kwargs):
                return self

        class _Proc:
            def __call__(self, *, text, audio, return_tensors="pt", padding=True):
                del text, audio, return_tensors, padding
                return _Inputs(input_ids=torch.tensor([[10, 99, 99, 11, 99, 99]], dtype=torch.long))

        class _SeqThinker:
            def __init__(self, logits_list):
                self.logits_list = logits_list
                self.calls = 0

            def __call__(self, **_inputs):
                out = self.logits_list[self.calls]
                self.calls += 1
                return SimpleNamespace(logits=out)

        base_logits = torch.full((1, 6, 20), -20.0, dtype=torch.float32)
        base_logits[0, 1, 2] = 10.0  # word 0 ("サイズ") start at bin 2 (grid col 4 -> 160ms)
        base_logits[0, 2, 2] = 6.0   # zero-dur beats bin 3 by 0.5 < 2.0
        base_logits[0, 2, 3] = 5.5   # pushed to bin 3 (grid col 6 -> 240ms) under multi-char=2.0
        base_logits[0, 4, 4] = 10.0  # word 1 ("です") start at bin 4 (320ms)
        base_logits[0, 5, 10] = 10.0 # word 1 end at bin 10 (800ms) -> 0.64s coverage of 1.0s
        shift_logits = torch.full((1, 6, 20), -2.0, dtype=torch.float32)  # uniform low-confidence pass

        class _AlignerProc:
            def encode_timestamp(self, text, language):
                del text, language
                return ["サイズ", "です"], "encoded"

        class _Model:
            def __init__(self):
                self.model = SimpleNamespace(
                    thinker=_SeqThinker([base_logits, shift_logits]),
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                )
                self.processor = _Proc()
                self.aligner_processor = _AlignerProc()
                self.timestamp_token_id = 99
                self.timestamp_segment_time = 80.0

        fake_wav = np.zeros(16000, dtype=np.float32)
        seg = TranscriptSegment("seg_pen", "ignored.wav", 10.0, 11.0, "サイズです", "Japanese")
        fake_mod = sys.modules[_Model.__module__]
        with mock.patch.object(fake_mod, "normalize_audios", return_value=[fake_wav], create=True), mock.patch.object(
            aligner, "_silero_frame_probs_16k", return_value=None
        ):
            wrapper = aligner.QwenForcedAligner("m", dtype="fp16", device="cpu")
            wrapper._model = _Model()
            with mock.patch.dict(os.environ, {"KOEAXIS_ALIGN_SHIFT_ENSEMBLE": "1", "KOEAXIS_ALIGN_SUBBIN": "off"}):
                os.environ.pop("KOEAXIS_ALIGN_DP_ZERO_PENALTY", None)
                res = wrapper.run_segment(seg, cleanup=False)
            wrapper._model = _Model()
            with mock.patch.dict(
                os.environ,
                {"KOEAXIS_ALIGN_SHIFT_ENSEMBLE": "1", "KOEAXIS_ALIGN_SUBBIN": "off", "KOEAXIS_ALIGN_DP_ZERO_PENALTY": "0"},
            ):
                res_z0 = wrapper.run_segment(seg, cleanup=False)
        self.assertEqual(res.status, "completed")
        self.assertEqual((res.tokens[0].start_time, res.tokens[0].end_time), (10.16, 10.24))
        self.assertEqual(res_z0.status, "completed")
        self.assertEqual((res_z0.tokens[0].start_time, res_z0.tokens[0].end_time), (10.16, 10.16))

        # Leading VAD bias suppresses false peaks before the first speech frame without touching -1e9 gaps.
        mat = np.full((2, 20), -5.0, dtype=np.float64)
        mat[:, 1::2] = -1e9  # odd interleaved invalid placeholders
        mat[0, 0] = -0.2     # false peak at t=0ms (prob ~0.82)
        mat[0, 16] = -3.5    # true speech peak at 640ms (delta = 3.3 < 4.0)
        mat[1, 18] = -0.2    # end at 720ms
        # Silero 32ms chunks: silence for 0..576ms (18 chunks), speech at 576ms+
        vad_probs = np.array([0.04] * 18 + [0.85] * 20, dtype=np.float64)
        biased = aligner._apply_leading_vad_bias(mat, fake_wav, step_ms=40.0, vad_probs=vad_probs)
        # Invalid odd placeholders stay untouched.
        self.assertTrue(np.all(biased[:, 1::2] == -1e9))
        # First speech bin is <= 13 (center 520ms + pad_right 80ms >= 576ms); leading bin 0 is penalized by 4.0.
        self.assertAlmostEqual(biased[0, 0], mat[0, 0] - 4.0)
        self.assertAlmostEqual(biased[0, 16], mat[0, 16])
        self.assertEqual(aligner.dp_monotonic_decode_bins(biased, zero_dur_penalty=0.0)[0], 16)

        # Guards: low overall VAD peak, speech starting at bin 0, and penalty=0 are strict no-ops.
        low_vad = np.full(30, 0.20, dtype=np.float64)
        self.assertIs(aligner._apply_leading_vad_bias(mat, fake_wav, step_ms=40.0, vad_probs=low_vad), mat)
        early_vad = np.full(30, 0.80, dtype=np.float64)
        self.assertIs(aligner._apply_leading_vad_bias(mat, fake_wav, step_ms=40.0, vad_probs=early_vad), mat)
        with mock.patch.dict(os.environ, {"KOEAXIS_ALIGN_LEADING_VAD_PENALTY": "0"}):
            self.assertIs(aligner._apply_leading_vad_bias(mat, fake_wav, step_ms=40.0, vad_probs=vad_probs), mat)
        with mock.patch.dict(os.environ, {"KOEAXIS_ALIGN_LEADING_VAD_PENALTY": "-1"}):
            with self.assertRaises(ValueError):
                aligner._resolve_leading_vad_penalty()

    def test_repair_piece_ranges_preserves_zero_duration_anchors(self):
        from modules.official.common import align_validation as av

        # Case 1 (HALFTIME seg[22] サイズ): leading zero-duration token well past owned_start_ms
        # keeps its raw timestamp instead of snapping back to owned_start_ms.
        pieces = [
            {"text": "サイズ", "start_ms": 236290, "end_ms": 236290},
            {"text": "アップ", "start_ms": 236523, "end_ms": 236756},
        ]
        ranges = av._repair_piece_ranges(pieces, 235704, 246450)
        self.assertEqual(ranges, [(236290, 236450), (236523, 236756)])

        # Case 2 (EP59 seg[55] た): leading zero-duration token pinned right against next token
        # backs off locally by default duration instead of snapping to owned_start_ms.
        pieces2 = [
            {"text": "た", "start_ms": 571380, "end_ms": 571380},
            {"text": "気", "start_ms": 571380, "end_ms": 571480},
        ]
        ranges2 = av._repair_piece_ranges(pieces2, 571130, 583810)
        self.assertEqual(ranges2, [(571220, 571380), (571380, 571480)])

        # Case 3: mid-segment long gap (>800ms) with zero-duration token near right keeps raw anchor.
        pieces3 = [
            {"text": "前", "start_ms": 10000, "end_ms": 10200},
            {"text": "中", "start_ms": 12000, "end_ms": 12000},
            {"text": "後", "start_ms": 12200, "end_ms": 12500},
        ]
        ranges3 = av._repair_piece_ranges(pieces3, 9700, 13000)
        self.assertEqual(ranges3, [(10000, 10200), (12000, 12160), (12200, 12500)])

        # Case 4: mid-segment long gap with zero-duration token pinned to right backs off locally.
        pieces4 = [
            {"text": "前", "start_ms": 10000, "end_ms": 10200},
            {"text": "中", "start_ms": 12200, "end_ms": 12200},
            {"text": "後", "start_ms": 12200, "end_ms": 12500},
        ]
        ranges4 = av._repair_piece_ranges(pieces4, 9700, 13000)
        self.assertEqual(ranges4, [(10000, 10200), (12040, 12200), (12200, 12500)])

        # Case 5: multiple leading zero-duration tokens with distinct anchors stay monotonic and >= raw.
        pieces5 = [
            {"text": "あ", "start_ms": 5000, "end_ms": 5000},
            {"text": "い", "start_ms": 5400, "end_ms": 5400},
            {"text": "う", "start_ms": 5700, "end_ms": 5900},
        ]
        ranges5 = av._repair_piece_ranges(pieces5, 4500, 6200)
        self.assertEqual(ranges5, [(5000, 5160), (5400, 5560), (5700, 5900)])

        # Case 6: missing raw start (0) before owned_start_ms clamps cleanly to owned_start_ms.
        pieces6 = [
            {"text": "あ", "start_ms": 0, "end_ms": 0},
            {"text": "い", "start_ms": 5500, "end_ms": 5700},
        ]
        ranges6 = av._repair_piece_ranges(pieces6, 5000, 6000)
        self.assertEqual(ranges6, [(5000, 5160), (5500, 5700)])


if __name__ == "__main__":
    unittest.main()
