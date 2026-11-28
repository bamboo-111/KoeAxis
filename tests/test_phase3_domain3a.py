"""Phase 3 Domain 3A verification: official config, cloud ASR, prepare, transcribe & speaker modules."""
from __future__ import annotations

import ast
import contextlib
import importlib.abc
import json
import os
import shutil
import socket
import sys
import tempfile
import unittest
import uuid
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ISO_SITE = ROOT / "module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages"
for p in (str(ISO_SITE), str(ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

from host.contracts import identity, ref  # noqa: E402
from host.runtime import Host  # noqa: E402
from tools.server import build_release as release  # noqa: E402

DOMAIN1_MODULES = ("stage.correct", "quality", "stage.normalize", "stage.export")
DOMAIN2_MODULES = (
    "prompt.translate",
    "glossary",
    "context.program",
    "provider.text_llm",
    "provider.audio_llm",
    "stage.split",
    "stage.translate",
    "stage.audio_review",
)
DOMAIN3A_MODULES = (
    "credentials",
    "config.manager",
    "provider.asr.cloud",
    "stage.prepare",
    "stage.transcribe",
    "stage.speaker",
)
REMAINING_TEMP_MODULES = (
    "stage.align",
    "provider.mfa",
    "stage.proofread_realign",
    "resource.models",
    "resource.execution",
    "workflow.pipeline",
)
RUNNER_PROFILES = ("", "-312", "-312-linux")


class _BlockLegacyFinder(importlib.abc.MetaPathFinder):
    def __init__(self, blocked_attempts: list[str]) -> None:
        self.blocked_attempts = blocked_attempts

    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in ("qwen_asr", "optimizer"):
            self.blocked_attempts.append(fullname)
            raise ImportError(f"blocked legacy import: {fullname}")
        return None


@contextlib.contextmanager
def _block_legacy_imports():
    saved_modules = {
        k: v for k, v in sys.modules.items() if k.split(".", 1)[0] in ("qwen_asr", "optimizer")
    }
    for k in saved_modules:
        sys.modules.pop(k, None)
    attempts: list[str] = []
    finder = _BlockLegacyFinder(attempts)
    sys.meta_path.insert(0, finder)
    try:
        yield attempts
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        for k in list(sys.modules):
            if k.split(".", 1)[0] in ("qwen_asr", "optimizer"):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


@contextlib.contextmanager
def _block_network_sockets():
    def _deny(*args, **kwargs):
        raise AssertionError("network socket access is forbidden in Domain 3A offline/replay tests")

    with (
        patch.object(socket, "create_connection", _deny),
        patch.object(socket.socket, "connect", _deny),
        patch.object(socket.socket, "connect_ex", _deny),
    ):
        yield


def _ensure_isolated_json_repair():
    try:
        import json_repair  # noqa: F401
        return None
    except ImportError:
        import importlib
        import types

        iso_str = str(ISO_SITE)
        if iso_str not in sys.path:
            sys.path.insert(0, iso_str)
        importlib.invalidate_caches()
        real_find_spec = importlib.machinery.PathFinder.find_spec

        class _JsonRepairOnlyFinder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "json_repair" or fullname.startswith("json_repair."):
                    return real_find_spec(fullname, path or [iso_str], target)
                return None

        finder = _JsonRepairOnlyFinder()
        sys.meta_path.insert(0, finder)
        fake = types.ModuleType("json_repair_isolation_handle")
        fake.stop = lambda: sys.meta_path.remove(finder) if finder in sys.meta_path else None
        return fake


def _write_wav(path: Path, seconds: float = 2.0, freq: float = 440.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = np.sin(np.linspace(0, freq * 2 * np.pi * seconds, int(16000 * seconds))).astype(np.float32)
    pcm = (frames * 10000).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)


class Domain3AAdmissionAndAstPurityTests(unittest.TestCase):
    def test_admission_counts_closures_and_ast_purity(self):
        expected_official = set(DOMAIN1_MODULES) | set(DOMAIN2_MODULES) | set(DOMAIN3A_MODULES)
        self.assertEqual(len(expected_official), 18)

        for suffix in RUNNER_PROFILES:
            profile_path = ROOT / f"module-registry/real_chain_runner/contracts-real-chain-runner{suffix}.json"
            catalog_path = ROOT / f"module-registry/real_chain_runner/catalog-real-chain-runner{suffix}.json"
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            self.assertNotIn("legacy_sources", profile)
            self.assertNotIn("legacy_sources", catalog)

            impls = catalog["implementations"]
            self.assertEqual(len(impls), 24, f"Unexpected count in {catalog_path.name}")
            official_rows = [r for r in impls if r["admission"] == "official"]
            temp_rows = [r for r in impls if r["admission"] == "temporary"]
            self.assertGreaterEqual(len(official_rows), 18)
            self.assertEqual(len(official_rows) + len(temp_rows), 24)
            self.assertTrue(expected_official.issubset({r["module_id"] for r in official_rows}))
            self.assertTrue({r["module_id"] for r in temp_rows}.issubset(set(REMAINING_TEMP_MODULES)))

            by_mod = {r["module_id"]: r for r in impls}
            for mod in DOMAIN3A_MODULES:
                rec = by_mod[mod]
                self.assertEqual(rec["admission"], "official")
                self.assertRegex(rec["source"], r"^modules/official/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.py$")
                content_paths = {item["path"] for item in rec["content_files"]}
                self.assertIn(rec["source"], content_paths)

            transcribe_paths = {item["path"] for item in by_mod["stage.transcribe"]["content_files"]}
            self.assertIn("modules/official/stage_prepare/audio.py", transcribe_paths)
            self.assertIn("modules/official/config_runtime/operations.py", transcribe_paths)

            models_paths = {item["path"] for item in by_mod["resource.models"]["content_files"]}
            self.assertIn("modules/official/stage_prepare/operations.py", models_paths)
            self.assertIn("modules/official/stage_speaker/operations.py", models_paths)

            pipeline_paths = {item["path"] for item in by_mod["workflow.pipeline"]["content_files"]}
            self.assertNotIn("modules/temporary/real_chain_runner/media.py", pipeline_paths)

        py_files = sorted((ROOT / "modules/official").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 85)
        for py_file in py_files:
            rel = py_file.relative_to(ROOT / "modules/official").as_posix()
            self.assertLessEqual(len(Path(rel).parts), 2, f"Exceeds single-subdir rule: {rel}")
            raw = py_file.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM present in {rel}")
            self.assertNotIn(b"\r\n", raw, f"CRLF present in {rel}")
            tree = ast.parse(raw, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertNotIn(top, ("qwen_asr", "optimizer"), f"{py_file}: forbidden import {alias.name}")
                        self.assertFalse(alias.name.startswith("modules.temporary"))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    self.assertNotIn(top, ("qwen_asr", "optimizer"), f"{py_file}: forbidden from-import {node.module}")
                    self.assertFalse(node.module.startswith("modules.temporary"))


class Domain3AHostAndStageTests(unittest.TestCase):
    def setUp(self):
        iso_handle = _ensure_isolated_json_repair()
        if iso_handle is not None:
            self.addCleanup(iso_handle.stop)

    def _new_host(self, prefix: str) -> tuple[Host, Path]:
        output = f"runs/experiments/{prefix}-{uuid.uuid4().hex}"
        self.addCleanup(shutil.rmtree, ROOT / output, True)
        registration = json.loads(
            (ROOT / "module-registry/real_chain_runner/plan-entry-312.json").read_text(encoding="utf-8")
        )
        host = Host(ROOT, output, registration)
        self.addCleanup(host.end_runs)
        return host, ROOT / output

    def test_official_config_and_credentials_via_host(self):
        host, _out_dir = self._new_host("D3A-CFG")
        ver = "0.1.0-real-chain-runner"
        records = [r for r in host.catalog["implementations"] if r["module_id"] in ("credentials", "config.manager")]
        self.assertTrue(all(r["admission"] == "official" for r in records))
        root_target = ref("config.manager", "resolve_view", ver)
        host.install_binding(
            {"binding_id": "d3a-cfg", "implementations": [identity(r) for r in records], "root_operations": [root_target]},
            records,
        )
        host.new_task("d3a-cfg-run", "d3a-cfg")
        secret_env = {
            "QIANWEN_API_KEY": "D3A_SECRET_QW_991",
            "GEMINI_API_KEY": "D3A_SECRET_GEM_992",
            "OPT54_CONTENT_CONTEXT": "togeradi-v1",
            "KOEAXIS_GLOSSARY": "custom.csv",
            "KOEAXIS_PROMPT_VERSION": "v2",
            "REAL_LLM_STAGES_ONLINE": "1",
        }
        with _block_legacy_imports() as blocked, patch.dict(os.environ, secret_env, clear=False):
            res = host.invoke(host.envelope({"run_id": "d3a-cfg-run", "binding_id": "d3a-cfg"}, root_target, {"config": {}}))
        self.assertEqual(res["outcome"], "returned", res)
        view = res["returned"]["config_view"]
        self.assertEqual(view["entries"]["content_context"], "togeradi-v1")
        self.assertEqual(view["entries"]["glossary"], "custom.csv")
        self.assertEqual(view["entries"]["prompt_version"], "v2")
        self.assertTrue(view["entries"]["secret_refs"]["QIANWEN_API_KEY"]["present"])
        self.assertTrue(view["entries"]["secret_refs"]["GEMINI_API_KEY"]["present"])
        self.assertTrue(view["entries"]["online_flags"]["REAL_LLM_STAGES_ONLINE"])
        self.assertTrue(view["provenance"])
        self.assertTrue(view["evaluation_records"])
        serialized = json.dumps({"view": view, "trace": host.trace}, ensure_ascii=False)
        for secret in ("D3A_SECRET_QW_991", "D3A_SECRET_GEM_992"):
            self.assertNotIn(secret, serialized)
        self.assertEqual(blocked, [])

    def test_official_cloud_asr_policy_and_fallback(self):
        from modules.official.provider_asr_cloud.client import CloudError, allowed
        from modules.official.provider_asr_cloud.operations import configuration
        from modules.official.common.models import TranscriptSegment
        from modules.official.stage_transcribe import transcribe_runner

        frozen = configuration()
        self.assertEqual(frozen["post_retry_limit"], 0)
        self.assertEqual(frozen["concurrency"], 1)
        for bad_cfg in (
            {"post_retry_limit": 1},
            {"concurrency": 2},
            {"unknown_flag": True},
            {"protocol": "invalid"},
        ):
            with self.assertRaises(CloudError):
                configuration(bad_cfg)
        with self.assertRaises(CloudError):
            allowed("https://evil.example.com/api/v1/tasks/1")
        with self.assertRaises(CloudError):
            allowed("http://maas.qianwenaiapi.com/api/v1/uploads")

        host, out_dir = self._new_host("D3A-CLOUD")
        ver = "0.1.0-real-chain-runner"
        records = [r for r in host.catalog["implementations"] if r["module_id"] in ("provider.asr.cloud", "stage.transcribe")]
        self.assertTrue(all(r["admission"] == "official" for r in records))
        root_target = ref("stage.transcribe", "run_bound", ver)
        host.install_binding(
            {"binding_id": "d3a-cloud", "implementations": [identity(r) for r in records], "root_operations": [root_target]},
            records,
        )
        host.new_task("d3a-cloud-run", "d3a-cloud")

        work = out_dir / "work"
        seg_dir = work / "segments"
        seg_wav = seg_dir / "segment_000001.wav"
        _write_wav(seg_wav, seconds=1.0)
        shutil.copyfile(seg_wav, work / "audio.wav")
        (work / "segments.json").write_text(
            json.dumps(
                [
                    {
                        "segment_id": "segment_000001",
                        "audio_path": str(seg_wav),
                        "source_audio_path": str(work / "audio.wav"),
                        "global_start_time": 0.0,
                        "global_end_time": 1.0,
                        "duration": 1.0,
                    }
                ]
            ),
            encoding="utf-8",
            newline="\n",
        )
        model_dir = work / "model"
        cache_dir = work / "cache"
        model_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)

        class FakeLocalASR:
            def __init__(self, **kwargs):
                pass

            def load(self):
                pass

            def close(self):
                pass

            def run_batch(self, segments):
                return [
                    TranscriptSegment(
                        s.segment_id,
                        s.audio_path,
                        s.global_start_time,
                        s.global_end_time,
                        "ローカル回退文字",
                        "Japanese",
                    )
                    for s in segments
                ]

        # Empty QIANWEN_API_KEY triggers missing_key -> fallback_requested -> local transcribe
        with (
            _block_legacy_imports() as blocked,
            _block_network_sockets(),
            patch.object(transcribe_runner, "QwenASRTranscriber", FakeLocalASR),
            patch.dict(os.environ, {"QIANWEN_API_KEY": ""}),
        ):
            res = host.invoke(
                host.envelope(
                    {"run_id": "d3a-cloud-run", "binding_id": "d3a-cloud"},
                    root_target,
                    {
                        "config": {
                            "work": str(work),
                            "model": str(model_dir),
                            "model_cache": str(cache_dir),
                            "cloud_asr": {"backend": "cloud", "fallback": "local"},
                            "transcribe_options": ["--device", "cpu", "--language", "Japanese"],
                        }
                    },
                )
            )
        self.assertEqual(res["outcome"], "returned", res)
        report = res["returned"]["report"]
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["backend"], "local")
        self.assertEqual(report["fallback"], {"from": "cloud", "reason": "missing_key"})
        self.assertTrue((work / "cloud-asr-usage.json").is_file())
        self.assertTrue((work / "transcript_segments.raw.json").is_file())
        raw_items = json.loads((work / "transcript_segments.raw.json").read_text(encoding="utf-8"))
        self.assertEqual(raw_items[0]["text"], "ローカル回退文字")
        self.assertEqual(blocked, [])

    def test_zero_legacy_host_execution_prepare_transcribe_speaker(self):
        from modules.official.common.models import SpeechRegion, TranscriptSegment
        from modules.official.common.speaker_assign import load_cached_speaker_track
        from modules.official.stage_prepare import prepare_runner
        from modules.official.stage_speaker import voiceprint as official_voiceprint
        from modules.official.stage_transcribe import transcribe_runner

        host, out_dir = self._new_host("D3A-PTS")
        ver = "0.1.0-real-chain-runner"
        official_ids = {"credentials", "config.manager", "provider.asr.cloud", "stage.prepare", "stage.transcribe", "stage.speaker"}
        needed = official_ids | {"resource.models"}
        records = [r for r in host.catalog["implementations"] if r["module_id"] in needed]
        self.assertEqual(len(records), len(needed))
        self.assertTrue(all(r["admission"] == "official" for r in records if r["module_id"] in official_ids))
        roots = [
            ref("config.manager", "resolve_view", ver),
            ref("stage.prepare", "run_bound", ver),
            ref("stage.transcribe", "run_bound", ver),
            ref("stage.speaker", "run_bound", ver),
        ]
        host.install_binding(
            {"binding_id": "d3a-pts", "implementations": [identity(r) for r in records], "root_operations": roots},
            records,
        )
        host.new_task("d3a-pts-run", "d3a-pts")

        work = out_dir / "work"
        work.mkdir(parents=True, exist_ok=True)
        media_in = out_dir / "input.wav"
        _write_wav(media_in, seconds=2.0)
        model_dir = out_dir / "model"
        cache_dir = out_dir / "cache"
        model_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        weights_file = out_dir / "weights.pt"
        weights_file.write_bytes(b"synthetic")
        enroll_file = out_dir / "enrollment.json"
        enroll_file.write_text(json.dumps({"members": {"A": [1.0, 0.0], "B": [0.0, 1.0]}}), encoding="utf-8", newline="\n")

        def fake_extract(source, target, **kwargs):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            return target

        class FakeVad:
            def detect(self, audio):
                return [SpeechRegion(0.1, 1.9)]

        class FakeASR:
            def __init__(self, **kwargs):
                pass

            def load(self):
                pass

            def close(self):
                pass

            def run_batch(self, segments):
                return [
                    TranscriptSegment(
                        s.segment_id,
                        s.audio_path,
                        s.global_start_time,
                        s.global_end_time,
                        "ゼロ旧倉テスト",
                        "Japanese",
                    )
                    for s in segments
                ]

        def fake_embeddings(samples, model, **kwargs):
            return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (10, 1))

        with (
            _block_legacy_imports() as blocked,
            _block_network_sockets(),
            patch.dict(os.environ, {"KOEAXIS_STAGE_ISOLATION": "0", "QIANWEN_API_KEY": ""}, clear=False),
            patch.object(prepare_runner, "extract_audio", fake_extract),
            patch.object(prepare_runner, "create_vad_adapter", lambda *a, **kw: FakeVad()),
            patch.object(transcribe_runner, "QwenASRTranscriber", FakeASR),
            patch.object(official_voiceprint, "load_redimnet", lambda *a, **kw: object()),
            patch.object(official_voiceprint, "window_embeddings", fake_embeddings),
        ):
            cfg_res = host.invoke(
                host.envelope({"run_id": "d3a-pts-run", "binding_id": "d3a-pts"}, roots[0], {"config": {}})
            )
            self.assertEqual(cfg_res["outcome"], "returned", cfg_res)
            cfg_view = cfg_res["returned"]["config_view"]

            prep_cfg = {"work": str(work), "media": str(media_in), "device": "cpu", "prepare_options": ["--eager-segment-export"]}
            prep_res = host.invoke(
                host.envelope(
                    {"run_id": "d3a-pts-run", "binding_id": "d3a-pts", "config_view": cfg_view},
                    roots[1],
                    {"config": prep_cfg},
                )
            )
            self.assertEqual(prep_res["outcome"], "returned", prep_res)
            self.assertTrue((work / "media-source.json").is_file())
            self.assertTrue((work / "segments.json").is_file())
            self.assertTrue((work / "audio.wav").is_file())

            tr_cfg = {
                "work": str(work),
                "model": str(model_dir),
                "model_cache": str(cache_dir),
                "cloud_asr": {"backend": "local"},
                "transcribe_options": ["--device", "cpu", "--language", "Japanese"],
            }
            tr_res = host.invoke(
                host.envelope(
                    {"run_id": "d3a-pts-run", "binding_id": "d3a-pts", "config_view": cfg_view},
                    roots[2],
                    {"config": tr_cfg},
                )
            )
            self.assertEqual(tr_res["outcome"], "returned", tr_res)
            self.assertTrue((work / "transcript_segments.raw.json").is_file())

            spk_cfg = {
                "work": str(work),
                "enrollment": str(enroll_file),
                "weights": str(weights_file),
                "device": "cpu",
            }
            spk_res = host.invoke(
                host.envelope(
                    {"run_id": "d3a-pts-run", "binding_id": "d3a-pts", "config_view": cfg_view},
                    roots[3],
                    {"config": spk_cfg},
                )
            )
            self.assertEqual(spk_res["outcome"], "returned", spk_res)
            track = load_cached_speaker_track(work / "audio.wav", work, enroll_file)
            self.assertIsNotNone(track)
            self.assertIn("A", track.members)

        self.assertEqual(blocked, [])


class Domain3ALegacyEquivalenceAndReleaseTests(unittest.TestCase):
    @unittest.skip("legacy repo removed; Domain 3A equivalence archived")
    def test_equivalence_with_legacy_helpers(self):
        return

    def test_release_audit_includes_domain3a_official_files(self):
        report = release.analyze(
            ROOT,
            "module-registry/real_chain_runner/catalog-real-chain-runner-312.json",
            "module-registry/real_chain_runner/contracts-real-chain-runner-312.json",
            None,
        )
        self.assertEqual(report["catalog_errors"], [])
        self.assertEqual(report["policy_conflicts"], [])
        self.assertEqual(report["parse_errors"], [])
        paths = {item["path"]: item["scope"] for item in report["files"]}
        expected_new = (
            "modules/official/common/defaults.py",
            "modules/official/common/model_runtime.py",
            "modules/official/common/vendor_qwen.py",
            "modules/official/common/stage_runtime.py",
            "modules/official/config_runtime/operations.py",
            "modules/official/provider_asr_cloud/client.py",
            "modules/official/provider_asr_cloud/operations.py",
            "modules/official/stage_prepare/operations.py",
            "modules/official/stage_prepare/prepare_runner.py",
            "modules/official/stage_transcribe/operations.py",
            "modules/official/stage_transcribe/transcribe_runner.py",
            "modules/official/stage_speaker/operations.py",
            "modules/official/stage_speaker/voiceprint.py",
            "modules/official/stage_speaker/redimnet_model.py",
        )
        for rel in expected_new:
            self.assertEqual(paths.get(rel), "workspace", rel)


if __name__ == "__main__":
    unittest.main()
