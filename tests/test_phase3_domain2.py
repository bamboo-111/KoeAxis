"""Phase 3 Domain 2 verification: LLM/resources official promotion, zero-legacy Host execution, replay equivalence, release audit."""
from __future__ import annotations

import ast
import base64
import contextlib
import hashlib
import importlib.abc
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import unittest
import uuid
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ISO_SITE = ROOT / "module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages"
for p in (str(ISO_SITE), str(ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

from host.contracts import identity  # noqa: E402
from host.runtime import Host  # noqa: E402
from tools.server import build_release as release  # noqa: E402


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
        raise AssertionError("network socket access is forbidden in Domain 2 offline/replay tests")

    with (
        patch.object(socket, "create_connection", _deny),
        patch.object(socket.socket, "connect", _deny),
        patch.object(socket.socket, "connect_ex", _deny),
    ):
        yield


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _write_wav(path: Path, seconds: float = 6.5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = np.sin(np.linspace(0, 440 * 2 * np.pi * seconds, int(16000 * seconds))).astype(np.float32)
    pcm = (frames * 12000).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)


def _write_speaker_cache(audio_path: Path, npz_path: Path, enrollment_path: Path) -> None:
    from modules.official.common.speaker_assign import cache_key, load_enrollment

    enrollment_data = {
        "members": {
            "理名": [1.0, 0.0],
            "朱李": [0.0, 1.0],
        },
        "ass": {
            "styles": {
                "理名": "Style: 1.理名,方正大黑_GBK,75,&H0000FFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,1.2,2,10,10,10,1",
                "朱李": "Style: 5.朱李,方正大黑_GBK,75,&H00FF8080,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,1.2,2,10,10,10,1",
            }
        },
    }
    _write_json(enrollment_path, enrollment_data)
    enrollment = load_enrollment(enrollment_path)
    key = cache_key(audio_path, enrollment, None)
    frames = 700
    scores = np.zeros((frames, 2), dtype=np.float16)
    scores[:250, 0] = 0.9
    scores[250:, 1] = 0.9
    tmp = npz_path.with_name(npz_path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        scores=scores,
        members=np.array(enrollment.members),
        step=0.01,
        meta=json.dumps({"key": key, "info": {"manual": False}}, ensure_ascii=False),
    )
    tmp.replace(npz_path)


def _populate_domain2_fixture(work: Path) -> dict[str, Path]:
    work.mkdir(parents=True, exist_ok=True)
    audio = work / "audio.wav"
    _write_wav(audio, seconds=6.5)
    enrollment = work / "enrollment.json"
    npz = work / "speaker_scores.npz"
    _write_speaker_cache(audio, npz, enrollment)

    _write_json(work / "lineage.json", {"source": "synthetic"})
    transcript = [
        {
            "segment_id": "segment_000001",
            "audio_path": str(work / "seg1.wav"),
            "source_audio_path": str(audio),
            "global_start_time": 0.1,
            "global_end_time": 2.4,
            "text": "トゲラジへようこそ。はい、始めましょう。",
            "language": "Japanese",
            "status": "completed",
        },
        {
            "segment_id": "segment_000002",
            "audio_path": str(work / "seg2.wav"),
            "source_audio_path": str(audio),
            "global_start_time": 2.5,
            "global_end_time": 2.7,
            "text": "",
            "language": "Japanese",
            "status": "completed",
        },
        {
            "segment_id": "segment_000003",
            "audio_path": str(work / "seg3.wav"),
            "source_audio_path": str(audio),
            "global_start_time": 2.8,
            "global_end_time": 5.8,
            "text": "それではメールを一つ紹介します。",
            "language": "Japanese",
            "status": "completed",
        },
    ]
    _write_json(work / "transcript_segments.json", transcript)
    _write_json(
        work / "aligned_segments.json",
        [
            {
                "segment_id": "segment_000001",
                "audio_path": str(work / "seg1.wav"),
                "source_audio_path": str(audio),
                "global_start_time": 0.1,
                "global_end_time": 2.4,
                "text": "トゲラジへようこそ。はい、始めましょう。",
                "language": "Japanese",
                "status": "completed",
                "tokens": [
                    {"text": "トゲラジへようこそ。", "start_time": 0.1, "end_time": 1.2},
                    {"text": "はい、", "start_time": 1.2, "end_time": 1.6},
                    {"text": "始めましょう。", "start_time": 1.6, "end_time": 2.4},
                ],
            },
            {
                "segment_id": "segment_000002",
                "audio_path": str(work / "seg2.wav"),
                "source_audio_path": str(audio),
                "global_start_time": 2.5,
                "global_end_time": 2.7,
                "text": "",
                "language": "Japanese",
                "status": "completed",
                "align_skipped": "empty_text",
                "tokens": [],
            },
            {
                "segment_id": "segment_000003",
                "audio_path": str(work / "seg3.wav"),
                "source_audio_path": str(audio),
                "global_start_time": 2.8,
                "global_end_time": 5.8,
                "text": "それではメールを一つ紹介します。",
                "language": "Japanese",
                "status": "completed",
                "tokens": [
                    {"text": "それでは", "start_time": 2.8, "end_time": 3.4},
                    {"text": "メールを", "start_time": 3.4, "end_time": 4.0},
                    {"text": "一つ紹介します。", "start_time": 4.0, "end_time": 5.8},
                ],
            },
        ],
    )
    _write_json(
        work / "segments.json",
        [
            {
                "segment_id": item["segment_id"],
                "audio_path": item["audio_path"],
                "source_audio_path": str(audio),
                "global_start_time": item["global_start_time"],
                "global_end_time": item["global_end_time"],
            }
            for item in transcript
        ],
    )
    return {"work": work, "audio": audio, "npz": npz, "enroll": enrollment}


def _fake_completion(text: str, *, prompt_tokens: int = 12, completion_tokens: int = 8) -> SimpleNamespace:
    msg = SimpleNamespace(content=text, role="assistant")
    choice = SimpleNamespace(index=0, finish_reason="stop", message=msg)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(id="fake-completion", model="synthetic", choices=[choice], usage=usage)


def _deterministic_gemini_response(payload: object, *, mark_suspect: bool = True) -> str:
    user_text = ""
    if isinstance(payload, dict):
        contents = payload.get("contents")
        if isinstance(contents, list) and contents:
            last = contents[-1]
            if isinstance(last, dict):
                user_text = "\n".join(
                    str(part.get("text") or "")
                    for part in (last.get("parts") or [])
                    if isinstance(part, dict)
                )
    if not user_text:
        user_text = str(payload or "")
    match = re.search(r"<input_subtitle>(\{.*?\})</input_subtitle>", user_text, re.S)
    if not match:
        arr_match = re.search(r"(\[\{.*\}\])\s*$", user_text, re.S)
        if arr_match:
            rows = json.loads(arr_match.group(1))
            return json.dumps({"groups": [[int(r["id"])] for r in rows]}, ensure_ascii=False)
        return json.dumps({"groups": [[1]]}, ensure_ascii=False)
    items = json.loads(match.group(1))
    out = {}
    for key in items:
        out[str(key)] = {
            "translation": f"测试译文{key}",
            "asr_suspect": bool(mark_suspect and str(key) == "1"),
            "needs_audio_review": bool(mark_suspect and str(key) == "1"),
            "suspect_types": ["name"] if (mark_suspect and str(key) == "1") else [],
            "reason": "ass_text=トゲラジへようこそ" if (mark_suspect and str(key) == "1") else "",
            "confidence": 0.4 if (mark_suspect and str(key) == "1") else 0.96,
        }
    return json.dumps(out, ensure_ascii=False)


class Domain2AdmissionAndAstPurityTests(unittest.TestCase):
    def test_profiles_admission_counts_and_ast_purity(self):
        expected_official = set(DOMAIN1_MODULES) | set(DOMAIN2_MODULES)
        self.assertEqual(len(expected_official), 12)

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
            self.assertGreaterEqual(len(official_rows), 12)
            self.assertTrue(expected_official.issubset({r["module_id"] for r in official_rows}))

            by_mod = {r["module_id"]: r for r in impls}
            for mod in DOMAIN2_MODULES:
                rec = by_mod[mod]
                self.assertEqual(rec["admission"], "official")
                self.assertRegex(rec["source"], r"^modules/official/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.py$")
                content_paths = {item["path"] for item in rec["content_files"]}
                self.assertIn(rec["source"], content_paths)

            self.assertIn("provider.text_llm/check_policy", profile["modules"]["stage.split"]["operations"]["run_bound"]["calls"])
            self.assertEqual(
                set(profile["modules"]["stage.translate"]["operations"]["run_bound"]["calls"]),
                {"provider.text_llm/check_policy", "prompt.translate/resolve", "glossary/resolve", "context.program/resolve"},
            )
            self.assertEqual(
                set(profile["modules"]["stage.audio_review"]["operations"]["run_bound"]["calls"]),
                {"provider.audio_llm/check_policy", "glossary/resolve", "context.program/resolve"},
            )

        py_files = sorted((ROOT / "modules/official").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 60)
        for py_file in py_files:
            rel = py_file.relative_to(ROOT / "modules/official").as_posix()
            self.assertLessEqual(len(Path(rel).parts), 2, f"Exceeds single-subdir rule: {rel}")
            tree = ast.parse(py_file.read_bytes(), filename=str(py_file))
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


class Domain2ResourceVersioningTests(unittest.TestCase):
    def test_resource_modules_versioned_resolution(self):
        _ensure_isolated_json_repair()
        registration = json.loads(
            (ROOT / "module-registry/real_chain_runner/plan-entry-312.json").read_text(encoding="utf-8")
        )
        out_rel = f"runs/experiments/P3D2-RES-{uuid.uuid4().hex}"
        out_abs = ROOT / out_rel
        self.addCleanup(shutil.rmtree, out_abs, True)

        with _block_legacy_imports() as blocked, _block_network_sockets():
            host = Host(ROOT, out_rel, registration)
            self.addCleanup(host.end_runs)
            ver = host.interface_version
            records = [r for r in host.catalog["implementations"] if r["module_id"] in ("prompt.translate", "glossary", "context.program")]
            manifest = {
                "binding_id": "domain2-resources",
                "implementations": [identity(r) for r in records],
                "root_operations": [
                    {"module_id": "prompt.translate", "operation_id": "resolve", "interface_version": ver},
                    {"module_id": "glossary", "operation_id": "resolve", "interface_version": ver},
                    {"module_id": "context.program", "operation_id": "resolve", "interface_version": ver},
                ],
            }
            host.install_binding(manifest, records)
            host.new_task("d2-res", "domain2-resources")
            task = {"run_id": "d2-res", "binding_id": "domain2-resources"}

            for pv, fname in (("v1", "translate_standard_v1.md"), ("v2", "translate_standard_v2.md")):
                res = host.invoke(
                    host.envelope(task, {"module_id": "prompt.translate", "operation_id": "resolve", "interface_version": ver}, {"version": pv})
                )
                self.assertEqual(res["outcome"], "returned", res)
                prompt = res["returned"]["prompt"]
                expected_text = (ROOT / "modules/official/resources_llm" / fname).read_text(encoding="utf-8")
                self.assertEqual(prompt["sha256"], hashlib.sha256(expected_text.encode("utf-8")).hexdigest())

            bad_prompt = host.invoke(
                host.envelope(task, {"module_id": "prompt.translate", "operation_id": "resolve", "interface_version": ver}, {"version": "v999"})
            )
            self.assertEqual(bad_prompt["outcome"], "raised")
            self.assertEqual(bad_prompt["raised"]["category"], "InvalidConfig")

            res_g = host.invoke(
                host.envelope(task, {"module_id": "glossary", "operation_id": "resolve", "interface_version": ver}, {})
            )
            self.assertEqual(res_g["outcome"], "returned", res_g)
            self.assertTrue(res_g["returned"]["glossary"]["exists"])
            self.assertGreater(res_g["returned"]["glossary"]["count"], 0)
            self.assertIn("=>", res_g["returned"]["glossary"]["prompt_text"])

            res_g_none = host.invoke(
                host.envelope(task, {"module_id": "glossary", "operation_id": "resolve", "interface_version": ver}, {"override": "none"})
            )
            self.assertEqual(res_g_none["outcome"], "returned", res_g_none)
            self.assertFalse(res_g_none["returned"]["glossary"]["exists"])
            self.assertEqual(res_g_none["returned"]["glossary"]["count"], 0)

            res_ctx = host.invoke(
                host.envelope(task, {"module_id": "context.program", "operation_id": "resolve", "interface_version": ver}, {"selected": "togeradi-v1"})
            )
            self.assertEqual(res_ctx["outcome"], "returned", res_ctx)
            program = res_ctx["returned"]["program"]
            expected_terms_sha = hashlib.sha256((ROOT / "modules/official/resources_llm/togeradi_terms.json").read_bytes()).hexdigest()
            self.assertEqual(program["terms_sha256"], expected_terms_sha)
            self.assertIn(expected_terms_sha, program["context"])
            self.assertGreater(len(program["glossary"]), 0)

            bad_ctx = host.invoke(
                host.envelope(task, {"module_id": "context.program", "operation_id": "resolve", "interface_version": ver}, {"selected": "unknown-ctx"})
            )
            self.assertEqual(bad_ctx["outcome"], "raised")
            self.assertEqual(bad_ctx["raised"]["category"], "InvalidConfig")
            self.assertEqual(blocked, [])


class Domain2ZeroLegacyHostExecutionTests(unittest.TestCase):
    def test_host_executes_all_domain2_official_modules_without_legacy_or_sockets(self):
        _ensure_isolated_json_repair()
        registration = json.loads(
            (ROOT / "module-registry/real_chain_runner/plan-entry-312.json").read_text(encoding="utf-8")
        )
        out_rel = f"runs/experiments/P3D2-HOST-{uuid.uuid4().hex}"
        out_abs = ROOT / out_rel
        self.addCleanup(shutil.rmtree, out_abs, True)

        with _block_legacy_imports() as blocked, _block_network_sockets():
            host = Host(ROOT, out_rel, registration)
            self.addCleanup(host.end_runs)

            records = [r for r in host.catalog["implementations"] if r["module_id"] in DOMAIN2_MODULES]
            self.assertEqual(len(records), 8)
            self.assertTrue(all(r["admission"] == "official" for r in records))
            ver = host.interface_version
            manifest = {
                "binding_id": "domain2-official",
                "implementations": [identity(r) for r in records],
                "root_operations": [
                    {"module_id": "stage.split", "operation_id": "run_bound", "interface_version": ver},
                    {"module_id": "stage.translate", "operation_id": "run_bound", "interface_version": ver},
                    {"module_id": "stage.audio_review", "operation_id": "run_bound", "interface_version": ver},
                ],
            }
            host.install_binding(manifest, records)
            host.new_task("d2-run", "domain2-official")
            task = {"run_id": "d2-run", "binding_id": "domain2-official"}

            fixture = _populate_domain2_fixture(out_abs / "upstream")
            split_target = {"module_id": "stage.split", "operation_id": "run_bound", "interface_version": ver}
            translate_target = {"module_id": "stage.translate", "operation_id": "run_bound", "interface_version": ver}
            audio_target = {"module_id": "stage.audio_review", "operation_id": "run_bound", "interface_version": ver}

            # 1. Offline & missing-credentials gate checks via Host
            off = host.invoke(
                host.envelope(task, split_target, {"mode": "offline", "repeat": "a", "output": out_rel, "upstream": str(fixture["work"]), "speaker_resources": None})
            )
            self.assertEqual(off["outcome"], "returned", off)
            self.assertEqual(off["returned"]["report"]["status"], "offline")

            cleared_env = {k: v for k, v in os.environ.items() if not k.startswith("GEMINI_API_KEY")}
            cleared_env["REAL_LLM_STAGES_ONLINE"] = "1"
            with patch.dict(os.environ, cleared_env, clear=True):
                no_cred = host.invoke(
                    host.envelope(
                        task,
                        split_target,
                        {
                            "mode": "online",
                            "repeat": "a",
                            "output": out_rel,
                            "upstream": str(fixture["work"]),
                            "speaker_resources": None,
                        },
                    )
                )
                self.assertEqual(no_cred["outcome"], "returned", no_cred)
                self.assertEqual(no_cred["returned"]["report"]["status"], "blocked_credentials")

            # 2. Online fixed-stub end-to-end execution of stage.split -> stage.translate -> stage.audio_review
            from modules.official.provider_audio_llm import mimo_requests as official_mimo
            from modules.official.provider_text_llm import gemini_native as official_gemini_native
            from modules.official.provider_text_llm import llm_client as official_llm_client

            mimo_seen_audio_sha: list[str] = []
            secret_gemini = "secret-gemini-token-d2"

            def fake_gemini_generate_content(*, model="", base_url="", api_key="", payload=None, timeout=180.0, **kwargs):
                return _fake_completion(_deterministic_gemini_response(payload, mark_suspect=True))

            def fake_mimo_chat(*, client=None, config=None, messages=None):
                for message in messages or []:
                    for part in (message.get("content") or []) if isinstance(message, dict) else []:
                        if isinstance(part, dict) and part.get("type") == "input_audio":
                            data = str((part.get("input_audio") or {}).get("data") or "")
                            mimo_seen_audio_sha.append(hashlib.sha256(data.encode("utf-8")).hexdigest())
                return _fake_completion(json.dumps([{
                    "id": "1",
                    "error_type": "asr_suspect",
                    "original": "トゲラジへようこそ。",
                    "translation": "测试译文1",
                    "suggested_original": "トゲラジへようこそ!",
                    "suggested_translation": "欢迎收听刺猬广播！",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "reason": "audio verified",
                    "confidence": 0.95,
                }], ensure_ascii=False))

            env = {
                "REAL_LLM_STAGES_ONLINE": "1",
                "GEMINI_API_KEY": secret_gemini,
                "GEMINI_BASE_URL": "https://synthetic.invalid/v1beta",
                "OPT54_CONTENT_CONTEXT": "togeradi-v1",
            }
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(official_gemini_native, "generate_content", fake_gemini_generate_content),
                patch.object(official_llm_client, "gemini_generate_content", fake_gemini_generate_content),
                patch.object(official_mimo, "chat_completion_create", fake_mimo_chat),
            ):
                split_res = host.invoke(
                    host.envelope(
                        task,
                        split_target,
                        {
                            "mode": "online",
                            "repeat": "a",
                            "output": out_rel,
                            "upstream": str(fixture["work"]),
                            "speaker_resources": {
                                "enroll": str(fixture["enroll"]),
                                "npz": str(fixture["npz"]),
                                "audio": str(fixture["audio"]),
                            },
                        },
                    )
                )
                self.assertEqual(split_res["outcome"], "returned", split_res)
                split_report = split_res["returned"]["report"]
                self.assertTrue(split_report["business_complete"], split_report)
                split_dir = out_abs / "stages" / "split-a"
                shutil.copyfile(fixture["work"] / "lineage.json", split_dir / "lineage.json")
                shutil.copyfile(fixture["work"] / "segments.json", split_dir / "segments.json")

                cfg_view = {
                    "entries": {
                        "prompt_version": "v2",
                        "content_context": "togeradi-v1",
                    },
                    "provenance": [],
                    "evaluation_records": [],
                }
                translate_res = host.invoke(
                    host.envelope(
                        task,
                        translate_target,
                        {"mode": "online", "repeat": "a", "output": out_rel, "upstream": str(split_dir)},
                        config_view=cfg_view,
                    )
                )
                self.assertEqual(translate_res["outcome"], "returned", translate_res)
                translate_report = translate_res["returned"]["report"]
                self.assertTrue(translate_report["business_complete"], translate_report)
                translate_dir = out_abs / "stages" / "translate-a"
                shutil.copyfile(fixture["work"] / "lineage.json", translate_dir / "lineage.json")
                shutil.copyfile(fixture["work"] / "segments.json", translate_dir / "segments.json")
                shutil.copyfile(split_dir / "split_segments.json", translate_dir / "split_segments.json")

                audio_res = host.invoke(
                    host.envelope(
                        task,
                        audio_target,
                        {"mode": "online", "phase": "full", "output": out_rel, "upstream": str(translate_dir)},
                        config_view=cfg_view,
                    )
                )
                self.assertEqual(audio_res["outcome"], "returned", audio_res)
                audio_report = audio_res["returned"]["report"]
                self.assertTrue(audio_report["business_ok"], audio_report)
                self.assertEqual(audio_report["audio_provider"], "gemini")
                self.assertEqual(audio_report["model_sent"], "gemini-4-hydrogen-xhigh")
                self.assertGreater(len(mimo_seen_audio_sha), 0)

                proof_path = out_abs / audio_report["artifact"]
                proof = json.loads(proof_path.read_text(encoding="utf-8"))
                self.assertEqual(proof["1"]["translated_subtitle"], "欢迎收听刺猬广播！")

            # 3. Verify default Gemini model resolves to gemini-4-hydrogen-xhigh without thinking downgrade,
            #    and verify stage.audio_review Gemini native audio backend path via Host.
            captured_translate_payloads: list[dict] = []

            def capture_translate_gemini(*, model="", base_url="", api_key="", payload=None, timeout=180.0, **kwargs):
                captured_translate_payloads.append({"model": model, "payload": payload, "timeout": timeout})
                return _fake_completion(_deterministic_gemini_response(payload, mark_suspect=False))

            default_env = {
                "REAL_LLM_STAGES_ONLINE": "1",
                "GEMINI_API_KEY": secret_gemini,
                "GEMINI_BASE_URL": "https://synthetic.invalid/v1beta",
                "OPT54_CONTENT_CONTEXT": "togeradi-v1",
            }
            with (
                patch.dict(os.environ, default_env, clear=True),
                patch.object(official_gemini_native, "generate_content", capture_translate_gemini),
                patch.object(official_llm_client, "gemini_generate_content", capture_translate_gemini),
            ):
                tr_default_res = host.invoke(
                    host.envelope(
                        task,
                        translate_target,
                        {"mode": "online", "repeat": "b", "output": out_rel, "upstream": str(split_dir)},
                        config_view=cfg_view,
                    )
                )
                self.assertEqual(tr_default_res["outcome"], "returned", tr_default_res)
                tr_default_report = tr_default_res["returned"]["report"]
                self.assertTrue(tr_default_report["business_complete"], tr_default_report)
                self.assertEqual(tr_default_report["model_sent"], "gemini-4-hydrogen-xhigh")
                self.assertEqual(tr_default_report["reasoning_effort"], "medium")
                self.assertGreater(len(captured_translate_payloads), 0)
                for item in captured_translate_payloads:
                    self.assertEqual(item["model"], "gemini-4-hydrogen-xhigh")
                    self.assertEqual(item["timeout"], 300.0)
                    gen_cfg = (item["payload"] or {}).get("generationConfig") or {}
                    self.assertEqual(gen_cfg.get("thinkingConfig"), {"thinkingLevel": "medium"})

            gemini_audio_calls: list[dict] = []

            def fake_gemini_audio(*, model="", base_url="", api_key="", payload=None, timeout=180.0, **kwargs):
                gemini_audio_calls.append({"model": model, "payload": payload, "timeout": timeout})
                return _fake_completion(json.dumps([{
                    "id": "1",
                    "error_type": "asr_suspect",
                    "original": "トゲラジへようこそ。",
                    "translation": "测试译文1",
                    "suggested_original": "トゲラジへようこそ!",
                    "suggested_translation": "欢迎收听刺猬广播！",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "reason": "gemini audio verified",
                    "confidence": 0.97,
                }], ensure_ascii=False))

            gem_audio_env = {
                "REAL_LLM_STAGES_ONLINE": "1",
                "GEMINI_API_KEY": secret_gemini,
                "GEMINI_BASE_URL": "https://synthetic.invalid/v1beta",
                "OPT54_CONTENT_CONTEXT": "togeradi-v1",
            }
            gem_cfg_view = {
                "entries": {
                    "prompt_version": "v2",
                    "content_context": "togeradi-v1",
                },
                "provenance": [],
                "evaluation_records": [],
            }
            with (
                patch.dict(os.environ, gem_audio_env, clear=True),
                patch.object(official_gemini_native, "generate_content", fake_gemini_audio),
            ):
                gem_audio_res = host.invoke(
                    host.envelope(
                        task,
                        audio_target,
                        {"mode": "online", "phase": "first-batch", "output": out_rel, "upstream": str(translate_dir)},
                        config_view=gem_cfg_view,
                    )
                )
                self.assertEqual(gem_audio_res["outcome"], "returned", gem_audio_res)
                gem_audio_report = gem_audio_res["returned"]["report"]
                self.assertTrue(gem_audio_report["business_ok"], gem_audio_report)
                self.assertEqual(gem_audio_report["audio_provider"], "gemini")
                self.assertEqual(gem_audio_report["model_sent"], "gemini-4-hydrogen-xhigh")
                self.assertEqual(gem_audio_report["reasoning_effort"], "high")
                self.assertGreater(len(gemini_audio_calls), 0)
                first_parts = gemini_audio_calls[0]["payload"]["contents"][0]["parts"]
                self.assertTrue(any(isinstance(part, dict) and "inlineData" in part for part in first_parts))
                self.assertEqual(
                    gemini_audio_calls[0]["payload"]["generationConfig"].get("thinkingConfig"),
                    {"thinkingLevel": "high"},
                )

            # 4. Verify global and per-stage reasoning_effort control (low/medium/high/xhigh).
            effort_translate_calls: list[dict] = []
            effort_audio_calls: list[dict] = []

            def capture_effort_translate(*, model="", base_url="", api_key="", payload=None, timeout=180.0, **kwargs):
                effort_translate_calls.append({"model": model, "payload": payload, "timeout": timeout})
                return _fake_completion(_deterministic_gemini_response(payload, mark_suspect=False))

            def capture_effort_audio(*, model="", base_url="", api_key="", payload=None, timeout=180.0, **kwargs):
                effort_audio_calls.append({"model": model, "payload": payload, "timeout": timeout})
                return _fake_completion("[]")

            effort_env = {
                "REAL_LLM_STAGES_ONLINE": "1",
                "GEMINI_API_KEY": secret_gemini,
                "GEMINI_BASE_URL": "https://synthetic.invalid/v1beta",
                "KOEAXIS_REASONING_EFFORT": "medium",
                "KOEAXIS_TRANSLATE_REASONING_EFFORT": "low",
                "OPT54_CONTENT_CONTEXT": "togeradi-v1",
            }
            effort_cfg_view = {
                "entries": {
                    "prompt_version": "v2",
                    "content_context": "togeradi-v1",
                    "reasoning_effort": "medium",
                    "translate_reasoning_effort": "low",
                    "audio_review_reasoning_effort": "xhigh",
                },
                "provenance": [],
                "evaluation_records": [],
            }
            with (
                patch.dict(os.environ, effort_env, clear=True),
                patch.object(official_gemini_native, "generate_content", capture_effort_translate),
                patch.object(official_llm_client, "gemini_generate_content", capture_effort_translate),
            ):
                tr_effort_res = host.invoke(
                    host.envelope(
                        task,
                        translate_target,
                        {"mode": "online", "repeat": "c", "output": out_rel, "upstream": str(split_dir)},
                        config_view=effort_cfg_view,
                    )
                )
                self.assertEqual(tr_effort_res["outcome"], "returned", tr_effort_res)
                self.assertEqual(tr_effort_res["returned"]["report"]["reasoning_effort"], "low")
                self.assertGreater(len(effort_translate_calls), 0)
                for item in effort_translate_calls:
                    self.assertEqual(
                        (item["payload"] or {}).get("generationConfig", {}).get("thinkingConfig"),
                        {"thinkingLevel": "low"},
                    )

            with (
                patch.dict(os.environ, effort_env, clear=True),
                patch.object(official_gemini_native, "generate_content", capture_effort_audio),
            ):
                ar_effort_res = host.invoke(
                    host.envelope(
                        task,
                        audio_target,
                        {"mode": "online", "phase": "first-batch", "output": out_rel, "upstream": str(translate_dir)},
                        config_view=effort_cfg_view,
                    )
                )
                self.assertEqual(ar_effort_res["outcome"], "returned", ar_effort_res)
                self.assertEqual(ar_effort_res["returned"]["report"]["reasoning_effort"], "xhigh")
                self.assertGreater(len(effort_audio_calls), 0)
                self.assertEqual(
                    effort_audio_calls[0]["payload"]["generationConfig"].get("thinkingConfig"),
                    {"thinkingLevel": "xhigh"},
                )

            # Verify redaction across calls and reports (zero secret leaks)
            for p in out_abs.rglob("*.json"):
                txt = p.read_text(encoding="utf-8")
                self.assertNotIn(secret_gemini, txt, f"Secret leaked in {p}")

            self.assertEqual(blocked, [])

    def test_opt12_funnel_numeric_guard_window_merge_and_station_casing(self):
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.common.models import WorkPaths
        from modules.official.quality.final_quality_mimo import mimo_checkpoint_check
        from modules.official.stage_audio_review import operations as ar_ops
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_candidates import build_manifest_suspect_report
        from modules.official.stage_normalize.operations import _normalize_bare_station_casing
        from modules.official.stage_split.semantic_boundary_merge import _merge_allowed
        from modules.official.stage_translate.translator import SubtitleTranslator

        # 1. Funnel filtering: drops rule-only entity/name/context/alignment_repaired noise, preserves LLM-reported suspects.
        manifest = {
            "1": {
                "original_subtitle": "渋谷ハロウィン",
                "translated_subtitle": "涩谷万圣节",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["entity"],
                "suspect_reason": "source contains an entity-like expression",
                "suspect_confidence": 0.76,
            },
            "2": {
                "original_subtitle": "香港リンネ",
                "translated_subtitle": "香港Rinne",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["entity"],
                "suspect_reason": "香港リンネ可能为活动名或ASR误识; source contains an entity-like expression",
                "suspect_confidence": 0.60,
            },
            "3": {
                "original_subtitle": "はい！",
                "translated_subtitle": "嗯！",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["short_response", "alignment_repaired"],
                "suspect_reason": "short response needs audio confirmation; 对齐局部塌缩已修补",
                "suspect_confidence": 0.72,
            },
            "4": {
                "original_subtitle": "でも",
                "translated_subtitle": "但是",
                "asr_suspect": False,
                "needs_audio_review": True,
                "suspect_types": ["context_linkage"],
                "suspect_reason": "缺少上文",
                "suspect_confidence": 0.70,
            },
        }
        legacy_report = build_manifest_suspect_report(manifest, confidence_threshold=0.75, filter_rule_only_entities=False)
        self.assertEqual(legacy_report[0]["suspect_ids"], ["1", "2", "3", "4"])
        self.assertNotIn("filtered_low_signal_count", legacy_report[0])
        tight_report = build_manifest_suspect_report(manifest, confidence_threshold=0.75, filter_rule_only_entities=True)
        self.assertEqual(tight_report[0]["suspect_ids"], ["2"])
        self.assertEqual(tight_report[0]["filtered_low_signal_count"], 3)

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as chk_dir:
            chk_wp = WorkPaths.from_workdir(Path(chk_dir))
            _write_json(chk_wp.translated_manifest, manifest)
            _write_json(chk_wp.mimo_proofread_manifest, manifest)
            _write_json(
                chk_wp.mimo_proofread_dir / "mimo_stage2_nearby_audio_report.json",
                [{"id": sid, "status": "completed", "target_ids": [sid]} for sid in tight_report[0]["suspect_ids"]],
            )
            _write_json(
                chk_wp.mimo_proofread_report,
                {
                    "mode": "two-stage-nearby",
                    "stage1_suspect_count": len(tight_report[0]["suspect_ids"]),
                    "audio_review_candidate_count": len(tight_report[0]["suspect_ids"]),
                    "filtered_low_signal_count": tight_report[0]["filtered_low_signal_count"],
                    "stage2_completed": len(tight_report[0]["suspect_ids"]),
                    "stage1_failed": 0,
                    "stage2_failed": 0,
                    "stage2_report": "mimo_stage2_nearby_audio_report.json",
                },
            )
            chk_res = mimo_checkpoint_check(chk_wp)
            self.assertEqual(chk_res["status"], "PASS", chk_res)

        station_orig_fix = evaluate_stage2_suggestion(
            subtitle_id="546",
            normalized={
                "id": "546",
                "asr_suspect": True,
                "needs_audio_review": False,
                "suggested_original": "interfm、トゲナシトゲアリのトゲラジ、川崎から世界へ。",
                "suggested_translation": "interfm 无刺有刺的刺刺广播，从川崎走向世界。",
                "confidence": 0.97,
                "reason": "no .jp in audio",
            },
            current_item={
                "original_subtitle": "interfm.jpトゲナシトゲアリのトゲラジ、川崎から世界へ。",
                "translated_subtitle": "interfm 无刺有刺的刺刺广播，从川崎走向世界。",
            },
            apply_confidence_threshold=0.9,
        )
        self.assertIsNone(station_orig_fix.rejection)
        self.assertEqual(
            station_orig_fix.updates.get("original_subtitle"),
            "interfm、トゲナシトゲアリのトゲラジ、川崎から世界へ。",
        )

        # 2. Numeric rewrite guard: block ungrounded date/number change, allow kanji numeral & station normalization.
        blocked_num = evaluate_stage2_suggestion(
            subtitle_id="515",
            normalized={
                "id": "515",
                "asr_suspect": True,
                "needs_audio_review": False,
                "suggested_original": "ライブブルーレイ＆DVDが3月4日にリリースされます。",
                "suggested_translation": "演唱会蓝光及DVD将于3月4日发售。",
                "confidence": 0.98,
                "reason": "heard 3月4日",
            },
            current_item={
                "original_subtitle": "ライブブルーレイ＆DVDが11月4日にリリースされます。",
                "translated_subtitle": "演唱会蓝光及DVD将于11月4日发售。",
            },
            apply_confidence_threshold=0.9,
        )
        self.assertIsNotNone(blocked_num.rejection)
        self.assertEqual(blocked_num.rejection["reason"], "original-numeric-value-changed-without-ass-reference")

        mimo_application_check = evaluate_stage2_suggestion(
            subtitle_id="515",
            normalized={
                "id": "515",
                "asr_suspect": True,
                "needs_audio_review": False,
                "suggested_original": "ライブブルーレイ＆DVDが十一月四日にリリースされます。",
                "suggested_translation": "演唱会蓝光及DVD将于11月4日发售。",
                "confidence": 0.98,
                "reason": "kanji date",
            },
            current_item={
                "original_subtitle": "ライブブルーレイ＆DVDが11月4日にリリースされます。",
                "translated_subtitle": "演唱会蓝光及DVD将于11月4日发售。",
            },
            apply_confidence_threshold=0.9,
        )
        from modules.official.stage_audio_review.mimo_guards import original_numeric_rewrite_guard

        self.assertTrue(
            original_numeric_rewrite_guard(
                current_original="ライブブルーレイ＆DVDが11月4日にリリースされます。",
                suggested_original="ライブブルーレイ＆DVDが十一月四日にリリースされます。",
                ass_guard={"reason": "no-ass-reference"},
            )["accepted"]
        )
        if mimo_application_check.rejection is not None:
            self.assertNotEqual(
                mimo_application_check.rejection["reason"],
                "original-numeric-value-changed-without-ass-reference",
            )

        # 3. Gemini audio stage args + speaker-annotated translate sliding window + tightened split merge.
        gem_args = ar_ops._stage_args(resume=False, provider="gemini")
        self.assertEqual((gem_args.nearby_batch_size, gem_args.nearby_context_subtitles), (5, 2))
        self.assertTrue(gem_args.filter_rule_only_entities)

        seg_a = ASRDataSeg(text="あいうえお", start_time=0, end_time=1000)
        seg_a.speaker = "理名"
        seg_b = ASRDataSeg(text="かきくけこ", start_time=1700, end_time=2500)
        seg_b.speaker = "理名"
        self.assertTrue(_merge_allowed([seg_a, seg_b], max_chars=28, max_gap_ms=1000))
        self.assertFalse(_merge_allowed([seg_a, seg_b], max_chars=28, max_gap_ms=600))

        tr = SubtitleTranslator(
            thread_num=1,
            batch_num=1,
            model="gemini-4-hydrogen-xhigh",
            base_url="https://synthetic.invalid/v1beta",
            api_key="k",
            target_language="简体中文",
            context_lines=1,
        )
        try:
            ctx = tr._context_for_chunks([[seg_a], [seg_b]])
            keys = list(ctx)
            self.assertEqual(ctx[keys[0]], ([], ["[理名] かきくけこ"]))
            self.assertEqual(ctx[keys[1]], (["[理名] あいうえお"], []))
        finally:
            tr.stop()

        # 4. Bare interfm casing normalization without touching email addresses.
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as td:
            wp = WorkPaths.from_workdir(Path(td))
            payload = {
                "1": {
                    "start_time": 1000,
                    "end_time": 2000,
                    "original_subtitle": "interfm トゲナシトゲアリのトゲラジ",
                    "translated_subtitle": "interfm 无刺有刺的刺刺广播",
                },
                "2": {
                    "start_time": 2000,
                    "end_time": 3000,
                    "original_subtitle": "メールは togeradi@interfm.jp まで",
                    "translated_subtitle": "邮件请发到 togeradi@interfm.jp",
                },
            }
            _write_json(wp.normalized_manifest, payload)
            self.assertEqual(_normalize_bare_station_casing(wp), 1)
            out = json.loads(wp.normalized_manifest.read_text(encoding="utf-8"))
            self.assertEqual(out["1"]["original_subtitle"], "InterFM トゲナシトゲアリのトゲラジ")
            self.assertEqual(out["1"]["translated_subtitle"], "InterFM 无刺有刺的刺刺广播")
            self.assertEqual(out["2"]["original_subtitle"], "メールは togeradi@interfm.jp まで")
            self.assertEqual(out["2"]["translated_subtitle"], "邮件请发到 togeradi@interfm.jp")

        # 5. Phonetic kana-equivalence & glossary-grounded no-ASS audio review fixes, plus togeradi-v2 ITN.
        from modules.official.stage_audio_review.mimo_guards import (
            extract_glossary_term_signals,
            kana_reading_signal,
        )
        from modules.official.stage_normalize.program_memory import apply_to_work_paths

        glossary_terms = extract_glossary_term_signals(
            [
                {"group": "广播用", "source": "声ログ", "target": "「声log」"},
                {"group": "通用日语", "source": "おつトゲさま", "target": "辛苦了刺"},
                {"group": "剧中成员名（日文）", "source": "井芹仁菜", "target": "井芹仁菜"},
                {"group": "声优/乐手名（中文）", "source": "りな", "target": "理名"},
                {"group": "声优/乐手名（中文）", "source": "しゅり", "target": "朱李"},
            ]
        )
        # Kana-reading equivalent cases (when fugashi is available, kanji/kana match; always exact for kana-only script changes).
        for cur_orig, sug_orig in (
            ("とげなしとげありのトゲラジ", "トゲナシトゲアリのトゲラジ"),
            *(
                [
                    ("さおたいがこたつに入ってのインスト演奏など", "竿隊がこたつに入ってのインスト演奏など"),
                    ("壮劇の叫びのライブブルーレイが", "奏檄の叫びのライブブルーレイが"),
                ]
                if kana_reading_signal("竿隊") == "サオタイ"
                else []
            ),
        ):
            res = evaluate_stage2_suggestion(
                subtitle_id="10",
                normalized={
                    "id": "10",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug_orig,
                    "suggested_translation": "译文",
                    "confidence": 0.96,
                    "reason": "kana equivalent",
                },
                current_item={"original_subtitle": cur_orig, "translated_subtitle": "译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=glossary_terms,
            )
            self.assertIsNone(res.rejection, (cur_orig, res.rejection))
            self.assertEqual(res.updates.get("original_subtitle"), sug_orig)

        # Glossary-term-grounded local replacements.
        for cur_orig, sug_orig in (
            ("伊勢里ニナの仮装で", "井芹仁菜の仮装で。"),
            ("どうも伊勢里ニナかによるよ", "どの井芹仁菜かによるよ。"),
            ("よくわかんない攻略でしたけど", "よくわかんない声ログでしたけど。"),
            ("皆さんの地元ですね", "理名さんの地元ですね。"),
            ("オーストゲ", "おつトゲ！"),
        ):
            res = evaluate_stage2_suggestion(
                subtitle_id="11",
                normalized={
                    "id": "11",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug_orig,
                    "suggested_translation": "译文",
                    "confidence": 0.96,
                    "reason": "glossary term",
                },
                current_item={"original_subtitle": cur_orig, "translated_subtitle": "译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=glossary_terms,
            )
            self.assertIsNone(res.rejection, (cur_orig, res.rejection))
            self.assertEqual(res.updates.get("original_subtitle"), sug_orig)

        # Ungrounded deletions or non-glossary rewrites must still be blocked.
        for cur_orig, sug_orig in (
            ("ミニオンだから結構", "ミニオンだから"),
            ("でもそれならさミニオンやりたくない", "でもそれならさみんなでやりたくない"),
        ):
            blocked = evaluate_stage2_suggestion(
                subtitle_id="12",
                normalized={
                    "id": "12",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug_orig,
                    "suggested_translation": "译文",
                    "confidence": 0.96,
                    "reason": "ungrounded",
                },
                current_item={"original_subtitle": cur_orig, "translated_subtitle": "译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=glossary_terms,
            )
            self.assertIsNotNone(blocked.rejection, (cur_orig, sug_orig))

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as td:
            wp = WorkPaths.from_workdir(Path(td))
            payload = {
                "1": {
                    "start_time": 1000,
                    "end_time": 2000,
                    "original_subtitle": "INTER FM トゲナシトゲアリのトゲラジ",
                    "translated_subtitle": "INTER FM 无刺有刺的刺刺广播",
                },
                "2": {
                    "start_time": 2000,
                    "end_time": 3000,
                    "original_subtitle": "こんばんとげ おつとげさま",
                    "translated_subtitle": "刺刺晚上好 辛苦了",
                },
                "81": {
                    "start_time": 176020,
                    "end_time": 178610,
                    "original_subtitle": "トゲラジアットインターFMドットJP",
                    "translated_subtitle": "togeradi@interfm.jp",
                },
                "82": {
                    "start_time": 178610,
                    "end_time": 181000,
                    "original_subtitle": "TOGERADIアットインターFMドットJP",
                    "translated_subtitle": "togeradi@interfm.jp",
                },
            }
            _write_json(wp.normalized_manifest, payload)
            report = apply_to_work_paths(wp, ROOT / "experiments/references/togeradi-memory/togeradi-v2.json")
            out = json.loads(wp.normalized_manifest.read_text(encoding="utf-8"))
            self.assertEqual(out["1"]["original_subtitle"], "InterFMトゲナシトゲアリのトゲラジ")
            self.assertEqual(out["2"]["original_subtitle"], "こんばんトゲ おつトゲさま")
            self.assertEqual(out["81"]["original_subtitle"], "togeradi@interfm.jp")
            self.assertEqual(out["82"]["original_subtitle"], "togeradi@interfm.jp")
            self.assertEqual(report["flagged_cue_count"], 0)


class Domain2FixedReplayEquivalenceTests(unittest.TestCase):
    @unittest.skip("legacy repo removed; Domain 2 replay equivalence archived")
    def test_prompts_context_split_translate_and_mimo_replay_equivalence(self):
        return

    def _run_equivalence(self):
        from optimizer import gemini_native as old_gemini_native
        from optimizer import llm_client as old_llm_client
        from optimizer.prompts import get_prompt as old_get_prompt
        from qwen_asr import mimo_requests as old_mimo_req
        from qwen_asr import mimo_proofread as old_mimo_proof
        from qwen_asr import optimizer_bridge_stages as old_stages
        from qwen_asr.models import WorkPaths as OldWorkPaths

        from modules.official.common.models import WorkPaths as NewWorkPaths
        from modules.official.provider_audio_llm import mimo_requests as new_mimo_req
        from modules.official.provider_text_llm import gemini_native as new_gemini_native
        from modules.official.provider_text_llm import llm_client as new_llm_client
        from modules.official.resources_llm.glossary import build_glossary_prompt, resolve_glossary_path
        from modules.official.resources_llm.program_context import resolve_content_context, resolve_content_glossary
        from modules.official.resources_llm.prompts import resolve_translate_prompt
        from modules.official.stage_audio_review import mimo_proofread as new_mimo_proof
        from modules.official.stage_split.split_runner import run_split_stage as new_run_split
        from modules.official.stage_translate.translate_runner import run_translate_stage as new_run_translate

        # 1. Prompt parity (v1 & v2 LF-normalized exact match)
        for pv, legacy_name in (("v1", "translate/standard"), ("v2", "translate/standard_v2")):
            old_text = old_get_prompt(legacy_name, target_language="简体中文", custom_prompt="TERM").replace("\r\n", "\n")
            new_text = resolve_translate_prompt(version=pv, target_language="简体中文", custom_prompt="TERM")["text"]
            self.assertEqual(hashlib.sha256(new_text.encode("utf-8")).hexdigest(), hashlib.sha256(old_text.encode("utf-8")).hexdigest())

        # 2. Program context & glossary parity
        ctx_str, terms_sha = resolve_content_context("togeradi-v1")
        ctx_gloss, _ = resolve_content_glossary("togeradi-v1")
        terms_raw = (ROOT / "experiments/references/togeradi-terms/terms.json").read_bytes()
        self.assertEqual(terms_sha, hashlib.sha256(terms_raw).hexdigest())
        self.assertIn(terms_sha, ctx_str)
        self.assertGreater(len(ctx_gloss), 0)

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as td:
            root_tmp = Path(td)
            old_dir = root_tmp / "old_work"
            new_dir = root_tmp / "new_work"
            old_fx = _populate_domain2_fixture(old_dir)
            new_fx = _populate_domain2_fixture(new_dir)

            # 3. Fixed-response split equivalence (omitting empty segment which old adapter skips via bytecode patch)
            for work in (old_dir, new_dir):
                aligned = [row for row in json.loads((work / "aligned_segments.json").read_text(encoding="utf-8")) if row.get("text")]
                transcript = [row for row in json.loads((work / "transcript_segments.json").read_text(encoding="utf-8")) if row.get("text")]
                _write_json(work / "aligned_segments.json", aligned)
                _write_json(work / "transcript_segments.json", transcript)

            captured_old_prompts: list[str] = []
            captured_new_prompts: list[str] = []

            def make_gemini(bucket: list[str]):
                def _fake(*, model="", base_url="", api_key="", payload=None, timeout=180.0, **kwargs):
                    bucket.append(json.dumps(payload or {}, ensure_ascii=False, sort_keys=True))
                    return _fake_completion(_deterministic_gemini_response(payload, mark_suspect=True))
                return _fake

            with (
                patch.object(old_gemini_native, "generate_content", make_gemini(captured_old_prompts)),
                patch.object(old_llm_client, "gemini_generate_content", make_gemini(captured_old_prompts)),
                patch.object(new_gemini_native, "generate_content", make_gemini(captured_new_prompts)),
                patch.object(new_llm_client, "gemini_generate_content", make_gemini(captured_new_prompts)),
            ):
                old_stages.run_split_stage(
                    work_paths=OldWorkPaths.from_workdir(old_dir),
                    optimizer_root=OLD / "optimizer",
                    llm_model="gemini-3.8-flash-high",
                    base_url="https://synthetic.invalid/v1beta",
                    api_key="k",
                    thread_num=1,
                    split_mode="rule",
                    split_boundaries="bunsetsu",
                    speaker_enroll=old_fx["enroll"],
                )
                new_run_split(
                    work_paths=NewWorkPaths.from_workdir(new_dir),
                    llm_model="gemini-3.8-flash-high",
                    base_url="https://synthetic.invalid/v1beta",
                    api_key="k",
                    thread_num=1,
                    split_mode="rule",
                    split_boundaries="bunsetsu",
                    speaker_enroll=new_fx["enroll"],
                )

                old_split = json.loads((old_dir / "split_segments.json").read_text(encoding="utf-8"))
                new_split = json.loads((new_dir / "split_segments.json").read_text(encoding="utf-8"))
                self.assertEqual(old_split, new_split)
                self.assertEqual(captured_old_prompts, captured_new_prompts)

                # 4. Fixed-response translate equivalence
                captured_old_prompts.clear()
                captured_new_prompts.clear()
                glossary_prompt = build_glossary_prompt(resolve_glossary_path())
                from modules.temporary.real_llm_stages import operations as legacy_llm_ops
                legacy_llm_ops._install_csv_glossary()
                old_stages.run_translate_stage(
                    work_paths=OldWorkPaths.from_workdir(old_dir),
                    target_language="简体中文",
                    llm_model="gemini-3.8-flash-high",
                    base_url="https://synthetic.invalid/v1beta",
                    api_key="k",
                    optimizer_root=OLD / "optimizer",
                    thread_num=1,
                    batch_num=20,
                    glossary_xlsx=resolve_glossary_path(),
                    prompt_version="v2",
                    program_context=ctx_str,
                )
                new_run_translate(
                    work_paths=NewWorkPaths.from_workdir(new_dir),
                    target_language="简体中文",
                    llm_model="gemini-3.8-flash-high",
                    base_url="https://synthetic.invalid/v1beta",
                    api_key="k",
                    thread_num=1,
                    batch_num=20,
                    glossary_prompt=glossary_prompt,
                    prompt_version="v2",
                    program_context=ctx_str,
                )
                old_tr = json.loads((old_dir / "translated_segments.json").read_text(encoding="utf-8"))
                new_tr = json.loads((new_dir / "translated_segments.json").read_text(encoding="utf-8"))
                self.assertEqual(old_tr, new_tr)
                self.assertEqual(
                    [hashlib.sha256(p.encode("utf-8")).hexdigest() for p in captured_old_prompts],
                    [hashlib.sha256(p.encode("utf-8")).hexdigest() for p in captured_new_prompts],
                )

            # 5. Fixed-response MiMo audio review equivalence (clip base64 + prompt SHA + output branch)
            old_mimo_sigs: list[str] = []
            new_mimo_sigs: list[str] = []

            def make_mimo(bucket: list[str]):
                def _fake(*, client=None, config=None, messages=None):
                    bucket.append(hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest())
                    return _fake_completion(json.dumps([{
                        "id": "1",
                        "error_type": "translation_error",
                        "suggested_translation": "欢迎来到刺猬广播。",
                        "asr_suspect": True,
                        "needs_audio_review": False,
                        "reason": "matched",
                        "confidence": 0.96,
                    }], ensure_ascii=False))
                return _fake

            def _args():
                return SimpleNamespace(
                    resume=False, segment_limit=0, stage1_confidence_threshold=0.75,
                    stage1_apply_threshold=0.8, stage2_apply_threshold=0.9, workers=1,
                    nearby_audio_workers=1, nearby_batch_size=3, nearby_batch_max_gap_s=8.0,
                    nearby_padding_s=1.5, nearby_context_subtitles=1, audio_review_scope="suspects",
                    max_glossary_entries=80, max_retries=1, retry_base_delay=0.0, retry_max_delay=0.0,
                    keep_raw=False, diagnostic_all=False,
                )

            with (
                patch.object(old_mimo_req, "chat_completion_create", make_mimo(old_mimo_sigs)),
                patch.object(new_mimo_req, "chat_completion_create", make_mimo(new_mimo_sigs)),
            ):
                old_out = old_dir / "experiments/mimo-proofread"
                new_out = new_dir / "experiments/mimo-proofread"
                old_mimo_proof._run_two_stage_nearby(
                    args=_args(),
                    client=object(),
                    config=old_mimo_proof.MiMoConfig("https://example.invalid/v1", "k", "mimo-v2.6-pro", 60.0, 4096, 0.0, True, {"thinking": {"type": "disabled"}}, False),
                    segments=json.loads((old_dir / "segments.json").read_text(encoding="utf-8")),
                    translated=json.loads((old_dir / "translated_segments.json").read_text(encoding="utf-8")),
                    glossary=ctx_gloss,
                    output_dir=old_out,
                    manifest_path=old_out / "mimo_proofread_segments.json",
                    report_path=old_out / "mimo_proofread_report.json",
                    srt_path=old_out / "subtitles.mimo-proofread.srt",
                )
                new_mimo_proof.run_two_stage_nearby(
                    args=_args(),
                    client=object(),
                    config=new_mimo_proof.MiMoConfig("https://example.invalid/v1", "k", "mimo-v2.6-pro", 60.0, 4096, 0.0, True, {"thinking": {"type": "disabled"}}, False),
                    segments=json.loads((new_dir / "segments.json").read_text(encoding="utf-8")),
                    translated=json.loads((new_dir / "translated_segments.json").read_text(encoding="utf-8")),
                    glossary=ctx_gloss,
                    output_dir=new_out,
                    manifest_path=new_out / "mimo_proofread_segments.json",
                    report_path=new_out / "mimo_proofread_report.json",
                    srt_path=new_out / "subtitles.mimo-proofread.srt",
                )
            self.assertEqual(old_mimo_sigs, new_mimo_sigs)
            old_branch = json.loads((old_out / "mimo_proofread_segments.json").read_text(encoding="utf-8"))
            new_branch = json.loads((new_out / "mimo_proofread_segments.json").read_text(encoding="utf-8"))
            self.assertEqual(old_branch, new_branch)


class Domain2ReleaseAuditTests(unittest.TestCase):
    def test_release_audit_passes_with_unchanged_exceptions(self):
        result = release.analyze(ROOT, release.CATALOG, release.PROFILE, None)
        self.assertEqual(result["catalog_errors"], [])
        self.assertEqual(result["policy_conflicts"], [])
        self.assertEqual(result["parse_errors"], [])
        self.assertLessEqual(len(release.WORKSPACE_EXCEPTIONS), 5)
        self.assertLessEqual(len(release.LEGACY_EXCEPTIONS), 12)
        included = {e["path"] for e in result["files"] if e["scope"] == "workspace"}
        for py_file in (ROOT / "modules/official").rglob("*.py"):
            self.assertIn(py_file.relative_to(ROOT).as_posix(), included)
        for asset in (ROOT / "modules/official/resources_llm").glob("*"):
            if asset.is_file() and asset.suffix != ".pyc":
                self.assertIn(asset.relative_to(ROOT).as_posix(), included)


class RinaFlashAndGuardRegressionTests(unittest.TestCase):
    def test_boundary_dedup_preserves_reduplicated_word_after_sentence_end(self):
        from modules.official.common.align_validation import _remove_exact_boundary_duplicate

        pieces = [
            {"text": "バイバイ", "start_ms": 48118, "end_ms": 48400},
            {"text": "バイバイ", "start_ms": 49398, "end_ms": 49718},
            {"text": "し", "start_ms": 49718, "end_ms": 49878},
            {"text": "て", "start_ms": 49878, "end_ms": 49958},
            {"text": "ます", "start_ms": 49958, "end_ms": 50118},
        ]
        deduped = _remove_exact_boundary_duplicate("バイバイ。バイバイ。", pieces)
        self.assertEqual("".join(p["text"] for p in deduped), "バイバイバイバイしてます")

        # Partial unpunctuated overlap still strips only the complete sentence-ending prefix if matched
        pieces_with_punc = [
            {"text": "バイバイ。", "start_ms": 48118, "end_ms": 48400},
            {"text": "バイバイ", "start_ms": 49398, "end_ms": 49718},
            {"text": "してます。", "start_ms": 49718, "end_ms": 50118},
        ]
        deduped2 = _remove_exact_boundary_duplicate("バイバイ。バイバイ。", pieces_with_punc)
        self.assertEqual("".join(p["text"] for p in deduped2), "バイバイしてます。")

    def test_translate_schema_and_sanitizer_block_suspect_types_explosion(self):
        from modules.official.provider_audio_llm.mimo_requests import _prompt_nearby_entries
        from modules.official.stage_translate.translator import (
            ALLOWED_LLM_SUSPECT_TYPES,
            MAX_LLM_SUSPECT_TYPES,
            SubtitleTranslator,
            _normalize_translation_payload,
        )

        tr = SubtitleTranslator(
            thread_num=1,
            batch_num=5,
            model="gemini-4-hydrogen-xhigh",
            base_url="https://example.invalid/v1beta",
            api_key="k",
            target_language="Simplified Chinese",
            prompt_version="v2",
        )
        schema = tr._build_chunk_response_schema({"1": "テスト"})
        st_schema = schema["properties"]["1"]["properties"]["suspect_types"]
        self.assertEqual(st_schema["maxItems"], MAX_LLM_SUSPECT_TYPES)
        self.assertEqual(st_schema["items"]["enum"], list(ALLOWED_LLM_SUSPECT_TYPES))

        junk = ["name"] + [f"junk_{i}" for i in range(1588)] + ["semantic_contradiction", "entity", "question", "time", "fragment"]
        text, meta = _normalize_translation_payload({
            "translation": "测试",
            "confidence": 0.7,
            "asr_suspect": True,
            "needs_audio_review": True,
            "suspect_types": junk,
            "reason": "x" * 400,
        })
        self.assertEqual(text, "测试")
        self.assertEqual(meta["suspect_types"], ["name", "semantic_contradiction", "entity", "question", "time"])
        self.assertLessEqual(len(meta["suspect_reason"]), 240)

        compact = _prompt_nearby_entries(
            {
                "2": {"start_time": 1000, "end_time": 2000, "original_subtitle": "A", "translated_subtitle": "甲", "suspect_types": junk, "suspect_reason": "ctx"},
                "3": {"start_time": 2000, "end_time": 3000, "original_subtitle": "B", "translated_subtitle": "乙", "suspect_types": junk, "suspect_reason": "y" * 300},
            },
            {"3": {"start_time": 2000, "end_time": 3000, "original_subtitle": "B", "translated_subtitle": "乙", "suspect_types": junk, "suspect_reason": "y" * 300}},
        )
        self.assertNotIn("suspect_types", compact["2"])
        self.assertEqual(len(compact["3"]["suspect_types"]), 5)
        self.assertLessEqual(len(compact["3"]["suspect_reason"]), 160)

    def test_no_ass_guards_accept_reduplication_and_local_phonetic_fixes_and_keep_blocks(self):
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_candidates import build_manifest_suspect_report

        allowed_cases = [
            ("バイしてます。でもこっちには誰もいないんです。", "バイバイしてます。でもこっちには誰もいないんです。"),
            ("楽しい。", "悲しい。"),
            ("行こうかな。", "撮ろうかな。"),
            ("カメラマンのしゅうりさん。", "カメラマンの朱李さん。"),
            ("いいじゃん、き、イメージから黄色だからね、", "いいじゃん、き、イメージカラー黄色だからね、"),
            ("でもトゲでユニオンやるか。結構喜びそう、しゅり。", "でもトゲでミニオンやるか。結構喜びそう、しゅり。"),
            ("じゃあ私ボボやるわ、一番ちっちゃい", "じゃあ私ボブやるわ、一番ちっちゃい"),
            ("トランムに乗ったね。", "トラムに乗ったね。"),
        ]
        for cur, sug in allowed_cases:
            res = evaluate_stage2_suggestion(
                subtitle_id="1",
                normalized={
                    "id": "1",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug,
                    "suggested_translation": "译文",
                    "confidence": 0.96,
                    "reason": "audio",
                },
                current_item={"original_subtitle": cur, "translated_subtitle": "原译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=set(),
            )
            self.assertIsNone(res.rejection, (cur, sug, res.rejection))
            self.assertEqual(res.updates.get("original_subtitle"), sug)

        for cur, sug in (
            ("ミニオンだから。結構", "ミニオンだから。"),
            ("でもそれならさ、ミニオンやりたくない。", "でもそれならさ、みんなでやりたくない？"),
            ("あの日じゃないか。あ、今回の旅、ずっと話して。", "あの日じゃないか。あ、今回の旅、通して。"),
        ):
            blocked = evaluate_stage2_suggestion(
                subtitle_id="2",
                normalized={
                    "id": "2",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug,
                    "suggested_translation": "译文",
                    "confidence": 0.96,
                    "reason": "hallucination",
                },
                current_item={"original_subtitle": cur, "translated_subtitle": "原译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=set(),
            )
            self.assertIsNotNone(blocked.rejection, (cur, sug))

        manifest = {
            "1": {
                "original_subtitle": "楽しい。",
                "translated_subtitle": "好开心。",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["semantic_contradiction"],
                "suspect_reason": "前句无人却说开心，疑为悲しい",
                "suspect_confidence": 0.72,
            }
        }
        report = build_manifest_suspect_report(manifest, confidence_threshold=0.75, filter_rule_only_entities=True)
        self.assertEqual(report[0]["suspect_ids"], ["1"])

    def test_ep55_itn_quotes_ascii_glossary_guards_and_split_overlap_clamp(self):
        import csv
        import re
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_guards import extract_glossary_term_signals
        from modules.official.stage_normalize.program_memory import apply_to_manifest, parse_program_memory

        mem = parse_program_memory(json.loads((ROOT / "experiments/references/togeradi-memory/togeradi-v2.json").read_text(encoding="utf-8")))
        manifest_mem = {
            "1": {"start_time": 0, "end_time": 2000, "original_subtitle": "ガールズバンドクライスペシャルライブ赤色の響祭を", "translated_subtitle": "《Girls Band Cry》特别演唱会“赤色响祭”"},
            "2": {"start_time": 2000, "end_time": 3000, "original_subtitle": "おつとげー！", "translated_subtitle": "辛苦了刺！"},
        }
        apply_to_manifest(manifest_mem, mem)
        self.assertEqual(manifest_mem["1"]["translated_subtitle"], "《Girls Band Cry》特别演唱会《赤色响祭》")
        self.assertEqual(manifest_mem["2"]["original_subtitle"], "おつトゲー！")

        with (ROOT / "experiments/references/glossary/翻译对照.csv").open("r", encoding="utf-8-sig") as f:
            entries = list(csv.DictReader(f))
        terms = extract_glossary_term_signals(entries)
        self.assertIn("radiko", terms)
        self.assertIn("ガルクラ", terms)
        self.assertIn("傘村トータ", terms)

        for cur, sug in (
            ("結構、なんかYouTubeとかでも、ECラジオとかでもいいし、", "結構、なんかYouTubeとかでもいいし、radikoとかでもいいし、"),
            ("笠村斗太さんで18歳の責任。", "傘村トータさんで18歳の責任。"),
            ("今、明る倉のポップアップストアにいます。", "今、ガルクラのポップアップストアにいます。"),
        ):
            res = evaluate_stage2_suggestion(
                subtitle_id="1",
                normalized={
                    "id": "1",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug,
                    "suggested_translation": "",
                    "confidence": 0.95,
                    "reason": "glossary term grounded",
                },
                current_item={"original_subtitle": cur, "translated_subtitle": "译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=terms,
            )
            self.assertIsNone(res.rejection, (cur, sug, res.rejection))
            self.assertEqual(res.updates.get("original_subtitle"), sug)

        # High-confidence (>=0.92) local audio fixes without hallucination or sentence-boundary drops are accepted
        for cur_fix, sug_fix in (
            ("長いよね。", "やばいよね。"),
            ("ねえ。日本に帰ってきて、見張りのスクイズを探そうと思って。", "ねえ。日本に帰ってきて、身代わりのスクイーズを探そうと思って。"),
            ("ありがとうございます。", "おめでとうございます。"),
        ):
            accepted_fix = evaluate_stage2_suggestion(
                subtitle_id="2",
                normalized={
                    "id": "2",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug_fix,
                    "suggested_translation": "",
                    "confidence": 0.95,
                    "reason": "audio verified",
                },
                current_item={"original_subtitle": cur_fix, "translated_subtitle": "译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=terms,
            )
            self.assertIsNone(accepted_fix.rejection, (cur_fix, sug_fix, accepted_fix.rejection))
            self.assertEqual(accepted_fix.updates.get("original_subtitle"), sug_fix)

        # Low-confidence, pure-kanji phonetic hallucinations, and cross-sentence drops stay blocked
        for cur_blk, sug_blk, conf_blk in (
            ("長いよね。", "やばいよね。", 0.85),
            ("共催を11月3日火曜日祝日に開催します。", "咆哮を11月3日火曜日祝日に開催します。", 0.95),
            ("みたいな。クドスチ", "工藤新一", 0.95),
            ("美味しいものもね、たくさん食べて。食べました。", "美味しいものもね、たくさん食べて。", 0.95),
        ):
            blocked = evaluate_stage2_suggestion(
                subtitle_id="2",
                normalized={
                    "id": "2",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug_blk,
                    "suggested_translation": "",
                    "confidence": conf_blk,
                    "reason": "blocked candidate",
                },
                current_item={"original_subtitle": cur_blk, "translated_subtitle": "译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=terms,
            )
            self.assertIsNotNone(blocked.rejection, (cur_blk, sug_blk, conf_blk))

        # Verify split_runner clamps 1ms neighbor overlap
        from modules.official.stage_split import split_runner
        from modules.official.common.models import WorkPaths

        tmp_root = Path(tempfile.mkdtemp(prefix="ep55-split-clamp-", dir=str(ROOT / "runs/experiments")))
        self.addCleanup(shutil.rmtree, tmp_root, True)
        wp = WorkPaths.from_workdir(tmp_root)
        aligned_rows = [
            {
                "segment_id": "seg_1",
                "audio_path": str(tmp_root / "seg_1.wav"),
                "global_start_time": 0.0,
                "global_end_time": 2.0,
                "text": "はい。わかりました。",
                "language": "Japanese",
                "status": "completed",
                "tokens": [
                    {"text": "はい", "start_time": 0.0, "end_time": 0.25},
                    {"text": "。", "start_time": 0.25, "end_time": 0.30},
                    {"text": "わかりました", "start_time": 0.299, "end_time": 1.5},
                ],
            }
        ]
        wp.transcript_manifest.write_text(
            json.dumps([{"segment_id": "seg_1", "status": "completed", "text": "はい。わかりました。"}], ensure_ascii=False),
            encoding="utf-8",
        )
        wp.aligned_manifest.write_text(json.dumps(aligned_rows, ensure_ascii=False), encoding="utf-8")
        split_runner.run_split_stage(wp, llm_model=None, split_mode="rule", split_boundaries="off")
        sp_data = json.loads(wp.split_manifest.read_text(encoding="utf-8"))
        cues = [sp_data[k] for k in sorted(sp_data, key=int)]
        for a, b in zip(cues, cues[1:]):
            self.assertLessEqual(a["end_time"], b["start_time"])

    def test_ep55_unison_short_speaker_and_bunsetsu_split_protections(self):
        import numpy as np
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.common.speaker_assign import SpeakerAssigner, SpeakerTrack
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_export.speaker_export import (
            CueSpeaker,
            SpeakerAssigner as ExportSpeakerAssigner,
            build_speaker_ass,
            is_fixed_unison_cue,
        )
        from modules.official.stage_split.splitter import SubtitleSplitter
        from modules.official.stage_split.splitter_bunsetsu import bunsetsu_start_offsets, speaker_cut_offsets

        # 1. Fixed unison cues mark Default/unison with Name="齐声", while mid-show solo reads & ordinary speech stay normal
        segs_unison = [
            ASRDataSeg("InterFM", 6900, 8200, "InterFM"),
            ASRDataSeg("皆さんこんばんは", 15500, 16700, "大家晚上好"),
            ASRDataSeg("せーの", 1199000, 1200000, "预备"),
            ASRDataSeg("おつトゲー！", 1200200, 1201800, "辛苦了刺！"),
            ASRDataSeg("フレー フレー 優作さん", 1675000, 1678000, "加油 加油 优作"),
            ASRDataSeg("今夜はこの曲からスタートです", 300000, 302000, "今晚从这首歌开始"),
            ASRDataSeg("川崎から世界へ", 302300, 304000, "从川崎走向世界"),
            ASRDataSeg("今日はオフの日でした", 222000, 224000, "今天是休息日"),
            ASRDataSeg("皆さんこんばんはって書いてあります", 800000, 803000, "上面写着大家晚上好"),
        ]
        self.assertTrue(is_fixed_unison_cue(segs_unison, 0))
        self.assertTrue(is_fixed_unison_cue(segs_unison, 1))
        self.assertFalse(is_fixed_unison_cue(segs_unison, 2))
        self.assertTrue(is_fixed_unison_cue(segs_unison, 3))
        self.assertTrue(is_fixed_unison_cue(segs_unison, 4))
        self.assertFalse(is_fixed_unison_cue(segs_unison, 6))
        self.assertFalse(is_fixed_unison_cue(segs_unison, 7))
        self.assertFalse(is_fixed_unison_cue(segs_unison, 8))

        ass_out = build_speaker_ass(
            segs_unison,
            [CueSpeaker("理名", 0.5) for _ in segs_unison],
            members=["理名", "夕莉"],
        )
        self.assertIn("Dialogue: 0,0:00:06.90,0:00:08.20,Default,齐声,0,0,0,,InterFM", ass_out)
        self.assertIn("Dialogue: 0,0:20:00.20,0:20:01.80,Default,齐声,0,0,0,,辛苦了刺！\\Nおつトゲー！", ass_out)
        self.assertIn("Dialogue: 0,0:03:42.00,0:03:44.00,1.理名,,0,0,0,,今天是休息日\\N今日はオフの日でした", ass_out)

        # Neighbor guard: in-place polite replacement (id=223) allowed even if prev ends with おめでとう, real prepend still blocked
        r223 = evaluate_stage2_suggestion(
            subtitle_id="223",
            normalized={
                "id": "223",
                "asr_suspect": True,
                "needs_audio_review": False,
                "suggested_original": "おめでとうございます。",
                "suggested_translation": "恭喜。",
                "confidence": 0.95,
                "reason": "audio",
            },
            current_item={"original_subtitle": "ありがとうございます。", "translated_subtitle": "谢谢。"},
            previous_item={"original_subtitle": "まずはおめでとう。", "translated_subtitle": "首先恭喜。"},
            apply_confidence_threshold=0.9,
            glossary_terms=set(),
        )
        self.assertIsNone(r223.rejection, r223.rejection)
        self.assertEqual(r223.updates.get("original_subtitle"), "おめでとうございます。")

        r_prepend_blk = evaluate_stage2_suggestion(
            subtitle_id="224",
            normalized={
                "id": "224",
                "asr_suspect": True,
                "needs_audio_review": False,
                "suggested_original": "世界へトゲラジ",
                "suggested_translation": "向世界刺刺广播",
                "confidence": 0.95,
                "reason": "merge leak",
            },
            current_item={"original_subtitle": "トゲラジ", "translated_subtitle": "刺刺广播"},
            previous_item={"original_subtitle": "川崎から世界へ", "translated_subtitle": "从川崎走向世界"},
            apply_confidence_threshold=0.9,
            glossary_terms=set(),
        )
        self.assertIsNotNone(r_prepend_blk.rejection)

        # 2. Short cue scoring: tight boundary + background differential rescue on non-same-speaker surroundings
        scores = np.zeros((450, 2), dtype=np.float32)  # 4.5s at 10ms step
        scores[:150, 0] = 0.36   # speaker 0 dominates 0..1.5s
        scores[:150, 1] = 0.24
        scores[150:, 0] = 0.24   # speaker 1 dominates after 1.5s
        scores[150:, 1] = 0.38
        # Short cue at 1.00s..1.40s: speaker 1 speaks in 1.05..1.35 (margin masked by 50ms edge pad -> base=理名, margin=0.012)
        scores[105:135, 0] = 0.24
        scores[105:135, 1] = 0.30
        track = SpeakerTrack(members=["理名", "夕莉"], scores=scores, step=0.01)
        tok_short = [
            ASRDataSeg("えーとですね", 100, 900),
            ASRDataSeg("うん", 1000, 1400),
            ASRDataSeg("はいそうですね", 2000, 3200),
        ]
        for cls in (SpeakerAssigner, ExportSpeakerAssigner):
            assigner = cls.from_track(track, tok_short, min_margin=0.05)
            lbls = assigner.label_cues(tok_short)
            self.assertEqual(lbls[0].speaker, "理名")
            self.assertEqual(lbls[1].speaker, "夕莉")
            self.assertEqual(lbls[2].speaker, "夕莉")

        # 3. SpeakerAssigner.split_cues must not slice inside words like 高校3年生 / 18歳 / 歩いていきましょう
        scores_cut = np.zeros((300, 2), dtype=np.float32)
        scores_cut[:60, 0] = 0.80  # first token scored strongly to speaker 0
        scores_cut[60:, 1] = 0.80  # remaining tokens scored strongly to speaker 1
        track_cut = SpeakerTrack(members=["理名", "夕莉"], scores=scores_cut, step=0.01)
        bad_split_tokens = [
            ASRDataSeg("高校", 0, 250),
            ASRDataSeg("3", 250, 400),
            ASRDataSeg("年", 400, 600),
            ASRDataSeg("生", 600, 900),
        ]
        assigner_cut = SpeakerAssigner.from_track(track_cut, bad_split_tokens, min_margin=0.05)
        res_cues, res_cuts = assigner_cut.split_cues(
            [ASRDataSeg("高校3年生", 0, 900)],
            lambda t, s, e: ASRDataSeg(t, s, e),
        )
        self.assertEqual(res_cuts, 0)
        self.assertEqual([c.text for c in res_cues], ["高校3年生"])

        # 4. Bunsetsu & tail merge protections: no split after opening bracket, no split inside 面白すぎて, no cross-silence merge
        if bunsetsu_start_offsets("リスナーの皆さんからいただいた「もし〇〇だったら」") is not None:
            starts_b = bunsetsu_start_offsets("リスナーの皆さんからいただいた「もし〇〇だったら」")
            self.assertNotIn(len("リスナーの皆さんからいただいた「"), starts_b)
            starts_omo = bunsetsu_start_offsets("面白すぎて")
            self.assertNotIn(2, starts_omo)
            self.assertNotIn(len("高校3年"), speaker_cut_offsets("高校3年生") or set())
            self.assertNotIn(len("18"), speaker_cut_offsets("18歳も聞いたでしょ？") or set())
            self.assertNotIn(len("歩い"), speaker_cut_offsets("歩いていきましょう") or set())

        splitter = SubtitleSplitter(1, "", "", "", bunsetsu_boundaries=True)
        try:
            merged = splitter._merge_tail_fragments([
                ASRDataSeg("聞こえる？これ。", 1000, 2000),
                ASRDataSeg("と", 5600, 5800),
            ])
            self.assertEqual(len(merged), 2)
        finally:
            splitter.stop()

        # 5. bridge_guards must extract protected short response even when preceded/followed by punctuation
        from modules.official.common.align_validation import _new_asr_data_seg, _normalize_content
        from modules.official.stage_split import bridge_guards

        src_punc = [
            ASRDataSeg("。え、", 340135, 341537),
            ASRDataSeg("えって", 341731, 341894),
            ASRDataSeg("羊", 342404, 344294),
        ]
        merged_punc = [ASRDataSeg("。え、えって羊", 340135, 344294)]
        extracted = bridge_guards.extract_protected_short_responses(
            src_punc,
            merged_punc,
            normalize_content=_normalize_content,
            new_asr_data_seg=_new_asr_data_seg,
        )
        self.assertEqual([s.text for s in extracted], ["。え、", "えって羊"])
        bridge_guards.validate_split_content_preserved(src_punc, extracted, normalize_content=_normalize_content)
        bridge_guards.validate_split_short_responses_preserved(src_punc, extracted, normalize_content=_normalize_content)

    def test_ep56_program_memory_guards_splitter_and_unison(self) -> None:
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_guards import (
            extract_glossary_term_signals,
            normalize_qa_item,
        )
        from modules.official.stage_export.speaker_export import is_fixed_unison_cue
        from modules.official.stage_normalize.program_memory import (
            apply_to_manifest,
            load_program_memory,
        )
        from modules.official.stage_split.splitter import SubtitleSplitter
        from modules.official.stage_split.splitter_bunsetsu import bunsetsu_start_offsets

        memory = load_program_memory(
            ROOT / "experiments" / "references" / "togeradi-memory" / "togeradi-v2.json"
        )
        manifest = {
            "27": {
                "original_subtitle": "ガールズバンドクライスペシャルライブ 赤色の響祭",
                "translated_subtitle": "是《Girls Band Cry》特别演唱会 赤色之共催",
            },
            "657": {
                "original_subtitle": "クライスペシャルライブ赤色の響祭を来週11月3日",
                "translated_subtitle": "Cry 特别演唱会「赤色之共催」将于下周11月3日",
            },
            "678": {
                "original_subtitle": "赤色の響祭の予習のためにもぜひチェックしてください",
                "translated_subtitle": "为了预习赤色共催也请务必关注一下",
            },
            "115": {
                "original_subtitle": "もうね、そのピュアアリーナMMが間近に迫っているという",
                "translated_subtitle": "那个啊，毕竟Pia Arena MM已经近在眼前了，",
            },
            "690": {
                "original_subtitle": "トゲラジ at インターフェム jp",
                "translated_subtitle": "togeradi@interfm.jp",
            },
            "188": {
                "original_subtitle": "皆様おつとけです。",
                "translated_subtitle": "大家辛苦了刺。",
            },
            "714": {
                "original_subtitle": "そしてもう来週にはガールズバンドクライスペシャルライブ赤色の",
                "translated_subtitle": "而且到了下周《Girls Band Cry》特别演唱会赤色的",
            },
            "715": {
                "original_subtitle": "教材が終わってます",
                "translated_subtitle": "教材就已经结束了",
            },
        }
        mem_report = apply_to_manifest(manifest, memory)
        self.assertEqual(manifest["27"]["translated_subtitle"], "是《Girls Band Cry》特别演唱会 《赤色响祭》")
        self.assertEqual(manifest["657"]["translated_subtitle"], "Cry 特别演唱会《赤色响祭》将于下周11月3日")
        self.assertEqual(manifest["678"]["translated_subtitle"], "为了预习《赤色响祭》也请务必关注一下")
        self.assertEqual(manifest["115"]["original_subtitle"], "もうね、そのぴあアリーナMMが間近に迫っているという")
        self.assertEqual(manifest["690"]["original_subtitle"], "togeradi@interfm.jp")
        self.assertEqual(manifest["188"]["original_subtitle"], "皆様おつトゲです。")
        self.assertEqual(manifest["715"]["original_subtitle"], "響祭が終わってます")
        self.assertEqual(mem_report["flagged_cue_count"], 0)

        glossary = extract_glossary_term_signals([{"source": "おつトゲです"}, {"source": "トベナイゾウ"}])
        positives = [
            (
                "484",
                {"original_subtitle": "アPadとかは。", "translated_subtitle": "iPad之类的呢。"},
                None,
                None,
                {"id": "484", "original": "アPadとかは。", "translation": "iPad之类的呢。", "suggested_original": "iPadとかは。", "asr_suspect": True, "confidence": 0.98},
                "iPadとかは。",
            ),
            (
                "115",
                {"original_subtitle": "もうね、そのピュアアリーナMMが間近に迫っているという", "translated_subtitle": "那个啊"},
                None,
                None,
                {"id": "115", "original": "もうね、そのピュアアリーナMMが間近に迫っているという", "translation": "那个啊", "suggested_original": "もうね、そのぴあアリーナMMが間近に迫っているという", "asr_suspect": True, "confidence": 0.98},
                "もうね、そのぴあアリーナMMが間近に迫っているという",
            ),
            (
                "214",
                {"original_subtitle": "まんじゅう1でした、まんじゅう1でした。", "translated_subtitle": "全票一致，全票一致。"},
                None,
                None,
                {"id": "214", "original": "まんじゅう1でした、まんじゅう1でした。", "translation": "全票一致，全票一致。", "suggested_original": "満場一致でした、満場一致でした。", "asr_suspect": True, "confidence": 0.95},
                "満場一致でした、満場一致でした。",
            ),
            (
                "188",
                {"original_subtitle": "皆様おつとけです。", "translated_subtitle": "大家辛苦了刺。"},
                {"original_subtitle": "ラジオネーム飛べないゾさん。"},
                {"original_subtitle": "おつトゲです。"},
                {"id": "188", "original": "皆様おつとけです。", "translation": "大家辛苦了刺。", "suggested_original": "皆様おつトゲです。", "asr_suspect": True, "confidence": 0.98},
                "皆様おつトゲです。",
            ),
            (
                "235",
                {"original_subtitle": "しり様は。", "translated_subtitle": "朱李大人呢？"},
                {"original_subtitle": "うん。"},
                {"original_subtitle": "しゅり様は"},
                {"id": "235", "original": "しり様は。", "translation": "朱李大人呢？", "suggested_original": "しゅり様は。", "asr_suspect": True, "confidence": 0.98},
                "しゅり様は。",
            ),
            (
                "348",
                {"original_subtitle": "けれどもトゲナエゾウさん、", "translated_subtitle": "不过Togenaezou，"},
                None,
                None,
                {"id": "348", "original": "けれどもトゲナエゾウさん、", "translation": "不过Togenaezou，", "suggested_original": "けれどもトベナイゾウさん、", "suggested_translation": "不过Tobenaizou，", "asr_suspect": True, "confidence": 0.90},
                "けれどもトベナイゾウさん、",
            ),
            (
                "486",
                {"original_subtitle": "タブレットっタレどッてどうなんですかね。", "translated_subtitle": "平板电脑怎么样呢。"},
                None,
                None,
                {"id": "486", "original": "タブレットっタレどッてどうなんですかね。", "translation": "平板电脑怎么样呢。", "suggested_original": "タブレットってどうなんですかね。", "asr_suspect": True, "confidence": 0.95},
                "タブレットってどうなんですかね。",
            ),
        ]
        for sid, cur_item, prev_item, next_item, raw_sug, expected_orig in positives:
            res = evaluate_stage2_suggestion(
                subtitle_id=sid,
                normalized=normalize_qa_item(raw_sug),
                current_item=cur_item,
                previous_item=prev_item,
                next_item=next_item,
                apply_confidence_threshold=0.75,
                glossary_terms=glossary,
            )
            self.assertIsNone(res.rejection, f"Unexpected rejection for {sid}: {res.rejection}")
            self.assertEqual(res.updates.get("original_subtitle"), expected_orig)

        negatives = [
            (
                "neg1",
                {"original_subtitle": "ミニオンで頑張ろう。", "translated_subtitle": "一起加油吧。"},
                None,
                None,
                {"id": "neg1", "original": "ミニオンで頑張ろう。", "translation": "一起加油吧。", "suggested_original": "みんなで頑張ろう。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "neg2",
                {"original_subtitle": "赤色の共催でした。", "translated_subtitle": "是赤色响祭。"},
                None,
                None,
                {"id": "neg2", "original": "赤色の共催でした。", "translation": "是赤色响祭。", "suggested_original": "赤色の咆哮でした。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "neg3",
                {"original_subtitle": "10月20日に開催します。", "translated_subtitle": "将于10月20日举办。"},
                None,
                None,
                {"id": "neg3", "original": "10月20日に開催します。", "translation": "将于10月20日举办。", "suggested_original": "10月27日に開催します。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "363",
                {"original_subtitle": "俺だ俺だ俺だ。キルキルキル。", "translated_subtitle": "是我，是我，是我。朱李朱李朱李。"},
                None,
                None,
                {"id": "363", "original": "俺だ俺だ俺だ。キルキルキル。", "translation": "是我，是我，是我。朱李朱李朱李。", "suggested_original": "朱李だ。", "suggested_translation": "是朱李。", "asr_suspect": True, "confidence": 0.90},
            ),
            (
                "neg5",
                {"original_subtitle": "川崎から世界へ。", "translated_subtitle": "从川崎走向世界。"},
                None,
                {"original_subtitle": "トゲラジ。"},
                {"id": "neg5", "original": "川崎から世界へ。", "translation": "从川崎走向世界。", "suggested_original": "川崎から世界へトゲラジ。", "asr_suspect": True, "confidence": 0.98},
            ),
        ]
        for sid, cur_item, prev_item, next_item, raw_sug in negatives:
            res = evaluate_stage2_suggestion(
                subtitle_id=sid,
                normalized=normalize_qa_item(raw_sug),
                current_item=cur_item,
                previous_item=prev_item,
                next_item=next_item,
                apply_confidence_threshold=0.75,
                glossary_terms=glossary,
            )
            self.assertIsNotNone(res.rejection, f"Expected rejection for {sid}")

        domain_text = "トゲラジ at インターフェム.jp，SNSでの感想はお願いします"
        domain_starts = bunsetsu_start_offsets(domain_text)
        if domain_starts is not None:
            self.assertNotIn(domain_text.index("jp"), domain_starts)

        splitter = SubtitleSplitter(1, "", "", "", bunsetsu_boundaries=True)
        try:
            tokens = [
                ASRDataSeg("トゲラジ", 1000, 1400),
                ASRDataSeg(" ", 1400, 1400),
                ASRDataSeg("at", 1400, 1600),
                ASRDataSeg(" ", 1600, 1600),
                ASRDataSeg("インターフェム.", 1600, 2250),
                ASRDataSeg("jp，", 2250, 2550),
                ASRDataSeg("SNS", 2550, 2900),
                ASRDataSeg("で", 2900, 3000),
                ASRDataSeg("の", 3000, 3100),
                ASRDataSeg("感想", 3100, 3400),
                ASRDataSeg("は", 3400, 3500),
                ASRDataSeg("よろしく", 3500, 3900),
                ASRDataSeg("お", 3900, 4000),
                ASRDataSeg("願", 4000, 4150),
                ASRDataSeg("い", 4150, 4250),
                ASRDataSeg("し", 4250, 4350),
                ASRDataSeg("ます", 4350, 4600),
            ]
            split_res = splitter.split_subtitle(ASRData(tokens)).segments
            self.assertTrue(any("インターフェム.jp" in s.text for s in split_res), [s.text for s in split_res])

            jingle_merged = splitter._merge_split_compound_jingles([
                ASRDataSeg("声", 179620, 180120),
                ASRDataSeg("ログ。", 181960, 182460),
                ASRDataSeg("インター", 703280, 704090),
                ASRDataSeg("FM。", 705640, 706580),
                ASRDataSeg("声", 800000, 800500),
                ASRDataSeg("ログ。", 804000, 804500),
            ])
            self.assertEqual([s.text for s in jingle_merged], ["声ログ。", "インターFM。", "声", "ログ。"])
            from modules.official.stage_split.split_runner import postprocess_split_segments

            runner_jingle = postprocess_split_segments(
                splitter,
                [ASRDataSeg("声", 179620, 180120), ASRDataSeg("ログ。", 181960, 182460)],
            )
            self.assertEqual([s.text for s in runner_jingle], ["声ログ。"])
        finally:
            splitter.stop()

        self.assertTrue(is_fixed_unison_cue([ASRDataSeg("せーの おつトゲー！", 1553770, 1556730)], 0))

    def test_ep57_program_memory_guards_and_splitter(self) -> None:
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_guards import (
            extract_glossary_term_signals,
            normalize_qa_item,
        )
        from modules.official.stage_normalize.program_memory import (
            apply_to_manifest,
            load_program_memory,
        )
        from modules.official.stage_split.splitter import SubtitleSplitter
        from modules.official.stage_split.splitter_bunsetsu import (
            bunsetsu_start_offsets,
            speaker_cut_offsets,
        )

        memory = load_program_memory(
            ROOT / "experiments" / "references" / "togeradi-memory" / "togeradi-v2.json"
        )
        manifest = {
            "102": {
                "original_subtitle": "トゲナシトゲアリライブイン",
                "translated_subtitle": "《无刺有刺 LIVE in",
            },
            "103": {
                "original_subtitle": "日本武道館 衝撃の叫びのブルーレイ＆DVDに封入されていますので",
                "translated_subtitle": "日本武道馆 奏檄的呐喊》的蓝光与DVD中",
            },
            "104": {
                "original_subtitle": "奏檄の叫びのライブ",
                "translated_subtitle": "奏檄的呐喊演唱会",
            },
            "615": {
                "original_subtitle": "togeradi@interfm.jp",
                "translated_subtitle": "togeradi@interfm.jp",
            },
            "616": {
                "original_subtitle": "TOGERADI",
                "translated_subtitle": "TOGERADI",
            },
            "699": {
                "original_subtitle": "先週今週で紹介できなかった恋ログを",
                "translated_subtitle": "上周和这周没能介绍的「声log」",
            },
            "213": {
                "original_subtitle": "本番トゲです",
                "translated_subtitle": "晚上好刺",
            },
            "609": {
                "original_subtitle": "せーの、オストゲ！",
                "translated_subtitle": "预备，辛苦了刺！",
            },
            "953": {
                "original_subtitle": "世界へは毎週火曜日の2時30分から放送中です",
                "translated_subtitle": "走向世界 每周二2点30分正在播出",
            },
        }
        apply_to_manifest(manifest, memory)
        self.assertEqual(manifest["616"]["original_subtitle"], "TOGERADI")
        self.assertEqual(manifest["103"]["original_subtitle"], "日本武道館 奏檄の叫びのブルーレイ＆DVDに封入されていますので")
        self.assertEqual(manifest["103"]["translated_subtitle"], "日本武道馆 奏檄之叫》的蓝光与DVD中")
        self.assertEqual(manifest["104"]["translated_subtitle"], "《奏檄之叫》演唱会")
        self.assertEqual(manifest["699"]["original_subtitle"], "先週今週で紹介できなかった声ログを")
        self.assertEqual(manifest["213"]["original_subtitle"], "こんばんトゲです")
        self.assertEqual(manifest["609"]["original_subtitle"], "せーの、おつトゲ！")
        self.assertEqual(manifest["953"]["original_subtitle"], "世界へは毎週火曜日の23時30分から放送中です")
        self.assertEqual(manifest["953"]["translated_subtitle"], "走向世界 每周二23点30分正在播出")

        for phrase in ("ということで、ありがとうございます。", "おめでとうございます。"):
            starts = bunsetsu_start_offsets(phrase)
            spk_cuts = speaker_cut_offsets(phrase)
            if starts is not None and spk_cuts is not None:
                cut_idx = phrase.index("ござい")
                self.assertNotIn(cut_idx, starts)
                self.assertNotIn(cut_idx, spk_cuts)

        splitter = SubtitleSplitter(1, "", "", "", bunsetsu_boundaries=True)
        try:
            merged_email = splitter._merge_split_compound_jingles([
                ASRDataSeg("TOGERADI", 1234650, 1235510),
                ASRDataSeg("アットインターFMドットJP", 1236620, 1238520),
            ])
            self.assertEqual([s.text for s in merged_email], ["TOGERADIアットインターFMドットJP"])
        finally:
            splitter.stop()

        glossary = extract_glossary_term_signals([])
        positives = [
            (
                "696",
                {"original_subtitle": "削りましたね。", "translated_subtitle": "稍微削减了一下呢。"},
                {"id": "696", "original": "削りましたね。", "translation": "稍微削减了一下呢。", "suggested_original": "引きずりましたね。", "suggested_translation": "稍微拖延了一下呢。", "asr_suspect": True, "confidence": 0.95},
                "引きずりましたね。",
            ),
            (
                "798",
                {"original_subtitle": "いあシり見てかちゃんシり見てで見るので。", "translated_subtitle": "不，发在“朱李看”或者“小朱李看”我都会看的。"},
                {"id": "798", "original": "いあシり見てかちゃんシり見てで見るので。", "translation": "不，发在“朱李看”或者“小朱李看”我都会看的。", "suggested_original": "はい、しゅり見てかちゃんしゅり見てで見るので。", "suggested_translation": "嗯，发在“朱李看”或者“小朱李看”我都会看的。", "asr_suspect": True, "confidence": 0.95},
                "はい、しゅり見てかちゃんしゅり見てで見るので。",
            ),
            (
                "557",
                {"original_subtitle": "デュオリンゴ。デュオリンゴやろう、3年後ね。", "translated_subtitle": "多邻国。来用多邻国吧，3年后呢。"},
                {"id": "557", "original": "デュオリンゴ。デュオリンゴやろう、3年後ね。", "translation": "多邻国。来用多邻国吧，3年后呢。", "suggested_original": "デュオリンゴやろう、3年後ね。", "suggested_translation": "来用多邻国吧，3年后呢。", "asr_suspect": True, "confidence": 0.92},
                "デュオリンゴやろう、3年後ね。",
            ),
        ]
        for sid, cur_item, raw_sug, expected_orig in positives:
            res = evaluate_stage2_suggestion(
                subtitle_id=sid,
                normalized=normalize_qa_item(raw_sug),
                current_item=cur_item,
                apply_confidence_threshold=0.75,
                glossary_terms=glossary,
            )
            self.assertIsNone(res.rejection, f"Unexpected rejection for {sid}: {res.rejection}")
            self.assertEqual(res.updates.get("original_subtitle"), expected_orig)

        negatives = [
            (
                "neg1",
                {"original_subtitle": "ミニオンで頑張ろう。", "translated_subtitle": "一起加油吧。"},
                {"id": "neg1", "original": "ミニオンで頑張ろう。", "translation": "一起加油吧。", "suggested_original": "みんなで頑張ろう。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "neg2",
                {"original_subtitle": "赤色の共催でした。", "translated_subtitle": "是赤色响祭。"},
                {"id": "neg2", "original": "赤色の共催でした。", "translation": "是赤色响祭。", "suggested_original": "赤色の咆哮でした。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "neg3",
                {"original_subtitle": "10月20日に開催します。", "translated_subtitle": "将于10月20日举办。"},
                {"id": "neg3", "original": "10月20日に開催します。", "translation": "将于10月20日举办。", "suggested_original": "10月27日に開催します。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "363",
                {"original_subtitle": "俺だ俺だ俺だ。キルキルキル。", "translated_subtitle": "是我，是我，是我。朱李朱李朱李。"},
                {"id": "363", "original": "俺だ俺だ俺だ。キルキルキル。", "translation": "是我，是我，是我。朱李朱李朱李。", "suggested_original": "朱李だ。", "suggested_translation": "是朱李。", "asr_suspect": True, "confidence": 0.90},
            ),
            (
                "neg_short_dup",
                {"original_subtitle": "美味しい、美味しい。", "translated_subtitle": "好吃，好吃。"},
                {"id": "neg_short_dup", "original": "美味しい、美味しい。", "translation": "好吃，好吃。", "suggested_original": "美味しい。", "asr_suspect": True, "confidence": 0.95},
            ),
        ]
        for sid, cur_item, raw_sug in negatives:
            res = evaluate_stage2_suggestion(
                subtitle_id=sid,
                normalized=normalize_qa_item(raw_sug),
                current_item=cur_item,
                apply_confidence_threshold=0.75,
                glossary_terms=glossary,
            )
            self.assertIsNotNone(res.rejection, f"Expected rejection for {sid}")

        # Ep17 edge-nudge regression: redistributed start_time must not swallow protected short response え、
        from modules.official.common.align_validation import _new_asr_data_seg, _normalize_content
        from modules.official.stage_split import bridge_guards

        src_nudge = [
            ASRDataSeg("すごい。", 591684, 591984),
            ASRDataSeg("え、", 592070, 592198),
            ASRDataSeg("いいのかい？", 592251, 592719),
        ]
        nudged_split = [
            ASRDataSeg("すごい。", 591684, 592184),
            ASRDataSeg("え、いいのかい？", 592184, 592719),
        ]
        extracted_nudge = bridge_guards.extract_protected_short_responses(
            src_nudge,
            nudged_split,
            normalize_content=_normalize_content,
            new_asr_data_seg=_new_asr_data_seg,
        )
        self.assertEqual([s.text for s in extracted_nudge], ["すごい。", "え、", "いいのかい？"])
        self.assertTrue(all(a.end_time <= b.start_time for a, b in zip(extracted_nudge, extracted_nudge[1:])))
        bridge_guards.validate_split_content_preserved(src_nudge, extracted_nudge, normalize_content=_normalize_content)
        bridge_guards.validate_split_short_responses_preserved(src_nudge, extracted_nudge, normalize_content=_normalize_content)

    def test_speaker_v2_multiprototype_and_ep17_deterministic_fixes(self) -> None:
        import numpy as np

        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.common.speaker_assign import (
            _voiceprint_digest as assign_digest,
            load_enrollment as load_assign_enrollment,
        )
        from modules.official.common.text_utils import clean_asr_correction_text
        from modules.official.service_jobs.jobconfig import validate_enrollment
        from modules.official.stage_export.speaker_export import (
            _voiceprint_digest as export_digest,
            is_fixed_unison_cue,
            load_enrollment as load_export_enrollment,
        )
        from modules.official.stage_normalize.program_memory import (
            apply_to_manifest,
            load_program_memory,
        )
        from modules.official.stage_speaker import voiceprint

        # 1. Backward compatibility & multi-prototype scoring in common + stage_export + stage_speaker.
        legacy_raw = json.loads(
            (ROOT / "experiments" / "references" / "speaker" / "enrollment-cpu-hop0.4.json").read_text(encoding="utf-8-sig")
        )
        for v2_name in ("enrollment-togeradi-v2.json", "enrollment-cpu-hop0.4-v2.json"):
            v2_path = ROOT / "experiments" / "references" / "speaker" / v2_name
            v2_raw = json.loads(v2_path.read_text(encoding="utf-8-sig"))
            info = validate_enrollment(v2_raw, legacy_raw)
            self.assertEqual(info["members"], ["夕莉", "朱李", "理名"])

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            tmp_dir = Path(tmp)
            single_path = tmp_dir / "single.json"
            single_payload = {
                "model": "redimnet_m",
                "weights": "M-vb2+vox2+cnc-ft_mix.pt",
                "win": 0.75,
                "hop": 0.4,
                "members": {"理名": [1.0, 0.0], "夕莉": [0.0, 1.0]},
            }
            _write_json(single_path, single_payload)
            single_a = load_assign_enrollment(single_path)
            single_e = load_export_enrollment(single_path)
            self.assertIsNone(single_a.prototypes)
            self.assertIsNone(single_e.prototypes)
            self.assertEqual(assign_digest(single_payload), export_digest(single_payload))

            proto_path = tmp_dir / "proto.json"
            proto_payload = {
                **single_payload,
                "hop": 0.2,
                "prototypes": {
                    "理名": [[1.0, 0.0], [0.8, 0.6]],
                    "夕莉": [[0.0, 1.0], [-0.6, 0.8]],
                },
                "prototype_agg": "blend80",
            }
            _write_json(proto_path, proto_payload)
            proto_a = load_assign_enrollment(proto_path)
            proto_e = load_export_enrollment(proto_path)
            self.assertIsNotNone(proto_a.prototypes)
            self.assertEqual(proto_a.digest, proto_e.digest)
            self.assertNotEqual(proto_a.digest, single_a.digest)
            sub_a = proto_a.subset(["理名"])
            self.assertIsNotNone(sub_a.prototypes)
            self.assertEqual(sub_a.prototype_agg, "blend80")

            emb = np.array([[0.8, 0.6], [0.0, 1.0]], dtype=np.float32)
            scored = voiceprint.score_windows(emb, proto_a)
            # Window 0: centroid(理名)=0.8, max_proto(理名)=1.0 => 0.8*0.8 + 0.2*1.0 = 0.84
            self.assertAlmostEqual(float(scored[0, 0]), 0.84, places=5)
            self.assertGreater(float(scored[1, 1]), float(scored[1, 0]))

            # local_regions uses max(win, hop*4) so fine hop doesn't shrink tail
            ws = np.zeros((160, 2), dtype=np.float32)
            ws[:, 0] = 0.9
            ws[20:120, 0] = 0.0
            ws[20:120, 1] = 0.9
            regions = voiceprint.local_regions(ws, ["理名", "夕莉"], ["理名"], hop=0.2, win=0.75)
            self.assertIn("夕莉", regions)
            self.assertGreaterEqual(regions["夕莉"][0][1], 119 * 0.2 + 0.75 + voiceprint.LOCAL_PAD - 0.05)

        # 2. EP17 deterministic text, glossary, program memory, and unison fixes.
        self.assertEqual(
            clean_asr_correction_text("InterFMトゲなしトゲありのトゲラジ"),
            "InterFMトゲナシトゲアリのトゲラジ",
        )
        self.assertEqual(
            clean_asr_correction_text("トゲラシ togeraji @ interfm . j p"),
            "トゲラジ togeraji@interfm.jp",
        )
        self.assertEqual(
            clean_asr_correction_text("interfm jp"),
            "interfm.jp",
        )

        memory = load_program_memory(ROOT / "experiments" / "references" / "togeradi-memory" / "togeradi-v2.json")
        manifest = {
            "1": {"original_subtitle": "とゆりでした。おつとげ。", "translated_subtitle": "和夕莉。辛苦了刺。"},
            "2": {"original_subtitle": "せーの、おつトゲー！", "translated_subtitle": "预备，辛苦了刺！"},
        }
        apply_to_manifest(manifest, memory)
        self.assertEqual(manifest["1"]["original_subtitle"], "とゆりでした。おつトゲ。")
        self.assertEqual(manifest["2"]["original_subtitle"], "せーの、おつトゲー！")

        self.assertTrue(is_fixed_unison_cue([ASRDataSeg("おつトゲ。", 668000, 669200)], 0))
        self.assertTrue(is_fixed_unison_cue([ASRDataSeg("おつとげ。", 668000, 669200)], 0))
        self.assertTrue(is_fixed_unison_cue([ASRDataSeg("おつとげー。", 668000, 669200)], 0))

    def test_audio_review_options_2_and_3_funnel_batching_and_neighbor_fixes(self) -> None:
        from types import SimpleNamespace

        from modules.official.stage_audio_review.mimo_audio import build_nearby_audio_batches
        from modules.official.stage_audio_review.mimo_candidates import build_manifest_suspect_report
        from modules.official.stage_audio_review.mimo_proofread import MiMoConfig, process_stage2_nearby_audio_batch_task

        # Option 3: filter rule-only alignment_repaired/content_conservation, rescue LLM-reasoned semantic/substantive suspects,
        # and still drop short <=2-char pure fragment fillers.
        manifest = {
            "1": {
                "original_subtitle": "待ってるんだよー。",
                "translated_subtitle": "一直在等啊。",
                "asr_suspect": False,
                "needs_audio_review": True,
                "suspect_types": ["alignment_repaired"],
                "suspect_reason": "对齐局部塌缩已修补，可能有未说出的文本",
                "suspect_confidence": 0.90,
            },
            "2": {
                "original_subtitle": "そうですか。",
                "translated_subtitle": "这样啊。",
                "asr_suspect": False,
                "needs_audio_review": True,
                "suspect_types": ["content_conservation"],
                "suspect_reason": "translation may have dropped source content",
                "suspect_confidence": 0.75,
            },
            "3": {
                "original_subtitle": "バカだ！",
                "translated_subtitle": "笨蛋！",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["short_response", "semantic"],
                "suspect_reason": "接在妄想问题后语义突兀，可能是爆発だ的ASR误识",
                "suspect_confidence": 0.65,
            },
            "4": {
                "original_subtitle": "各帯によって",
                "translated_subtitle": "根据各带",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["semantic"],
                "suspect_reason": "各带疑为価格帯误识",
                "suspect_confidence": 0.70,
            },
            "5": {
                "original_subtitle": "え、",
                "translated_subtitle": "哎？",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["fragment"],
                "suspect_reason": "短促语气词",
                "suspect_confidence": 0.72,
            },
        }
        report = build_manifest_suspect_report(manifest, confidence_threshold=0.75, filter_rule_only_entities=True)
        self.assertEqual(report[0]["suspect_ids"], ["3", "4"])
        self.assertEqual(report[0]["filtered_low_signal_count"], 2)

        # Option 2a: cross-segment batching when sharing source_audio_path, capped by max_span_s.
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            tmp_dir = Path(tmp)
            shared_wav = tmp_dir / "audio.wav"
            _write_wav(shared_wav, seconds=45.0)
            segs = [
                {"segment_id": "seg1", "global_start_time": 0.0, "global_end_time": 12.0, "audio_path": str(shared_wav), "source_audio_path": str(shared_wav)},
                {"segment_id": "seg2", "global_start_time": 12.0, "global_end_time": 26.0, "audio_path": str(shared_wav), "source_audio_path": str(shared_wav)},
                {"segment_id": "seg3", "global_start_time": 26.0, "global_end_time": 44.0, "audio_path": str(shared_wav), "source_audio_path": str(shared_wav)},
            ]
            tr = {
                "1": {"start_time": 1000, "end_time": 3000, "original_subtitle": "一", "translated_subtitle": "一"},
                "2": {"start_time": 13000, "end_time": 15000, "original_subtitle": "二", "translated_subtitle": "二"},
                "3": {"start_time": 39000, "end_time": 41000, "original_subtitle": "三", "translated_subtitle": "三"},
            }
            batches = build_nearby_audio_batches(
                subtitle_ids=["1", "2", "3"],
                segments=segs,
                translated=tr,
                context_subtitles=0,
                batch_size=5,
                max_gap_s=12.0,
                max_span_s=32.0,
            )
            self.assertEqual(batches, [["1", "2"], ["3"]])

            # Option 2b: high-confidence neighbor ASR fix accepted; low-conf and translation-only neighbor edits rejected.
            tr_stage2 = {
                "1": {"start_time": 1000, "end_time": 3000, "original_subtitle": "バカだ！", "translated_subtitle": "笨蛋！", "asr_suspect": True},
                "2": {"start_time": 3200, "end_time": 6000, "original_subtitle": "分けやすいか。", "translated_subtitle": "是不是好分啊。", "asr_suspect": False},
                "3": {"start_time": 6200, "end_time": 8500, "original_subtitle": "美味しいね。", "translated_subtitle": "真好吃呢。", "asr_suspect": False},
                "4": {"start_time": 8600, "end_time": 10500, "original_subtitle": "大丈夫です。", "translated_subtitle": "没问题。", "asr_suspect": False},
            }
            fake_response = json.dumps([
                {
                    "id": "1",
                    "error_type": "asr_suspect",
                    "original": "バカだ！",
                    "translation": "笨蛋！",
                    "suggested_original": "爆発だ！",
                    "suggested_translation": "爆炸吧！",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "reason": "audio says bakuhatsu da",
                    "confidence": 0.96,
                },
                {
                    "id": "2",
                    "error_type": "asr_suspect",
                    "original": "分けやすいか。",
                    "translation": "是不是好分啊。",
                    "suggested_original": "開けやすいか。",
                    "suggested_translation": "是不是好开啊。",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "reason": "audio says akeyasui ka",
                    "confidence": 0.97,
                },
                {
                    "id": "3",
                    "error_type": "translation_error",
                    "original": "美味しいね。",
                    "translation": "真好吃呢。",
                    "suggested_original": "",
                    "suggested_translation": "好好吃啊。",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "reason": "style only",
                    "confidence": 0.98,
                },
                {
                    "id": "4",
                    "error_type": "asr_suspect",
                    "original": "大丈夫です。",
                    "translation": "没问题。",
                    "suggested_original": "大丈夫だよ。",
                    "suggested_translation": "没问题啦。",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "reason": "low conf",
                    "confidence": 0.88,
                },
            ], ensure_ascii=False)

            class _FakeClient:
                class _Completions:
                    @staticmethod
                    def create(**_kwargs):
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content=fake_response))],
                            usage=None,
                        )
                chat = SimpleNamespace(completions=_Completions())

            cfg = MiMoConfig("", "k", "gemini-4-hydrogen-xhigh", 30.0, 2048, 0.0, False, None, False)
            res = process_stage2_nearby_audio_batch_task(
                target_ids=["1"],
                client=_FakeClient(),
                config=cfg,
                segments=segs[:1],
                translated=tr_stage2,
                glossary=[],
                clips_dir=tmp_dir / "clips",
                context_subtitles=3,
                padding_s=0.5,
                max_glossary_entries=20,
                max_retries=1,
                base_delay=0.1,
                max_delay=0.2,
                keep_raw=False,
                apply_confidence_threshold=0.9,
                allow_neighbor_asr_fixes=True,
                neighbor_apply_threshold=0.95,
            )
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0].updates["1"]["original_subtitle"], "爆発だ！")
            self.assertEqual(res[0].updates["2"]["original_subtitle"], "開けやすいか。")
            self.assertNotIn("3", res[0].updates)
            self.assertNotIn("4", res[0].updates)
            self.assertEqual(res[0].report_item.get("neighbor_applied_ids"), ["2"])


class DualAsrPhoneticDiffTests(unittest.TestCase):
    def test_homophone_and_boundary_suppression_vs_real_mismatch(self):
        from modules.official.stage_audio_review.dual_asr_diff import (
            DUAL_ASR_SUSPECT_TYPE,
            annotate_translated_with_dual_asr,
            is_phonetic_mismatch,
        )
        from modules.official.stage_audio_review.mimo_candidates import build_manifest_suspect_report
        from modules.official.provider_audio_llm.mimo_requests import _prompt_nearby_entries

        # Pure kanji/kana or InterFM equivalence must NOT flag
        flagged_eq, _ = is_phonetic_mismatch("InterFM、分かるかな。", "インターFMわかるかな", "インターFMわかるかな")
        self.assertFalse(flagged_eq)

        # Boundary shift covered in padded window must NOT flag
        flagged_shift, _ = is_phonetic_mismatch("本当に大丈夫だよ", "本当に", "本当に大丈夫だよありがとう")
        self.assertFalse(flagged_shift)

        # Real misrecognition ("お座りなのかな" vs "お座りの方が", "猫だよ" vs "デコだよ") MUST flag
        flagged_real, info = is_phonetic_mismatch("お座りなのかな", "お座りの方が", "お座りの方が")
        self.assertTrue(flagged_real, info)

        translated = {
            "1": {
                "start_time": 1000,
                "end_time": 3000,
                "original_subtitle": "お座りなのかな。",
                "translated_subtitle": "是坐着吗。",
            },
            "2": {
                "start_time": 3500,
                "end_time": 5500,
                "original_subtitle": "分かるよね。",
                "translated_subtitle": "能明白吧。",
            },
        }
        secondary_payload = {
            "schema": "dual-asr-secondary-v1",
            "words": [
                {"start_ms": 1100, "end_ms": 1800, "text": "お座りの方が", "punctuation": "。"},
                {"start_ms": 3600, "end_ms": 4800, "text": "わかるよね", "punctuation": "。"},
            ],
        }
        stats = annotate_translated_with_dual_asr(translated, secondary_payload)
        self.assertEqual(stats["mismatch_ids"], ["1"])
        self.assertIn(DUAL_ASR_SUSPECT_TYPE, translated["1"]["suspect_types"])
        self.assertEqual(translated["1"]["asr_alt_text"], "お座りの方が。")
        self.assertNotIn(DUAL_ASR_SUSPECT_TYPE, translated["2"].get("suspect_types", []))

        # Ensure funnel purification NEVER drops asr_dual_mismatch
        report = build_manifest_suspect_report(
            translated,
            confidence_threshold=0.75,
            filter_rule_only_entities=True,
        )
        self.assertEqual(report[0]["suspect_ids"], ["1"])

        # Ensure asr_alt_text is forwarded to Stage-2 audio prompt for target IDs
        compact = _prompt_nearby_entries(translated, {"1": translated["1"]})
        self.assertEqual(compact["1"]["asr_alt_text"], "お座りの方が。")
        self.assertNotIn("asr_alt_text", compact["2"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
