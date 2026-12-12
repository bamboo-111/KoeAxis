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

        # 1. Funnel filtering: drops rule-only entity/name/context noise, preserves LLM-reported & alignment_repaired.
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
        self.assertEqual(tight_report[0]["suspect_ids"], ["2", "3"])
        self.assertEqual(tight_report[0]["filtered_low_signal_count"], 2)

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
                    "stage1_suspect_count": 2,
                    "audio_review_candidate_count": 2,
                    "filtered_low_signal_count": tight_report[0]["filtered_low_signal_count"],
                    "stage2_completed": 2,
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
