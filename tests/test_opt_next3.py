"""Offline regression tests for Gemini native upgrades, real resume, and WebUI review/enrollment."""
from __future__ import annotations

import http.client
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ISO_SITE = ROOT / "module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages"
for _p in (str(ISO_SITE), str(ROOT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)


def _write_pcm_wav(path: Path, seconds: float = 2.0, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"\x01\x00" * int(rate * seconds)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)


class GeminiNativeUpgradeTests(unittest.TestCase):
    def setUp(self):
        from modules.official.provider_text_llm import llm_client

        with llm_client._SCHEMA_UNSUPPORTED_LOCK:
            llm_client._SCHEMA_UNSUPPORTED_ENDPOINTS.clear()

    def tearDown(self):
        from modules.official.provider_text_llm import llm_client

        with llm_client._SCHEMA_UNSUPPORTED_LOCK:
            llm_client._SCHEMA_UNSUPPORTED_ENDPOINTS.clear()

    def test_response_schema_and_400_fallback_memory(self):
        from modules.official.provider_text_llm import gemini_native, llm_client
        from modules.official.provider_text_llm.exceptions import LLMConnectionError
        from modules.official.stage_translate.translator import SubtitleTranslator

        tr_v1 = SubtitleTranslator(1, 5, "gemini-4-hydrogen-xhigh", "https://ep.invalid/v1beta", "k", "简体中文", prompt_version="v1")
        tr_v2 = SubtitleTranslator(1, 5, "gemini-4-hydrogen-xhigh", "https://ep.invalid/v1beta", "k", "简体中文", prompt_version="v2")
        try:
            s1 = tr_v1._build_chunk_response_schema({"1": "a", "2": "b"})
            self.assertEqual(s1["required"], ["1", "2"])
            self.assertEqual(s1["properties"]["1"]["type"], "STRING")

            s2 = tr_v2._build_chunk_response_schema({"1": "a"})
            self.assertEqual(s2["properties"]["1"]["required"], ["translation", "confidence"])
        finally:
            tr_v1.stop()
            tr_v2.stop()

        seen_payloads = []

        def fake_gen(*, base_url="", api_key="", model="", payload=None, timeout=120.0, **kwargs):
            seen_payloads.append(payload)
            if "responseSchema" in (payload.get("generationConfig") or {}):
                raise LLMConnectionError(detail="HTTP 400: Invalid JSON payload: unknown name responseSchema")
            return gemini_native._to_chat_completion(
                {"candidates": [{"content": {"parts": [{"text": '{"1": "甲"}'}]}, "finishReason": "STOP"}]},
                model,
            )

        with patch.object(llm_client, "gemini_generate_content", fake_gen):
            r1 = llm_client.call_llm(
                [{"role": "user", "content": "hi"}],
                model="gemini-4-hydrogen-xhigh",
                temperature=0.0,
                base_url="https://ep.invalid/v1beta",
                api_key="k",
                require_json=True,
                response_schema=s1,
            )
            self.assertEqual(r1.choices[0].message.content, '{"1": "甲"}')
            self.assertEqual(len(seen_payloads), 2)
            self.assertIn("responseSchema", seen_payloads[0]["generationConfig"])
            self.assertNotIn("responseSchema", seen_payloads[1]["generationConfig"])

            # Next call to the same endpoint remembers and skips responseSchema immediately.
            r2 = llm_client.call_llm(
                [{"role": "user", "content": "hi2"}],
                model="gemini-4-hydrogen-xhigh",
                temperature=0.0,
                base_url="https://ep.invalid/v1beta",
                api_key="k",
                require_json=True,
                response_schema=s1,
            )
            self.assertEqual(r2.choices[0].message.content, '{"1": "甲"}')
            self.assertEqual(len(seen_payloads), 3)
            self.assertNotIn("responseSchema", seen_payloads[2]["generationConfig"])

    def test_audio_system_prefix_hoisting_and_slot_pool(self):
        from modules.official.provider_audio_llm import telemetry as audio_tel
        from modules.official.provider_text_llm import gemini_native, telemetry as text_tel

        class FakeApi:
            declaration = {
                "environment": [
                    "GEMINI_API_KEY", "GEMINI_BASE_URL", "GEMINI_CONCURRENCY",
                    "GEMINI_API_KEY_1", "GEMINI_BASE_URL_1", "GEMINI_CONCURRENCY_1",
                    "GEMINI_MODEL",
                ]
            }
            def environment(self, name, default=""):
                vals = {
                    "GEMINI_API_KEY": "k0",
                    "GEMINI_BASE_URL": "https://s0.invalid/v1beta",
                    "GEMINI_CONCURRENCY": "2",
                    "GEMINI_API_KEY_1": "k1",
                    "GEMINI_BASE_URL_1": "https://s1.invalid/v1beta",
                    "GEMINI_CONCURRENCY_1": "3",
                    "GEMINI_MODEL": "gemini-4-hydrogen-xhigh",
                }
                return vals.get(name, default)

        slots, _ = text_tel.read_gemini_slots(FakeApi())
        self.assertEqual([s["concurrency"] for s in slots], [2, 3])
        self.assertEqual(text_tel.resolve_llm_workers(FakeApi(), slots), 5)
        pool = text_tel.GeminiSlotPool(slots)
        picked = [pool.acquire_slot()[0] for _ in range(5)]
        self.assertEqual(picked.count("https://s0.invalid/v1beta"), 2)
        self.assertEqual(picked.count("https://s1.invalid/v1beta"), 3)

        captured = []

        def fake_gen(*, base_url="", api_key="", model="", payload=None, timeout=300.0, **kwargs):
            captured.append(payload)
            return gemini_native._to_chat_completion(
                {"candidates": [{"content": {"parts": [{"text": "[]"}]}, "finishReason": "STOP"}]},
                model,
            )

        client = audio_tel.GeminiNativeAudioClient(base_url="https://s0.invalid/v1beta", api_key="k0", reasoning_effort="high")
        with patch.object(gemini_native, "generate_content", fake_gen):
            client.chat.completions.create(
                model="gemini-4-hydrogen-xhigh",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "You are stage 2 of a two-stage subtitle QA pipeline.\nRule.\nGlossary JSON: []"},
                        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                    ],
                }],
            )
        self.assertEqual(len(captured), 1)
        self.assertIn("systemInstruction", captured[0])
        self.assertEqual(captured[0]["contents"][0]["parts"][0]["text"], "Glossary JSON: []")
        self.assertEqual(captured[0]["generationConfig"]["responseSchema"]["type"], "ARRAY")

    def test_translate_batch_checkpoint_resume(self):
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.provider_text_llm import gemini_native, llm_client
        from modules.official.stage_translate.translator import SubtitleTranslator

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "translate_batches_checkpoint.json"
            data = ASRData([
                ASRDataSeg("テスト1", 0, 1000),
                ASRDataSeg("テスト2", 1000, 2000),
            ])
            calls = []

            def run_pass(fail_second: bool):
                tr = SubtitleTranslator(
                    thread_num=1,
                    batch_num=1,
                    model="gemini-4-hydrogen-xhigh",
                    base_url="https://ep.invalid/v1beta",
                    api_key="k",
                    target_language="简体中文",
                    prompt_version="v1",
                    checkpoint_path=ckpt,
                )

                def fake_call(messages, **kwargs):
                    txt = messages[-1]["content"]
                    calls.append(txt)
                    if fail_second and "テスト2" in txt:
                        raise RuntimeError("transient stop")
                    if "Error:" in txt:
                        raise RuntimeError("no retry")
                    val = "测试一" if "テスト1" in txt else "测试二"
                    msg = SimpleNamespace(content=json.dumps({"1": val}, ensure_ascii=False), role="assistant")
                    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

                try:
                    with patch("modules.official.stage_translate.translator.call_llm", side_effect=fake_call):
                        tr.translate(data)
                finally:
                    resumed = tr.resumed_chunks
                    tr.stop()
                return resumed

            resumed1 = run_pass(fail_second=True)
            self.assertEqual(resumed1, 0)
            self.assertEqual(data.segments[0].translated_text, "测试一")
            self.assertTrue(ckpt.is_file())
            calls.clear()

            # Second pass only calls chunk 2; chunk 1 is resumed from disk checkpoint!
            data2 = ASRData([ASRDataSeg("テスト1", 0, 1000), ASRDataSeg("テスト2", 1000, 2000)])
            with patch("modules.official.stage_translate.translator.call_llm") as mock_call:
                def fake_call2(messages, **kwargs):
                    txt = messages[-1]["content"]
                    calls.append(txt)
                    msg = SimpleNamespace(content=json.dumps({"1": "测试二"}, ensure_ascii=False), role="assistant")
                    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)
                mock_call.side_effect = fake_call2
                tr2 = SubtitleTranslator(
                    1, 1, "gemini-4-hydrogen-xhigh", "https://ep.invalid/v1beta", "k",
                    "简体中文", prompt_version="v1", checkpoint_path=ckpt,
                )
                try:
                    tr2.translate(data2)
                    self.assertEqual(tr2.resumed_chunks, 1)
                finally:
                    tr2.stop()
            self.assertEqual(len(calls), 1)
            self.assertIn("テスト2", calls[0])
            self.assertEqual([s.translated_text for s in data2.segments], ["测试一", "测试二"])


class ResumeIntegrationTests(unittest.TestCase):
    def test_host_retry_skips_completed_stages_and_rewrites_paths(self):
        from tests.test_real_chain_host312 import HostFullPath

        case = HostFullPath("test_suspect_audio_failure_stops")
        case.setUp()
        try:
            case.suspect = True
            case.fail_mimo = True
            first = case.invoke()
            self.assertEqual(first["outcome"], "raised")
            self.assertEqual(case.model_calls, ["asr", "align", "speaker"])
            calls_after_first = case.binder.calls

            case.fail_mimo = False
            case.config["retry"] = True
            retried = case.invoke()
            self.assertEqual(retried["outcome"], "returned", retried)
            report = retried["returned"]["report"]
            self.assertEqual(report["attempt"], 2)
            # Zero duplicate model calls and zero duplicate LLM calls for split/translate!
            self.assertEqual(case.model_calls, ["asr", "align", "speaker"])
            self.assertEqual(case.binder.calls, calls_after_first)
            resumed_flags = {s["stage"]: s["report"].get("resumed", False) for s in report["stages"]}
            for st in ("stage.prepare", "stage.transcribe", "stage.correct", "stage.align", "stage.speaker", "stage.split", "stage.translate"):
                self.assertTrue(resumed_flags[st], st)
            self.assertFalse(resumed_flags["stage.audio_review"])
            # Verify rewritten paths point into attempt 2's work dir
            a2_work = str((ROOT / case.output / "attempts/0002/work").resolve())
            segs = json.loads((ROOT / case.output / "attempts/0002/work/segments.json").read_text(encoding="utf-8"))
            self.assertTrue(segs[0]["source_audio_path"].startswith(a2_work))
        finally:
            case.doCleanups()

    def test_cross_process_resume_from_and_signature_guard(self):
        from tests.test_real_chain_host312 import HostFullPath
        from modules.official.workflow_job import launch
        from tools.server.run_job import run_job

        case1 = HostFullPath("test_suspect_audio_failure_stops")
        case1.setUp()
        try:
            case1.suspect = True
            case1.fail_mimo = True
            first = case1.invoke()
            self.assertEqual(first["outcome"], "raised")
            prev_dir = ROOT / case1.output
            self.assertTrue((prev_dir / "fixed-chain-state.json").is_file())

            # Validate launch.read_resume_dir & prepare sidecar video-meta.json
            self.assertEqual(launch.read_resume_dir(prev_dir), prev_dir.resolve())
            with self.assertRaises(launch.LaunchOptionError):
                launch.read_resume_dir(prev_dir, prev_dir / "child")

            # Cross-process resume with identical signature skips prior 7 stages
            case2 = HostFullPath("test_suspect_audio_success")
            case2.setUp()
            try:
                case2.config = dict(case1.config, _resume_from=str(prev_dir))
                case2.suspect = True
                res2 = case2.invoke()
                self.assertEqual(res2["outcome"], "returned", res2)
                self.assertEqual(case2.model_calls, [])
                self.assertEqual(case2.binder.calls, 0)

                # Changing content_context invalidates signature -> safe fallback full rerun!
                case3 = HostFullPath("test_suspect_audio_success")
                case3.setUp()
                try:
                    case3.config = dict(case1.config, _resume_from=str(prev_dir), content_context="togeradi-v1")
                    case3.suspect = True
                    res3 = case3.invoke()
                    self.assertEqual(res3["outcome"], "returned", res3)
                    self.assertEqual(case3.model_calls, ["asr", "align", "speaker"])
                    self.assertGreater(case3.binder.calls, 0)
                finally:
                    case3.doCleanups()
            finally:
                case2.doCleanups()
        finally:
            case1.doCleanups()

        # run_job automatically passes --resume-from when fixed-chain-state.json exists
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seen_argv = []
            calls = 0

            def fake_launcher(argv):
                nonlocal calls
                calls += 1
                seen_argv.append(argv)
                if calls == 1:
                    out = root / argv[argv.index("--output") + 1]
                    out.mkdir(parents=True)
                    (out / "fixed-chain-state.json").write_text("{}", encoding="utf-8")
                    return SimpleNamespace(returncode=1, stdout=json.dumps({"mode": "execute", "status": "failed", "category": "StageIncomplete"}), stderr="")
                return SimpleNamespace(returncode=0, stdout=json.dumps({"mode": "execute", "status": "completed"}), stderr="")

            out = run_job("cfg.json", "runs/experiments/j1", launcher=fake_launcher, sleeper=lambda _: None, root=root)
            self.assertEqual(out, {"status": "completed", "attempts": 2})
            self.assertIn("--resume-from", seen_argv[1])


class WebUIDownloadAndEnrollmentTests(unittest.TestCase):
    def setUp(self):
        from tests.test_webui import Env

        self.e = Env()

    def tearDown(self):
        self.e.close()

    def test_video_meta_upload_and_prepare_sidecar(self):
        from modules.official.stage_prepare.operations import source_metadata

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 1600)
        st, up = self.e.jcall("PUT", "/api/upload?kind=media&name=clip.wav&video_w=1920&video_h=1080", raw=wav_buf.getvalue())
        self.assertEqual(st, 200, up)
        media = next((self.e.app.uploads / up["upload_id"]).glob("media.*"))
        with patch("modules.official.stage_prepare.operations.subprocess.run") as fake_ffprobe:
            fake_ffprobe.return_value = SimpleNamespace(stdout=json.dumps({"format": {"duration": "0.1"}, "streams": []}))
            meta = source_metadata(media, "cpu")
        self.assertEqual((meta["video"]["width"], meta["video"]["height"]), (1920, 1080))

    def test_completed_subtitles_are_read_only(self):
        up = self.e.upload_media()
        status, job = self.e.jcall("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True})
        self.assertEqual(status, 200, job)
        jid = job["id"]
        self.assertEqual(self.e.wait(jid, ("completed", "failed"))["state"], "completed")
        work = self.e.root / f"runs/experiments/WEBUI-{jid}/work"
        base = f"/api/jobs/{jid}"
        ass = work / "export/subtitles.ass"
        original = ("\ufeff[Events]\r\nDialogue: 0,0,1,a,,0,0,0,,你好\\Nこんにちは\r\n"
                    "Dialogue: 1,0,1,b,,0,0,0,,厉害啊\\Nすごい\r\n").encode()
        ass.write_bytes(original)
        for route in ("review", "clip?start_ms=100&end_ms=900"):
            self.assertEqual(self.e.call("GET", f"{base}/{route}")[0], 404)
        self.assertEqual(self.e.jcall("POST", f"{base}/cues", {"edits": [{"id": "1", "speaker": "b"}]})[0], 404)
        self.assertEqual(self.e.call("GET", f"{base}/result?file=ass"), (200, original))
        status, zh = self.e.call("GET", f"{base}/result?file=ass&lang=zh")
        self.assertEqual(status, 200)
        self.assertIn("厉害啊".encode(), zh)
        self.assertNotIn("すごい".encode(), zh)
        official = zh.replace("厉害啊".encode(), "好厉害".encode())
        (work / "export/subtitles.zh.ass").write_bytes(official)
        self.assertEqual(self.e.call("GET", f"{base}/result?file=ass&lang=zh"), (200, official))
        self.assertEqual(ass.read_bytes(), original)
        self.assertFalse((work / "reports/manual_edits.json").exists())

    def test_enrollment_build_endpoint_and_webui_resume_args(self):
        # Create fake template weights file + two uploaded dry clips
        weights = self.e.root / "w.pt"
        weights.write_bytes(b"weights")
        tpl = json.loads((self.e.root / "job-config.json").read_text(encoding="utf-8"))
        tpl["config"]["weights"] = str(weights)
        (self.e.root / "job-config.json").write_text(json.dumps(tpl), encoding="utf-8")

        u1 = self.e.upload_media("s1.wav", b"a")
        u2 = self.e.upload_media("s2.wav", b"b")
        from tests.test_webui import enrollment

        def fake_runner(spec_path, stage_out, device):
            spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
            self.assertEqual(set(spec["members"]), {"甲", "乙"})
            payload = enrollment(dim=4, weights="w.pt")
            payload["members"] = {"甲": [0.1, 0.2, 0.3, 0.4], "乙": [0.4, 0.3, 0.2, 0.1]}
            stage_out.write_text(json.dumps(payload), encoding="utf-8")
            return SimpleNamespace(returncode=0)

        with patch.object(self.e.app, "build_enrollment", wraps=lambda body: self.e.app.__class__.build_enrollment(self.e.app, body, runner=fake_runner)):
            st, res = self.e.jcall(
                "POST",
                "/api/enrollments/build",
                {"name": "custom-guest.json", "members": [{"speaker": "甲", "upload_ids": [u1]}, {"speaker": "乙", "upload_ids": [u2]}]},
            )
        self.assertEqual(st, 200, res)
        self.assertEqual(res["name"], "custom-guest.json")
        self.assertTrue((self.e.app.lib / "enrollment/custom-guest.json").is_file())
        self.assertFalse((self.e.app.uploads / u1).exists())
        self.assertEqual(self.e.jcall("POST", "/api/enrollments/build", {"name": "bad.exe", "members": []})[0], 400)

        # Verify real enrollment_builder centroid calculation & WebUI retry --resume-from handoff
        import numpy as np
        from modules.official.stage_speaker import enrollment_builder, voiceprint

        c1 = self.e.root / "clip1.wav"
        _write_pcm_wav(c1, seconds=1.5)
        out_enr = self.e.root / "built.json"
        with (
            patch.object(voiceprint, "load_redimnet", return_value=object()),
            patch.object(voiceprint, "window_embeddings", return_value=np.array([[3.0, 4.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0]], dtype=np.float32)),
        ):
            summary = enrollment_builder.build_enrollment_file(
                template_enrollment_path=self.e.root / "input/enrollment.json",
                weights_path=weights,
                output_path=out_enr,
                members_clips={"嘉宾A": [c1]},
                device="cpu",
            )
        self.assertEqual(summary["members"], ["嘉宾A"])
        built = json.loads(out_enr.read_text(encoding="utf-8"))
        self.assertEqual(built["weights"], "w.pt")
        self.assertEqual(len(built["members"]["嘉宾A"]), 4)

        # Verify WebUI retry preserves fixed-chain-state.json in .prev and forwards --resume-from
        os.environ["STUB_FAIL"] = "1"
        try:
            up_r = self.e.upload_media()
            _, rjob = self.e.jcall("POST", "/api/jobs", {"media_upload": up_r, "confirm_cost": True})
            self.assertEqual(self.e.wait(rjob["id"], ("failed",))["state"], "failed")
        finally:
            del os.environ["STUB_FAIL"]
        run_path = self.e.root / ("runs/experiments/WEBUI-" + rjob["id"])
        (run_path / "fixed-chain-state.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.e.jcall("POST", f"/api/jobs/{rjob['id']}/retry")[0], 200)
        self.assertEqual(self.e.wait(rjob["id"], ("completed", "failed"))["state"], "completed")
        seen = json.loads((run_path / "seen.json").read_text(encoding="utf-8"))
        self.assertIn("--resume-from", seen["args"])
        self.assertFalse((self.e.root / ("runs/experiments/WEBUI-" + rjob["id"] + ".prev")).exists())

    def test_open_set_others_speaker_split_ass_and_review(self):
        import numpy as np
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.common.speaker_assign import SpeakerAssigner, SpeakerTrack
        from modules.official.stage_export.speaker_export import CueSpeaker, build_speaker_ass

        # Simulate guest episode where only "理名" is active among 3 enrolled members, plus external MC ("others")
        scores = np.zeros((400, 3), dtype=np.float32)
        scores[:200, 0] = 0.44   # 理名 speaks in first 2s
        scores[200:, 0] = 0.16   # External MC speaks in last 2s (low score across all enrolled)
        scores[:, 1] = 0.14
        scores[:, 2] = 0.15
        track = SpeakerTrack(members=["理名", "夕莉", "朱李"], scores=scores, step=0.01)
        tokens = [
            ASRDataSeg("はい", 100, 900),
            ASRDataSeg("わかりました", 1000, 1900),
            ASRDataSeg("では次の", 2100, 2900),
            ASRDataSeg("コーナーへ", 3000, 3900),
        ]
        cues = [ASRDataSeg("はいわかりましたでは次のコーナーへ", 100, 3900)]
        assigner = SpeakerAssigner.from_track(
            track,
            tokens,
            min_margin=0.05,
            allow_others=True,
            others_threshold=0.27,
            active_speakers=["理名"],
        )
        self.assertEqual(assigner.members, ["理名", "others"])
        split_cues, cuts = assigner.split_cues(cues, lambda t, s, e: ASRDataSeg(t, s, e))
        self.assertEqual(cuts, 1)
        self.assertEqual(len(split_cues), 2)
        labels = assigner.label_cues(split_cues)
        self.assertEqual([x.speaker for x in labels], ["理名", "others"])

        ass = build_speaker_ass(
            split_cues,
            labels,
            members=["理名"],
            ass_config={"styles": {"理名": "Style: 1.理名,Arial,60,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1"}},
        )
        self.assertIn("Style: others,", ass)
        self.assertNotIn("说话人待确认", ass)
        self.assertIn(",others,,", ass)


if __name__ == "__main__":
    unittest.main(verbosity=2)
