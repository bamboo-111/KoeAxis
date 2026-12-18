"""WebUI: config template diff, option validation, queue/recovery, token, end-to-end with a stub launcher."""
import http.client
import json
import os
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/server/webui"))
sys.path.insert(0, str(ROOT / "tools/server"))
import jobconfig as jc  # noqa: E402
import server  # noqa: E402

TOKEN = "t" * 32
STUB = textwrap.dedent('''
    import json, os, sys
    from pathlib import Path
    a = sys.argv[1:]
    out = Path(a[a.index("--output") + 1])
    cfg = json.load(open(a[a.index("--config") + 1], encoding="utf-8"))
    (out / "work/export").mkdir(parents=True)
    (out / "work/cloud-asr-cache").mkdir()
    (out / "work/cloud-asr-cache" / ("a" * 64 + ".json")).write_text("{}")
    (out / "launch-options.json").write_text("{}")
    (out / "work/progress.json").write_text(json.dumps({"status": "completed", "done": 12, "updated_at": "2026-01-01T00:00:00+00:00"}))
    (out / "work/export/subtitles.srt").write_text("1\\n00:00:00,000 --> 00:00:01,000\\nhi\\n", encoding="utf-8")
    (out / "work/final_quality.json").write_text(json.dumps({"status": "WARN"}))
    (out / "seen.json").write_text(json.dumps({"cfg": cfg, "args": a, "env": {k: v for k, v in os.environ.items() if k.startswith(("KOEAXIS_", "OPT54_"))}}))
    if os.environ.get("STUB_FAIL"):
        sys.exit(1)
''')
STUB_SLOW = "import time\ntime.sleep(60)\n"


def enrollment(hop=0.4, dim=4, weights="w.pt"):
    return {"model": "redimnet_m", "weights": weights, "win": 0.75, "hop": hop,
            "members": {"a": [0.1] * dim, "b": [0.2] * dim}}


def xlsx(path):
    path.write_text("group,source,target,note\nnames,a,b,\n", encoding="utf-8", newline="")


class Env:
    def __init__(self, stub=STUB):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "input").mkdir()
        (self.root / "input/enrollment.json").write_text(json.dumps(enrollment()), encoding="utf-8")
        self.template = {"plan_id": "P", "required_environment": ["X"], "config": {
            "media": "/m", "enrollment": str(self.root / "input/enrollment.json"), "device": "cpu",
            "cloud_asr": {"post_retry_limit": 0, "concurrency": 1}}}
        (self.root / "job-config.json").write_text(json.dumps(self.template), encoding="utf-8")
        self.stub = self.root / "stub.py"
        self.stub.write_text(stub, encoding="utf-8")
        self.app = server.App(self.root, TOKEN, launch=str(self.stub))
        self.httpd = server.make_server(self.app, "127.0.0.1", 0)
        import threading
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.port = self.httpd.server_address[1]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def call(self, method, path, body=None, token=TOKEN, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Authorization": "Bearer " + token} if token is not None else {}
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        if data is not None:
            headers["Content-Length"] = str(len(data))
        c.request(method, path, body=data, headers=headers)
        r = c.getresponse()
        payload = r.read()
        c.close()
        return r.status, payload

    def jcall(self, *a, **k):
        status, payload = self.call(*a, **k)
        return status, json.loads(payload)

    def upload_media(self, name="ep.mp3", data=b"abc"):
        status, d = self.jcall("PUT", "/api/upload?kind=media&name=" + name, raw=data)
        assert status == 200, d
        return d["upload_id"]

    def wait(self, job_id, states, timeout=20):
        end = time.time() + timeout
        while time.time() < end:
            _, job = self.jcall("GET", "/api/jobs/" + job_id)
            if job["state"] in states:
                return job
            time.sleep(0.1)
        raise AssertionError("timeout " + job["state"])


class ConfigTests(unittest.TestCase):
    def test_template_asr_context_is_scoped_without_discarding_custom_terms(self):
        from modules.official.service_jobs.jobconfig import scope_template

        for path in (ROOT / "experiments/references/configs").glob("episode54.*.local.json"):
            template = json.loads(path.read_text(encoding="utf-8"))
            cfg = template["config"]
            options = cfg["transcribe_options"]
            options[options.index("--asr-context-file") + 1] = str(
                ROOT / "experiments/references/togeradi-memory/asr-context-togeradi.txt")
            cloud = cfg["cloud_asr"]
            scope_template(template, "togeradi-v1")
            self.assertIn("context", cloud.get("secondary", cloud))
            self.assertIn("--asr-context-file", options)
            scope_template(template, "")
            self.assertNotIn("content_context", cfg)
            self.assertNotIn("keyterms", cloud)
            self.assertNotIn("context", cloud.get("secondary", cloud))
            self.assertNotIn("--asr-context-file", options)
            self.assertNotIn("--asr-context-mode", options)
            cloud["keyterms"] = ["custom"]
            scope_template(template, "")
            self.assertEqual(cloud["keyterms"], ["custom"])

    def test_default_config_differs_only_in_media(self):
        template = {"config": {"media": "/m", "enrollment": "/e", "cloud_asr": {"concurrency": 1}}, "plan_id": "P"}
        cfg = jc.build_config(template, "/up/media.mp3")
        self.assertEqual(jc.diff_paths(template, cfg), ["/config/media"])
        jc.check_against_template(template, cfg)

    def test_other_difference_rejected(self):
        template = {"config": {"media": "/m", "retry": False}}
        cfg = jc.build_config(template, "/x")
        cfg["config"]["retry"] = True
        with self.assertRaises(jc.OptionError):
            jc.check_against_template(template, cfg)

    def test_enrollment_validation(self):
        d = enrollment()
        jc.validate_enrollment(enrollment(0.2), d)
        for bad in (enrollment(weights="other.pt"), enrollment(dim=5), {"members": {}}, {"members": {"a": ["x"]}},
                    enrollment(hop=99), []):
            with self.assertRaises(jc.OptionError):
                jc.validate_enrollment(bad, d)

    def test_prompt_validation(self):
        jc.validate_prompt("v2", "togeradi-v1", "x")
        for args in (("v9", "", ""), ("v1", "other", ""), ("v1", "", "x" * 2001), ("v1", "", 5)):
            with self.assertRaises(jc.OptionError):
                jc.validate_prompt(*args)

    def test_name_traversal(self):
        for bad in ("../x", "a/b", "a\\b", "..", ".hidden", "", "a" * 90):
            with self.assertRaises(jc.OptionError):
                jc.safe_name(bad)
        jc.safe_name("翻译对照.csv")

    def test_job_environment_defaults(self):
        env = jc.job_environment(None, "v1", "", "")
        self.assertEqual(env, {"KOEAXIS_GLOSSARY": "none", "KOEAXIS_PROMPT_VERSION": "v1", "KOEAXIS_CUSTOM_PROMPT": ""})


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.e = Env()

    def tearDown(self):
        self.e.close()

    def test_media_probe_cached_and_cancelled(self):
        from unittest.mock import patch
        media = self.e.root / "sample.mp3"
        media.write_bytes(b"audio")
        cfg = {"config": {"media": str(media), "device": "cpu"}}
        with patch.object(server.subprocess, "run") as probe:
            probe.return_value.stdout = "12.5\n"
            self.assertEqual(self.e.app.media_duration(cfg), 12.5)
            self.assertEqual(self.e.app.media_duration(cfg), 12.5)
            self.assertEqual(probe.call_count, 1)
        job = {"id": "20260101-000000-abcdef", "state": "cancelled", "run_dir": "runs/experiments/test",
               "started": 100, "finished": 200}
        snap = self.e.app.progress(job)
        self.assertEqual(snap["run_status"], "cancelled")
        self.assertIsNone(snap["overall"]["remaining_s"])

    def test_token_required(self):
        self.assertEqual(self.e.call("GET", "/api/options", token=None)[0], 401)
        self.assertEqual(self.e.call("GET", "/api/options", token="wrong")[0], 401)
        self.assertEqual(self.e.call("GET", "/api/jobs", token="")[0], 401)
        self.assertEqual(self.e.call("GET", "/", token=None)[0], 200)

    def test_default_run_end_to_end(self):
        from unittest.mock import patch

        with patch.dict(os.environ, {"OPT54_CONTENT_CONTEXT": "togeradi-v1"}):
            up = self.e.upload_media()
            status, job = self.e.jcall("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True})
            self.assertEqual(status, 200, job)
            done = self.e.wait(job["id"], ("completed", "failed"))
        self.assertEqual(done["state"], "completed")
        self.assertEqual(done["quality"], {"status": "WARN"})
        seen = json.loads((self.e.root / "runs/experiments" / ("WEBUI-" + job["id"]) / "seen.json").read_text())
        self.assertEqual(jc.diff_paths(self.e.template, seen["cfg"]), ["/config/media"])
        self.assertEqual(seen["env"], {"KOEAXIS_GLOSSARY": "none", "KOEAXIS_PROMPT_VERSION": "v2", "KOEAXIS_CUSTOM_PROMPT": ""})
        self.assertIn("--execute", seen["args"])
        s, srt = self.e.call("GET", "/api/jobs/%s/result?file=srt" % job["id"])
        self.assertEqual(s, 200)
        self.assertIn(b"hi", srt)
        s, snap = self.e.jcall("GET", "/api/jobs/%s/progress" % job["id"])
        self.assertEqual(snap["run_status"], "completed")
        self.assertTrue((self.e.app.cache / ("a" * 64 + ".json")).is_file())  # cache harvested

    def test_custom_options_reach_the_job(self):
        self.assertEqual(self.e.call("PUT", "/api/upload?kind=enrollment&name=alt.json", raw=json.dumps(enrollment(0.2)).encode())[0], 200)
        gl = self.e.root / "g.csv"
        xlsx(gl)
        self.assertEqual(self.e.call("PUT", "/api/upload?kind=glossary&name=%E7%BF%BB%E8%AF%91%E5%AF%B9%E7%85%A7.csv", raw=gl.read_bytes())[0], 200)
        opts = self.e.jcall("GET", "/api/options")[1]
        self.assertEqual([o["name"] for o in opts["enrollments"]], ["default", "alt.json"])
        self.assertEqual([g["name"] for g in opts["glossaries"] if g["default"]], ["default"])
        self.assertIn("翻译对照.csv", [g["name"] for g in opts["glossaries"]])
        up = self.e.upload_media()
        _, job = self.e.jcall("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True, "enrollment": "alt.json",
                                                    "glossary": "default", "prompt_version": "v2",
                                                    "content_context": "togeradi-v1", "custom_prompt": "Be brief."})
        self.e.wait(job["id"], ("completed", "failed"))
        seen = json.loads((self.e.root / "runs/experiments" / ("WEBUI-" + job["id"]) / "seen.json").read_text())
        self.assertTrue(seen["cfg"]["config"]["enrollment"].replace("\\", "/").endswith("library/enrollment/alt.json"))
        self.assertTrue(seen["env"]["KOEAXIS_GLOSSARY"].endswith("翻译对照.csv"))
        self.assertEqual(
            (seen["env"]["KOEAXIS_PROMPT_VERSION"], seen["env"]["OPT54_CONTENT_CONTEXT"], seen["env"]["KOEAXIS_CUSTOM_PROMPT"]),
            ("v2", "togeradi-v1", "Be brief."),
        )

    def test_allow_others_and_active_speakers_options(self):
        up = self.e.upload_media()
        self.assertEqual(self.e.call("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True, "allow_others": "yes"})[0], 400)
        self.assertEqual(self.e.call("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True, "active_speakers": ["不存在"]})[0], 400)
        _, job = self.e.jcall(
            "POST",
            "/api/jobs",
            {"media_upload": up, "confirm_cost": True, "allow_others": True, "active_speakers": ["a"]},
        )
        self.e.wait(job["id"], ("completed", "failed"))
        seen = json.loads((self.e.root / "runs/experiments" / ("WEBUI-" + job["id"]) / "seen.json").read_text())
        self.assertEqual(seen["env"]["KOEAXIS_ALLOW_OTHERS"], "1")
        self.assertEqual(seen["env"]["KOEAXIS_ACTIVE_SPEAKERS"], "a")

    def test_bad_uploads_and_requests(self):
        c = self.e.call
        self.assertEqual(c("PUT", "/api/upload?kind=enrollment&name=bad.json", raw=b"not json")[0], 400)
        self.assertEqual(c("PUT", "/api/upload?kind=enrollment&name=w.json", raw=json.dumps(enrollment(weights="x")).encode())[0], 400)
        self.assertEqual(c("PUT", "/api/upload?kind=glossary&name=g.csv", raw=b"notzip")[0], 400)
        self.assertEqual(c("PUT", "/api/upload?kind=glossary&name=..%2Fg.csv", raw=b"x")[0], 400)
        self.assertEqual(c("PUT", "/api/upload?kind=media&name=x.exe", raw=b"x")[0], 400)
        self.assertEqual(c("PUT", "/api/upload?kind=media&name=x.mp3", raw=b"")[0], 400)
        self.assertEqual(list((self.e.root / "library/enrollment").iterdir()), [])
        up = self.e.upload_media()
        self.assertEqual(c("POST", "/api/jobs", {"media_upload": up})[0], 400)  # no cost confirmation
        self.assertEqual(c("POST", "/api/jobs", {"media_upload": "../../etc", "confirm_cost": True})[0], 400)
        self.assertEqual(c("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True, "enrollment": "../x"})[0], 400)
        self.assertEqual(c("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True, "prompt_version": "v9"})[0], 400)
        self.assertEqual(c("GET", "/api/jobs/not-an-id")[0], 400)
        self.assertEqual(c("GET", "/api/jobs/20260101-000000-abcdef")[0], 404)

    def test_failure_retry_and_restart_recovery(self):
        import os
        os.environ["STUB_FAIL"] = "1"
        try:
            up = self.e.upload_media()
            _, job = self.e.jcall("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True})
            self.assertEqual(self.e.wait(job["id"], ("failed", "completed"))["state"], "failed")
        finally:
            del os.environ["STUB_FAIL"]
        self.assertEqual(self.e.jcall("POST", "/api/jobs/%s/retry" % job["id"])[0], 200)
        self.assertEqual(self.e.wait(job["id"], ("completed", "failed"))["state"], "completed")
        self.assertEqual(self.e.jcall("GET", "/api/jobs/" + job["id"])[1]["attempts"], 2)
        # a job left "running" by a dead service becomes failed on restart
        j = self.e.app.load(job["id"])
        j["state"] = "running"
        self.e.app.save(j)
        server.App(self.e.root, TOKEN, launch=str(self.e.stub))
        self.assertEqual(self.e.app.load(job["id"])["state"], "failed")

    def test_queue_and_cancel(self):
        self.e.stub.write_text(STUB_SLOW, encoding="utf-8")
        up1, up2 = self.e.upload_media(), self.e.upload_media()
        _, j1 = self.e.jcall("POST", "/api/jobs", {"media_upload": up1, "confirm_cost": True})
        self.e.wait(j1["id"], ("running",))
        _, j2 = self.e.jcall("POST", "/api/jobs", {"media_upload": up2, "confirm_cost": True})
        self.assertEqual(self.e.jcall("GET", "/api/jobs/" + j2["id"])[1]["queue_position"], 1)
        self.assertEqual(self.e.jcall("DELETE", "/api/jobs/" + j2["id"])[0], 400)  # active
        self.e.jcall("POST", "/api/jobs/%s/cancel" % j2["id"])
        self.assertEqual(self.e.jcall("GET", "/api/jobs/" + j2["id"])[1]["state"], "cancelled")
        self.e.jcall("POST", "/api/jobs/%s/cancel" % j1["id"])
        self.assertEqual(self.e.wait(j1["id"], ("cancelled", "failed", "completed"))["state"], "cancelled")
        self.assertEqual(self.e.jcall("DELETE", "/api/jobs/" + j1["id"])[0], 200)

    def test_cleanup_keeps_latest_and_expires_audio(self):
        a = self.e.app
        a.keep = 1
        ids = []
        for n in range(2):
            up = self.e.upload_media()
            _, job = self.e.jcall("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True})
            self.e.wait(job["id"], ("completed", "failed"))
            ids.append(job["id"])
            time.sleep(1.1)
        a.cleanup()
        self.assertIsNone(a.load(ids[0]))
        self.assertIsNotNone(a.load(ids[1]))
        a.ttl = -1
        a.cleanup()
        self.assertFalse((a.uploads / a.load(ids[1])["media_upload"]).exists())
        self.assertEqual(self.e.jcall("GET", "/api/jobs/%s" % ids[1])[1]["audio_available"], False)

    def test_harvest_cache_skips_no_words_and_extracts_no_speech_error(self):
        a = self.e.app
        out = self.e.root / "runs/experiments/no-speech-check"
        cache_dir = out / "work/cloud-asr-cache"
        cache_dir.mkdir(parents=True)
        bad_hash = "a" * 64 + ".json"
        good_hash = "b" * 64 + ".json"
        (cache_dir / bad_hash).write_text(json.dumps({"text": "", "words": [], "imputed": "service_no_words_failure"}), encoding="utf-8")
        (cache_dir / good_hash).write_text(json.dumps({"text": "ok", "words": []}), encoding="utf-8")
        a.harvest_cache(out)
        self.assertFalse((a.cache / bad_hash).exists())
        self.assertTrue((a.cache / good_hash).exists())

        log_path = self.e.root / "no-speech.log"
        log_path.write_text('{"mode":"execute","status":"failed","category":"NoSpeechDetected","output":"x"}\n', encoding="utf-8")
        self.assertEqual(a._extract_job_error(log_path, 1), "no_speech_detected")
        log_path.write_text("plain failure line\n", encoding="utf-8")
        self.assertEqual(a._extract_job_error(log_path, 1), "exit_1")

    def test_bilingual_zh_first_order_and_single_language_export(self):
        from pathlib import Path
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.quality.final_quality_content import srt_stage_text
        from modules.official.stage_export.speaker_export import CueSpeaker, build_speaker_ass

        segs = [ASRDataSeg("はい、了解", 0, 1000, "好的，明白")]
        asr = ASRData(segs)
        srt_bi = asr.to_srt()
        srt_zh = asr.to_srt(language_mode="zh")
        srt_ja = asr.to_srt(language_mode="ja")
        self.assertEqual(srt_bi.splitlines()[2:4], ["好的，明白", "はい、了解"])
        self.assertEqual(srt_zh.splitlines()[2:], ["好的，明白"])
        self.assertEqual(srt_ja.splitlines()[2:], ["はい、了解"])

        parsed_new = ASRData.from_srt(srt_bi)
        self.assertEqual([(s.text, s.translated_text) for s in parsed_new.segments], [("はい、了解", "好的，明白")])
        legacy_srt = "1\n00:00:00,000 --> 00:00:01,000\nはい、了解\n好的，明白\n"
        parsed_old = ASRData.from_srt(legacy_srt)
        self.assertEqual([(s.text, s.translated_text) for s in parsed_old.segments], [("はい、了解", "好的，明白")])

        ass_bi = build_speaker_ass(segs, [CueSpeaker("a", 0.9)], members=["a"])
        ass_zh = build_speaker_ass(segs, [CueSpeaker("a", 0.9)], members=["a"], language_mode="zh")
        ass_ja = build_speaker_ass(segs, [CueSpeaker("a", 0.9)], members=["a"], language_mode="ja")
        self.assertIn(r"好的，明白\Nはい、了解", ass_bi)
        self.assertNotIn("はい、了解", ass_zh)
        self.assertIn("好的，明白", ass_zh)
        self.assertNotIn("好的，明白", ass_ja)
        self.assertIn("はい、了解", ass_ja)

        p_new = self.e.root / "new.srt"
        p_old = self.e.root / "old.srt"
        p_new.write_text(srt_bi, encoding="utf-8")
        p_old.write_text(legacy_srt, encoding="utf-8")
        self.assertEqual(srt_stage_text(p_new), "はい了解")
        self.assertEqual(srt_stage_text(p_old), "はい了解")

        # WebUI single-language download API & HTML controls on completed job
        up = self.e.upload_media()
        _, job = self.e.jcall("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True})
        self.assertEqual(self.e.wait(job["id"], ("completed",))["state"], "completed")
        work = self.e.root / ("runs/experiments/WEBUI-" + job["id"]) / "work"
        (work / "normalized_segments.json").write_text(
            json.dumps({"1": {"start_time": 0, "end_time": 1000, "original_subtitle": "おはよう", "translated_subtitle": "早上好"}}, ensure_ascii=False),
            encoding="utf-8",
        )
        (work / "export/subtitles.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\n早上好\nおはよう\n", encoding="utf-8")
        (work / "export/subtitles.ass").write_bytes(
            build_speaker_ass([ASRDataSeg("おはよう", 0, 1000, "早上好")], [CueSpeaker("a", 0.9)], members=["a"]).encode("utf-8")
        )

        st, body = self.e.call("GET", f"/api/jobs/{job['id']}/result?file=srt&lang=zh")
        self.assertEqual(st, 200)
        self.assertIn("早上好".encode("utf-8"), body)
        self.assertNotIn("おはよう".encode("utf-8"), body)

        st, body = self.e.call("GET", f"/api/jobs/{job['id']}/result?file=srt&lang=ja")
        self.assertEqual(st, 200)
        self.assertIn("おはよう".encode("utf-8"), body)
        self.assertNotIn("早上好".encode("utf-8"), body)

        st, body = self.e.call("GET", f"/api/jobs/{job['id']}/result?file=ass&lang=zh")
        self.assertEqual(st, 200)
        self.assertIn("早上好".encode("utf-8"), body)
        self.assertNotIn("おはよう".encode("utf-8"), body)

        st, body = self.e.call("GET", f"/api/jobs/{job['id']}/result?file=ass&lang=ja")
        self.assertEqual(st, 200)
        self.assertIn("おはよう".encode("utf-8"), body)
        self.assertNotIn("早上好".encode("utf-8"), body)

        st_bad, _ = self.e.call("GET", f"/api/jobs/{job['id']}/result?file=srt&lang=fr")
        self.assertEqual(st_bad, 400)

        st_html, html_bytes = self.e.call("GET", "/", token=None)
        st_css, css_bytes = self.e.call("GET", "/app.css", token=None)
        st_js, js_bytes = self.e.call("GET", "/app.js", token=None)
        self.assertEqual((st_html, st_css, st_js), (200, 200, 200))
        self.assertTrue(css_bytes)
        ui_bundle = html_bytes + b"\n" + js_bytes
        self.assertNotIn(b"view-review", ui_bundle)
        self.assertIn(b"dl-lang", ui_bundle)
        self.assertNotIn(b' data-a="review"', ui_bundle)
        self.assertIn(b"review_bundle", ui_bundle)

        import io
        import zipfile
        st_zip, zip_bytes = self.e.call("GET", f"/api/jobs/{job['id']}/result?file=review_bundle&audio=none")
        self.assertEqual(st_zip, 200)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
            self.assertEqual(names, {"subtitles.ass", "evidence.json", "glossary.csv", "AGENTS.md", "PROMPT.md", "listen.py"})
            self.assertIn('model_reasoning_effort = "high"', zf.read("AGENTS.md").decode("utf-8"))
            self.assertIn("def listen(", zf.read("listen.py").decode("utf-8"))

        st_bad_audio, _ = self.e.call("GET", f"/api/jobs/{job['id']}/result?file=review_bundle&audio=invalid")
        self.assertEqual(st_bad_audio, 400)

        self.assertIn(b"llmRoutesBox", ui_bundle)
        self.assertIn(b"/admin/llm-routes", ui_bundle)

        # Admin-only LLM route configuration + masked reads + test endpoint + hot env injection
        import os
        from unittest import mock
        from modules.official.provider_text_llm import gemini_native

        invite = self.e.jcall("POST", "/api/auth/invites", {"max_uses": 1, "expires_hours": 24})[1]["code"]
        self.e.jcall(
            "POST",
            "/api/auth/register",
            {"username": "member_route_chk", "password": "memberpassword99", "invite_code": invite},
            token=None,
        )
        member_tok = self.e.jcall(
            "POST",
            "/api/auth/login",
            {"username": "member_route_chk", "password": "memberpassword99"},
            token=None,
        )[1]["token"]
        self.assertEqual(self.e.jcall("GET", "/api/admin/llm-routes", token=member_tok)[0], 403)
        self.assertEqual(self.e.jcall("PUT", "/api/admin/llm-routes", {"mode": "failover"}, token=member_tok)[0], 403)

        fake_srv_env = {
            "GEMINI_API_KEY": "relay-secret-abcdef1234",
            "GEMINI_BASE_URL": "https://198.51.100.48",
            "GEMINI_MODEL": "gemini-4-hydrogen-xhigh",
            "GEMINI_CONCURRENCY": "4",
        }
        with mock.patch.dict(os.environ, fake_srv_env, clear=False):
            st_r, body_r = self.e.jcall("GET", "/api/admin/llm-routes")
            self.assertEqual(st_r, 200)
            self.assertTrue(body_r["server_relay"]["detected"])
            self.assertEqual(body_r["server_relay"]["host"], "198.51.100.48")
            self.assertNotIn("abcdef1234", json.dumps(body_r))

            st_u, body_u = self.e.jcall(
                "PUT",
                "/api/admin/llm-routes",
                {
                    "mode": "failover",
                    "aistudio": {
                        "base_url": "https://generativelanguage.googleapis.com/v1beta",
                        "model": "gemini-4-hydrogen",
                        "concurrency": 2,
                        "api_keys_text": "fake-aistudio-primary-123456\nfake-aistudio-second-654321",
                    },
                    "relay": {"use_server_env": True},
                },
            )
            self.assertEqual(st_u, 200)
            self.assertEqual(body_u["aistudio"]["key_count"], 2)
            self.assertNotIn("fake-aistudio-primary-123456", json.dumps(body_u))
            self.assertTrue(all("••••" in m for m in body_u["aistudio"]["masked_keys"]))

            # Blank api_keys_text on save preserves existing keys
            st_keep, body_keep = self.e.jcall(
                "PUT",
                "/api/admin/llm-routes",
                {"mode": "failover", "aistudio": {"api_keys_text": "", "concurrency": 3}},
            )
            self.assertEqual(st_keep, 200)
            self.assertEqual(body_keep["aistudio"]["key_count"], 2)
            self.assertEqual(body_keep["aistudio"]["concurrency"], 3)

            runtime_env = self.e.app.llm_routes.build_runtime_env(os.environ)
            self.assertEqual(runtime_env["GEMINI_API_KEY"], "fake-aistudio-primary-123456")
            self.assertEqual(runtime_env["GEMINI_MODEL"], "gemini-4-hydrogen")
            self.assertEqual(runtime_env["GEMINI_API_KEY_1"], "fake-aistudio-second-654321")
            self.assertEqual(runtime_env["GEMINI_MODEL_1"], "gemini-4-hydrogen")
            self.assertEqual(runtime_env["GEMINI_API_KEY_2"], "relay-secret-abcdef1234")
            self.assertEqual(runtime_env["GEMINI_MODEL_2"], "gemini-4-hydrogen-xhigh")
            # Keys never persist into job.json
            self.assertNotIn("fake-aistudio-primary-123456", (self.e.app.jobs_dir / f"{job['id']}.json").read_text("utf-8"))

            from types import SimpleNamespace
            with mock.patch.object(
                gemini_native,
                "generate_content",
                side_effect=lambda *, base_url, api_key, model, payload, timeout, transport=None: SimpleNamespace(
                    model=model,
                    choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))],
                ),
            ):
                st_t, body_t = self.e.jcall("POST", "/api/admin/llm-routes/test", {})
                self.assertEqual(st_t, 200)
                self.assertTrue(body_t["aistudio"]["ok"])
                self.assertTrue(body_t["relay"]["ok"])

    def test_orphan_uploads_and_failed_enrollment_cleanup_and_streaming(self):
        # 1. Orphan upload older than orphan_ttl_s is reclaimed while fresh upload stays intact
        orphan_id = self.e.upload_media("orphan.wav", b"orphan-bytes")
        fresh_id = self.e.upload_media("fresh.wav", b"fresh-bytes")
        orphan_dir = self.e.app.uploads / orphan_id
        old_ts = time.time() - 10_000
        for p in [orphan_dir, *orphan_dir.iterdir()]:
            os.utime(p, (old_ts, old_ts))
        self.e.app.cleanup(orphan_ttl_s=3600)
        self.assertFalse(orphan_dir.exists())
        self.assertTrue((self.e.app.uploads / fresh_id).is_dir())

        # 2. Failed build_enrollment still cleans up its uploaded speaker sample in finally
        clip_id = self.e.upload_media("clip.wav", b"bad-sample")
        self.assertTrue((self.e.app.uploads / clip_id).is_dir())
        with self.assertRaises(server.jc.OptionError):
            self.e.app.build_enrollment(
                {"name": "fail-enr.json", "members": [{"speaker": "理名", "upload_ids": [clip_id]}]},
                runner=lambda _spec, _out, _dev: type("P", (), {"returncode": 1})(),
            )
        self.assertFalse((self.e.app.uploads / clip_id).exists())

        # 3. Cached review_bundle.zip is resolved as Path for zero-copy streaming download
        st_c, job = self.e.jcall("POST", "/api/jobs", {"media_upload": fresh_id, "confirm_cost": True})
        self.assertEqual(st_c, 200, job)
        self.e.wait(job["id"], {"completed"})
        cached_zip = self.e.root / self.e.app.load(job["id"])["run_dir"] / "work/export/review_bundle.zip"
        cached_zip.parent.mkdir(parents=True, exist_ok=True)
        cached_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        payload, fname = self.e.app.export_result_payload(self.e.app.load(job["id"]), "review_bundle", audio_mode="full")
        self.assertIsInstance(payload, Path)
        self.assertTrue(fname.endswith(".zip"))
        st, raw = self.e.call("GET", f"/api/jobs/{job['id']}/result?file=review_bundle&audio=full")
        self.assertEqual(st, 200)
        self.assertEqual(raw, cached_zip.read_bytes())

    def test_content_disposition_and_unhandled_500_json_fallback(self):
        from unittest import mock

        self.assertEqual(
            server._content_disposition("ep54.zh.srt"),
            'attachment; filename="ep54.zh.srt"',
        )
        zh_header = server._content_disposition('第54期 "精校"\n.ass')
        self.assertIn("filename*=UTF-8''", zh_header)
        self.assertNotIn("\n", zh_header)
        self.assertNotIn("\r", zh_header)

        with mock.patch.object(self.e.app, "options", side_effect=RuntimeError("boom-secret-detail")):
            st, body = self.e.jcall("GET", "/api/options")
        self.assertEqual(st, 500)
        self.assertEqual(body, {"error": "internal_error"})
        self.assertNotIn("boom-secret-detail", json.dumps(body))

    def test_cancel_before_proc_register_runner_error_and_cancelled_queued_workspace(self):
        a = self.e.app
        up = self.e.upload_media()
        job = a.create_job({"media_upload": up, "confirm_cost": True})
        out = a.root / job["run_dir"]
        (out / "fixed-chain-state.json").parent.mkdir(parents=True, exist_ok=True)
        (out / "fixed-chain-state.json").write_text('{"attempts":[]}', encoding="utf-8")

        # 1. Cancelling a queued job before run() executes must not move out -> .prev.
        a.cancel(job["id"])
        a.run(job)
        self.assertTrue((out / "fixed-chain-state.json").is_file())
        self.assertFalse((a.root / (job["run_dir"] + ".prev")).exists())
        self.assertEqual(a.load(job["id"])["state"], "cancelled")

        # 2. Cancelling a running job before self.procs is populated still marks cancel_requested and ends cancelled.
        up2 = self.e.upload_media()
        job2 = a.create_job({"media_upload": up2, "confirm_cost": True})
        orig_runner = a.host_runner
        try:
            def cancel_during_run(cur_job, _cfg, _out):
                self.assertNotIn(cur_job["id"], a.procs)
                a.cancel(cur_job["id"])
                return 0

            a.host_runner = cancel_during_run
            a.run(job2)
            self.assertEqual(a.load(job2["id"])["state"], "cancelled")

            # 3. Exception from host_runner transitions job to failed instead of leaving it stuck running.
            up3 = self.e.upload_media()
            job3 = a.create_job({"media_upload": up3, "confirm_cost": True})
            a.host_runner = lambda _j, _c, _o: (_ for _ in ()).throw(RuntimeError("runner_boom"))
            a.run(job3)
            failed = a.load(job3["id"])
            self.assertEqual(failed["state"], "failed")
            self.assertEqual(failed["error"], "RuntimeError")
        finally:
            a.host_runner = orig_runner

    def test_llm_routes_store_preserves_unconfigured_aistudio_env_and_validates_inputs(self):
        from modules.official.service_jobs.llm_routes_store import LlmRoutesStore

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "llm_routes.json"
            store = LlmRoutesStore(path)
            ai_env = {
                "GEMINI_API_KEY": "fake-env-key-123456",
                "GEMINI_BASE_URL": "https://generativelanguage.googleapis.com/v1beta",
                "GEMINI_MODEL": "gemini-4-hydrogen",
            }
            # Unconfigured store must not wipe inherited AI Studio server env vars.
            self.assertEqual(store.build_runtime_env(ai_env), {})
            # Boolean concurrency must be rejected.
            with self.assertRaises(jc.OptionError):
                store.update({"aistudio": {"concurrency": True}}, updated_by="admin")
            # List api_keys must deduplicate preserving order.
            store.update(
                {"aistudio": {"api_keys": ["k1", "k2", "k1", "  ", "k3"]}},
                updated_by="admin",
            )
            self.assertEqual(store.load()["aistudio"]["api_keys"], ["k1", "k2", "k3"])
            # Corrupt JSON fields must not crash load() or split strings into characters.
            path.write_text(
                json.dumps(
                    {
                        "mode": "failover",
                        "aistudio": {"api_keys": "abc", "concurrency": "bad"},
                        "relay": {"concurrency": True},
                        "updated_at": "bad",
                    }
                ),
                encoding="utf-8",
            )
            loaded = store.load()
            self.assertEqual(loaded["aistudio"]["api_keys"], [])
            self.assertEqual(loaded["aistudio"]["concurrency"], 6)
            self.assertEqual(loaded["relay"]["concurrency"], 4)
            self.assertEqual(loaded["updated_at"], 0.0)


if __name__ == "__main__":
    unittest.main()
