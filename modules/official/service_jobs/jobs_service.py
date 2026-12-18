"""Official job queue and persistence service backing `service.jobs`."""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from modules.official.observe import progress_snapshot as ps
from modules.official.service_jobs import jobconfig as jc
from modules.official.service_jobs.downloads import render_export_bytes, resolve_export_payload
from modules.official.service_jobs.auth_store import AuthStore
from modules.official.service_jobs.llm_routes_store import LlmRoutesStore

MEDIA_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".mp4", ".mkv", ".webm"}
LIMITS = {"media": 600 * 1024 * 1024, "enrollment": 1024 * 1024, "glossary": 2 * 1024 * 1024}
JOB_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}\Z")
DEFAULT_GLOSSARY = "翻译对照.csv"
RESULT_FILES = {
    "srt": "work/export/subtitles.srt",
    "ass": "work/export/subtitles.ass",
    "normalized_srt": "work/subtitles.normalized.srt",
    "review_bundle": "work/export/review_bundle.zip",
}
AUDIO_EXT = MEDIA_EXT
FINISHED = ("completed", "failed", "cancelled")


class App:
    def __init__(
        self,
        root,
        token,
        ttl_hours=24,
        keep=5,
        python=None,
        launch=None,
        extra_args=None,
        *,
        host_runner=None,
        start_worker=True,
    ):
        self.root = Path(root)
        self.token = token
        self.ttl = ttl_hours * 3600
        self.keep = keep
        self.python = python or sys.executable
        self.launch = launch or "modules/official/workflow_job/launch.py"
        self.extra_args = extra_args or []
        self.host_runner = host_runner
        self.web = self.root / "webui"
        self.jobs_dir = self.web / "jobs"
        self.uploads = self.web / "uploads"
        self.cache = self.web / "asr-cache"
        self.lib = self.root / "library"
        for d in (
            self.jobs_dir,
            self.uploads,
            self.cache,
            self.lib / "enrollment",
            self.lib / "glossary",
        ):
            d.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.procs = {}
        self.media_probe_cache = {}
        self.auth = AuthStore(self.web / "auth.json", self.token)
        self.llm_routes = LlmRoutesStore(self.web / "llm_routes.json")
        self.recover()
        if start_worker:
            threading.Thread(target=self.worker, daemon=True).start()

    def path(self, job_id):
        if not JOB_ID.fullmatch(job_id):
            raise jc.OptionError("invalid_job_id")
        return self.jobs_dir / (job_id + ".json")

    def load(self, job_id):
        path = self.path(job_id)
        with self.lock:
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except OSError:
                return None

    def save(self, job):
        with self.lock:
            tmp = self.jobs_dir / (job["id"] + ".tmp")
            tmp.write_text(
                json.dumps(job, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            os.replace(tmp, self.path(job["id"]))

    def all_jobs(self):
        out = []
        with self.lock:
            for p in sorted(self.jobs_dir.glob("*.json")):
                if not JOB_ID.fullmatch(p.stem):
                    continue
                try:
                    out.append(json.loads(p.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    pass
        return out

    def recover(self):
        for job in self.all_jobs():
            if job["state"] == "running":
                job.update(state="failed", error="service_restarted", finished=time.time())
                self.save(job)

    def template(self):
        return jc.load_json(self.root / "job-config.json")

    def default_enrollment(self):
        return jc.load_json(self.template()["config"]["enrollment"])

    def options(self):
        default = self.default_enrollment()
        enrolls = [
            {
                "name": "default",
                "label": "当前配置",
                "members": sorted(default["members"]),
                "model": default.get("model"),
                "hop": default.get("hop"),
                "default": True,
            }
        ]
        for p in sorted((self.lib / "enrollment").glob("*.json")):
            try:
                info = jc.validate_enrollment(jc.load_json(p), default)
                enrolls.append({"name": p.name, "label": p.name, **info, "default": False})
            except (OSError, ValueError):
                continue
        glossaries = [
            {"name": "default", "label": "跟随节目预设（无预设时不使用）", "default": True},
            {"name": "none", "label": "不使用", "default": False},
        ]
        for p in sorted((self.lib / "glossary").glob("*.csv")):
            glossaries.append({"name": p.name, "label": p.name, "default": False})
        return {
            "enrollments": enrolls,
            "glossaries": glossaries,
            "prompt_versions": [
                {"name": "v1", "label": "标准 v1", "default": False},
                {"name": "v2", "label": "标准 v2", "default": True},
            ],
            "contexts": [
                {"name": "", "label": "无", "default": True},
                {"name": "togeradi-v1", "label": "节目上下文 togeradi-v1", "default": False},
            ],
            "max_custom_prompt": jc.MAX_CUSTOM_PROMPT,
            "limits": LIMITS,
            "media_ext": sorted(MEDIA_EXT),
        }

    def upload(self, kind, name, length, stream, *, video_size=None):
        if kind not in LIMITS:
            raise jc.OptionError("unknown_kind")
        if not 0 < length <= LIMITS[kind]:
            raise jc.OptionError("bad_size")
        if shutil.disk_usage(self.root).free < length + 3 * 1024**3:
            raise jc.OptionError("disk_space_low")
        if kind == "media":
            ext = Path(name).suffix.lower()
            if ext not in MEDIA_EXT:
                raise jc.OptionError("bad_extension")
            uid = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
            dest_dir = self.uploads / uid
            dest = dest_dir / ("media" + ext)
            dest_dir.mkdir()
            tmp = dest_dir / "part"
        else:
            safe = jc.safe_name(name)
            if safe.lower().endswith(".json" if kind == "enrollment" else ".csv") is False:
                raise jc.OptionError("bad_extension")
            dest = self.lib / kind / safe
            tmp = dest.with_name(secrets.token_hex(4) + ".part")
            if dest.exists():
                raise jc.OptionError("name_exists")
        got = 0
        try:
            with open(tmp, "wb") as f:
                while got < length:
                    chunk = stream.read(min(1 << 20, length - got))
                    if not chunk:
                        raise jc.OptionError("truncated_upload")
                    f.write(chunk)
                    got += len(chunk)
            if kind == "enrollment":
                jc.validate_enrollment(jc.load_json(tmp), self.default_enrollment())
            elif kind == "glossary":
                jc.validate_glossary(tmp)
            os.replace(tmp, dest)
            if kind == "media" and video_size is not None:
                vw, vh = video_size
                if type(vw) is int and type(vh) is int and 0 < vw <= 65536 and 0 < vh <= 65536:
                    (dest_dir / "video-meta.json").write_text(
                        json.dumps({"width": vw, "height": vh, "original_name": str(name)[:120]}, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
        except (ValueError, OSError):
            tmp.unlink(missing_ok=True)
            if kind == "media":
                shutil.rmtree(dest_dir, ignore_errors=True)
            raise
        return {"upload_id": dest_dir.name, "name": name} if kind == "media" else {"name": dest.name}

    def create_job(self, body, *, created_by=None):
        template = self.template()
        upload_id = body.get("media_upload")
        if not isinstance(upload_id, str) or not JOB_ID.fullmatch(upload_id):
            raise jc.OptionError("bad_media_upload")
        media = (
            next((self.uploads / upload_id).glob("media.*"), None)
            if (self.uploads / upload_id).is_dir()
            else None
        )
        if media is None:
            raise jc.OptionError("media_upload_not_found")
        if body.get("confirm_cost") is not True:
            raise jc.OptionError("cost_not_confirmed")
        enroll = body.get("enrollment", "default")
        enroll_path = None
        if enroll != "default":
            enroll_path = self.lib / "enrollment" / jc.safe_name(enroll)
            jc.validate_enrollment(jc.load_json(enroll_path), self.default_enrollment())
        context = body.get("content_context", "")
        glossary = body.get("glossary", "default")
        if glossary == "default":
            if not context:
                glossary = "none"
            elif (self.lib / "glossary" / DEFAULT_GLOSSARY).is_file():
                glossary = DEFAULT_GLOSSARY
        gpath = None
        if glossary not in ("none", "default"):
            gpath = self.lib / "glossary" / jc.safe_name(glossary)
            if not gpath.is_file():
                raise jc.OptionError("glossary_not_found")
        version = body.get("prompt_version", "v2")
        custom = body.get("custom_prompt", "")
        jc.validate_prompt(version, context, custom)
        jc.scope_template(template, context)

        raw_allow_others = body.get("allow_others")
        if raw_allow_others is not None and type(raw_allow_others) is not bool:
            raise jc.OptionError("invalid_allow_others")
        raw_active = body.get("active_speakers")
        active_speakers = None
        if raw_active is not None:
            if not isinstance(raw_active, list) or any(not isinstance(x, str) or not x.strip() for x in raw_active):
                raise jc.OptionError("invalid_active_speakers")
            enroll_data = jc.load_json(enroll_path) if enroll_path is not None else self.default_enrollment()
            known_members = set(enroll_data.get("members") or {})
            cleaned = [x.strip() for x in raw_active if x.strip()]
            if any(x not in known_members for x in cleaned):
                raise jc.OptionError("unknown_active_speaker")
            if cleaned and set(cleaned) != known_members:
                active_speakers = cleaned

        job_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        cfg = jc.build_config(template, media, enroll_path)
        jc.check_against_template(template, cfg)
        (self.jobs_dir / (job_id + ".config.json")).write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        options_dict = {
            "enrollment": enroll,
            "glossary": glossary,
            "prompt_version": version,
            "content_context": context,
            "custom_prompt": custom,
        }
        if raw_allow_others is not None:
            options_dict["allow_others"] = raw_allow_others
        if active_speakers:
            options_dict["active_speakers"] = active_speakers
        job = {
            "id": job_id,
            "state": "queued",
            "created": time.time(),
            "started": None,
            "finished": None,
            "media_upload": upload_id,
            "media_name": str(body.get("media_name", media.name))[:120],
            "options": options_dict,
            "env": jc.job_environment(
                gpath,
                version,
                context,
                custom,
                allow_others=raw_allow_others,
                active_speakers=active_speakers,
            ),
            "run_dir": "runs/experiments/WEBUI-" + job_id,
            "attempts": 0,
            "error": None,
        }
        if glossary == "default":
            job["env"]["KOEAXIS_GLOSSARY"] = ""  # Use the selected preset's built-in glossary.
        if created_by:
            job["created_by"] = str(created_by)
        self.save(job)
        self.wake.set()
        return job

    def cancel(self, job_id):
        with self.lock:
            job = self.load(job_id)
            if job is None:
                return None
            if job["state"] == "queued":
                job.update(state="cancelled", finished=time.time())
                self.save(job)
            elif job["state"] == "running":
                job["cancel_requested"] = True
                self.save(job)
                proc = self.procs.get(job_id)
                if proc is not None:
                    self.kill(proc)
            return job

    def retry(self, job_id):
        with self.lock:
            job = self.load(job_id)
            if job is None:
                return None
            if job["state"] not in ("failed", "cancelled"):
                raise jc.OptionError("not_retryable")
            if not (self.uploads / job["media_upload"]).is_dir():
                raise jc.OptionError("audio_expired")
            job.update(state="queued", error=None, finished=None, started=None, cancel_requested=False)
            self.save(job)
            self.wake.set()
            return job

    def delete(self, job_id):
        with self.lock:
            job = self.load(job_id)
            if job is None:
                return False
            if job["state"] in ("queued", "running"):
                raise jc.OptionError("job_active")
            self.remove_job(job)
            return True

    def remove_job(self, job):
        shutil.rmtree(self.root / job["run_dir"], ignore_errors=True)
        shutil.rmtree(self.root / (job["run_dir"] + ".prev"), ignore_errors=True)
        shutil.rmtree(self.uploads / job["media_upload"], ignore_errors=True)
        for suffix in (".json", ".config.json", ".log"):
            (self.jobs_dir / (job["id"] + suffix)).unlink(missing_ok=True)

    @staticmethod
    def kill(proc):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (OSError, AttributeError):
            proc.terminate()

    def worker(self):
        last_cleanup = 0
        while True:
            self.wake.wait(30)
            self.wake.clear()
            try:
                while True:
                    queued = [j for j in self.all_jobs() if j["state"] == "queued"]
                    if not queued:
                        break
                    self.run(min(queued, key=lambda j: j["created"]))
                if time.time() - last_cleanup > 600:
                    last_cleanup = time.time()
                    self.cleanup()
            except Exception as exc:
                print("worker error:", type(exc).__name__, file=sys.stderr, flush=True)

    def seed_args(self):
        files = list(self.cache.glob("*.json"))
        if not files:
            seed = self.root / "runs/experiments/seed-cache-run3"
            if seed.is_dir():
                for f in seed.glob("*.json"):
                    shutil.copy2(f, self.cache / f.name)
        return ["--seed-cloud-cache", str(self.cache)] if any(self.cache.glob("*.json")) else []

    def run(self, job):
        job_id = job["id"]
        out = self.root / job["run_dir"]
        prev = self.root / (job["run_dir"] + ".prev")
        config_path = self.jobs_dir / (job_id + ".config.json")
        with self.lock:
            fresh = self.load(job_id)
            if not fresh or fresh.get("state") != "queued":
                return
            job = fresh
            job.update(
                state="running",
                started=time.time(),
                attempts=job["attempts"] + 1,
                error=None,
                cancel_requested=False,
            )
            self.save(job)
        shutil.rmtree(prev, ignore_errors=True)
        resume_args = []
        if (out / "fixed-chain-state.json").is_file() and not out.is_symlink():
            os.replace(out, prev)
            resume_args = ["--resume-from", str(prev)]
        else:
            shutil.rmtree(out, ignore_errors=True)
        spawn_error = None
        if self.host_runner is not None:
            try:
                code = int(self.host_runner(job, config_path, out))
            except Exception as exc:
                code = -1
                spawn_error = type(exc).__name__
        else:
            cmd = [
                self.python,
                "-B",
                self.launch,
                "--config",
                str(config_path),
                "--output",
                job["run_dir"],
                "--execute",
                *self.seed_args(),
                *resume_args,
                *self.extra_args,
            ]
            env = dict(os.environ)
            # An empty WebUI preset must not inherit a station preset from the server.
            env.pop("OPT54_CONTENT_CONTEXT", None)
            for k, v in self.llm_routes.build_runtime_env(os.environ).items():
                if v == "":
                    env.pop(k, None)
                else:
                    env[k] = v
            env.update(job["env"])
            proc = None
            try:
                with open(self.jobs_dir / (job_id + ".log"), "ab") as log:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=self.root,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    with self.lock:
                        self.procs[job_id] = proc
                        if (self.load(job_id) or {}).get("cancel_requested"):
                            self.kill(proc)
                    code = proc.wait()
            except Exception as exc:
                code = -1
                spawn_error = type(exc).__name__
            finally:
                with self.lock:
                    self.procs.pop(job_id, None)
        self.harvest_cache(out)
        with self.lock:
            job = self.load(job_id)
            if job is None:
                return
            state = "completed" if code == 0 and (out / RESULT_FILES["srt"]).is_file() else "failed"
            if job.get("cancel_requested"):
                state = "cancelled"
            if state == "completed":
                shutil.rmtree(prev, ignore_errors=True)
            error_msg = (
                None
                if state == "completed"
                else (
                    job.get("error")
                    or spawn_error
                    or self._extract_job_error(self.jobs_dir / (job_id + ".log"), code)
                )
            )
            job.update(
                state=state,
                finished=time.time(),
                exit_code=code,
                error=error_msg,
            )
            self.save(job)

    @staticmethod
    def _extract_job_error(log_path, code):
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return "exit_%s" % code
        for line in reversed(lines[-20:]):
            text = line.strip()
            if not text.startswith("{"):
                continue
            try:
                obj = json.loads(text)
            except (ValueError, TypeError):
                continue
            if isinstance(obj, dict) and obj.get("mode") == "execute" and obj.get("status") == "failed":
                category = str(obj.get("category") or "").strip()
                if category == "NoSpeechDetected":
                    return "no_speech_detected"
                if category:
                    return category
        return "exit_%s" % code

    def harvest_cache(self, out):
        src = out / "work" / "cloud-asr-cache"
        if src.is_dir():
            for f in src.glob("*.json"):
                if re.fullmatch(r"[0-9a-f]{64}\.json", f.name) and not (self.cache / f.name).exists():
                    try:
                        cached = json.loads(f.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if isinstance(cached, dict) and cached.get("imputed") == "service_no_words_failure":
                        continue
                    shutil.copy2(f, self.cache / f.name)

    def cleanup(self, *, orphan_ttl_s=None):
        now = time.time()
        all_jobs = self.all_jobs()
        jobs = sorted(
            (j for j in all_jobs if j["state"] in FINISHED),
            key=lambda j: j["finished"] or 0,
        )
        for job in jobs[: -self.keep] if self.keep else jobs:
            self.remove_job(job)
        for job in jobs[-self.keep :] if self.keep else []:
            if (job["finished"] or now) + self.ttl < now:
                run = self.root / job["run_dir"]
                if run.is_dir():
                    for p in run.rglob("*"):
                        if p.is_file() and not p.is_symlink() and p.suffix.lower() in AUDIO_EXT:
                            p.unlink(missing_ok=True)
                shutil.rmtree(self.root / (job["run_dir"] + ".prev"), ignore_errors=True)
                shutil.rmtree(self.uploads / job["media_upload"], ignore_errors=True)
        # Reclaim orphan upload directories (abandoned uploads or interrupted enrollment builds).
        referenced = {j.get("media_upload") for j in self.all_jobs() if j.get("media_upload")}
        eff_orphan_ttl = (
            float(orphan_ttl_s)
            if orphan_ttl_s is not None
            else (min(float(self.ttl), 7200.0) if self.ttl > 0 else 7200.0)
        )
        if self.uploads.is_dir():
            for udir in self.uploads.iterdir():
                if not udir.is_dir() or udir.is_symlink() or udir.name in referenced:
                    continue
                try:
                    mtimes = [udir.stat().st_mtime]
                    for child in udir.iterdir():
                        mtimes.append(child.stat().st_mtime)
                    newest = max(mtimes)
                except OSError:
                    continue
                if newest + eff_orphan_ttl < now:
                    shutil.rmtree(udir, ignore_errors=True)

    def view(self, job):
        view = {
            k: job.get(k)
            for k in (
                "id",
                "state",
                "created",
                "started",
                "finished",
                "media_name",
                "options",
                "attempts",
                "error",
                "created_by",
            )
        }
        view["audio_available"] = (self.uploads / job["media_upload"]).is_dir()
        if job["state"] == "queued":
            with self.lock:
                queue = sorted((j for j in self.all_jobs() if j["state"] == "queued"), key=lambda j: j["created"])
                queued_ids = [j["id"] for j in queue]
                if job["id"] in queued_ids:
                    view["queue_position"] = queued_ids.index(job["id"]) + 1
                else:
                    fresh = self.load(job["id"])
                    if isinstance(fresh, dict):
                        view["state"] = fresh.get("state", view["state"])
                        view["started"] = fresh.get("started", view["started"])
        if view["state"] == "completed":
            q = self.root / job["run_dir"] / "work" / "final_quality.json"
            try:
                data = json.loads(q.read_text(encoding="utf-8"))
                view["quality"] = {k: data[k] for k in ("status", "overall", "verdict") if k in data} or None
            except (OSError, ValueError):
                view["quality"] = None
        return view

    def media_duration(self, config):
        media = config.get("config", {}).get("media")
        if not isinstance(media, str) or not media:
            return None
        path = Path(media)
        if not path.is_absolute():
            path = self.root / path
        try:
            stat = path.stat()
            key = (str(path), stat.st_size, stat.st_mtime_ns)
        except OSError:
            return None
        with self.lock:
            if key not in self.media_probe_cache:
                try:
                    result = subprocess.run(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-show_entries",
                            "format=duration",
                            "-of",
                            "default=noprint_wrappers=1:nokey=1",
                            str(path),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=True,
                    )
                    duration = ps.positive(result.stdout.strip())
                except (OSError, subprocess.SubprocessError, ValueError):
                    duration = None
                if len(self.media_probe_cache) >= 128:
                    self.media_probe_cache.clear()
                self.media_probe_cache[key] = duration
            return self.media_probe_cache[key]

    def progress(self, job):
        if job["state"] == "queued":
            return {"run_status": "queued", **self.view(job)}
        run = self.root / job["run_dir"]
        marker = run / "launch-options.json"
        started = job.get("started") or (marker.stat().st_mtime if marker.exists() else time.time())
        state = job["state"] if job["state"] in FINISHED else None
        now = job["finished"] if job["state"] in FINISHED and job.get("finished") else time.time()
        config = ps.read_json(self.jobs_dir / (job["id"] + ".config.json"))
        duration, _ = ps.media_info(run, config)
        if duration is None:
            duration = self.media_duration(config)
        snap = ps.build_task_progress_snapshot(
            run,
            started_at=started,
            now=now,
            run_state=state,
            duration=duration,
            config=config,
        )
        cur = snap.get("current")
        snap["cloud_upload"] = bool(
            cur and cur["name"] == "transcribe" and job["state"] == "running" and cur["elapsed_s"] > 20
        )
        return snap

    def export_result_payload(self, job, file_key, *, lang="bilingual", audio_mode="full"):
        if file_key not in RESULT_FILES:
            raise FileNotFoundError("result_not_found")
        if file_key == "review_bundle":
            norm_audio = str(audio_mode or "full").strip().lower()
            try:
                payload, suffix = resolve_export_payload(
                    self.root / job["run_dir"], file_key, audio_mode=norm_audio
                )
            except ValueError as exc:
                raise jc.OptionError(str(exc)) from None
            tag = "-lite" if norm_audio == "none" else ""
            return payload, f"review-bundle-{job['id']}{tag}{suffix}"
        norm_lang = str(lang or "bilingual").strip().lower()
        try:
            payload, suffix = resolve_export_payload(self.root / job["run_dir"], file_key, lang=norm_lang)
        except ValueError as exc:
            raise jc.OptionError(str(exc)) from None
        filename = (
            f"subtitles-{job['id']}{suffix}"
            if norm_lang == "bilingual"
            else f"subtitles-{job['id']}-{norm_lang}{suffix}"
        )
        return payload, filename

    def export_result(self, job, file_key, *, lang="bilingual", audio_mode="full"):
        payload, filename = self.export_result_payload(job, file_key, lang=lang, audio_mode=audio_mode)
        return (payload.read_bytes() if isinstance(payload, Path) else payload), filename

    def build_enrollment(self, body, *, runner=None):
        if not isinstance(body, dict):
            raise jc.OptionError("bad_request")
        safe = jc.safe_name(str(body.get("name") or ""))
        if not safe.lower().endswith(".json"):
            raise jc.OptionError("bad_extension")
        dest = self.lib / "enrollment" / safe
        if dest.exists():
            raise jc.OptionError("name_exists")
        rows = body.get("members")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 12:
            raise jc.OptionError("enrollment_without_members")
        members_clips = {}
        used_uploads = []
        for row in rows:
            if not isinstance(row, dict):
                raise jc.OptionError("enrollment_bad_member")
            speaker = str(row.get("speaker") or "").strip()
            if not speaker or len(speaker) > 40 or "\x00" in speaker:
                raise jc.OptionError("enrollment_bad_member")
            upload_ids = row.get("upload_ids")
            if not isinstance(upload_ids, list) or not 1 <= len(upload_ids) <= 5:
                raise jc.OptionError("enrollment_bad_member")
            clips = []
            for uid in upload_ids:
                if not isinstance(uid, str) or not JOB_ID.fullmatch(uid):
                    raise jc.OptionError("bad_media_upload")
                udir = self.uploads / uid
                media = next((p for p in sorted(udir.glob("media.*")) if p.is_file()), None) if udir.is_dir() else None
                if media is None:
                    raise jc.OptionError("media_upload_not_found")
                clips.append(str(media))
                used_uploads.append(udir)
            members_clips[speaker] = clips

        tmp_dir = None
        try:
            tpl = self.template()["config"]
            tpl_enroll = str(tpl.get("enrollment") or "")
            weights = str(tpl.get("weights") or "")
            device = str(tpl.get("device") or "cpu")
            if not tpl_enroll or not Path(tpl_enroll).is_file():
                raise jc.OptionError("template_enrollment_missing")
            if not weights or not Path(weights).is_file():
                raise jc.OptionError("speaker_weights_missing")

            tmp_dir = self.web / ("enroll-build-" + secrets.token_hex(4))
            tmp_dir.mkdir(parents=True, exist_ok=True)
            stage_out = tmp_dir / safe
            spec_path = tmp_dir / "spec.json"
            spec = {
                "template": tpl_enroll,
                "weights": weights,
                "output": str(stage_out),
                "members": members_clips,
            }
            spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
            if runner is not None:
                proc = runner(spec_path, stage_out, device)
            else:
                proc = subprocess.run(
                    [
                        self.python,
                        "-B",
                        "-m",
                        "modules.official.stage_speaker.enrollment_builder",
                        "--spec",
                        str(spec_path),
                        "--device",
                        device,
                    ],
                    cwd=self.root,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=300,
                    check=False,
                )
            if proc.returncode != 0 or not stage_out.is_file():
                raise jc.OptionError("enrollment_build_failed")
            info = jc.validate_enrollment(jc.load_json(stage_out), self.default_enrollment())
            os.replace(stage_out, dest)
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            for udir in used_uploads:
                shutil.rmtree(udir, ignore_errors=True)
        return {"name": dest.name, "label": dest.name, **info}
