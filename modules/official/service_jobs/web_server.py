"""KoeAxis WebUI backend: stdlib HTTP/TLS entrypoint backed by official `service_jobs`."""
import argparse
import hmac
import json
import os
import subprocess
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from modules.official.observe import progress_snapshot as ps
from modules.official.service_jobs import jobconfig as jc
from modules.official.service_jobs.auth_store import RateLimitError
from modules.official.service_jobs.jobs_service import (
    AUDIO_EXT,
    DEFAULT_GLOSSARY,
    FINISHED,
    JOB_ID,
    LIMITS,
    MEDIA_EXT,
    RESULT_FILES,
    App,
)

HERE = Path(__file__).resolve().parent


class Handler(BaseHTTPRequestHandler):
    app = None
    server_version = "KoeAxisWebUI"
    timeout = 120

    def setup(self):
        self.request.settimeout(20)
        if hasattr(self.request, "do_handshake"):
            self.request.do_handshake()
        super().setup()

    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def raw_credential(self):
        got = self.headers.get("Authorization", "")
        return got[7:].strip() if got.startswith("Bearer ") else self.headers.get("X-Token", "").strip()

    def client_ip(self):
        peer = self.client_address[0] if self.client_address else "local"
        if peer in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            fwd = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            if fwd:
                return fwd
        return peer

    def authorized(self):
        return self.app.auth.authenticate(self.raw_credential()) is not None

    def _read_json(self, max_bytes=1 << 20):
        raw_len = int(self.headers.get("Content-Length", "0") or 0)
        body = json.loads(self.rfile.read(min(max(0, raw_len), max_bytes)))
        if not isinstance(body, dict):
            raise ValueError("json_object_required")
        return body

    def route(self, method):
        url = urllib.parse.urlsplit(self.path)
        parts = [urllib.parse.unquote(p) for p in url.path.strip("/").split("/")]
        query = urllib.parse.parse_qs(url.query)
        if method == "GET" and url.path in ("/", "/index.html"):
            return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if method == "GET" and url.path == "/koeaxis-progress.js":
            return self.send(200, (HERE / "koeaxis-progress.js").read_bytes(), "text/javascript; charset=utf-8")
        if parts[0] != "api":
            return self.send(404, {"error": "not_found"})
        app = self.app
        ip = self.client_ip()
        try:
            if parts[1:] == ["auth", "status"] and method == "GET":
                return self.send(200, app.auth.status())
            if parts[1:] == ["auth", "login"] and method == "POST":
                body = self._read_json()
                return self.send(200, app.auth.login(body.get("username"), body.get("password"), client_ip=ip))
            if parts[1:] == ["auth", "register"] and method == "POST":
                body = self._read_json()
                return self.send(
                    200,
                    app.auth.register(body.get("username"), body.get("password"), body.get("invite_code"), client_ip=ip),
                )
            if parts[1:] == ["auth", "logout"] and method == "POST":
                app.auth.logout(self.raw_credential())
                return self.send(200, {"ok": True})

            cred = self.raw_credential()
            principal = app.auth.authenticate(cred)
            if principal is None:
                if cred:
                    app.auth.limiter.check(ip)
                    app.auth.limiter.record_failure(ip)
                return self.send(401, {"error": "unauthorized"})

            if parts[1:] == ["auth", "me"] and method == "GET":
                return self.send(
                    200,
                    {
                        "user": {
                            k: principal[k]
                            for k in ("username", "display_name", "role", "auth_type")
                        }
                    },
                )
            if parts[1:] == ["auth", "password"] and method == "POST":
                if principal["auth_type"] != "session":
                    raise jc.OptionError("session_required")
                body = self._read_json()
                new_tok = app.auth.change_password(
                    principal["username"],
                    body.get("old_password"),
                    body.get("new_password"),
                )
                return self.send(200, {"token": new_tok})
            if parts[1:3] == ["auth", "invites"]:
                if principal["role"] != "admin":
                    return self.send(403, {"error": "forbidden"})
                if len(parts) == 3 and method == "GET":
                    return self.send(200, app.auth.list_admin_summary())
                if len(parts) == 3 and method == "POST":
                    body = self._read_json()
                    return self.send(
                        200,
                        app.auth.create_invite(
                            principal["username"],
                            max_uses=body.get("max_uses", 1),
                            expires_hours=body.get("expires_hours", 168),
                            note=str(body.get("note") or ""),
                        ),
                    )
                if len(parts) == 4 and method == "DELETE":
                    return self.send(200, {"deleted": app.auth.revoke_invite(parts[3])})
            if parts[1:3] == ["admin", "llm-routes"]:
                if principal["role"] != "admin":
                    return self.send(403, {"error": "forbidden"})
                if len(parts) == 3 and method == "GET":
                    return self.send(200, app.llm_routes.public_view(os.environ))
                if len(parts) == 3 and method == "PUT":
                    app.llm_routes.update(self._read_json(), updated_by=principal["username"])
                    return self.send(200, app.llm_routes.public_view(os.environ))
                if len(parts) == 4 and parts[3] == "test" and method == "POST":
                    raw_len = int(self.headers.get("Content-Length", "0") or 0)
                    draft = self._read_json() if raw_len > 0 else None
                    return self.send(200, app.llm_routes.test_routes(os.environ, draft=draft))

            if parts[1:] == ["options"] and method == "GET":
                return self.send(200, app.options())
            if parts[1:] == ["upload"] and method == "PUT":
                vw_raw = query.get("video_w", [""])[0]
                vh_raw = query.get("video_h", [""])[0]
                video_size = None
                if vw_raw and vh_raw:
                    try:
                        video_size = (int(vw_raw), int(vh_raw))
                    except ValueError:
                        raise jc.OptionError("bad_video_size") from None
                result = app.upload(
                    query.get("kind", [""])[0],
                    query.get("name", [""])[0],
                    int(self.headers.get("Content-Length", "0")),
                    self.rfile,
                    video_size=video_size,
                )
                return self.send(200, result)
            if parts[1:] == ["enrollments", "build"] and method == "POST":
                return self.send(200, app.build_enrollment(self._read_json()))
            if parts[1:] == ["jobs"]:
                if method == "GET":
                    jobs = sorted(app.all_jobs(), key=lambda j: j["created"], reverse=True)
                    return self.send(200, {"jobs": [app.view(j) for j in jobs]})
                if method == "POST":
                    return self.send(200, app.view(app.create_job(self._read_json(), created_by=principal["username"])))
            if len(parts) >= 3 and parts[1] == "jobs":
                job = app.load(parts[2])
                if job is None:
                    return self.send(404, {"error": "job_not_found"})
                action = parts[3] if len(parts) > 3 else ""
                if method == "GET" and action == "":
                    return self.send(200, app.view(job))
                if method == "GET" and action == "progress":
                    return self.send(200, app.progress(job))
                if method == "GET" and action == "review":
                    return self.send(200, app.job_review(parts[2]))
                if method == "GET" and action == "clip":
                    wav = app.job_clip(parts[2], int(query.get("start_ms", ["-1"])[0]), int(query.get("end_ms", ["-1"])[0]))
                    return self.send(200, wav, "audio/wav")
                if method == "POST" and action == "cues":
                    body = self._read_json(max_bytes=2 << 20)
                    return self.send(200, app.update_job_cues(parts[2], body.get("edits"), edited_by=principal["username"]))
                if method == "GET" and action == "result":
                    key = query.get("file", ["srt"])[0]
                    lang = (query.get("lang", ["bilingual"])[0] or "bilingual").strip().lower()
                    audio = (query.get("audio", ["clips"])[0] or "clips").strip().lower()
                    if job["state"] != "completed" or key not in RESULT_FILES:
                        return self.send(404, {"error": "result_not_found"})
                    try:
                        data, filename = app.export_result(job, key, lang=lang, audio_mode=audio)
                    except FileNotFoundError:
                        return self.send(404, {"error": "result_not_found"})
                    ctype = "application/zip" if key == "review_bundle" else "application/octet-stream"
                    return self.send(
                        200,
                        data,
                        ctype,
                        {"Content-Disposition": f'attachment; filename="{filename}"'},
                    )
                if method == "POST" and action == "cancel":
                    return self.send(200, app.view(app.cancel(parts[2])))
                if method == "POST" and action == "retry":
                    return self.send(200, app.view(app.retry(parts[2])))
                if method == "DELETE" and action == "":
                    app.delete(parts[2])
                    return self.send(200, {"deleted": True})
            return self.send(404, {"error": "not_found"})
        except RateLimitError as exc:
            return self.send(429, {"error": str(exc)})
        except FileNotFoundError:
            return self.send(404, {"error": "not_found"})
        except (ValueError, KeyError, TypeError) as exc:
            code = str(exc) if isinstance(exc, jc.OptionError) else "bad_request"
            return self.send(400, {"error": code})

    def do_GET(self):
        self.route("GET")

    def do_PUT(self):
        self.route("PUT")

    def do_POST(self):
        self.route("POST")

    def do_DELETE(self):
        self.route("DELETE")


class _TLSServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    ssl_context = None

    def get_request(self):
        sock, addr = self.socket.accept()
        if self.ssl_context is not None:
            sock = self.ssl_context.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
        return sock, addr

    def handle_error(self, request, client_address):
        pass


def make_server(app, host="127.0.0.1", port=8787, tls_cert=None, tls_key=None):
    handler = type("BoundHandler", (Handler,), {"app": app})
    server = _TLSServer((host, port), handler)
    if tls_cert:
        import ssl

        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(tls_cert, tls_key)
        server.ssl_context = ctx
    return server


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/opt/koeaxis")
    ap.add_argument("--host", default="127.0.0.1", help="bind address; 0.0.0.0 only together with --tls-cert")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--tls-cert")
    ap.add_argument("--tls-key")
    ap.add_argument("--token-file", default="/etc/koeaxis/webui.token")
    ap.add_argument("--ttl-hours", type=float, default=float(os.environ.get("KOEAXIS_AUDIO_TTL_HOURS", "24")))
    ap.add_argument("--keep", type=int, default=5)
    args = ap.parse_args()
    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    if len(token) < 24:
        sys.exit("token too short")
    if args.host not in ("127.0.0.1", "::1", "localhost") and not (args.tls_cert and args.tls_key):
        sys.exit("non-loopback bind requires --tls-cert and --tls-key")
    app = App(args.root, token, args.ttl_hours, args.keep)
    make_server(app, args.host, args.port, args.tls_cert, args.tls_key).serve_forever()


__all__ = [
    "AUDIO_EXT",
    "App",
    "DEFAULT_GLOSSARY",
    "FINISHED",
    "Handler",
    "JOB_ID",
    "LIMITS",
    "MEDIA_EXT",
    "RESULT_FILES",
    "_TLSServer",
    "jc",
    "main",
    "make_server",
    "ps",
    "subprocess",
]

if __name__ == "__main__":
    main()
