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

    def authorized(self):
        got = self.headers.get("Authorization", "")
        got = got[7:] if got.startswith("Bearer ") else self.headers.get("X-Token", "")
        return hmac.compare_digest(got.encode("utf-8"), self.app.token.encode("utf-8"))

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
        if not self.authorized():
            return self.send(401, {"error": "unauthorized"})
        app = self.app
        try:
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
                body = json.loads(
                    self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 1 << 20))
                )
                return self.send(200, app.build_enrollment(body))
            if parts[1:] == ["jobs"]:
                if method == "GET":
                    jobs = sorted(app.all_jobs(), key=lambda j: j["created"], reverse=True)
                    return self.send(200, {"jobs": [app.view(j) for j in jobs]})
                if method == "POST":
                    body = json.loads(
                        self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 1 << 20))
                    )
                    return self.send(200, app.view(app.create_job(body)))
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
                    body = json.loads(
                        self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 2 << 20))
                    )
                    return self.send(200, app.update_job_cues(parts[2], body.get("edits")))
                if method == "GET" and action == "result":
                    key = query.get("file", ["srt"])[0]
                    rel = RESULT_FILES.get(key)
                    file = app.root / job["run_dir"] / rel if rel else None
                    if job["state"] != "completed" or file is None or not file.is_file():
                        return self.send(404, {"error": "result_not_found"})
                    return self.send(
                        200,
                        file.read_bytes(),
                        "application/octet-stream",
                        {"Content-Disposition": 'attachment; filename="%s"' % ("subtitles-" + job["id"] + file.suffix)},
                    )
                if method == "POST" and action == "cancel":
                    return self.send(200, app.view(app.cancel(parts[2])))
                if method == "POST" and action == "retry":
                    return self.send(200, app.view(app.retry(parts[2])))
                if method == "DELETE" and action == "":
                    app.delete(parts[2])
                    return self.send(200, {"deleted": True})
            return self.send(404, {"error": "not_found"})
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
