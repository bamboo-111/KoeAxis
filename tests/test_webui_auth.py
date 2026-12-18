"""Offline tests for invite-gated registration, login, sessions, invites, and shared team attribution."""
from __future__ import annotations

import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/server/webui"))
sys.path.insert(0, str(ROOT / "tools/server"))
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
from modules.official.service_jobs.auth_store import AuthRateLimiter, AuthStore  # noqa: E402

MASTER_TOKEN = "master-token-" + ("k" * 24)
STUB = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "a = sys.argv[1:]\n"
    "out = Path(a[a.index('--output') + 1])\n"
    "(out / 'work/export').mkdir(parents=True, exist_ok=True)\n"
    "(out / 'work/progress.json').write_text(json.dumps({'status': 'completed', 'done': 12}), encoding='utf-8')\n"
    "(out / 'work/export/subtitles.srt').write_text('1\\n00:00:00,000 --> 00:00:01,000\\nhi\\n', encoding='utf-8')\n"
    "(out / 'work/export/subtitles.ass').write_text('[Script Info]\\n', encoding='utf-8')\n"
    "(out / 'work/normalized_segments.json').write_text(json.dumps({"
    "'1': {'start_time': 0, 'end_time': 1000, 'original_subtitle': 'テスト', 'translated_subtitle': '测试', 'speaker': 'A'}"
    "}), encoding='utf-8')\n"
    "(out / 'work/final_quality.json').write_text(json.dumps({'status': 'PASS'}), encoding='utf-8')\n"
)


class _Env:
    def __init__(self, test: unittest.TestCase) -> None:
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR"))
        test.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for d in ("runs/experiments", "library/enrollment", "library/glossary"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        enr = self.root / "default.json"
        enr.write_text(
            json.dumps({"model": "redimnet_m", "weights": "w.pt", "win": 0.75, "hop": 0.4, "members": {"A": [1.0, 0.0]}}),
            encoding="utf-8",
            newline="\n",
        )
        self.stub = self.root / "stub.py"
        self.stub.write_text(STUB, encoding="utf-8", newline="\n")
        (self.root / "job-config.json").write_text(
            json.dumps({"config": {"media": "/m", "enrollment": str(enr)}, "plan_id": "P"}),
            encoding="utf-8",
            newline="\n",
        )
        self.app = server.App(self.root, MASTER_TOKEN, launch=str(self.stub))
        self.srv = server.make_server(self.app, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        # unittest cleanups run in reverse: stop serve_forever before closing its socket.
        test.addCleanup(self.srv.server_close)
        test.addCleanup(self.srv.shutdown)

    def req(self, method: str, path: str, body: dict | bytes | None = None, *, token: str | None = None, headers: dict | None = None):
        hdrs = dict(headers or {})
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        raw = body
        if isinstance(body, dict):
            raw = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request(method, path, raw, hdrs)
            r = c.getresponse()
            data = r.read()
            try:
                parsed = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                parsed = data
            return r.status, parsed
        finally:
            c.close()

    def upload_media(self, token: str, name: str = "ep.mp3") -> str:
        code, res = self.req("PUT", f"/api/upload?kind=media&name={name}", b"fake-audio", token=token)
        assert code == 200, (code, res)
        return res["upload_id"]


class WebUIAuthTests(unittest.TestCase):
    def test_bootstrap_invite_flow_team_attribution_and_password_rotation(self):
        env = _Env(self)

        # 1. Uninitialized state rejects wrong invite, bootstraps first admin via master token
        code, st = env.req("GET", "/api/auth/status")
        self.assertEqual(code, 200)
        self.assertFalse(st["initialized"])
        self.assertEqual(st["user_count"], 0)

        self.assertEqual(env.req("GET", "/api/auth/me")[0], 401)
        code, bad = env.req("POST", "/api/auth/register", {"username": "alice", "password": "password123", "invite_code": "KX-XXXX-XXXX"})
        self.assertEqual(code, 400)
        self.assertEqual(bad["error"], "invalid_invite")

        code, admin_reg = env.req(
            "POST",
            "/api/auth/register",
            {"username": "alice", "password": "password123", "invite_code": MASTER_TOKEN},
        )
        self.assertEqual(code, 200, admin_reg)
        admin_tok = admin_reg["token"]
        self.assertEqual(admin_reg["user"]["role"], "admin")
        self.assertTrue(env.req("GET", "/api/auth/status")[1]["initialized"])

        # Master token still authenticates as admin
        code, master_me = env.req("GET", "/api/auth/me", token=MASTER_TOKEN)
        self.assertEqual(code, 200)
        self.assertEqual(master_me["user"]["role"], "admin")
        self.assertEqual(master_me["user"]["auth_type"], "master_token")

        # 2. Admin creates 1-use invite; member registers; second use rejected
        code, inv = env.req("POST", "/api/auth/invites", {"max_uses": 1, "expires_hours": 24, "note": "translator"}, token=admin_tok)
        self.assertEqual(code, 200, inv)
        inv_code = inv["code"]
        self.assertTrue(inv_code.startswith("KX-"))

        code, bob_reg = env.req(
            "POST",
            "/api/auth/register",
            {"username": "bob", "password": "bobpassword9", "invite_code": inv_code.lower()},
        )
        self.assertEqual(code, 200, bob_reg)
        bob_tok = bob_reg["token"]
        self.assertEqual(bob_reg["user"]["role"], "member")

        # Re-using 1-use invite fails; non-admin cannot inspect or create invites (403)
        code, exhausted = env.req("POST", "/api/auth/register", {"username": "carol", "password": "carolpassword9", "invite_code": inv_code})
        self.assertEqual(code, 400)
        self.assertEqual(exhausted["error"], "invalid_invite")
        self.assertEqual(env.req("GET", "/api/auth/invites", token=bob_tok)[0], 403)
        self.assertEqual(env.req("POST", "/api/auth/invites", {"max_uses": 1}, token=bob_tok)[0], 403)

        # Admin sees invite marked inactive and both users in summary; can create & revoke invite
        summary = env.req("GET", "/api/auth/invites", token=admin_tok)[1]
        self.assertEqual([u["username"] for u in summary["users"]], ["alice", "bob"])
        self.assertFalse(summary["invites"][0]["active"])
        inv2 = env.req("POST", "/api/auth/invites", {"max_uses": 3}, token=admin_tok)[1]
        self.assertEqual(env.req("DELETE", f"/api/auth/invites/{inv2['code']}", token=admin_tok)[1], {"deleted": True})
        self.assertEqual(env.req("POST", "/api/auth/register", {"username": "carol", "password": "carolpassword9", "invite_code": inv2["code"]})[0], 400)

        # 3. Shared team workspace: admins see the creator but cannot edit completed subtitles.
        up = env.upload_media(bob_tok)
        code, job = env.req("POST", "/api/jobs", {"media_upload": up, "confirm_cost": True}, token=bob_tok)
        self.assertEqual(code, 200, job)
        self.assertEqual(job["created_by"], "bob")

        deadline = time.time() + 10
        while time.time() < deadline:
            cur = env.req("GET", f"/api/jobs/{job['id']}", token=admin_tok)[1]
            if cur["state"] == "completed":
                break
            time.sleep(0.05)
        self.assertEqual(cur["state"], "completed")

        code, edit_res = env.req(
            "POST",
            f"/api/jobs/{job['id']}/cues",
            {"edits": [{"id": "1", "translated_subtitle": "人工校对"}]},
            token=admin_tok,
        )
        self.assertEqual(code, 404, edit_res)
        jobs_list = env.req("GET", "/api/jobs", token=bob_tok)[1]["jobs"]
        self.assertEqual(jobs_list[0]["created_by"], "bob")
        self.assertNotIn("edited_by", jobs_list[0])

        # 4. Change password revokes old session and issues new valid session; logout revokes current session
        code, pw_res = env.req(
            "POST",
            "/api/auth/password",
            {"old_password": "bobpassword9", "new_password": "newbobpassword9"},
            token=bob_tok,
        )
        self.assertEqual(code, 200, pw_res)
        bob_new_tok = pw_res["token"]
        self.assertEqual(env.req("GET", "/api/auth/me", token=bob_tok)[0], 401)
        self.assertEqual(env.req("GET", "/api/auth/me", token=bob_new_tok)[0], 200)

        self.assertEqual(env.req("POST", "/api/auth/login", {"username": "bob", "password": "bobpassword9"})[0], 400)
        code, bob_login = env.req("POST", "/api/auth/login", {"username": "bob", "password": "newbobpassword9"})
        self.assertEqual(code, 200, bob_login)
        bob_login_tok = bob_login["token"]

        self.assertEqual(env.req("POST", "/api/auth/logout", token=bob_login_tok)[0], 200)
        self.assertEqual(env.req("GET", "/api/auth/me", token=bob_login_tok)[0], 401)

    def test_rate_limit_blocks_after_10_failed_logins(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as td:
            store = AuthStore(Path(td) / "auth.json", MASTER_TOKEN, rate_limiter=AuthRateLimiter(max_attempts=3, window_s=60))
            for _ in range(3):
                with self.assertRaises(ValueError):
                    store.login("nobody", "wrongpass", client_ip="1.2.3.4")
            with self.assertRaises(Exception) as ctx:
                store.login("nobody", "wrongpass", client_ip="1.2.3.4")
            self.assertEqual(str(ctx.exception), "too_many_attempts")

        env = _Env(self)
        env.req("POST", "/api/auth/register", {"username": "alice", "password": "password123", "invite_code": MASTER_TOKEN})
        for _ in range(10):
            code, _ = env.req(
                "POST",
                "/api/auth/login",
                {"username": "alice", "password": "wrong-password"},
                headers={"X-Forwarded-For": "203.0.113.9"},
            )
            self.assertEqual(code, 400)
        code, limited = env.req(
            "POST",
            "/api/auth/login",
            {"username": "alice", "password": "password123"},
            headers={"X-Forwarded-For": "203.0.113.9"},
        )
        self.assertEqual(code, 429)
        self.assertEqual(limited["error"], "too_many_attempts")

    def test_auth_store_rejects_bool_expires_hours_and_nonfinite_expiry_or_user_key(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as td:
            auth_path = Path(td) / "auth.json"
            store = AuthStore(auth_path, MASTER_TOKEN)
            with self.assertRaises(ValueError):
                store.create_invite("admin", expires_hours=True)
            reg = store.register("bob", "bobpassword9", MASTER_TOKEN)
            tok = reg["token"]
            data = json.loads(auth_path.read_text(encoding="utf-8"))
            sid = next(iter(data["sessions"]))
            data["sessions"][sid]["expires_at"] = float("nan")
            data["sessions"]["bad_user_key"] = {"user_key": ["not-a-str"], "expires_at": time.time() + 3600}
            data["invites"]["KX-NAN0-0001"] = {
                "code": "KX-NAN0-0001",
                "expires_at": float("nan"),
                "max_uses": 1,
                "used_count": 0,
            }
            auth_path.write_text(json.dumps(data), encoding="utf-8")
            self.assertIsNone(store.authenticate(tok))
            with self.assertRaises(ValueError):
                store.register("carol", "carolpassword9", "KX-NAN0-0001")


if __name__ == "__main__":
    unittest.main()
