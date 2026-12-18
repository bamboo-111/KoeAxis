"""Zero-dependency stdlib auth store (invite-gated registration, scrypt passwords, sessions)."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import threading
import time
from collections import deque
from pathlib import Path

from modules.official.service_jobs import jobconfig as jc

USERNAME_RE = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff][A-Za-z0-9_.\-\u4e00-\u9fff]{1,23}\Z")
RESERVED_USERNAMES = frozenset({"admin-token", "system", "token"})
INVITE_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
MAX_INVITE_USES = 50
MAX_INVITE_HOURS = 720.0
DEFAULT_SESSION_DAYS = 30.0
SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_MAXMEM = 32 * 1024 * 1024


class RateLimitError(jc.OptionError):
    """Raised when an authentication client exceeds its failure budget."""


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    raw = password.encode("utf-8")
    if hasattr(hashlib, "scrypt"):
        dk = hashlib.scrypt(
            raw,
            salt=salt,
            n=SCRYPT_N,
            r=SCRYPT_R,
            p=SCRYPT_P,
            maxmem=SCRYPT_MAXMEM,
            dklen=32,
        )
        return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${dk.hex()}"
    rounds = 200_000
    dk = hashlib.pbkdf2_hmac("sha256", raw, salt, rounds, dklen=32)
    return f"pbkdf2_sha256${rounds}${salt.hex()}${dk.hex()}"


def _verify_password(password: str, encoded: str) -> bool:
    try:
        parts = encoded.split("$")
        raw = password.encode("utf-8")
        if parts[0] == "scrypt" and len(parts) == 6:
            n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
            salt = bytes.fromhex(parts[4])
            expected = bytes.fromhex(parts[5])
            actual = hashlib.scrypt(
                raw,
                salt=salt,
                n=n,
                r=r,
                p=p,
                maxmem=max(SCRYPT_MAXMEM, 256 * r * n),
                dklen=len(expected),
            )
            return hmac.compare_digest(actual, expected)
        if parts[0] == "pbkdf2_sha256" and len(parts) == 4:
            rounds = int(parts[1])
            salt = bytes.fromhex(parts[2])
            expected = bytes.fromhex(parts[3])
            actual = hashlib.pbkdf2_hmac("sha256", raw, salt, rounds, dklen=len(expected))
            return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False
    return False


class AuthRateLimiter:
    """Bounded per-IP sliding-window failure limiter."""

    def __init__(self, *, max_attempts: int = 10, window_s: float = 300.0, max_keys: int = 512) -> None:
        self.max_attempts = int(max_attempts)
        self.window_s = float(window_s)
        self.max_keys = int(max_keys)
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _prune(self, bucket: deque[float], now: float) -> None:
        cutoff = now - self.window_s
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def check(self, key: str, *, now: float | None = None) -> None:
        client = str(key or "local")
        now = time.time() if now is None else float(now)
        with self._lock:
            bucket = self._buckets.get(client)
            if not bucket:
                return
            self._prune(bucket, now)
            if not bucket:
                self._buckets.pop(client, None)
                return
            if len(bucket) >= self.max_attempts:
                raise RateLimitError("too_many_attempts")

    def record_failure(self, key: str, *, now: float | None = None) -> None:
        client = str(key or "local")
        now = time.time() if now is None else float(now)
        with self._lock:
            bucket = self._buckets.get(client)
            if bucket is None:
                if len(self._buckets) >= self.max_keys:
                    oldest = next(iter(self._buckets))
                    self._buckets.pop(oldest, None)
                bucket = deque()
                self._buckets[client] = bucket
            self._prune(bucket, now)
            bucket.append(now)

    def clear(self, key: str) -> None:
        client = str(key or "local")
        with self._lock:
            self._buckets.pop(client, None)


def _session_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _validate_username(username: str) -> tuple[str, str]:
    if not isinstance(username, str):
        raise jc.OptionError("invalid_username")
    cleaned = username.strip()
    if not USERNAME_RE.fullmatch(cleaned) or ".." in cleaned:
        raise jc.OptionError("invalid_username")
    key = cleaned.lower()
    if key in RESERVED_USERNAMES:
        raise jc.OptionError("invalid_username")
    return cleaned, key


def _validate_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < 8 or len(password) > 128 or "\x00" in password:
        raise jc.OptionError("weak_password")
    return password


class AuthStore:
    """File-backed team user, invite code, and session registry."""

    def __init__(
        self,
        path: Path | str,
        master_token: str,
        *,
        session_ttl_days: float = DEFAULT_SESSION_DAYS,
        rate_limiter: AuthRateLimiter | None = None,
    ) -> None:
        self.path = Path(path)
        self.master_token = str(master_token or "")
        self.session_ttl_s = float(session_ttl_days) * 86400.0
        self.limiter = rate_limiter or AuthRateLimiter()
        self.lock = threading.RLock()
        self._dummy_hash: str | None = None

    def _empty(self) -> dict:
        return {"version": 1, "users": {}, "sessions": {}, "invites": {}}

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    "version": 1,
                    "users": dict(data.get("users") or {}),
                    "sessions": dict(data.get("sessions") or {}),
                    "invites": dict(data.get("invites") or {}),
                }
        except (OSError, ValueError):
            pass
        return self._empty()

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{secrets.token_hex(4)}.tmp")
        payload = (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self.path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    @staticmethod
    def _is_expired(rec: object, now: float) -> bool:
        if not isinstance(rec, dict):
            return True
        try:
            exp = float(rec.get("expires_at", 0) or 0)
        except (TypeError, ValueError):
            return True
        return not math.isfinite(exp) or exp <= now

    def _prune_sessions(self, data: dict, now: float) -> bool:
        sessions = data["sessions"]
        stale = [sid for sid, rec in sessions.items() if self._is_expired(rec, now)]
        for sid in stale:
            sessions.pop(sid, None)
        return bool(stale)

    def _issue_session(self, data: dict, user_key: str, now: float) -> str:
        raw = "kxs_" + secrets.token_urlsafe(32)
        data["sessions"][_session_hash(raw)] = {
            "user_key": user_key,
            "created_at": now,
            "expires_at": now + self.session_ttl_s,
        }
        return raw

    def _dummy_verify(self, password: str) -> None:
        if self._dummy_hash is None:
            self._dummy_hash = _hash_password("koeaxis-timing-guard-placeholder")
        _verify_password(password, self._dummy_hash)

    def status(self) -> dict:
        with self.lock:
            data = self._load()
            return {
                "initialized": bool(data["users"]),
                "user_count": len(data["users"]),
                "allow_token_login": True,
            }

    def authenticate(self, credential: str) -> dict | None:
        cred = str(credential or "").strip()
        if not cred:
            return None
        if self.master_token and hmac.compare_digest(cred.encode("utf-8"), self.master_token.encode("utf-8")):
            return {
                "username": "admin",
                "display_name": "管理员(令牌)",
                "role": "admin",
                "auth_type": "master_token",
            }
        sid = _session_hash(cred)
        now = time.time()
        with self.lock:
            data = self._load()
            pruned = self._prune_sessions(data, now)
            sess = data["sessions"].get(sid)
            if not isinstance(sess, dict):
                if pruned:
                    self._save(data)
                return None
            user_key = sess.get("user_key")
            user = data["users"].get(user_key) if isinstance(user_key, str) else None
            if not isinstance(user, dict):
                data["sessions"].pop(sid, None)
                self._save(data)
                return None
            if pruned:
                self._save(data)
            return {
                "username": user["username"],
                "display_name": user["username"],
                "role": user["role"],
                "auth_type": "session",
                "session_hash": sid,
            }

    def register(self, username: str, password: str, invite_code: str, *, client_ip: str = "") -> dict:
        self.limiter.check(client_ip)
        cleaned, key = _validate_username(username)
        pw = _validate_password(password)
        code_raw = str(invite_code or "").strip()
        now = time.time()
        with self.lock:
            data = self._load()
            self._prune_sessions(data, now)
            if key in data["users"]:
                raise jc.OptionError("username_taken")
            used_invite_key = None
            if (
                code_raw
                and self.master_token
                and hmac.compare_digest(code_raw.encode("utf-8"), self.master_token.encode("utf-8"))
            ):
                role = "admin"
                invited_by = "webui.token"
            else:
                norm_code = code_raw.upper()
                inv = data["invites"].get(norm_code)
                if (
                    self._is_expired(inv, now)
                    or int(inv.get("used_count", 0) or 0) >= int(inv.get("max_uses", 0) or 0)
                ):
                    self.limiter.record_failure(client_ip, now=now)
                    raise jc.OptionError("invalid_invite")
                role = "member"
                invited_by = str(inv.get("created_by") or "admin")
                used_invite_key = norm_code
                inv["used_count"] = int(inv.get("used_count", 0) or 0) + 1
                used_by = list(inv.get("used_by") or [])
                used_by.append(cleaned)
                inv["used_by"] = used_by

            data["users"][key] = {
                "username": cleaned,
                "role": role,
                "password_hash": _hash_password(pw),
                "created_at": now,
                "invited_by": invited_by,
            }
            raw_token = self._issue_session(data, key, now)
            if used_invite_key is not None:
                data["invites"][used_invite_key] = inv
            self._save(data)
            self.limiter.clear(client_ip)
            return {
                "token": raw_token,
                "user": {
                    "username": cleaned,
                    "display_name": cleaned,
                    "role": role,
                    "auth_type": "session",
                },
            }

    def login(self, username: str, password: str, *, client_ip: str = "") -> dict:
        self.limiter.check(client_ip)
        key = str(username or "").strip().lower()
        pw = str(password or "")
        now = time.time()
        with self.lock:
            data = self._load()
            user = data["users"].get(key)
            if not isinstance(user, dict) or not pw or not _verify_password(pw, str(user.get("password_hash") or "")):
                if not isinstance(user, dict):
                    self._dummy_verify(pw or "invalid")
                self.limiter.record_failure(client_ip, now=now)
                raise jc.OptionError("bad_credentials")
            self._prune_sessions(data, now)
            raw_token = self._issue_session(data, key, now)
            self._save(data)
            self.limiter.clear(client_ip)
            return {
                "token": raw_token,
                "user": {
                    "username": user["username"],
                    "display_name": user["username"],
                    "role": user["role"],
                    "auth_type": "session",
                },
            }

    def logout(self, credential: str) -> bool:
        cred = str(credential or "").strip()
        if not cred:
            return False
        sid = _session_hash(cred)
        with self.lock:
            data = self._load()
            removed = data["sessions"].pop(sid, None) is not None
            if removed:
                self._save(data)
            return removed

    def change_password(self, username: str, old_password: str, new_password: str) -> str:
        key = str(username or "").strip().lower()
        old_pw = str(old_password or "")
        new_pw = _validate_password(new_password)
        now = time.time()
        with self.lock:
            data = self._load()
            user = data["users"].get(key)
            if not isinstance(user, dict) or not _verify_password(old_pw, str(user.get("password_hash") or "")):
                raise jc.OptionError("bad_credentials")
            user["password_hash"] = _hash_password(new_pw)
            for sid in [k for k, rec in data["sessions"].items() if isinstance(rec, dict) and rec.get("user_key") == key]:
                data["sessions"].pop(sid, None)
            self._prune_sessions(data, now)
            raw_token = self._issue_session(data, key, now)
            self._save(data)
            return raw_token

    def create_invite(
        self,
        created_by: str,
        *,
        max_uses: int = 1,
        expires_hours: float = 168.0,
        note: str = "",
    ) -> dict:
        if isinstance(max_uses, bool) or isinstance(expires_hours, bool):
            raise jc.OptionError("invalid_invite_options")
        try:
            uses = int(max_uses)
            hours = float(expires_hours)
        except (TypeError, ValueError):
            raise jc.OptionError("invalid_invite_options") from None
        if not (1 <= uses <= MAX_INVITE_USES) or not (1.0 <= hours <= MAX_INVITE_HOURS):
            raise jc.OptionError("invalid_invite_options")
        note_clean = str(note or "").replace("\x00", "").strip()[:80]
        now = time.time()
        with self.lock:
            data = self._load()
            for _ in range(16):
                part1 = "".join(secrets.choice(INVITE_ALPHABET) for _ in range(4))
                part2 = "".join(secrets.choice(INVITE_ALPHABET) for _ in range(4))
                code = f"KX-{part1}-{part2}"
                if code not in data["invites"]:
                    break
            else:
                raise jc.OptionError("invite_generation_failed")
            record = {
                "code": code,
                "created_by": str(created_by or "admin"),
                "created_at": now,
                "expires_at": now + hours * 3600.0,
                "max_uses": uses,
                "used_count": 0,
                "used_by": [],
                "note": note_clean,
            }
            data["invites"][code] = record
            self._save(data)
            return {**record, "active": True}

    def list_admin_summary(self) -> dict:
        now = time.time()
        with self.lock:
            data = self._load()
            invites = []
            for code, rec in data["invites"].items():
                if not isinstance(rec, dict):
                    continue
                expires_at = float(rec.get("expires_at", 0) or 0)
                used_count = int(rec.get("used_count", 0) or 0)
                max_uses = int(rec.get("max_uses", 0) or 0)
                invites.append(
                    {
                        "code": code,
                        "created_by": rec.get("created_by", ""),
                        "created_at": rec.get("created_at", 0),
                        "expires_at": expires_at,
                        "max_uses": max_uses,
                        "used_count": used_count,
                        "used_by": list(rec.get("used_by") or []),
                        "note": rec.get("note", ""),
                        "active": now < expires_at and used_count < max_uses,
                    }
                )
            invites.sort(key=lambda r: float(r.get("created_at") or 0), reverse=True)
            users = sorted(
                (
                    {
                        "username": u["username"],
                        "role": u["role"],
                        "created_at": u.get("created_at", 0),
                        "invited_by": u.get("invited_by", ""),
                    }
                    for u in data["users"].values()
                    if isinstance(u, dict)
                ),
                key=lambda u: float(u.get("created_at") or 0),
            )
            return {"invites": invites, "users": users}

    def revoke_invite(self, code: str) -> bool:
        norm = str(code or "").strip().upper()
        if not norm:
            return False
        with self.lock:
            data = self._load()
            existed = data["invites"].pop(norm, None) is not None
            if existed:
                self._save(data)
            return existed
