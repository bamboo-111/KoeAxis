"""Admin-managed dual-mode LLM route & API key store for WebUI (failover + hot injection)."""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

from modules.official.provider_text_llm import gemini_native
from modules.official.provider_text_llm.telemetry import (
    RELAY_GEMINI_MODEL,
    gemini_root,
    is_accepted_gemini_model,
    scrub,
)
from modules.official.service_jobs import jobconfig as jc

DEFAULT_AISTUDIO_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_AISTUDIO_MODEL = "gemini-helium"
DEFAULT_AISTUDIO_CONCURRENCY = 6
DEFAULT_RELAY_CONCURRENCY = 4
VALID_MODES = ("failover", "aistudio_only", "relay_only")
MAX_TOTAL_SLOTS = 10
_SLOT_SUFFIXES = ("",) + tuple(f"_{i}" for i in range(1, 10))


def mask_key(key: str) -> str:
    raw = str(key or "").strip()
    if not raw:
        return ""
    if len(raw) <= 8:
        return raw[:2] + "••••"
    return raw[:4] + "••••" + raw[-4:]


def _clean_url(raw: Any, *, field_err: str = "invalid_llm_url") -> str:
    url = str(raw or "").strip().rstrip("/")
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise jc.OptionError(field_err)
    return url


def _clean_concurrency(raw: Any, default: int) -> int:
    if raw in (None, ""):
        return default
    if isinstance(raw, bool):
        raise jc.OptionError("invalid_llm_concurrency")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise jc.OptionError("invalid_llm_concurrency") from exc
    if not (1 <= val <= 16):
        raise jc.OptionError("invalid_llm_concurrency")
    return val


def _safe_loaded_concurrency(raw: Any, default: int) -> int:
    if isinstance(raw, bool):
        return default
    try:
        val = int(raw or default)
    except (TypeError, ValueError):
        return default
    return max(1, min(16, val))


def _clean_model(raw: Any, default: str) -> str:
    model = str(raw or "").strip() or default
    if not is_accepted_gemini_model(model):
        raise jc.OptionError("invalid_llm_model")
    return model


def _parse_keys_text(raw: Any) -> list[str]:
    text = str(raw or "")
    out: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[\s,;]+", text):
        k = part.strip()
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out[:9]


def _default_config() -> dict[str, Any]:
    return {
        "schema": 1,
        "mode": "failover",
        "aistudio": {
            "base_url": DEFAULT_AISTUDIO_BASE_URL,
            "model": DEFAULT_AISTUDIO_MODEL,
            "api_keys": [],
            "concurrency": DEFAULT_AISTUDIO_CONCURRENCY,
        },
        "relay": {
            "use_server_env": True,
            "base_url": "",
            "model": RELAY_GEMINI_MODEL,
            "api_key": "",
            "concurrency": DEFAULT_RELAY_CONCURRENCY,
        },
        "updated_at": 0.0,
        "updated_by": "",
    }


def _extract_server_relay(base_env: Mapping[str, str]) -> dict[str, Any]:
    """Locate existing non-AI-Studio relay settings inherited from server process env."""
    fallback_base = str(base_env.get("GEMINI_BASE_URL") or "").strip()
    fallback_model = str(base_env.get("GEMINI_MODEL") or "").strip() or RELAY_GEMINI_MODEL
    for suffix in _SLOT_SUFFIXES:
        key = str(base_env.get(f"GEMINI_API_KEY{suffix}") or "").strip()
        raw_base = str(base_env.get(f"GEMINI_BASE_URL{suffix}") or "").strip() or fallback_base
        if not key or not raw_base:
            continue
        if gemini_native.is_google_ai_studio_url(raw_base):
            continue
        model = str(base_env.get(f"GEMINI_MODEL{suffix}") or "").strip() or fallback_model
        raw_conc = str(base_env.get(f"GEMINI_CONCURRENCY{suffix}") or "").strip()
        try:
            conc = max(1, min(16, int(raw_conc))) if raw_conc else DEFAULT_RELAY_CONCURRENCY
        except ValueError:
            conc = DEFAULT_RELAY_CONCURRENCY
        return {
            "detected": True,
            "base_url": raw_base,
            "host": (urlparse(raw_base).netloc or "").lower(),
            "model": model,
            "api_key": key,
            "concurrency": conc,
        }
    return {
        "detected": False,
        "base_url": "",
        "host": "",
        "model": RELAY_GEMINI_MODEL,
        "api_key": "",
        "concurrency": DEFAULT_RELAY_CONCURRENCY,
    }


class LlmRoutesStore:
    """Thread-safe persisted store for WebUI-managed Gemini routes and API keys."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.lock = threading.RLock()

    def load(self) -> dict[str, Any]:
        with self.lock:
            base = _default_config()
            if not self.path.is_file():
                return base
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return base
            if not isinstance(raw, dict):
                return base
            mode = str(raw.get("mode") or "failover").strip()
            if mode in VALID_MODES:
                base["mode"] = mode
            ai_raw = raw.get("aistudio")
            if isinstance(ai_raw, dict):
                raw_keys = ai_raw.get("api_keys")
                keys_list = raw_keys if isinstance(raw_keys, list) else []
                base["aistudio"] = {
                    "base_url": str(ai_raw.get("base_url") or DEFAULT_AISTUDIO_BASE_URL).strip() or DEFAULT_AISTUDIO_BASE_URL,
                    "model": str(ai_raw.get("model") or DEFAULT_AISTUDIO_MODEL).strip() or DEFAULT_AISTUDIO_MODEL,
                    "api_keys": list(dict.fromkeys(str(k).strip() for k in keys_list if isinstance(k, str) and k.strip()))[:9],
                    "concurrency": _safe_loaded_concurrency(ai_raw.get("concurrency"), DEFAULT_AISTUDIO_CONCURRENCY),
                }
            rl_raw = raw.get("relay")
            if isinstance(rl_raw, dict):
                base["relay"] = {
                    "use_server_env": bool(rl_raw.get("use_server_env", True)),
                    "base_url": str(rl_raw.get("base_url") or "").strip(),
                    "model": str(rl_raw.get("model") or RELAY_GEMINI_MODEL).strip() or RELAY_GEMINI_MODEL,
                    "api_key": str(rl_raw.get("api_key") or "").strip(),
                    "concurrency": _safe_loaded_concurrency(rl_raw.get("concurrency"), DEFAULT_RELAY_CONCURRENCY),
                }
            try:
                base["updated_at"] = float(raw.get("updated_at") or 0.0)
            except (TypeError, ValueError):
                base["updated_at"] = 0.0
            base["updated_by"] = str(raw.get("updated_by") or "")
            return base

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{secrets.token_hex(4)}.tmp")
        payload = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self.path)
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _merge_update(self, current: dict[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise jc.OptionError("bad_request")
        merged = json.loads(json.dumps(current))
        if "mode" in payload:
            mode = str(payload.get("mode") or "").strip()
            if mode not in VALID_MODES:
                raise jc.OptionError("invalid_llm_mode")
            merged["mode"] = mode

        ai_in = payload.get("aistudio")
        if isinstance(ai_in, Mapping):
            ai = merged["aistudio"]
            if "base_url" in ai_in:
                ai["base_url"] = _clean_url(ai_in.get("base_url")) or DEFAULT_AISTUDIO_BASE_URL
            if "model" in ai_in:
                ai["model"] = _clean_model(ai_in.get("model"), DEFAULT_AISTUDIO_MODEL)
            if "concurrency" in ai_in:
                ai["concurrency"] = _clean_concurrency(ai_in.get("concurrency"), DEFAULT_AISTUDIO_CONCURRENCY)
            if ai_in.get("clear_keys") is True:
                ai["api_keys"] = []
            elif "api_keys_text" in ai_in:
                parsed = _parse_keys_text(ai_in.get("api_keys_text"))
                if parsed:
                    ai["api_keys"] = parsed
            elif isinstance(ai_in.get("api_keys"), list):
                parsed = list(dict.fromkeys(str(k).strip() for k in ai_in["api_keys"] if str(k).strip()))[:9]
                if parsed:
                    ai["api_keys"] = parsed

        rl_in = payload.get("relay")
        if isinstance(rl_in, Mapping):
            rl = merged["relay"]
            if "use_server_env" in rl_in:
                rl["use_server_env"] = bool(rl_in.get("use_server_env"))
            if "base_url" in rl_in:
                rl["base_url"] = _clean_url(rl_in.get("base_url"))
            if "model" in rl_in:
                rl["model"] = _clean_model(rl_in.get("model"), RELAY_GEMINI_MODEL)
            if "concurrency" in rl_in:
                rl["concurrency"] = _clean_concurrency(rl_in.get("concurrency"), DEFAULT_RELAY_CONCURRENCY)
            if rl_in.get("clear_key") is True:
                rl["api_key"] = ""
            elif "api_key" in rl_in:
                val = str(rl_in.get("api_key") or "").strip()
                if val:
                    rl["api_key"] = val

        return merged

    def update(self, payload: Mapping[str, Any], *, updated_by: str) -> dict[str, Any]:
        with self.lock:
            merged = self._merge_update(self.load(), payload)
            merged["updated_at"] = time.time()
            merged["updated_by"] = str(updated_by or "")
            self._write(merged)
            return merged

    def _resolved_tiers(
        self,
        cfg: Mapping[str, Any],
        base_env: Mapping[str, str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        srv_relay = _extract_server_relay(base_env)
        ai_cfg = cfg["aistudio"]
        rl_cfg = cfg["relay"]

        ai_slots = [
            {
                "base": gemini_root(ai_cfg["base_url"]),
                "key": key,
                "model": ai_cfg["model"],
                "concurrency": int(ai_cfg["concurrency"]),
            }
            for key in ai_cfg.get("api_keys") or []
            if key
        ]

        relay_slots: list[dict[str, Any]] = []
        if rl_cfg.get("use_server_env", True):
            if srv_relay["detected"]:
                use_configured_conc = (
                    float(cfg.get("updated_at") or 0.0) > 0.0
                    or int(rl_cfg["concurrency"]) != DEFAULT_RELAY_CONCURRENCY
                )
                relay_slots.append(
                    {
                        "base": gemini_root(srv_relay["base_url"]),
                        "key": srv_relay["api_key"],
                        "model": srv_relay["model"],
                        "concurrency": int(rl_cfg["concurrency"]) if use_configured_conc else int(srv_relay["concurrency"]),
                    }
                )
        elif rl_cfg.get("base_url") and rl_cfg.get("api_key"):
            relay_slots.append(
                {
                    "base": gemini_root(rl_cfg["base_url"]),
                    "key": rl_cfg["api_key"],
                    "model": rl_cfg["model"],
                    "concurrency": int(rl_cfg["concurrency"]),
                }
            )
        return ai_slots, relay_slots, srv_relay

    def public_view(self, base_env: Mapping[str, str]) -> dict[str, Any]:
        cfg = self.load()
        ai_slots, relay_slots, srv_relay = self._resolved_tiers(cfg, base_env)
        mode = cfg["mode"]
        if mode == "failover":
            if ai_slots and relay_slots:
                eff = f"主线路：AI Studio ({ai_slots[0]['model']} × {len(ai_slots)} Key) → 自动回退：中转 ({relay_slots[0]['model']})"
            elif ai_slots:
                eff = f"主线路：AI Studio ({ai_slots[0]['model']} × {len(ai_slots)} Key)，未检测到可用备用中转"
            elif relay_slots:
                eff = f"尚未填写 AI Studio Key，当前自动使用服务器中转 ({relay_slots[0]['model']})"
            else:
                eff = "尚未配置任何可用 API 线路"
        elif mode == "aistudio_only":
            eff = f"仅使用 AI Studio ({ai_slots[0]['model']} × {len(ai_slots)} Key)" if ai_slots else "仅 AI Studio 模式，但尚未填写 API Key"
        else:
            eff = f"仅使用中转 ({relay_slots[0]['model']})" if relay_slots else "仅中转模式，但未检测到可用中转"

        return {
            "mode": mode,
            "effective_summary": eff,
            "aistudio": {
                "base_url": cfg["aistudio"]["base_url"],
                "model": cfg["aistudio"]["model"],
                "concurrency": cfg["aistudio"]["concurrency"],
                "key_count": len(cfg["aistudio"]["api_keys"]),
                "masked_keys": [mask_key(k) for k in cfg["aistudio"]["api_keys"]],
            },
            "relay": {
                "use_server_env": cfg["relay"]["use_server_env"],
                "base_url": cfg["relay"]["base_url"],
                "model": cfg["relay"]["model"],
                "concurrency": cfg["relay"]["concurrency"],
                "has_custom_key": bool(cfg["relay"]["api_key"]),
                "masked_custom_key": mask_key(cfg["relay"]["api_key"]),
            },
            "server_relay": {
                "detected": srv_relay["detected"],
                "host": srv_relay["host"],
                "model": srv_relay["model"],
                "concurrency": srv_relay["concurrency"],
                "masked_key": mask_key(srv_relay["api_key"]),
            },
            "updated_at": cfg["updated_at"],
            "updated_by": cfg["updated_by"],
        }

    def build_runtime_env(self, base_env: Mapping[str, str]) -> dict[str, str]:
        """Build ephemeral GEMINI_* overrides injected at job spawn (never written to job.json)."""
        cfg = self.load()
        ai_slots, relay_slots, _ = self._resolved_tiers(cfg, base_env)
        mode = cfg["mode"]
        if mode == "failover":
            ordered = ai_slots + relay_slots
        elif mode == "aistudio_only":
            ordered = ai_slots
        else:
            ordered = relay_slots

        if not ordered and not self.path.is_file():
            # Leave inherited server GEMINI_* settings (e.g. AI Studio-only env) untouched until configured.
            return {}

        overrides: dict[str, str] = {}
        for suffix in _SLOT_SUFFIXES:
            overrides[f"GEMINI_API_KEY{suffix}"] = ""
            overrides[f"GEMINI_BASE_URL{suffix}"] = ""
            overrides[f"GEMINI_MODEL{suffix}"] = ""
            overrides[f"GEMINI_CONCURRENCY{suffix}"] = ""

        for idx, slot in enumerate(ordered[:MAX_TOTAL_SLOTS]):
            suffix = _SLOT_SUFFIXES[idx]
            overrides[f"GEMINI_API_KEY{suffix}"] = slot["key"]
            overrides[f"GEMINI_BASE_URL{suffix}"] = slot["base"]
            overrides[f"GEMINI_MODEL{suffix}"] = slot["model"]
            overrides[f"GEMINI_CONCURRENCY{suffix}"] = str(slot["concurrency"])
        return overrides

    @staticmethod
    def _probe_slot(base_url: str, api_key: str, model: str, *, timeout: float = 20.0) -> dict[str, Any]:
        host = (urlparse(base_url).netloc or "").lower()
        if not base_url or not api_key:
            return {"ok": False, "configured": False, "host": host, "model": model, "detail": "未配置 API Key"}
        started = time.perf_counter()
        payload = gemini_native.build_payload(
            [{"role": "user", "content": "Reply with OK"}],
            temperature=0.0,
            require_json=False,
            disable_thinking=True,
            extra_body=None,
            max_tokens=16,
            base_url=base_url,
        )
        try:
            resp = gemini_native.generate_content(
                base_url=gemini_root(base_url),
                api_key=api_key,
                model=model,
                payload=payload,
                timeout=timeout,
            )
            txt = str(resp.choices[0].message.content or "").strip() if resp.choices else ""
            return {
                "ok": True,
                "configured": True,
                "host": host,
                "model": resp.model or model,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "detail": f"OK ({txt[:24]})" if txt else "OK",
            }
        except Exception as exc:
            return {
                "ok": False,
                "configured": True,
                "host": host,
                "model": model,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "detail": scrub(str(exc), [api_key])[:180],
            }

    def test_routes(
        self,
        base_env: Mapping[str, str],
        draft: Mapping[str, Any] | None = None,
        *,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        cfg = self.load()
        if draft is not None:
            cfg = self._merge_update(cfg, draft)
        ai_slots, relay_slots, _ = self._resolved_tiers(cfg, base_env)

        if ai_slots:
            ai_res = self._probe_slot(ai_slots[0]["base"], ai_slots[0]["key"], ai_slots[0]["model"], timeout=timeout)
        else:
            ai_res = {
                "ok": False,
                "configured": False,
                "host": (urlparse(cfg["aistudio"]["base_url"]).netloc or "").lower(),
                "model": cfg["aistudio"]["model"],
                "detail": "尚未填写 AI Studio API Key",
            }

        if relay_slots:
            rl_res = self._probe_slot(relay_slots[0]["base"], relay_slots[0]["key"], relay_slots[0]["model"], timeout=timeout)
        else:
            rl_res = {
                "ok": False,
                "configured": False,
                "host": (urlparse(cfg["relay"]["base_url"]).netloc or "").lower(),
                "model": cfg["relay"]["model"],
                "detail": "未检测到可用备用中转",
            }

        return {"aistudio": ai_res, "relay": rl_res}
