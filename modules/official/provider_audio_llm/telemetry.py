"""Telemetry capture, redaction, reuse indexing, and circuit logic for official audio LLM provider."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

from host.contracts import ModuleError
from modules.official.provider_audio_llm import mimo_requests

ROOT = Path(__file__).resolve().parents[3]
WORKERS = 4
BATCH_SIZE = 5
MAX_TOKENS = 16384
TEMPERATURE = 0.0
TIMEOUT_S = 300.0
DETERMINISTIC = frozenset({
    "api_request_rejected",
    "audio_unsupported",
    "auth",
    "forbidden",
})
BOUND_OPERATION = "stage.audio_review/run_bound"
BOUND_FILES = ("segments.json", "translated_segments.json", "split_segments.json")


class CircuitOpen(BaseException):
    """Stops one protocol immediately. BaseException so legacy except Exception cannot retry it."""

    def __init__(self, failure_class: str) -> None:
        super().__init__(failure_class)
        self.failure_class = failure_class


def scrub(text: Any, secrets: Any = None) -> str:
    out = "" if text is None else str(text)
    for secret in secrets or []:
        if secret and secret in out:
            out = out.replace(secret, "[REDACTED]")
    out = re.sub(r"https?://\S+", "[url]", out)
    out = re.sub(
        r"(?i)(x-api-key|authorization|api[_-]?key)(['\"=: ]+)\S+",
        r"\1\2[REDACTED]",
        out,
    )
    return out


def endpoint_view(url: Any) -> dict[str, str]:
    parsed = urlparse(str(url or ""))
    host = parsed.hostname or ""
    path = parsed.path or ""
    if re.fullmatch(r"\d+(?:\.\d+){3}", host) or ":" in host:
        kind = "numeric"
    elif host:
        kind = "named"
    else:
        kind = "absent"
    if "/v1beta" in path or "/v1alpha" in path:
        path_class = "native-versioned"
    elif path.rstrip("/").endswith("/v1"):
        path_class = "openai-v1"
    elif path.rstrip("/").endswith("/anthropic"):
        path_class = "anthropic-base"
    elif path:
        path_class = "other"
    else:
        path_class = "empty"
    return {"scheme": parsed.scheme or "absent", "host_kind": kind, "path_class": path_class}


def classify_message(text: str, status: Any = None) -> dict[str, Any]:
    raw = text or ""
    lowered = raw.lower()
    if status is None:
        match = re.search(r"HTTP(?:/1\.[01])?\s+(\d{3})", raw)
        if match is None:
            match = re.search(r"(?i)error code:\s*(\d{3})", raw)
        if match:
            status = int(match.group(1))
    if status in (401, 403) or "invalid api key" in lowered or "authentication" in lowered:
        return {"class": "auth" if status != 403 else "forbidden", "http_status": status or 401, "layer": "http_api"}
    audio_tokens = ("input_audio", "audio content", "unsupported content", "media_type", "invalid content type", "content block")
    if any(token in lowered for token in audio_tokens) and (status in (400, 404, 415, 422) or "audio" in lowered):
        return {"class": "audio_unsupported", "http_status": status or 400, "layer": "protocol"}
    if any(token in lowered for token in ("connecterror", "proxyerror", "connection refused", "getaddrinfo", "name or service not known")):
        return {"class": "transport_connect", "http_status": status, "layer": "transport"}
    if "timed out" in lowered or "timeout" in lowered or "请求超时" in raw:
        return {"class": "timeout", "http_status": status, "layer": "transport"}
    if status == 429 or (status is not None and status >= 500) or "ratelimit" in lowered:
        return {"class": "transient_upstream", "http_status": status, "layer": "http_api"}
    if status == 400 or "bad request" in lowered:
        return {"class": "api_request_rejected", "http_status": 400, "layer": "http_api"}
    if status is not None:
        return {"class": "http_other", "http_status": status, "layer": "http_api"}
    return {"class": "other", "http_status": None, "layer": "unknown"}


def load_mimo_spec() -> dict[str, Any]:
    return {
        "permissions": {
            "offline": {"network": False, "credentials": False},
            "online": {"network": True, "endpoints": "gemini-native"},
        }
    }


def online_granted(spec: Any, flag: Any) -> bool:
    if str(flag or "") != "1":
        return False
    permissions = spec.get("permissions") if isinstance(spec, dict) else None
    if not isinstance(permissions, dict):
        return False
    offline = permissions.get("offline") if isinstance(permissions.get("offline"), dict) else {}
    online = permissions.get("online") if isinstance(permissions.get("online"), dict) else {}
    if offline.get("network") is not False or offline.get("credentials") is not False:
        return False
    return online.get("network") is True


def _stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _ReusedChoice:
    def __init__(self, content: str) -> None:
        self.message = type("Message", (), {"content": content})()


class _ReusedResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_ReusedChoice(content)]
        self.usage = None


def load_mimo_reuse(root: Any, *, expected_model: str = "") -> dict[str, str]:
    """Index saved calls by exact public-prompt SHA. Ambiguous or failed rows are excluded."""
    from modules.official.provider_text_llm.telemetry import is_accepted_gemini_model

    directory = Path(root)
    if not directory.is_dir():
        raise ValueError("audio review reuse calls missing")
    grouped: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.rglob("*.json")):
        if path.parent.name == "reused":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or data.get("ok") is not True or data.get("failure_class") not in (None, "none"):
            continue
        prompt = data.get("prompt")
        response = data.get("response")
        if not isinstance(prompt, str) or not prompt or not isinstance(response, str) or not response.strip():
            continue
        row_model = str(data.get("model") or "").strip()
        if expected_model:
            if row_model != expected_model:
                continue
        elif not is_accepted_gemini_model(row_model):
            continue
        digest = _sha_text(prompt)
        if digest != data.get("prompt_sha256"):
            continue
        response_sha = _sha_text(response)
        bucket = grouped.setdefault(digest, {"response": response, "response_sha": response_sha, "ambiguous": False})
        if bucket["response_sha"] != response_sha:
            bucket["ambiguous"] = True
    return {digest: item["response"] for digest, item in grouped.items() if not item["ambiguous"]}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _output_dir(output: str) -> Path:
    if not output or ".." in str(output).split("/"):
        raise RuntimeError("refusing output path")
    path = (ROOT / str(output)).resolve()
    root = ROOT.resolve()
    if path != root and root not in path.parents:
        raise RuntimeError("refusing output outside the project")
    return path


def _inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    base = root.resolve()
    if resolved != base and base not in resolved.parents:
        raise RuntimeError("refusing to write outside the run directory")
    return resolved


def call_artifact_path(output: str, stage: str, phase: str, index: int) -> Path:
    directory = _output_dir(output)
    phase_name = str(phase or "unphased")
    stage_name = str(stage or "unspecified")
    if phase_name in {"", ".", ".."} or "/" in phase_name or "\\" in phase_name:
        raise RuntimeError("refusing call phase")
    if stage_name in {"", ".", ".."} or "/" in stage_name or "\\" in stage_name:
        raise RuntimeError("refusing call stage")
    return _inside(directory / "calls" / stage_name / phase_name / f"{int(index):04d}.json", directory)


def update_progress(
    output: str,
    stage: str,
    phase: str,
    completed: int,
    total: int,
    failure_class: str,
    status: str,
    total_known: bool = False,
    archive: bool = False,
) -> dict[str, Any]:
    payload = {
        "ticket": "AUDIO-REVIEW",
        "stage": stage,
        "phase": phase,
        "completed": int(completed),
        "total": int(total),
        "total_known": bool(total_known),
        "failure_class": failure_class or "none",
        "status": status,
        "updated": _stamp(),
    }
    if output:
        _write_json(_output_dir(output) / "progress.json", payload)
    return payload


def _resolve_upstream(raw: Any) -> Path:
    text = str(raw or "").strip()
    if not text or ".." in text.replace("\\", "/").split("/"):
        raise ValueError("upstream path is empty or unsafe")
    path = Path(text)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if path.is_file():
        if path.name not in BOUND_FILES:
            raise ValueError("upstream file is not a required manifest: " + path.name)
        return path.parent
    if path.is_dir():
        return path
    raise FileNotFoundError("upstream path does not exist: " + str(path))


def _load_bound_json(source: Path, name: str) -> Any:
    file = source / name
    if not file.is_file():
        raise FileNotFoundError("missing upstream file: " + name)
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("parse failed: %s: %s" % (name, exc.msg)) from exc


def _source_label(source: Path) -> str:
    label_path = source / "lineage.json"
    if not label_path.is_file():
        return "unlabeled-supplied"
    try:
        payload = json.loads(label_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("parse failed: lineage.json: %s" % exc.msg) from exc
    if not isinstance(payload, dict):
        raise ValueError("parse failed: lineage.json: object required")
    label = str(payload.get("source") or "")
    if label not in {"synthetic", "baseline", "B", "current-run"}:
        raise ValueError("unsupported lineage source")
    return label


def _copy_bound_inputs(dest: Path, source: Path) -> dict[str, str]:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for name in BOUND_FILES:
        src = source / name
        target = dest / name
        shutil.copyfile(src, target)
        copied[name] = _sha_bytes(target.read_bytes())
    return copied


def _scrub_tree(root: Path, secrets: list[str]) -> None:
    if not root.is_dir():
        return
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".json", ".txt", ".srt", ".log", ".md"}:
            continue
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeError:
            continue
        cleaned = scrub(text, secrets)
        if cleaned != text:
            path.write_text(cleaned, encoding="utf-8", newline="\n")


def _public_prompt(messages: Any, secrets: list[str]) -> str:
    chunks: list[str] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            chunks.append(content)
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                chunks.append(str(part.get("text") or ""))
            elif isinstance(part, dict) and part.get("type") == "input_audio":
                audio = part.get("input_audio") or {}
                data = str(audio.get("data") or "")
                chunks.append("[audio sha256=%s bytes=%s format=%s]" % (
                    _sha_text(data), len(data), audio.get("format") or "",
                ))
    return scrub("\n".join(chunks), secrets)


def _response_text(response: Any) -> str:
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        return ""
    return "" if content is None else str(content)


def _usage_counts(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0}
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else getattr(details, "reasoning_tokens", None)
    counts: dict[str, int] = {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
    }
    if isinstance(reasoning, int) and not isinstance(reasoning, bool):
        counts["reasoning_tokens"] = reasoning
    return counts


class AudioLlmCapture:
    def __init__(
        self,
        output: str,
        stage: str,
        phase: str,
        secrets: list[str],
        archive: bool,
        *,
        expected_model: str = "gemini-4-hydrogen-xhigh",
    ) -> None:
        self.output = output
        self.stage = stage
        self.phase = phase
        self.secrets = [item for item in secrets if item]
        self.archive = archive
        self.expected_model = expected_model
        self.calls: list[dict[str, Any]] = []
        self.completed = 0
        self.index_base = 0
        if (_output_dir(output) / "chain-state.json").is_file():
            calls_dir = _output_dir(output) / "calls" / stage / phase
            self.index_base = max((int(p.stem) for p in calls_dir.glob("*.json") if p.stem.isdigit()), default=0)
        self.failures = 0
        self.failure_class = "none"
        self.circuit_open = False
        self.transient_run = 0
        self.total = 0
        self.total_known = False
        self.tokens_in = 0
        self.tokens_out = 0
        self.reused = 0
        self.reuse: dict[str, str] | None = None
        self.reuse_loaded = False
        self.lock = threading.Lock()
        self._original: Any = None
        self._module: Any = None

    def set_reuse(self, index: dict[str, str] | None) -> None:
        self.reuse = index if isinstance(index, dict) else {}
        self.reuse_loaded = True

    def set_total(self, total: int) -> None:
        with self.lock:
            self.total = int(total)
            self.total_known = True
            completed = self.completed
            failure = self.failure_class
        update_progress(
            self.output, self.stage, self.phase, completed, total, failure, "running",
            total_known=True, archive=self.archive,
        )

    def install(self, module: Any = None) -> None:
        target = mimo_requests if module is None else module
        self._module = target
        self._original = target.chat_completion_create
        target.chat_completion_create = self._wrap(target.chat_completion_create)

    def restore(self) -> None:
        if self._module is not None and self._original is not None:
            self._module.chat_completion_create = self._original
        self._module = None
        self._original = None

    def _wrap(self, original: Any) -> Any:
        def wrapped(**kwargs: Any) -> Any:
            if self.circuit_open:
                raise CircuitOpen(self.failure_class or "circuit")
            started = time.perf_counter()
            model = str(getattr(kwargs.get("config"), "model", "") or "")
            base = str(getattr(kwargs.get("config"), "base_url", "") or "")
            view = endpoint_view(base)
            prompt = _public_prompt(kwargs.get("messages"), self.secrets)
            cached = None if self.reuse is None or model != self.expected_model else self.reuse.get(_sha_text(prompt))
            if isinstance(cached, str) and cached:
                self._note_reuse(model, view, prompt, cached)
                return _ReusedResponse(cached)
            request_started_unix_s = time.time()
            request_started = time.perf_counter()
            response = None
            error = None
            try:
                response = original(**kwargs)
            except BaseException as exc:
                error = exc
                raise
            finally:
                finished = time.time()
                duration = time.perf_counter() - request_started
                kind = classify_message(scrub(str(error), self.secrets), getattr(error, "status_code", None)) if error is not None else {"class": "none"}
                usage_obj = getattr(response, "usage", None)
                usage_known = usage_obj is not None and all(
                    isinstance(getattr(usage_obj, key, None), int) and not isinstance(getattr(usage_obj, key, None), bool)
                    for key in ("prompt_tokens", "completion_tokens")
                )
                self._finish(
                    error is None, kind["class"], model, view, prompt,
                    scrub(_response_text(response), self.secrets) if error is None else "",
                    started,
                    _usage_counts(response) if error is None else {"prompt_tokens": 0, "completion_tokens": 0},
                    timing=(request_started_unix_s, finished, duration),
                    usage_known=usage_known,
                )
                if error is not None and isinstance(error, Exception):
                    if kind["class"] in DETERMINISTIC:
                        self.circuit_open = True
                        raise CircuitOpen(kind["class"]) from None
                    self.transient_run += 1
                    if self.transient_run >= 3:
                        self.circuit_open = True
                        self.failure_class = kind["class"]
                        raise CircuitOpen(kind["class"]) from None
            self.transient_run = 0
            return response

        return wrapped

    def _finish(
        self,
        ok: bool,
        failure_class: str,
        model: str,
        view: dict[str, str],
        prompt: str,
        response: str,
        started: float,
        usage: dict[str, int],
        timing: tuple[float, float, float] | None = None,
        usage_known: bool = False,
    ) -> None:
        with self.lock:
            self.completed += 1
            index = self.completed
            if not ok:
                self.failures += 1
                self.failure_class = failure_class
            self.tokens_in += int(usage.get("prompt_tokens") or 0)
            self.tokens_out += int(usage.get("completion_tokens") or 0)
            record = {
                "index": index,
                "ok": ok,
                "failure_class": failure_class,
                "model": model,
                "request_started_unix_s": timing[0] if timing else None,
                "request_finished_unix_s": timing[1] if timing else None,
                "request_duration_s": timing[2] if timing else None,
                "usage_known": usage_known,
                "sdk_retry_count": "unknown",
                "elapsed_s": round(time.perf_counter() - started, 3),
                "prompt_sha256": _sha_text(prompt),
                "response_sha256": _sha_text(response),
                "prompt_chars": len(prompt),
                "response_chars": len(response),
                "endpoint": view,
            }
            self.calls.append({key: value for key, value in record.items() if key != "endpoint"})
            completed = self.completed
            failure = self.failure_class
            total = self.total if self.total_known else completed
        _write_json(call_artifact_path(self.output, self.stage, self.phase, self.index_base + index), {
            "index": self.index_base + index,
            "stage": self.stage,
            "phase": self.phase,
            "new_not_baseline": True,
            "ok": ok,
            "failure_class": failure_class,
            "model": model,
            "endpoint": view,
            "elapsed_s": record["elapsed_s"],
            "request_started_unix_s": record["request_started_unix_s"],
            "request_finished_unix_s": record["request_finished_unix_s"],
            "request_duration_s": record["request_duration_s"],
            "usage_known": record["usage_known"],
            "sdk_retry_count": "unknown",
            "network": True,
            "reused": False,
            "prompt_sha256": record["prompt_sha256"],
            "response_sha256": record["response_sha256"],
            "usage": usage,
            "prompt": prompt,
            "response": response,
        })
        update_progress(
            self.output, self.stage, self.phase, completed, total, failure, "running",
            total_known=self.total_known, archive=self.archive,
        )

    def _note_reuse(self, model: str, view: dict[str, str], prompt: str, response: str) -> None:
        with self.lock:
            self.reused += 1
            index = self.reused
        directory = _output_dir(self.output) / "calls" / self.stage / self.phase / "reused"
        _write_json(directory / ("%04d.json" % index), {
            "index": index,
            "stage": self.stage,
            "phase": self.phase,
            "reused": True,
            "network": False,
            "ok": True,
            "failure_class": "none",
            "model": model,
            "endpoint": view,
            "elapsed_s": 0.0,
            "prompt_sha256": _sha_text(prompt),
            "response_sha256": _sha_text(response),
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            "request_started_unix_s": None,
            "request_finished_unix_s": None,
            "request_duration_s": None,
            "usage_known": False,
            "sdk_retry_count": "unknown",
            "prompt": prompt,
            "response": response,
        })


class RedactLog(logging.Filter):
    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self.secrets = secrets

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            text = record.getMessage()
        except (TypeError, ValueError):
            text = str(record.msg)
        record.msg = scrub(text, self.secrets)
        record.args = ()
        return True


AUDIO_REVIEW_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "STRING"},
            "error_type": {"type": "STRING"},
            "original": {"type": "STRING"},
            "translation": {"type": "STRING"},
            "suggested_original": {"type": "STRING"},
            "suggested_translation": {"type": "STRING"},
            "asr_suspect": {"type": "BOOLEAN"},
            "needs_audio_review": {"type": "BOOLEAN"},
            "reason": {"type": "STRING"},
            "confidence": {"type": "NUMBER"},
        },
        "required": ["id", "confidence"],
    },
}


def _split_audio_system_prefix(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Hoist repeated stage instruction prologue into systemInstruction for prefix caching."""
    marker = "\nGlossary JSON:"
    out: list[dict[str, Any]] = []
    hoisted: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            out.append(msg)
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.startswith("You are stage ") and marker in content:
            prefix, rest = content.split(marker, 1)
            hoisted.append(prefix)
            out.append({"role": "user", "content": "Glossary JSON:" + rest})
            continue
        if isinstance(content, list):
            new_parts = []
            changed = False
            for part in content:
                if (
                    not changed
                    and isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                    and part["text"].startswith("You are stage ")
                    and marker in part["text"]
                ):
                    prefix, rest = part["text"].split(marker, 1)
                    hoisted.append(prefix)
                    new_parts.append({**part, "text": "Glossary JSON:" + rest})
                    changed = True
                else:
                    new_parts.append(part)
            out.append({"role": "user", "content": new_parts} if changed else msg)
            continue
        out.append(msg)
    if not hoisted:
        return messages
    return [{"role": "system", "content": "\n".join(hoisted)}, *out]


class _GeminiNativeAudioCompletions:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float,
        reasoning_effort: str = "",
        slots: list[dict[str, Any]] | None = None,
    ) -> None:
        from modules.official.provider_text_llm.telemetry import GeminiSlotPool

        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.slot_pool = GeminiSlotPool(slots) if slots and len(slots) > 1 else None

    def create(self, **kwargs: Any) -> Any:
        from modules.official.provider_text_llm import gemini_native, llm_client
        from modules.official.provider_text_llm.exceptions import LLMConnectionError

        model = str(kwargs.get("model") or "")
        messages = _split_audio_system_prefix(list(kwargs.get("messages") or []))
        temperature = float(kwargs.get("temperature", 0.0))
        max_tokens = kwargs.get("max_tokens")
        extra_body = dict(kwargs.get("extra_body") or {}) if kwargs.get("extra_body") else {}
        if self.reasoning_effort and "reasoning_effort" not in extra_body:
            extra_body["reasoning_effort"] = self.reasoning_effort
        active_base, active_key = self.slot_pool.acquire_slot() if self.slot_pool is not None else (self.base_url, self.api_key)
        norm_root = gemini_native.native_api_root(active_base)
        endpoint_key = (norm_root, model)
        with llm_client._SCHEMA_UNSUPPORTED_LOCK:
            schema_blocked = endpoint_key in llm_client._SCHEMA_UNSUPPORTED_ENDPOINTS
        use_schema = None if schema_blocked else AUDIO_REVIEW_RESPONSE_SCHEMA
        system_text = "\n".join(
            str(m.get("content") or "")
            for m in messages
            if isinstance(m, dict) and m.get("role") in {"system", "developer"}
        )
        cached_name = (
            gemini_native.ensure_cached_content(base_url=norm_root, api_key=active_key, model=model, system_text=system_text)
            if system_text
            else None
        )
        payload = gemini_native.build_payload(
            messages,
            temperature=temperature,
            require_json=True,
            disable_thinking=False,
            extra_body=extra_body or None,
            max_tokens=int(max_tokens) if max_tokens is not None else None,
            response_schema=use_schema,
            cached_content=cached_name,
        )
        try:
            return gemini_native.generate_content(
                base_url=active_base,
                api_key=active_key,
                model=model,
                payload=payload,
                timeout=self.timeout,
            )
        except LLMConnectionError as exc:
            if use_schema is None or not gemini_native._schema_error_text(exc):
                raise
            with llm_client._SCHEMA_UNSUPPORTED_LOCK:
                llm_client._SCHEMA_UNSUPPORTED_ENDPOINTS.add(endpoint_key)
            fallback_payload = gemini_native.build_payload(
                messages,
                temperature=temperature,
                require_json=True,
                disable_thinking=False,
                extra_body=extra_body or None,
                max_tokens=int(max_tokens) if max_tokens is not None else None,
                response_schema=None,
                cached_content=cached_name,
            )
            return gemini_native.generate_content(
                base_url=active_base,
                api_key=active_key,
                model=model,
                payload=fallback_payload,
                timeout=self.timeout,
            )


class GeminiNativeAudioClient:
    """OpenAI chat.completions compatible wrapper backed by Gemini native generateContent."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 300.0,
        reasoning_effort: str = "",
        slots: list[dict[str, Any]] | None = None,
    ) -> None:
        self.chat = SimpleNamespace(
            completions=_GeminiNativeAudioCompletions(
                base_url=base_url,
                api_key=api_key,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
                slots=slots,
            )
        )


def _declared_env(api: Any, name: str, default: str = "") -> str:
    declared = (getattr(api, "declaration", None) or {}).get("environment") or []
    if name in declared:
        return str(api.environment(name, default) or "").strip()
    return default


def resolve_audio_workers(api: Any, slots: list[dict[str, Any]] | None = None) -> int:
    from modules.official.provider_text_llm.telemetry import resolve_llm_workers

    return resolve_llm_workers(api, list(slots or []), stage_key="audio_review_concurrency", default=WORKERS)


def resolve_audio_backend(api: Any) -> dict[str, Any]:
    from modules.official.common.config_helpers import config_entry
    from modules.official.provider_text_llm.telemetry import (
        correct_gemini_model,
        is_accepted_gemini_model,
        load_llm_spec,
        online_granted as text_online_granted,
        read_gemini_slots,
        resolve_stage_reasoning_effort,
    )

    llm_flag = _declared_env(api, "REAL_LLM_STAGES_ONLINE", "")
    granted = text_online_granted(load_llm_spec(), llm_flag)
    slots, gem_before = read_gemini_slots(api)
    cfg_model = config_entry(api, "audio_review_model", None)
    env_model = _declared_env(api, "KOEAXIS_AUDIO_REVIEW_MODEL", "")
    raw_model = str(cfg_model if cfg_model not in (None, "") else (env_model or gem_before)).strip()
    sent = correct_gemini_model(raw_model)
    effort = resolve_stage_reasoning_effort(
        api,
        "audio_review_reasoning_effort",
        "KOEAXIS_AUDIO_REVIEW_REASONING_EFFORT",
        default="high" if sent.endswith("-xhigh") else "",
    )
    slot = slots[0] if slots else None
    workers = resolve_audio_workers(api, slots)
    return {
        "provider": "gemini",
        "granted": granted,
        "key": slot["key"] if slot else "",
        "base_url": slot["base"] if slot else "",
        "base_state": "set" if slot else "unset",
        "model_before": raw_model,
        "model_sent": sent,
        "model_ok": is_accepted_gemini_model(sent),
        "reasoning_effort": effort,
        "workers": workers,
        "slots": slots,
        "endpoint_source": "gemini-native-audio",
        "secrets": [s["key"] for s in slots],
    }
