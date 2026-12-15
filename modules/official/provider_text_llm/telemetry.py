"""Telemetry capture, redaction, reuse indexing, and circuit logic for official text LLM provider."""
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

from modules.official.provider_text_llm import gemini_native, llm_client

ROOT = Path(__file__).resolve().parents[3]
TICKET = "REAL-LLM-STAGES-001"
RELAY_GEMINI_MODEL = "gemini-4-hydrogen-xhigh"
ACCEPTED_GEMINI_MODELS = frozenset({RELAY_GEMINI_MODEL})
VALID_REASONING_EFFORTS = frozenset({"low", "medium", "high", "xhigh"})
WORKERS = 4
DETERMINISTIC = frozenset({
    "api_model_route_rejected",
    "api_request_rejected",
    "auth",
    "cli_parameter_rejected",
})
STAGE_OPERATION = {
    "split": "stage.split/run",
    "translate": "stage.translate/run",
    "text": "stage.text_proofread/run",
}
STAGE_BOUND_OPERATION = {
    "split": "stage.split/run_bound",
    "translate": "stage.translate/run_bound",
    "text": "stage.text_proofread/run_bound",
}
BOUND_FILES = {
    "split": ("aligned_segments.json", "transcript_segments.json"),
    "translate": ("split_segments.json", "aligned_segments.json"),
    "text": ("translated_segments.json", "segments.json"),
}


class CircuitOpen(BaseException):
    """Stops a stage immediately. BaseException so retry loops cannot swallow it."""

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
        r"(?i)(x-goog-api-key|x-api-key|authorization|api[_-]?key)(['\"=: ]+)\S+",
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


def gemini_root(base: Any) -> str:
    raw = str(base or "").strip().rstrip("/")
    if not raw:
        return ""
    lowered = raw.lower()
    if "/v1beta" in lowered or "/v1alpha" in lowered:
        return raw
    if lowered.endswith("/v1"):
        raw = raw[: -len("/v1")]
    return raw + "/v1beta"


_OFFICIAL_GEMINI_MODEL_RE = re.compile(r"^gemini-(?:2\.5|3(?:\.\d+)?|4)-[\w.-]+$")


def correct_gemini_model(name: Any) -> str:
    text = str(name or "").strip()
    return text or RELAY_GEMINI_MODEL


def is_accepted_gemini_model(name: Any) -> bool:
    text = str(name or "").strip()
    return text in ACCEPTED_GEMINI_MODELS or text.startswith("gemini-4-") or bool(_OFFICIAL_GEMINI_MODEL_RE.fullmatch(text))


def classify_message(text: str) -> dict[str, Any]:
    raw = text or ""
    lowered = raw.lower()
    if "unrecognized arguments" in lowered:
        return {"class": "cli_parameter_rejected", "http_status": None, "layer": "cli_parser"}
    status = None
    match = re.search(r"HTTP(?:/1\.[01])?\s+(\d{3})", raw)
    if match is None:
        match = re.search(r"(?i)error code:\s*(\d{3})", raw)
    if match:
        status = int(match.group(1))
    if "unknown provider for model" in lowered:
        return {"class": "api_model_route_rejected", "http_status": status or 400, "layer": "http_api"}
    if status in (401, 403) or "invalid api key" in lowered or "authenticationerror" in lowered or "llmautherror" in lowered:
        return {"class": "auth", "http_status": status or 401, "layer": "http_api"}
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


def load_llm_spec() -> dict[str, Any]:
    return {
        "permissions": {
            "offline": {"network": False, "credentials": False},
            "online": {"network": True, "endpoints": "Gemini native generateContent"},
        }
    }


def online_granted(spec: Any, flag: Any = None) -> bool:
    if flag is None and not isinstance(spec, dict):
        flag = spec
        spec = None
    if str(flag or "") != "1":
        return False
    if isinstance(spec, dict) and isinstance(spec.get("permissions"), dict):
        permissions = spec["permissions"]
        offline = permissions.get("offline") if isinstance(permissions.get("offline"), dict) else {}
        online = permissions.get("online") if isinstance(permissions.get("online"), dict) else {}
        if offline.get("network") is not False or offline.get("credentials") is not False:
            return False
        if online.get("network") is not True:
            return False
    return True


def _stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _read_progress(output: str) -> dict[str, Any]:
    path = _output_dir(output) / "progress.json"
    if not path.is_file():
        return {
            "ticket": TICKET,
            "stage": "none",
            "repeat": "none",
            "completed": 0,
            "total": 0,
            "total_known": False,
            "failure_class": "none",
            "stages": {},
        }
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        loaded = {}
    if not isinstance(loaded, dict):
        loaded = {}
    loaded.setdefault("ticket", TICKET)
    loaded.setdefault("stages", {})
    return loaded


def update_progress(
    output: str,
    stage: str,
    repeat: str,
    completed: int,
    total: int,
    failure_class: str,
    status: str,
    total_known: bool | None = None,
) -> dict[str, Any]:
    if not output:
        return {}
    directory = _output_dir(output)
    if not directory.is_dir():
        return {}
    payload = _read_progress(output)
    known = bool(total_known) if total_known is not None else bool(total)
    slot = {
        "repeat": repeat,
        "completed": int(completed),
        "total": int(total),
        "total_known": known,
        "failure_class": failure_class or "none",
        "status": status,
    }
    payload["stages"][stage] = slot
    payload.update({
        "ticket": TICKET,
        "updated_at": _stamp(),
        "stage": stage,
        "repeat": repeat,
        "completed": int(completed),
        "total": int(total),
        "total_known": known,
        "failure_class": failure_class or "none",
        "last_progress_at": _stamp(),
        "host_call_boundary": "sequential; host invoke is not thread-safe",
        "batch_workers": WORKERS,
    })
    _write_json(directory / "progress.json", payload)
    return payload


def _inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    base = root.resolve()
    if resolved != base and base not in resolved.parents:
        raise RuntimeError("refusing to write outside the run directory")
    return resolved


def _copy_inputs(dest: Path, names: list[str], source_dir: Path) -> dict[str, str]:
    dest.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for name in names:
        src = source_dir / name
        if not src.is_file():
            raise FileNotFoundError(name)
        target = dest / name
        shutil.copyfile(src, target)
        copied[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    return copied


def _resolve_upstream(stage: str, raw: Any) -> Path:
    text = str(raw or "").strip()
    if not text or ".." in text.replace("\\", "/").split("/"):
        raise ValueError("upstream path is empty or unsafe")
    path = Path(text)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    known = {name for names in BOUND_FILES.values() for name in names}
    if path.is_file():
        if path.name not in known:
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
        raise ValueError("lineage.json source must be synthetic, baseline, B, or current-run")
    return label


def _segment_ids(items: Any, name: str) -> list[str]:
    if not isinstance(items, list) or not items:
        raise ValueError("%s must be a non-empty list" % name)
    found: list[str] = []
    for item in items:
        if not isinstance(item, dict) or not str(item.get("segment_id") or ""):
            raise ValueError("%s item missing segment_id" % name)
        found.append(str(item["segment_id"]))
    if len(found) != len(set(found)):
        raise ValueError("duplicate segment_id in " + name)
    return found


def _payload_text(payload: Any) -> str:
    chunks: list[str] = []
    if not isinstance(payload, dict):
        return ""
    system = payload.get("systemInstruction")
    if isinstance(system, dict):
        for part in system.get("parts") or []:
            if isinstance(part, dict) and part.get("text"):
                chunks.append(str(part["text"]))
    elif isinstance(system, str):
        chunks.append(system)
    for item in payload.get("contents") or []:
        if not isinstance(item, dict):
            continue
        for part in item.get("parts") or []:
            if isinstance(part, dict) and part.get("text"):
                chunks.append(str(part["text"]))
    return "\n".join(chunks)


def _response_text(response: Any) -> str:
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        return ""
    return "" if content is None else str(content)


def _usage_raw(response: Any, secrets: tuple[str, ...] = ()) -> tuple[dict[str, Any], bool]:
    result: dict[str, Any] = {}
    truncated = False
    seen: set[int] = set()
    visits = 0
    forbidden = re.compile(r"(?i)(secret|password|passwd|api_?key|authorization|credential|bearer)")
    secret_tokens = tuple(str(s).lower() for s in secrets if s)

    def walk(value: Any, prefix: str, depth: int) -> None:
        nonlocal truncated, visits
        visits += 1
        if visits > 1024 or depth > 8:
            truncated = True
            return
        if value is None or (isinstance(value, int) and not isinstance(value, bool) and value >= 0):
            if prefix:
                if len(result) >= 64:
                    truncated = True
                else:
                    result[prefix] = value
            return
        if isinstance(value, dict):
            fields = value
        elif hasattr(value, "model_dump") and callable(value.model_dump):
            fields = value.model_dump()
        elif hasattr(value, "__dict__"):
            fields = vars(value)
        else:
            return
        if not isinstance(fields, dict):
            return
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
        for key, child in fields.items():
            if visits > 1024:
                truncated = True
                break
            if (
                not isinstance(key, str)
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", key)
                or forbidden.search(key)
                or any(secret in key.lower() for secret in secret_tokens)
            ):
                continue
            path = prefix + "." + key if prefix else key
            if len(path) > 256:
                truncated = True
                continue
            walk(child, path, depth + 1)

    try:
        walk(getattr(response, "usage", None), "", 0)
    except Exception:
        return {}, True
    return result, truncated


def _cached_source(raw: dict[str, Any]) -> str | None:
    preferred = "prompt_tokens_details.cached_tokens"
    if isinstance(raw.get(preferred), int) and not isinstance(raw[preferred], bool):
        return preferred
    for key, value in raw.items():
        if key.split(".")[-1] in ("cachedContentTokenCount", "cached_content_token_count") and isinstance(value, int) and not isinstance(value, bool):
            return key
    return None


def _usage_counts(response: Any, raw: dict[str, Any] | None = None) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None)
    cached = details.get("cached_tokens") if isinstance(details, dict) else getattr(details, "cached_tokens", None)
    if cached is None:
        raw = _usage_raw(response)[0] if raw is None else raw
        source = _cached_source(raw)
        if source is not None:
            cached = raw[source]
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": None}
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "cached_tokens": cached,
    }


def _usage_known(response: Any) -> bool:
    usage = getattr(response, "usage", None)
    return usage is not None and all(
        isinstance(getattr(usage, key, None), int) and not isinstance(getattr(usage, key, None), bool)
        for key in ("prompt_tokens", "completion_tokens")
    )


_FAILOVER_STATE = threading.local()


def failover_has_backup() -> bool:
    return bool(getattr(_FAILOVER_STATE, "has_backup", False))


def _is_blocked_content_filter(response: Any) -> bool:
    try:
        choice = response.choices[0]
        finish = str(getattr(choice, "finish_reason", "") or "").lower()
        msg = getattr(choice, "message", None)
        content = str(getattr(msg, "content", "") or "").strip()
        return finish == "content_filter" and not content
    except (AttributeError, IndexError, TypeError):
        return False


class TextLlmCapture:
    def __init__(self, output: str, stage: str, repeat: str, secrets: list[str]) -> None:
        self.output = output
        self.stage = stage
        self.repeat = repeat
        self.secrets = [item for item in secrets if item]
        self.calls: list[dict[str, Any]] = []
        self.completed = 0
        self.failures = 0
        self.failure_class = "none"
        self.circuit_open = False
        self.transient_run = 0
        self.total = 0
        self.total_known = False
        self.tokens_in = 0
        self.tokens_out = 0
        self.lock = threading.Lock()
        self._originals: list[tuple[Any, str, Any]] = []
        self.reused: list[dict[str, Any]] = []
        self.reused_count = 0
        self.reuse_by_prompt: dict[str, Any] = {}

    def _record_failover_trace(
        self,
        *,
        model: str,
        view: dict[str, str],
        prompt: str,
        started: float,
        failure_class: str,
        http_status: Any,
        error_name: str,
        timing: tuple[float, float, float],
    ) -> None:
        with self.lock:
            self.completed += 1
            index = self.completed
        directory = _output_dir(self.output)
        call_dir = directory / "calls" / f"{self.stage}-{self.repeat}"
        _write_json(call_dir / f"{index:04d}.json", {
            "index": index,
            "stage": self.stage,
            "repeat": self.repeat,
            "new_not_baseline": True,
            "ok": False,
            "failover_retried": True,
            "failure_class": failure_class,
            "model": model,
            "endpoint": view,
            "elapsed_s": round(time.perf_counter() - started, 3),
            "request_started_unix_s": timing[0],
            "request_finished_unix_s": timing[1],
            "request_duration_s": timing[2],
            "usage_known": False,
            "sdk_retry_count": "unknown",
            "prompt_sha256": _sha_text(prompt),
            "response_sha256": _sha_text(""),
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": None},
            "usage_raw": {},
            "usage_raw_truncated": False,
            "cached_source": None,
            "prompt": prompt,
            "response": "",
            "http_status": http_status,
            "error_name": error_name,
            "network": True,
            "reused": False,
        })

    def set_total(self, total: int) -> None:
        with self.lock:
            self.total = int(total)
            self.total_known = True
        update_progress(
            self.output, self.stage, self.repeat, self.completed, self.total,
            self.failure_class, "running", total_known=True,
        )

    def install(self) -> None:
        self._originals = [
            (gemini_native, "generate_content", gemini_native.generate_content),
            (llm_client, "gemini_generate_content", llm_client.gemini_generate_content),
        ]
        wrapped = self._wrap(gemini_native.generate_content)
        gemini_native.generate_content = wrapped
        llm_client.gemini_generate_content = wrapped

    def restore(self) -> None:
        for owner, name, original in self._originals:
            setattr(owner, name, original)
        self._originals = []

    def set_reuse(self, table: dict[str, Any] | None) -> None:
        self.reuse_by_prompt = dict(table or {})

    def _reused_completion(self, text: str, model: str) -> SimpleNamespace:
        message = SimpleNamespace(content=text, role="assistant")
        choice = SimpleNamespace(index=0, finish_reason="stop", message=message)
        usage = SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        return SimpleNamespace(id="reused-translate", model=model, choices=[choice], usage=usage)

    def _note_reuse(self, hit: dict[str, Any], model: str, view: dict[str, str], prompt: str) -> None:
        with self.lock:
            self.reused_count += 1
            index = self.reused_count
            record = {
                "index": index,
                "ok": True,
                "reused": True,
                "network": False,
                "failure_class": "none",
                "model": model,
                "source": hit.get("source") or "",
                "prompt_sha256": _sha_text(prompt),
                "response_sha256": hit.get("response_sha256") or _sha_text(hit.get("response") or ""),
            }
            self.reused.append(record)
        directory = _output_dir(self.output)
        _write_json(directory / "calls" / ("%s-%s" % (self.stage, self.repeat)) / "reused" / ("%04d.json" % index), {
            "index": index,
            "stage": self.stage,
            "repeat": self.repeat,
            "reused": True,
            "network": False,
            "new_not_baseline": True,
            "ok": True,
            "failure_class": "none",
            "model": model,
            "endpoint": view,
            "source": hit.get("source") or "",
            "prompt_sha256": record["prompt_sha256"],
            "response_sha256": record["response_sha256"],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": None},
            "usage_raw": {},
            "usage_raw_truncated": False,
            "cached_source": None,
            "request_started_unix_s": None,
            "request_finished_unix_s": None,
            "request_duration_s": None,
            "usage_known": False,
            "sdk_retry_count": "unknown",
            "prompt": prompt,
            "response": hit.get("response") or "",
        })

    def _wrap(self, original: Any) -> Any:
        def wrapped(**kwargs: Any) -> Any:
            model = str(kwargs.get("model") or "")
            view = endpoint_view(kwargs.get("base_url"))
            prompt = scrub(_payload_text(kwargs.get("payload")), self.secrets)
            hit = self.reuse_by_prompt.get(_sha_text(prompt))
            if hit is not None and hit.get("model") == model and str(hit.get("response") or "").strip():
                self._note_reuse(hit, model, view, prompt)
                return self._reused_completion(hit["response"], model)
            if self.circuit_open:
                raise CircuitOpen(self.failure_class)
            request_started_unix_s = time.time()
            started = time.perf_counter()
            failover_pending = failover_has_backup()
            response = None
            error = None
            try:
                response = original(**kwargs)
            except BaseException as exc:
                error = exc
                raise
            finally:
                finished = time.time()
                duration = time.perf_counter() - started
                kind = classify_message(scrub(str(error), self.secrets)) if error is not None else {"class": "none"}
                if error is not None and failover_pending and isinstance(error, Exception):
                    self._record_failover_trace(
                        model=model,
                        view=view,
                        prompt=prompt,
                        started=started,
                        failure_class=kind["class"],
                        http_status=kind.get("http_status"),
                        error_name=type(error).__name__,
                        timing=(request_started_unix_s, finished, duration),
                    )
                else:
                    raw, raw_truncated = _usage_raw(response, tuple(self.secrets)) if error is None else ({}, False)
                    usage = _usage_counts(response, raw) if error is None else {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": None}
                    source = _cached_source(raw)
                    if source is not None and (isinstance(usage["cached_tokens"], bool) or usage["cached_tokens"] != raw[source]):
                        source = None
                    self._finish(
                        error is None, kind["class"], model, view, prompt,
                        scrub(_response_text(response), self.secrets) if error is None else "",
                        started, usage,
                        http_status=kind.get("http_status"), error_name=type(error).__name__ if error is not None else "",
                        timing=(request_started_unix_s, finished, duration), usage_known=_usage_known(response),
                        usage_raw=raw, usage_raw_truncated=raw_truncated, cached_source=source,
                    )
                    if error is not None and isinstance(error, Exception):
                        stop = kind["class"] in DETERMINISTIC and not (
                            self.stage == "translate" and kind["class"] == "api_request_rejected"
                        )
                        if stop:
                            self.circuit_open = True
                            raise CircuitOpen(kind["class"]) from None
                        self.transient_run += 1
                        if self.transient_run >= 6:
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
        usage: dict[str, Any],
        http_status: Any = None,
        error_name: str = "",
        timing: tuple[float, float, float] | None = None,
        usage_known: bool = False,
        usage_raw: dict[str, Any] | None = None,
        usage_raw_truncated: bool = False,
        cached_source: str | None = None,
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
                "http_status": http_status,
                "error_name": error_name,
            }
            self.calls.append(record)
            completed = self.completed
            failure = self.failure_class
            total = self.total if self.total_known else completed
        directory = _output_dir(self.output)
        call_dir = directory / "calls" / f"{self.stage}-{self.repeat}"
        _write_json(call_dir / f"{index:04d}.json", {
            "index": index,
            "stage": self.stage,
            "repeat": self.repeat,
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
            "prompt_sha256": record["prompt_sha256"],
            "response_sha256": record["response_sha256"],
            "usage": usage,
            "usage_raw": usage_raw or {},
            "usage_raw_truncated": usage_raw_truncated,
            "cached_source": cached_source,
            "prompt": prompt,
            "response": response,
            "http_status": http_status,
            "error_name": error_name,
            "network": True,
            "reused": False,
        })
        update_progress(
            self.output, self.stage, self.repeat, completed, total, failure, "running",
            total_known=self.total_known,
        )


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


def call_version(api: Any, target_op: str, default_version: str) -> str | None:
    """Resolve bound interface version for `target_op` from `api.declaration['calls']`."""
    calls = (getattr(api, "declaration", None) or {}).get("calls") or []
    for entry in calls:
        text = str(entry)
        op, _, ver = text.partition("@")
        if op == target_op:
            return ver or default_version
    return None


def _positive_int(raw: Any, default: int) -> int:
    try:
        val = int(str(raw).strip())
        return val if val > 0 else default
    except (TypeError, ValueError):
        return default


def read_gemini_slots(api: Any) -> tuple[list[dict[str, Any]], str]:
    from modules.official.common.config_helpers import config_entry

    declared = set((getattr(api, "declaration", None) or {}).get("environment") or [])
    llm_routes = config_entry(api, "llm_routes", None)
    routes = llm_routes if isinstance(llm_routes, dict) else {}

    def _env_or_route(name: str) -> str:
        if name in declared:
            return str(api.environment(name, "") or "").strip()
        if name in routes:
            return str(routes.get(name) or "").strip()
        return ""

    before = str(api.environment("GEMINI_MODEL", "") or "").strip()
    primary_model = correct_gemini_model(before)
    primary_base = gemini_root(str(api.environment("GEMINI_BASE_URL", "") or ""))

    slots: list[dict[str, Any]] = []
    suffixes = [""] + [f"_{index}" for index in range(1, 10)]
    for suffix in suffixes:
        key = str(api.environment(f"GEMINI_API_KEY{suffix}", "") or "").strip()
        base_name = "GEMINI_BASE_URL" if suffix == "" else f"GEMINI_BASE_URL{suffix}"
        raw_base = str(api.environment(base_name, "") or "").strip()
        base = gemini_root(raw_base) if raw_base else primary_base
        model_name = "GEMINI_MODEL" if suffix == "" else f"GEMINI_MODEL{suffix}"
        raw_model = _env_or_route(model_name)
        slot_model = correct_gemini_model(raw_model) if raw_model else primary_model
        conc_name = "GEMINI_CONCURRENCY" if suffix == "" else f"GEMINI_CONCURRENCY{suffix}"
        conc = min(16, _positive_int(_env_or_route(conc_name), WORKERS))
        if key and base:
            slots.append({
                "name": f"gemini{suffix}",
                "key": key,
                "base": base,
                "model": slot_model,
                "concurrency": conc,
            })
    return slots, before


def _slot_tiers(slots: list[dict[str, Any]]) -> list[int]:
    if not slots:
        return []
    has_ai_studio = any(gemini_native.is_google_ai_studio_url(s.get("base")) for s in slots)
    has_non_ai_studio = any(not gemini_native.is_google_ai_studio_url(s.get("base")) for s in slots)
    mixed_ai_and_relay = has_ai_studio and has_non_ai_studio
    out: list[int] = []
    for s in slots:
        explicit_tier = s.get("tier")
        if explicit_tier is not None and not isinstance(explicit_tier, bool):
            out.append(int(explicit_tier))
        elif mixed_ai_and_relay:
            out.append(0 if gemini_native.is_google_ai_studio_url(s.get("base")) else 1)
        else:
            out.append(0)
    return out


def resolve_llm_workers(
    api: Any,
    slots: list[dict[str, Any]],
    *,
    stage_key: str = "llm_concurrency",
    default: int = WORKERS,
) -> int:
    from modules.official.common.config_helpers import config_entry

    for key in (stage_key, "llm_concurrency"):
        raw = config_entry(api, key, None)
        if raw not in (None, ""):
            return max(1, min(16, _positive_int(raw, default)))
    if not slots:
        return default
    tiers = _slot_tiers(slots)
    min_tier = min(tiers)
    tier0_slots = [s for s, t in zip(slots, tiers) if t == min_tier]
    total = sum(max(1, _positive_int(slot.get("concurrency"), default)) for slot in tier0_slots)
    return max(1, min(16, total or default))


def _cooldown_duration_s(exc: Exception, consecutive_failures: int) -> float:
    text = str(exc or "").lower()
    name = type(exc).__name__.lower()
    if (
        "auth" in name
        or "401" in text
        or "403" in text
        or "api key not valid" in text
        or "location" in text
        or "permission" in text
    ):
        return 600.0
    if "ratelimit" in name or "429" in text or "resource_exhausted" in text or "quota" in text:
        schedule = (60.0, 120.0, 240.0, 300.0)
        return schedule[min(max(0, consecutive_failures - 1), len(schedule) - 1)]
    schedule = (15.0, 60.0, 180.0, 300.0)
    return schedule[min(max(0, consecutive_failures - 1), len(schedule) - 1)]


class GeminiSlotPool:
    """Thread-safe priority failover + weighted round-robin pool over Gemini API slots."""

    def __init__(self, slots: list[dict[str, Any]], *, time_fn: Any = None) -> None:
        if not slots:
            raise ValueError("at least one Gemini slot is required")
        self._slots: list[dict[str, Any]] = []
        self._tiers: list[list[int]] = []
        self._tier_rings: list[list[int]] = []
        self._tier_ptrs: list[int] = []

        valid_raw = [s for s in slots if str(s.get("base") or "") and str(s.get("key") or "")]
        if not valid_raw:
            raise ValueError("no valid Gemini slot credentials")
        raw_tiers = _slot_tiers(valid_raw)
        unique_tiers = sorted(set(raw_tiers))
        tier_map = {t: pos for pos, t in enumerate(unique_tiers)}
        for _ in unique_tiers:
            self._tiers.append([])
            self._tier_rings.append([])
            self._tier_ptrs.append(0)

        for idx, (raw, raw_t) in enumerate(zip(valid_raw, raw_tiers)):
            base = str(raw.get("base") or "")
            key = str(raw.get("key") or "")
            tier_id = tier_map[raw_t]
            weight = max(1, min(16, _positive_int(raw.get("concurrency"), 1)))
            spec = {
                "name": str(raw.get("name") or f"slot_{idx}"),
                "base": base,
                "key": key,
                "model": str(raw.get("model") or ""),
                "concurrency": weight,
                "_idx": idx,
                "_tier": tier_id,
            }
            self._slots.append(spec)
            self._tiers[tier_id].append(idx)
            self._tier_rings[tier_id].extend([idx] * weight)

        if not self._slots:
            raise ValueError("no valid Gemini slot credentials")
        self._time = time_fn or time.monotonic
        self._cooldown_until: list[float] = [0.0] * len(self._slots)
        self._consec_failures: list[int] = [0] * len(self._slots)
        self._last_errors: list[str] = [""] * len(self._slots)
        self._fallback_count = 0
        self._tier_success_counts: dict[int, int] = {t: 0 for t in range(len(self._tiers))}
        self._lock = threading.Lock()

    def _next_in_tier_locked(self, tier_id: int, now: float, *, allow_cooled: bool = False) -> int | None:
        ring = self._tier_rings[tier_id]
        if not ring:
            return None
        ptr = self._tier_ptrs[tier_id]
        n = len(ring)
        for step in range(n):
            idx = ring[(ptr + step) % n]
            if allow_cooled or self._cooldown_until[idx] <= now:
                self._tier_ptrs[tier_id] = (ptr + step + 1) % n
                return idx
        return None

    def acquire_slot_spec(self) -> dict[str, Any]:
        with self._lock:
            now = self._time()
            for tier_id in range(len(self._tiers)):
                chosen = self._next_in_tier_locked(tier_id, now, allow_cooled=False)
                if chosen is not None:
                    return dict(self._slots[chosen])
            chosen = self._next_in_tier_locked(0, now, allow_cooled=True)
            return dict(self._slots[chosen if chosen is not None else 0])

    def acquire_slot(self) -> tuple[str, str]:
        spec = self.acquire_slot_spec()
        return str(spec["base"]), str(spec["key"])

    def iter_failover_slots(self) -> list[dict[str, Any]]:
        with self._lock:
            now = self._time()
            candidates: list[dict[str, Any]] = []
            for tier_id in range(len(self._tiers)):
                chosen = self._next_in_tier_locked(tier_id, now, allow_cooled=False)
                if chosen is not None:
                    candidates.append(dict(self._slots[chosen]))
            if candidates:
                return candidates
            for tier_id in range(len(self._tiers)):
                chosen = self._next_in_tier_locked(tier_id, now, allow_cooled=True)
                if chosen is not None:
                    candidates.append(dict(self._slots[chosen]))
            return candidates

    def record_success(self, slot_idx: int, tier_id: int | None = None) -> None:
        with self._lock:
            if 0 <= slot_idx < len(self._slots):
                self._cooldown_until[slot_idx] = 0.0
                self._consec_failures[slot_idx] = 0
                self._last_errors[slot_idx] = ""
                t = int(self._slots[slot_idx]["_tier"]) if tier_id is None else int(tier_id)
                self._tier_success_counts[t] = self._tier_success_counts.get(t, 0) + 1

    def record_failure(self, slot_idx: int, exc: Exception) -> float:
        with self._lock:
            if not (0 <= slot_idx < len(self._slots)):
                return 0.0
            self._consec_failures[slot_idx] += 1
            dur = _cooldown_duration_s(exc, self._consec_failures[slot_idx])
            self._cooldown_until[slot_idx] = self._time() + dur
            self._last_errors[slot_idx] = type(exc).__name__
            return dur

    def execute(self, fn: Any, *, treat_content_filter_as_error: bool = True) -> Any:
        candidates = self.iter_failover_slots()
        last_exc: Exception | None = None
        failover_log = logging.getLogger("koeaxis.llm_failover")
        for idx, slot in enumerate(candidates):
            has_backup = idx < len(candidates) - 1
            prev = getattr(_FAILOVER_STATE, "has_backup", False)
            _FAILOVER_STATE.has_backup = has_backup
            try:
                res = fn(slot)
            except Exception as exc:
                if type(exc).__name__ == "CircuitOpen":
                    raise
                last_exc = exc
                self.record_failure(int(slot["_idx"]), exc)
                if has_backup:
                    next_slot = candidates[idx + 1]
                    with self._lock:
                        self._fallback_count += 1
                    failover_log.warning(
                        "LLM slot %s (%s / %s) failed (%s); failing over to %s (%s / %s)",
                        slot.get("name"),
                        urlparse(slot.get("base") or "").netloc,
                        slot.get("model"),
                        type(exc).__name__,
                        next_slot.get("name"),
                        urlparse(next_slot.get("base") or "").netloc,
                        next_slot.get("model"),
                    )
                    continue
                raise
            finally:
                _FAILOVER_STATE.has_backup = prev

            if treat_content_filter_as_error and has_backup and _is_blocked_content_filter(res):
                err = RuntimeError("content_filter empty response")
                last_exc = err
                self.record_failure(int(slot["_idx"]), err)
                next_slot = candidates[idx + 1]
                with self._lock:
                    self._fallback_count += 1
                failover_log.warning(
                    "LLM slot %s (%s / %s) returned content_filter; failing over to %s (%s / %s)",
                    slot.get("name"),
                    urlparse(slot.get("base") or "").netloc,
                    slot.get("model"),
                    next_slot.get("name"),
                    urlparse(next_slot.get("base") or "").netloc,
                    next_slot.get("model"),
                )
                continue

            self.record_success(int(slot["_idx"]), int(slot["_tier"]))
            return res
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No Gemini slots available")

    def summary(self) -> dict[str, Any]:
        with self._lock:
            now = self._time()
            return {
                "tier_count": len(self._tiers),
                "fallback_count": self._fallback_count,
                "tier_success_counts": {str(k): v for k, v in sorted(self._tier_success_counts.items())},
                "slots": [
                    {
                        "name": s["name"],
                        "tier": s["_tier"],
                        "host": (urlparse(s["base"]).netloc or "").lower(),
                        "model": s["model"],
                        "cooled_down": self._cooldown_until[s["_idx"]] > now,
                        "last_error": self._last_errors[s["_idx"]],
                    }
                    for s in self._slots
                ],
            }


def resolve_stage_reasoning_effort(api: Any, stage_key: str, stage_env: str, default: str = "") -> str:
    """Resolve stage-specific then global reasoning effort ('low'|'medium'|'high'|'xhigh'|'')."""
    from host.contracts import ModuleError
    from modules.official.common.config_helpers import config_entry

    declared = (getattr(api, "declaration", None) or {}).get("environment") or []

    def _from_env(name: str) -> str:
        if name in declared:
            return str(api.environment(name, "") or "").strip()
        return ""

    candidates = (
        config_entry(api, stage_key, None),
        _from_env(stage_env),
        config_entry(api, "reasoning_effort", None),
        _from_env("KOEAXIS_REASONING_EFFORT"),
    )
    for raw in candidates:
        if raw in (None, ""):
            continue
        val = str(raw).strip().lower()
        if val not in VALID_REASONING_EFFORTS:
            raise ModuleError("InvalidConfig", f"unknown reasoning_effort: {val}")
        return val
    return default


def redact_slots_policy(granted: bool, slots: list[dict[str, str]], before: str) -> dict[str, Any]:
    sent = correct_gemini_model(before)
    return {
        "online_granted": bool(granted),
        "slot_count": len(slots),
        "model_before": before,
        "model_sent": sent,
        "model_ok": is_accepted_gemini_model(sent),
        "endpoints": [endpoint_view(slot["base"]) for slot in slots],
    }


def load_translate_reuse(directory: Any, expected_model: str | None = None) -> dict[str, Any]:
    """Index saved translate responses by exact prompt sha. Call order is not an identity."""
    path = Path(str(directory or "").strip())
    if not path.is_dir():
        raise ValueError("translate reuse calls missing")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for file in sorted(item for item in path.glob("*.json") if item.is_file()):
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or payload.get("reused") is True:
            continue
        if payload.get("stage") not in (None, "translate"):
            continue
        prompt = payload.get("prompt")
        response = payload.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str):
            continue
        prompt_sha = payload.get("prompt_sha256")
        response_sha = payload.get("response_sha256")
        if _sha_text(prompt) != prompt_sha or _sha_text(response) != response_sha:
            continue
        if payload.get("ok") is not True or not response.strip():
            continue
        if expected_model is not None:
            if payload.get("model") != expected_model:
                continue
        elif not is_accepted_gemini_model(payload.get("model")):
            continue
        grouped.setdefault(prompt_sha, []).append({
            "response": response,
            "response_sha256": response_sha,
            "source": file.name,
            "model": payload.get("model"),
        })
    accepted = {}
    ambiguous = 0
    for key, items in grouped.items():
        if len({item["response_sha256"] for item in items}) != 1:
            ambiguous += 1
            continue
        accepted[key] = items[-1]
    return {"by_prompt": accepted, "ambiguous": ambiguous, "files": sum(len(items) for items in grouped.values())}
