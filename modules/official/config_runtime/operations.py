"""Official Host-managed credentials reference resolver and immutable ConfigView builder."""
from __future__ import annotations

from pathlib import Path

from host.contracts import ModuleError, ref, returned
from modules.official.common.stage_runtime import config_entry

VERSION = "0.1.0-real-chain-runner"

SECRET_ENV_NAMES = (
    "QIANWEN_API_KEY",
    "ELEVENLABS_API_KEY",
    "GEMINI_API_KEY",
    *(f"GEMINI_API_KEY_{i}" for i in range(1, 10)),
)
ONLINE_FLAG_ENV_NAMES = ("REAL_LLM_STAGES_ONLINE",)
CREDENTIAL_ENV_NAMES = SECRET_ENV_NAMES + ONLINE_FLAG_ENV_NAMES

LLM_ROUTE_ENV_NAMES = (
    "GEMINI_BASE_URL",
    "GEMINI_MODEL",
    "GEMINI_CONCURRENCY",
    *(f"GEMINI_BASE_URL_{i}" for i in range(1, 10)),
    *(f"GEMINI_MODEL_{i}" for i in range(1, 10)),
    *(f"GEMINI_CONCURRENCY_{i}" for i in range(1, 10)),
    "KOEAXIS_SPLIT_MODEL",
    "KOEAXIS_TRANSLATE_MODEL",
    "KOEAXIS_AUDIO_REVIEW_MODEL",
    "KOEAXIS_REASONING_EFFORT",
    "KOEAXIS_SPLIT_REASONING_EFFORT",
    "KOEAXIS_TRANSLATE_REASONING_EFFORT",
    "KOEAXIS_AUDIO_REVIEW_REASONING_EFFORT",
)

CONFIG_ENV_NAMES = (
    "KOEAXIS_LEGACY_ROOT",
    "KOEAXIS_STAGE_ISOLATION",
    "KOEAXIS_ALIGN_BF16_STORAGE",
    "KOEAXIS_CPU_THREADS",
    "OPT54_CONTENT_CONTEXT",
    "KOEAXIS_GLOSSARY",
    "KOEAXIS_PROMPT_VERSION",
    "KOEAXIS_CUSTOM_PROMPT",
    *LLM_ROUTE_ENV_NAMES,
)


def _resolve_credentials(api):
    secret_refs = {}
    for name in SECRET_ENV_NAMES:
        value = api.environment(name, "")
        present = isinstance(value, str) and bool(value.strip())
        secret_refs[name] = {"source": "env", "key": name, "present": present}
    online_flags = {}
    for name in ONLINE_FLAG_ENV_NAMES:
        value = api.environment(name, "")
        online_flags[name] = value == "1"
    return {"secret_refs": secret_refs, "online_flags": online_flags}, []


def _resolve_config_view(arguments, api, interface_version):
    cfg = arguments.get("config")
    if not isinstance(cfg, dict):
        raise ModuleError("InvalidConfig", "config_manager requires object config")

    creds_res = api.call(ref("credentials", "resolve_refs", interface_version), {})
    creds = returned(creds_res)
    secret_refs = creds.get("secret_refs")
    online_flags = creds.get("online_flags")
    if not isinstance(secret_refs, dict) or not isinstance(online_flags, dict):
        raise ModuleError("InvalidConfig", "credentials returned invalid reference structure")

    provenance = []

    def record_source(field, source, detail=None):
        item = {"field": field, "source": source}
        if detail is not None:
            item["detail"] = detail
        provenance.append(item)

    raw_legacy = api.environment("KOEAXIS_LEGACY_ROOT", None)
    if isinstance(raw_legacy, str) and raw_legacy.strip():
        if not Path(raw_legacy).is_absolute():
            raise ModuleError("InvalidConfig", "legacy_root_requires_absolute_path")
        legacy_root = raw_legacy.strip()
        record_source("legacy_root", "env", "KOEAXIS_LEGACY_ROOT")
    else:
        legacy_root = ""
        record_source("legacy_root", "default")

    raw_isolation = api.environment("KOEAXIS_STAGE_ISOLATION", None)
    isolation_str = "1" if raw_isolation is None else raw_isolation
    if isolation_str not in ("0", "1"):
        raise ModuleError("InvalidConfig", "KOEAXIS_STAGE_ISOLATION must be 0 or 1")
    stage_isolation = isolation_str == "1"
    record_source("stage_isolation", "env" if raw_isolation is not None else "default")

    raw_bf16 = api.environment("KOEAXIS_ALIGN_BF16_STORAGE", None)
    align_bf16_storage = "1" if raw_bf16 is None else raw_bf16
    if align_bf16_storage not in ("0", "1", "2", "3"):
        raise ModuleError("InvalidConfig", "KOEAXIS_ALIGN_BF16_STORAGE must be 0, 1, 2 or 3")
    record_source("align_bf16_storage", "env" if raw_bf16 is not None else "default")

    if "content_context" in cfg:
        content_context = cfg["content_context"]
        record_source("content_context", "config")
    else:
        raw_ctx = api.environment("OPT54_CONTENT_CONTEXT", None)
        content_context = "" if raw_ctx is None else raw_ctx
        record_source("content_context", "env" if raw_ctx is not None else "default")
    if not isinstance(content_context, str) or content_context not in ("", "togeradi-v1"):
        raise ModuleError("InvalidConfig", "unknown content_context")

    raw_glossary = api.environment("KOEAXIS_GLOSSARY", None)
    glossary = "" if raw_glossary is None else str(raw_glossary).strip()
    record_source("glossary", "env" if raw_glossary is not None else "default")

    raw_prompt_ver = api.environment("KOEAXIS_PROMPT_VERSION", None)
    prompt_version = "" if raw_prompt_ver is None else str(raw_prompt_ver).strip()
    record_source("prompt_version", "env" if raw_prompt_ver is not None else "default")

    raw_custom_prompt = api.environment("KOEAXIS_CUSTOM_PROMPT", None)
    custom_prompt = "" if raw_custom_prompt is None else str(raw_custom_prompt)
    record_source("custom_prompt", "env" if raw_custom_prompt is not None else "default")

    raw_cpu_threads = api.environment("KOEAXIS_CPU_THREADS", None)
    cpu_threads = None if raw_cpu_threads is None else str(raw_cpu_threads)
    record_source("cpu_threads", "env" if raw_cpu_threads is not None else "default")

    audio_review_provider = "gemini"
    record_source("audio_review_provider", "default")

    raw_split_model = api.environment("KOEAXIS_SPLIT_MODEL", None)
    split_model = "" if raw_split_model is None else str(raw_split_model).strip()
    record_source("split_model", "env" if raw_split_model is not None else "default")

    raw_translate_model = api.environment("KOEAXIS_TRANSLATE_MODEL", None)
    translate_model = "" if raw_translate_model is None else str(raw_translate_model).strip()
    record_source("translate_model", "env" if raw_translate_model is not None else "default")

    raw_audio_model = api.environment("KOEAXIS_AUDIO_REVIEW_MODEL", None)
    audio_review_model = "" if raw_audio_model is None else str(raw_audio_model).strip()
    record_source("audio_review_model", "env" if raw_audio_model is not None else "default")

    valid_efforts = ("", "low", "medium", "high", "xhigh")
    raw_global_effort = api.environment("KOEAXIS_REASONING_EFFORT", None)
    global_effort = "" if raw_global_effort is None else str(raw_global_effort).strip().lower()
    if global_effort not in valid_efforts:
        raise ModuleError("InvalidConfig", "unknown reasoning_effort")
    effort_values = {"reasoning_effort": global_effort}
    record_source("reasoning_effort", "env" if raw_global_effort is not None else "default")
    for field_name, env_name, stage_default in (
        ("split_reasoning_effort", "KOEAXIS_SPLIT_REASONING_EFFORT", "medium"),
        ("translate_reasoning_effort", "KOEAXIS_TRANSLATE_REASONING_EFFORT", "medium"),
        ("audio_review_reasoning_effort", "KOEAXIS_AUDIO_REVIEW_REASONING_EFFORT", "medium"),
    ):
        raw_effort = api.environment(env_name, None)
        explicit = "" if raw_effort is None else str(raw_effort).strip().lower()
        if explicit not in valid_efforts:
            raise ModuleError("InvalidConfig", f"unknown {field_name}")
        if explicit:
            effort_values[field_name] = explicit
            record_source(field_name, "env", env_name)
        elif global_effort:
            effort_values[field_name] = global_effort
            record_source(field_name, "env", "KOEAXIS_REASONING_EFFORT")
        else:
            effort_values[field_name] = stage_default
            record_source(field_name, "default")

    llm_routes = {}
    for name in LLM_ROUTE_ENV_NAMES:
        val = api.environment(name, None)
        if val is not None:
            llm_routes[name] = str(val)
    if llm_routes:
        record_source("llm_routes", "env", sorted(llm_routes))

    allow_partial_audio_review = cfg.get("allow_partial_audio_review", False)
    if type(allow_partial_audio_review) is not bool:
        raise ModuleError("InvalidConfig", "allow_partial_audio_review must be boolean")
    record_source("allow_partial_audio_review", "config" if "allow_partial_audio_review" in cfg else "default")
    rescan_limit = cfg.get("overlap_rescan_limit", 3)
    if type(rescan_limit) is not int or not 0 <= rescan_limit <= 4:
        raise ModuleError("InvalidConfig", "overlap_rescan_limit must be an integer from 0 to 4")
    record_source("overlap_rescan_limit", "config" if "overlap_rescan_limit" in cfg else "default")
    record_source("speaker_review_weights", "config" if cfg.get("weights") else "default")

    record_source("secret_refs", "credentials", sorted(secret_refs))
    record_source("online_flags", "credentials", sorted(online_flags))

    entries = {
        "legacy_root": legacy_root,
        "stage_isolation": stage_isolation,
        "align_bf16_storage": align_bf16_storage,
        "content_context": content_context,
        "glossary": glossary,
        "prompt_version": prompt_version,
        "custom_prompt": custom_prompt,
        "cpu_threads": cpu_threads,
        "split_model": split_model,
        "translate_model": translate_model,
        "audio_review_provider": audio_review_provider,
        "audio_review_model": audio_review_model,
        "allow_partial_audio_review": allow_partial_audio_review,
        "overlap_rescan_limit": rescan_limit,
        "speaker_review_weights": str(cfg.get("weights") or ""),
        **effort_values,
        "llm_routes": llm_routes,
        "secret_refs": secret_refs,
        "online_flags": online_flags,
    }
    evaluation_records = [{
        "event": "config.manager.resolve_view",
        "run_id": api.context["run_id"],
        "binding_id": api.context["binding_id"],
    }]
    config_view = {
        "entries": entries,
        "provenance": provenance,
        "evaluation_records": evaluation_records,
    }
    if hasattr(api, "redact") and api.redact(config_view) != config_view:
        raise ModuleError("SecretInConfig", "credential value leaked into config_view")
    return {"config_view": config_view}, []


class Implementation:
    """Host entrypoint for official `credentials` and `config.manager` roles."""

    def __init__(self, settings):
        self.role = settings["role"]
        self.interface_version = settings.get("interface_version", VERSION)

    def invoke(self, operation, arguments, api):
        if self.role == "credentials":
            if operation != "resolve_refs":
                raise ModuleError("UnknownOperation", operation)
            return _resolve_credentials(api)
        if self.role == "config_manager":
            if operation != "resolve_view":
                raise ModuleError("UnknownOperation", operation)
            return _resolve_config_view(arguments, api, self.interface_version)
        raise ModuleError("InvalidConfig", "unknown config runtime role: " + str(self.role))
