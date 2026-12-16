"""Job configuration for the KoeAxis WebUI: one template, a closed set of overrides."""
import copy
import json
import re
from pathlib import Path

from modules.official.common.program_rules import legacy_owner

OVERRIDABLE_CONFIG = ("media", "enrollment")
PROMPT_VERSIONS = ("v1", "v2")
CONTEXTS = ("", "togeradi-v1")
MAX_CUSTOM_PROMPT = 2000
NAME = re.compile(r"[\w][\w.\- ]{0,78}\Z")


class OptionError(ValueError):
    pass


def safe_name(name):
    if not isinstance(name, str) or not NAME.fullmatch(name) or ".." in name:
        raise OptionError("invalid_name")
    return name


def scope_template(template, selected):
    """Scope a freshly loaded WebUI template without dropping custom ASR inputs."""
    cfg = template["config"]
    cfg.pop("content_context", None)  # The validated job option owns the selection.

    def foreign(value):
        owner = legacy_owner(value, "legacy_asr_digests")
        return owner and owner != selected

    cloud = cfg.get("cloud_asr") or {}
    for provider in (cloud, cloud.get("secondary") or {}):
        for key in ("context", "keyterms"):
            if key in provider and foreign(provider[key]):
                del provider[key]

    options = cfg.get("transcribe_options") or []
    if "--asr-context-file" in options:
        index = options.index("--asr-context-file")
        if index + 1 < len(options):
            path = Path(options[index + 1])
            if path.is_file() and foreign(path.read_text(encoding="utf-8-sig").strip()):
                del options[index:index + 2]
                if "--asr-context-mode" in options:
                    mode = options.index("--asr-context-mode")
                    del options[mode:mode + 2]


def build_config(template, media, enrollment=None):
    """Deep-copy the template and set only media (and optionally enrollment)."""
    cfg = copy.deepcopy(template)
    if not isinstance(cfg.get("config"), dict):
        raise OptionError("template_without_config")
    cfg["config"]["media"] = str(media)
    if enrollment is not None:
        cfg["config"]["enrollment"] = str(enrollment)
    return cfg


def diff_paths(a, b, prefix=""):
    """Leaf paths where a and b differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            path = prefix + "/" + key
            if key not in a or key not in b:
                out.append(path)
            else:
                out += diff_paths(a[key], b[key], path)
        return out
    return [] if a == b else [prefix]


def check_against_template(template, cfg, allowed=("/config/media", "/config/enrollment")):
    """Reject configs that differ from the template outside the allowed paths."""
    extra = [p for p in diff_paths(template, cfg) if p not in allowed]
    if extra:
        raise OptionError("config_differs_from_template:" + ",".join(extra))


def validate_enrollment(data, default):
    """data/default: parsed enrollment json. Same model and weights file as the default are required."""
    if not isinstance(data, dict) or not isinstance(data.get("members"), dict) or not data["members"]:
        raise OptionError("enrollment_without_members")
    dims = set()
    for name, vec in data["members"].items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(vec, list)
            or not vec
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vec)
        ):
            raise OptionError("enrollment_bad_member")
        dims.add(len(vec))
    if len(dims) != 1:
        raise OptionError("enrollment_dimension_mismatch")
    for key in ("model", "weights"):
        if data.get(key, "") != default.get(key, ""):
            raise OptionError("enrollment_" + key + "_differs_from_deployed")
    for key in ("win", "hop"):
        value = data.get(key, default.get(key))
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0.05 <= value <= 5:
            raise OptionError("enrollment_bad_" + key)
    if dims != {len(next(iter(default["members"].values())))}:
        raise OptionError("enrollment_dimension_differs_from_deployed")
    return {
        "members": sorted(data["members"]),
        "model": data.get("model"),
        "win": data.get("win", default.get("win")),
        "hop": data.get("hop", default.get("hop")),
    }


def validate_glossary(path):
    """UTF-8 CSV with header group,source,target,note and at least one usable row; limited size."""
    import csv

    path = Path(path)
    if path.stat().st_size > 2 * 1024 * 1024:
        raise OptionError("glossary_too_large")
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"source", "target"} <= set(reader.fieldnames or ()):
                raise OptionError("glossary_bad_header")
            rows = sum(
                1 for r in reader if (r.get("source") or "").strip() and (r.get("target") or "").strip()
            )
    except (UnicodeDecodeError, csv.Error):
        raise OptionError("glossary_not_csv") from None
    if not rows:
        raise OptionError("glossary_empty")


def validate_prompt(version, context, custom):
    if version not in PROMPT_VERSIONS:
        raise OptionError("unknown_prompt_version")
    if context not in CONTEXTS:
        raise OptionError("unknown_content_context")
    if not isinstance(custom, str) or len(custom) > MAX_CUSTOM_PROMPT or "\x00" in custom:
        raise OptionError("custom_prompt_invalid")


def job_environment(
    glossary_path,
    prompt_version,
    context,
    custom,
    *,
    allow_others=None,
    active_speakers=None,
):
    """Extra environment for the stage workers; defaults reproduce the current behavior."""
    env = {
        "KOEAXIS_GLOSSARY": str(glossary_path) if glossary_path else "none",
        "KOEAXIS_PROMPT_VERSION": prompt_version,
        "KOEAXIS_CUSTOM_PROMPT": custom,
    }
    if context:
        env["OPT54_CONTENT_CONTEXT"] = context
    if allow_others is not None:
        env["KOEAXIS_ALLOW_OTHERS"] = "1" if allow_others else "0"
    if active_speakers:
        env["KOEAXIS_ACTIVE_SPEAKERS"] = ",".join(str(x) for x in active_speakers)
    return env


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
