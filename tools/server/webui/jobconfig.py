"""Thin STD-20 entrypoint forwarding to `modules.official.service_jobs.jobconfig`."""
from importlib import import_module
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_IMPL = import_module("modules.official.service_jobs.jobconfig")
sys.modules[__name__] = _IMPL
