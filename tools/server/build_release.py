"""Thin STD-20 entrypoint forwarding to `modules.official.distribution.release_builder`."""
from importlib import import_module
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_IMPL = import_module("modules.official.distribution.release_builder")
if __name__ == "__main__":
    raise SystemExit(_IMPL.main())
sys.modules[__name__] = _IMPL
