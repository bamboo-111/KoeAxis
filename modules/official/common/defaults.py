"""Shared model and segmentation defaults owned by KoeAxis official modules."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ASR_MODEL = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_ALIGN_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_MODEL_CACHE_DIR = PROJECT_ROOT / ".model-cache"
DEFAULT_MAX_SEGMENT_SECONDS = 15.0
DEFAULT_MIN_SEGMENT_SECONDS = 2.0
