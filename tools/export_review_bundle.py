"""Export a zero-redundancy Codex second-pass review ZIP bundle from any completed KoeAxis run."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.official.stage_export.review_bundle import build_review_bundle_zip  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Completed run directory containing work/")
    parser.add_argument("--ass", default="", help="Optional explicit final bilingual ASS path")
    parser.add_argument("--glossary", default="", help="Optional glossary CSV path")
    parser.add_argument("--out", default="", help="Output ZIP path (default: <run-dir>/work/export/review_bundle.zip)")
    parser.add_argument("--audio", choices=("clips", "none"), default="clips")
    parser.add_argument("--max-clips", type=int, default=24)
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    out_zip = Path(args.out).resolve() if args.out else (run_dir / "work/export/review_bundle.zip")
    ass_path = Path(args.ass).resolve() if args.ass else None
    glossary_path = Path(args.glossary).resolve() if args.glossary else None
    raw = build_review_bundle_zip(
        run_dir,
        output_zip=out_zip,
        ass_path=ass_path,
        glossary_path=glossary_path,
        audio_mode=args.audio,
        max_clips=args.max_clips,
    )
    print(f"Wrote {out_zip} ({len(raw)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
