"""Read-only offline second opinion on uncertain ASS speakers; emits JSON to stdout."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.official.common.speaker_assign import load_cached_speaker_track, load_enrollment
from modules.official.stage_export.cue_review import limited_threads, review_cues
from modules.official.stage_export.review_bundle import _parse_ass_cues
from modules.official.stage_export.speaker_export import SPEAKER_UNSURE, member_styles


def probe(work: Path, enrollment_path: Path, weights: str | None = None) -> dict:
    audio = work / "audio.wav"
    track = load_cached_speaker_track(audio, work, enrollment_path)
    if track is None:
        raise ValueError("Missing or mismatched speaker cache: use this run's original audio and enrollment")
    enrollment = load_enrollment(enrollment_path)
    styles = member_styles(track.members, enrollment.ass.get("styles") or {})
    names = {line.split(":", 1)[1].split(",", 1)[0].strip(): name for name, line in styles.items()}
    if len(names) != len(track.members):
        raise ValueError("Ambiguous speaker styles")
    _, cues, _ = _parse_ass_cues(work / "export/subtitles.ass")
    overlays = [(c["s_ms"], c["e_ms"]) for c in cues if c["layer"] != 0]
    pending = [dict(c, current=names.get(c["style"])) for c in cues
               if c["layer"] == 0 and c["name"] == SPEAKER_UNSURE]
    return review_cues(audio, track, enrollment_path, pending, overlays, weights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path, help="Completed work directory containing export/subtitles.ass")
    parser.add_argument("--enrollment", required=True, type=Path, help="Voiceprint enrollment used by this run")
    parser.add_argument("--weights", help="ReDimNet-M weights if this task did not use the default file")
    args = parser.parse_args()
    with limited_threads():
        report = probe(args.work, args.enrollment, args.weights)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
