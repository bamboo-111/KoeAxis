"""Build validated speaker enrollment JSON files from raw audio/video dry clips."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from modules.official.stage_speaker import voiceprint

MIN_WINDOW_RMS = 1e-3
DEFAULT_DECIMALS = 6


def _to_16k_wav(source: Path, dest: Path) -> Path:
    if source.suffix.lower() == ".wav":
        try:
            voiceprint.read_wav_16k(source)
            return source
        except Exception:
            pass
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(voiceprint.SAMPLE_RATE),
            "-sample_fmt",
            "s16",
            str(dest),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=True,
    )
    return dest


def _extract_member_centroid(
    clips: list[Path],
    model: Any,
    *,
    win: float,
    hop: float,
    device: str,
    tmp_dir: Path,
) -> tuple[list[float], int]:
    all_vecs: list[np.ndarray] = []
    min_samples = max(1, int(round(win * voiceprint.SAMPLE_RATE)))
    for idx, clip in enumerate(clips):
        wav_path = _to_16k_wav(clip, tmp_dir / f"clip_{idx}.wav")
        samples = voiceprint.read_wav_16k(wav_path)
        if len(samples) < min_samples:
            raise ValueError(f"clip too short (< {win}s): {clip.name}")
        emb = voiceprint.window_embeddings(samples, model, win=win, hop=hop, device=device)
        w, h = int(win * voiceprint.SAMPLE_RATE), int(hop * voiceprint.SAMPLE_RATE)
        raw_frames = np.lib.stride_tricks.sliding_window_view(samples, w)[:: max(1, h)]
        if len(raw_frames) == len(emb):
            rms = np.sqrt(np.mean(np.square(raw_frames), axis=1))
            active = emb[rms >= MIN_WINDOW_RMS]
            if len(active):
                emb = active
        all_vecs.append(emb)
    merged = np.concatenate(all_vecs, axis=0)
    if not len(merged):
        raise ValueError("no voiced windows extracted from clips")
    centroid = merged.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm <= 1e-12 or not np.isfinite(norm):
        raise ValueError("invalid degenerate embedding norm")
    centroid = centroid / norm
    return [round(float(x), DEFAULT_DECIMALS) for x in centroid.tolist()], int(len(merged))


def build_enrollment_file(
    *,
    template_enrollment_path: Path,
    weights_path: Path,
    output_path: Path,
    members_clips: dict[str, list[Path]],
    device: str = "cpu",
) -> dict[str, Any]:
    """Compute ReDimNet centroids for each speaker and write a validated enrollment JSON."""
    if not members_clips:
        raise ValueError("at least one speaker with audio clips is required")
    template = json.loads(Path(template_enrollment_path).read_text(encoding="utf-8-sig"))
    tpl_members = template.get("members") or {}
    if not isinstance(tpl_members, dict) or not tpl_members:
        raise ValueError("template enrollment has no reference members")
    expected_dim = len(next(iter(tpl_members.values())))
    model_name = str(template.get("model") or "redimnet_m")
    weights_label = str(template.get("weights") or "")
    win = float(template.get("win", 0.75))
    hop = float(template.get("hop", 0.2))
    resolved_device = voiceprint.resolve_device(device)
    model = voiceprint.load_redimnet(weights_path, resolved_device)
    encoded_members: dict[str, list[float]] = {}
    windows_per_member: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="koeaxis-enroll-") as tmp:
        tmp_dir = Path(tmp)
        for idx, (speaker, clips) in enumerate(members_clips.items()):
            name = str(speaker or "").strip()
            if not name:
                raise ValueError("speaker name cannot be empty")
            if not clips:
                raise ValueError(f"speaker {name} has no clips")
            member_dir = tmp_dir / f"m{idx}"
            member_dir.mkdir(parents=True, exist_ok=True)
            vec, win_count = _extract_member_centroid(
                [Path(c) for c in clips],
                model,
                win=win,
                hop=hop,
                device=resolved_device,
                tmp_dir=member_dir,
            )
            if len(vec) != expected_dim:
                raise ValueError(f"dimension mismatch for {name}: got {len(vec)}, expected {expected_dim}")
            encoded_members[name] = vec
            windows_per_member[name] = win_count
    payload: dict[str, Any] = {
        "model": model_name,
        "weights": weights_label,
        "win": win,
        "hop": hop,
        "members": encoded_members,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_out, output_path)
    return {
        "name": output_path.name,
        "members": sorted(encoded_members),
        "model": model_name,
        "hop": hop,
        "windows_per_member": windows_per_member,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="JSON spec with template, weights, output, members")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    members_clips = {
        str(name): [Path(p) for p in paths]
        for name, paths in (spec.get("members") or {}).items()
    }
    summary = build_enrollment_file(
        template_enrollment_path=Path(spec["template"]),
        weights_path=Path(spec["weights"]),
        output_path=Path(spec["output"]),
        members_clips=members_clips,
        device=args.device,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
