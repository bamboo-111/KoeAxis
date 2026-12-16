"""Phase 3 Domain 1 verification: official promotion, zero-legacy Host execution, equivalence, and release audit."""
from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.abc
import json
import os
import shutil
import sys
import tempfile
import unittest
import uuid
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ISO_SITE = ROOT / "module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages"
for p in (str(ISO_SITE), str(ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

from host.contracts import identity  # noqa: E402
from host.runtime import Host  # noqa: E402
from tools.server import build_release as release  # noqa: E402

DOMAIN1_MODULES = ("stage.correct", "quality", "stage.normalize", "stage.export")
RUNNER_PROFILES = ("", "-312", "-312-linux")


def _ensure_isolated_json_repair() -> None:
    import importlib
    iso_str = str(ISO_SITE)
    if iso_str in sys.path:
        sys.path.remove(iso_str)
    sys.path.insert(0, iso_str)
    for k in list(sys.modules):
        if k == "json_repair" or k.startswith("json_repair."):
            sys.modules.pop(k, None)
    importlib.invalidate_caches()


class _BlockLegacyFinder(importlib.abc.MetaPathFinder):
    def __init__(self, blocked_attempts: list[str]) -> None:
        self.blocked_attempts = blocked_attempts

    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in ("qwen_asr", "optimizer"):
            self.blocked_attempts.append(fullname)
            raise ImportError(f"blocked legacy import: {fullname}")
        return None


@contextlib.contextmanager
def _block_legacy_imports():
    saved_modules = {
        k: v for k, v in sys.modules.items() if k.split(".", 1)[0] in ("qwen_asr", "optimizer")
    }
    for k in saved_modules:
        sys.modules.pop(k, None)
    attempts: list[str] = []
    finder = _BlockLegacyFinder(attempts)
    sys.meta_path.insert(0, finder)
    try:
        yield attempts
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        for k in list(sys.modules):
            if k.split(".", 1)[0] in ("qwen_asr", "optimizer"):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _write_wav(path: Path, seconds: float = 4.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * int(16000 * seconds))


def _write_speaker_cache(
    audio_path: Path,
    npz_path: Path,
    enrollment_path: Path,
) -> None:
    from modules.official.stage_export.speaker_export import (
        STEP,
        cache_key,
        load_enrollment,
    )

    enrollment_data = {
        "members": {
            "理名": [1.0, 0.0],
            "朱李": [0.0, 1.0],
        },
        "ass": {
            "styles": {
                "理名": "Style: 1.理名,方正大黑_GBK,75,&H0000FFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,1.2,2,10,10,10,1",
                "朱李": "Style: 5.朱李,方正大黑_GBK,75,&H00FF8080,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,1.2,2,10,10,10,1",
            }
        },
    }
    _write_json(enrollment_path, enrollment_data)
    enrollment = load_enrollment(enrollment_path)
    key = cache_key(audio_path, enrollment, None)
    frames = 700
    scores = np.zeros((frames, 2), dtype=np.float16)
    scores[:250, 0] = 0.9
    scores[250:, 1] = 0.9
    tmp = npz_path.with_name(npz_path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        scores=scores,
        members=np.array(enrollment.members),
        step=STEP,
        meta=json.dumps({"key": key, "info": {"manual": False}}, ensure_ascii=False),
    )
    tmp.replace(npz_path)


def _populate_fixture_workdir(work: Path, enrollment_path: Path) -> tuple[str, str, Path]:
    """Populate a realistic deterministic workdir (clean + align + empty skip + speaker + cross-cue email)."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "reports").mkdir(exist_ok=True)
    (work / "export").mkdir(exist_ok=True)

    audio = work / "audio.wav"
    _write_wav(audio, seconds=6.5)
    _write_speaker_cache(audio, work / "speaker_scores.npz", enrollment_path)

    raw_transcript = [
        {
            "segment_id": "s1",
            "audio_path": "s1.wav",
            "global_start_time": 0.1,
            "global_end_time": 1.8,
            "text": "トゲラシ togeradi @ interfm . j p シュリーさん",
            "language": "Japanese",
            "status": "completed",
        },
        {
            "segment_id": "s2",
            "audio_path": "s2.wav",
            "global_start_time": 1.9,
            "global_end_time": 2.1,
            "text": "",
            "language": "Japanese",
            "status": "completed",
        },
        {
            "segment_id": "s3",
            "audio_path": "s3.wav",
            "global_start_time": 2.2,
            "global_end_time": 5.5,
            "text": "メールは user@example.com foo@example.com です。",
            "language": "Japanese",
            "status": "completed",
        },
    ]
    _write_json(work / "transcript_segments.raw.json", raw_transcript)
    _write_json(work / "transcript_segments.json", raw_transcript)

    _write_json(
        work / "aligned_segments.json",
        [
            {
                "segment_id": "s1",
                "audio_path": "s1.wav",
                "global_start_time": 0.1,
                "global_end_time": 1.8,
                "text": "トゲラジtogeradi@interfm.jp朱李さん",
                "status": "completed",
                "tokens": [
                    {"text": "トゲラジ", "start_time": 0.1, "end_time": 0.6},
                    {"text": "togeradi@interfm.jp", "start_time": 0.6, "end_time": 1.3},
                    {"text": "朱李さん", "start_time": 1.3, "end_time": 1.8},
                ],
            },
            {
                "segment_id": "s2",
                "audio_path": "s2.wav",
                "global_start_time": 1.9,
                "global_end_time": 2.1,
                "text": "",
                "status": "completed",
                "align_skipped": "empty_text",
                "tokens": [],
            },
            {
                "segment_id": "s3",
                "audio_path": "s3.wav",
                "global_start_time": 2.2,
                "global_end_time": 5.5,
                "text": "メールは user@example.com foo@example.com です。",
                "status": "completed",
                "tokens": [
                    {"text": "メールは", "start_time": 2.2, "end_time": 3.0},
                    {"text": "user@example.com", "start_time": 3.0, "end_time": 4.0},
                    {"text": "foo@example.com", "start_time": 4.0, "end_time": 5.0},
                    {"text": "です。", "start_time": 5.0, "end_time": 5.5},
                ],
            },
        ],
    )

    cues = {
        "1": {
            "start_time": 100,
            "end_time": 1800,
            "original_subtitle": "トゲラジ togeradi@interfm.jp 朱李さん、",
            "translated_subtitle": "刺猬广播 togeradi@interfm.jp 朱李",
            "speaker": "理名",
            "asr_suspect": False,
            "needs_audio_review": False,
            "suspect_types": [],
            "suspect_reason": "",
            "confidence": 0.95,
        },
        "2": {
            "start_time": 2200,
            "end_time": 3100,
            "original_subtitle": "メールは user",
            "translated_subtitle": "邮件请发给",
            "speaker": "朱李",
            "asr_suspect": False,
            "needs_audio_review": False,
            "suspect_types": [],
            "suspect_reason": "",
            "confidence": 0.95,
        },
        "3": {
            "start_time": 3100,
            "end_time": 5500,
            "original_subtitle": "@example.com foo@example.com です。",
            "translated_subtitle": "example.com 这里。",
            "speaker": "朱李",
            "asr_suspect": False,
            "needs_audio_review": False,
            "suspect_types": [],
            "suspect_reason": "",
            "confidence": 0.95,
        },
    }
    _write_json(work / "split_segments.json", cues)
    _write_json(work / "translated_segments.json", cues)
    _write_json(work / "experiments" / "mimo-proofread" / "mimo_proofread_segments.json", cues)
    _write_json(work / "experiments" / "mimo-proofread" / "mimo_proofread_report.json", {"mode": "test", "status": "PASS"})
    _write_json(work / "media-source.json", {"schema": 1, "media_path": str(audio), "video": {"width": 1920, "height": 1080}})

    memory_path = work / "memory-v2.json"
    _write_json(
        memory_path,
        {
            "protect_cross_cue_addresses": True,
            "rules": [
                {"id": "sample-replace", "field": "translation", "pattern": "刺猬广播", "replace": "刺猬电台"},
                {"id": "mail-domain-fix", "field": "source", "pattern": r"example\.com", "replace": "blocked.example"},
            ],
        },
    )
    ass_ref = work / "reference.ass"
    ass_ref.write_text(
        "[Script Info]\nScriptType: v4.00+\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.10,0:00:01.80,1.理名,,0,0,0,,トゲラジ togeradi@interfm.jp 朱李さん\n",
        encoding="utf-8",
        newline="\n",
    )
    return str(memory_path), str(enrollment_path), ass_ref


def _normalize_report_paths(value: object, work_root: Path) -> object:
    old_prefix = str(work_root.resolve())
    posix_prefix = work_root.resolve().as_posix()

    def walk(item: object) -> object:
        if isinstance(item, str):
            return item.replace(old_prefix, "<WORK>").replace(posix_prefix, "<WORK>")
        if isinstance(item, list):
            return [walk(x) for x in item]
        if isinstance(item, dict):
            return {k: walk(v) for k, v in item.items()}
        return item

    return walk(value)


class AdmissionAndAstPurityTests(unittest.TestCase):
    def test_profiles_and_official_ast_purity(self):
        for suffix in RUNNER_PROFILES:
            profile_path = ROOT / f"module-registry/real_chain_runner/contracts-real-chain-runner{suffix}.json"
            catalog_path = ROOT / f"module-registry/real_chain_runner/catalog-real-chain-runner{suffix}.json"
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

            self.assertNotIn("legacy_sources", profile, f"legacy_sources must be omitted in {profile_path.name}")
            self.assertEqual(
                profile["modules"]["stage.correct"]["operations"]["run_bound"]["host_capabilities"],
                [],
            )
            by_mod = {r["module_id"]: r for r in catalog["implementations"]}
            for mod in DOMAIN1_MODULES:
                rec = by_mod[mod]
                self.assertEqual(rec["admission"], "official", f"{mod} must be official in {catalog_path.name}")
                self.assertTrue(
                    rec["source"].startswith("modules/official/"),
                    f"{mod} source must be under modules/official/: {rec['source']}",
                )
                content_paths = {item["path"] for item in rec["content_files"]}
                self.assertIn(rec["source"], content_paths)

        py_files = sorted((ROOT / "modules/official").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 35)
        for py_file in py_files:
            rel = py_file.relative_to(ROOT / "modules/official").as_posix()
            self.assertTrue(
                len(Path(rel).parts) <= 2,
                f"official module path exceeds Host single-subdir depth rule: {rel}",
            )
            tree = ast.parse(py_file.read_bytes(), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertNotIn(top, ("qwen_asr", "optimizer"), f"{py_file}: forbidden import {alias.name}")
                        self.assertFalse(
                            alias.name.startswith("modules.temporary"),
                            f"{py_file}: forbidden temporary dependency {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    self.assertNotIn(top, ("qwen_asr", "optimizer"), f"{py_file}: forbidden from-import {node.module}")
                    self.assertFalse(
                        node.module.startswith("modules.temporary"),
                        f"{py_file}: forbidden temporary from-import {node.module}",
                    )


class ZeroLegacyHostExecutionTests(unittest.TestCase):
    def test_host_executes_domain1_official_modules_without_legacy(self):
        _ensure_isolated_json_repair()
        registration = json.loads(
            (ROOT / "module-registry/real_chain_runner/plan-entry-312.json").read_text(encoding="utf-8")
        )
        out_rel = f"runs/experiments/P3D1-HOST-{uuid.uuid4().hex}"
        out_abs = ROOT / out_rel
        self.addCleanup(shutil.rmtree, out_abs, True)

        with _block_legacy_imports() as blocked_attempts:
            host = Host(ROOT, out_rel, registration)
            self.addCleanup(host.end_runs)

            records = [r for r in host.catalog["implementations"] if r["module_id"] in DOMAIN1_MODULES]
            self.assertEqual(len(records), 4)
            self.assertTrue(all(r["admission"] == "official" for r in records))
            ver = host.interface_version
            manifest = {
                "binding_id": "domain1-official",
                "implementations": [identity(r) for r in records],
                "root_operations": [
                    {"module_id": "stage.correct", "operation_id": "run_bound", "interface_version": ver},
                    {"module_id": "quality", "operation_id": "run", "interface_version": ver},
                    {"module_id": "stage.normalize", "operation_id": "run", "interface_version": ver},
                    {"module_id": "stage.export", "operation_id": "run", "interface_version": ver},
                ],
            }
            host.install_binding(manifest, records)
            host.new_task("d1-run", "domain1-official")
            task = {"run_id": "d1-run", "binding_id": "domain1-official"}

            work = out_abs / "work"
            memory_file, enrollment_file, ass_ref = _populate_fixture_workdir(work, out_abs / "enrollment.json")
            raw_source = work / "transcript_segments.raw.json"

            # 1. stage.correct
            refs = [
                {
                    "artifact_id": f"art-{name}",
                    "locator": f"correct/{name}",
                    "representation": "application/json; charset=utf-8",
                    "permissions": ["read", "write"],
                    "content_identity": None,
                    "state_owner": "stage.correct",
                    "writer_operation": manifest["root_operations"][0],
                    "lifetime": "run",
                }
                for name in ("raw-backup.json", "transcript_segments.json", "corrected_segments.json")
            ]
            res_correct = host.invoke(
                host.envelope(
                    task,
                    manifest["root_operations"][0],
                    {
                        "mode": "rules",
                        "raw_source": str(raw_source),
                        "raw_backup": refs[0],
                        "transcript_manifest": refs[1],
                        "report_manifest": refs[2],
                    },
                    artifact_refs=refs,
                )
            )
            self.assertEqual(res_correct["outcome"], "returned", res_correct)
            rep_correct = res_correct["returned"]["report"]
            self.assertEqual(rep_correct["corrected_count"], 3)
            self.assertGreaterEqual(rep_correct["changed"], 1)
            self.assertEqual(rep_correct["failed"], 0)
            self.assertTrue(rep_correct["load_transcripts"])
            shutil.copyfile(out_abs / "correct/transcript_segments.json", work / "transcript_segments.json")

            # 2. quality
            res_quality = host.invoke(
                host.envelope(
                    task,
                    manifest["root_operations"][1],
                    {"work": str(work), "memory": memory_file, "speaker": enrollment_file, "ass_reference": str(ass_ref)},
                )
            )
            self.assertEqual(res_quality["outcome"], "returned", res_quality)
            rep_quality = res_quality["returned"]["report"]
            self.assertEqual(rep_quality["returncode"], 0)
            self.assertNotEqual(rep_quality["business"]["status"], "FAIL")

            # 3. stage.normalize
            res_norm = host.invoke(
                host.envelope(
                    task,
                    manifest["root_operations"][2],
                    {"work": str(work), "memory": memory_file, "speaker": enrollment_file, "ass_reference": str(ass_ref)},
                )
            )
            self.assertEqual(res_norm["outcome"], "returned", res_norm)
            pm_report = json.loads((work / "reports/program_memory.json").read_text(encoding="utf-8"))
            self.assertIn("protected_cross_cue_addresses", pm_report)
            self.assertGreaterEqual(len(pm_report["protected_cross_cue_addresses"]), 1)
            self.assertGreaterEqual(pm_report["changed_cue_count"], 1)
            norm_data = json.loads((work / "normalized_segments.json").read_text(encoding="utf-8"))
            self.assertIn("刺猬电台", norm_data["1"]["translated_subtitle"])
            self.assertEqual(norm_data["2"]["original_subtitle"], "メールは user")
            # Protect the split address, apply the explicit rule to the second, keep both boundaries.
            self.assertEqual(norm_data["3"]["original_subtitle"], "@example.com foo@blocked.example です")

            # 4. stage.export (with speaker ASS, empty_text alignment skip, canvas, ass_reference)
            res_export = host.invoke(
                host.envelope(
                    task,
                    manifest["root_operations"][3],
                    {"work": str(work), "memory": memory_file, "speaker": enrollment_file, "ass_reference": str(ass_ref)},
                )
            )
            self.assertEqual(res_export["outcome"], "returned", res_export)
            rep_export = res_export["returned"]["report"]
            self.assertEqual(rep_export["returncode"], 0)
            self.assertEqual(rep_export["legacy_ass_similarity"]["status"], "preserved")
            self.assertTrue((work / "export/subtitles.srt").is_file())
            self.assertTrue((work / "export/subtitles.ass").is_file())
            ass_text = (work / "export/subtitles.ass").read_text(encoding="utf-8-sig")
            self.assertIn("PlayResX: 1920", ass_text)
            self.assertIn("PlayResY: 1080", ass_text)
            export_media = json.loads((work / "reports/export-media.json").read_text(encoding="utf-8"))
            self.assertEqual(export_media["video"], {"width": 1920, "height": 1080})
            self.assertTrue((work / "reports/ass_quality.aligned.json").is_file())

        self.assertEqual(blocked_attempts, [], f"Legacy imports attempted during Host run: {blocked_attempts}")


class LegacyEquivalenceTests(unittest.TestCase):
    @unittest.skip("legacy repo removed; Domain 1 equivalence archived")
    def test_domain1_equivalence_against_legacy_repo(self):
        return

        base = Path(tempfile.mkdtemp(prefix="p3d1-equiv-", dir=os.environ.get("PI_SCRATCH_DIR")))
        self.addCleanup(shutil.rmtree, base, True)
        # Put works under ROOT / runs/experiments briefly so official ensure_work_inside_project allows them,
        # OR use temporary run directories under runs/experiments cleaned up automatically.
        run_legacy_rel = f"runs/experiments/P3D1-LEG-{uuid.uuid4().hex}"
        run_off_rel = f"runs/experiments/P3D1-OFF-{uuid.uuid4().hex}"
        work_leg = (ROOT / run_legacy_rel / "work").resolve()
        work_off = (ROOT / run_off_rel / "work").resolve()
        self.addCleanup(shutil.rmtree, ROOT / run_legacy_rel, True)
        self.addCleanup(shutil.rmtree, ROOT / run_off_rel, True)

        mem_leg, enroll_leg, _ = _populate_fixture_workdir(work_leg, ROOT / run_legacy_rel / "enroll.json")
        mem_off, enroll_off, _ = _populate_fixture_workdir(work_off, ROOT / run_off_rel / "enroll.json")

        # Keep titles identical so generated ASS bytes match verbatim
        _write_json(work_leg / "project.json", {"source_name": "equiv-ep"})
        _write_json(work_off / "project.json", {"source_name": "equiv-ep"})
        # Use shared audio path inside media-source.json only for non-speaker or keep same mtime?
        # Wait: _finalize_exports sets source_name from media_path.stem (`audio`), and write_speaker_ass reads source_name (`equiv-ep`) BEFORE _finalize_exports.
        mem_leg_obj = json.loads(Path(mem_leg).read_text(encoding="utf-8"))
        # Turn off protect_cross_cue_addresses on plain legacy cmd_normalize, wait: let's test WITH protect_cross_cue_addresses using legacy wrapper!
        del mem_leg_obj

        saved_sys_path = list(sys.path)
        sys.path.insert(0, str(OLD))
        try:
            from qwen_asr.corrector import run_correction_stage
            from qwen_asr.models import TranscriptSegment as LegTranscriptSegment, WorkPaths as LegWorkPaths
            from qwen_asr.final_quality import evaluate_final_quality as leg_eval_quality
            from modules.temporary.real_chain_finish import legacy as leg_finish
            import qwen_asr.commands.normalize as leg_norm_cmd
            import qwen_asr.program_memory as leg_pm

            # --- 1. stage.correct equivalence ---
            raw_rows_leg = json.loads((work_leg / "transcript_segments.raw.json").read_text(encoding="utf-8"))
            raw_rows_off = json.loads((work_off / "transcript_segments.raw.json").read_text(encoding="utf-8"))

            from modules.official.common.models import TranscriptSegment as OffTranscriptSegment, WorkPaths as OffWorkPaths
            from modules.official.stage_correct.rules import run_rules_correction

            leg_paths = LegWorkPaths.from_workdir(work_leg)
            off_paths = OffWorkPaths.from_workdir(work_off)

            leg_corr, leg_rep = run_correction_stage(
                leg_paths, [LegTranscriptSegment(**r) for r in raw_rows_leg], "", "", "", mode="rules"
            )
            off_corr, off_rep = run_rules_correction(
                off_paths, [OffTranscriptSegment(**r) for r in raw_rows_off]
            )
            self.assertEqual([s.text for s in off_corr], [s.text for s in leg_corr])
            self.assertEqual([r.corrected_text for r in off_rep], [r.corrected_text for r in leg_rep])
            self.assertEqual([r.changed for r in off_rep], [r.changed for r in leg_rep])
            self.assertEqual(
                json.loads((work_off / "transcript_segments.json").read_text(encoding="utf-8")),
                json.loads((work_leg / "transcript_segments.json").read_text(encoding="utf-8")),
            )
            self.assertEqual(
                json.loads((work_off / "corrected_segments.json").read_text(encoding="utf-8")),
                json.loads((work_leg / "corrected_segments.json").read_text(encoding="utf-8")),
            )

            # --- 2. quality equivalence (before normalize/export) ---
            from modules.official.quality.final_quality import evaluate_final_quality as off_eval_quality

            q_leg = leg_eval_quality(leg_paths, include_export=False, require_srt=False)
            q_off = off_eval_quality(off_paths, include_export=False, require_srt=False)
            self.assertEqual(
                _normalize_report_paths(q_off, work_off),
                _normalize_report_paths(q_leg, work_leg),
            )

            # --- 3. stage.normalize equivalence ---
            from modules.official.stage_normalize.operations import Implementation as OffNormalizeImpl

            args_norm = leg_finish.deterministic_args("normalize", work_leg, memory_file=mem_leg)
            orig_apply_pm = leg_norm_cmd.apply_program_memory_if_requested
            orig_pm_apply = leg_pm.apply_to_manifest

            def capture_pm(a, p):
                shutil.copyfile(p.normalized_manifest, work_leg / "reports/normalized-before-program-memory.json")
                leg_pm.apply_to_manifest = lambda manifest, memory: leg_finish.apply_address_boundary_protection(
                    manifest, memory, orig_pm_apply
                )
                try:
                    return orig_apply_pm(a, p)
                finally:
                    leg_pm.apply_to_manifest = orig_pm_apply

            leg_norm_cmd.apply_program_memory_if_requested = capture_pm
            try:
                norm_code_leg = leg_norm_cmd.cmd_normalize(args_norm, leg_paths)
            finally:
                leg_norm_cmd.apply_program_memory_if_requested = orig_apply_pm
            self.assertEqual(norm_code_leg, 0)

            res_norm_off, _ = OffNormalizeImpl({"role": "normalize"}).invoke(
                "run", {"work": str(work_off), "memory": mem_off, "speaker": None, "ass_reference": None}, None
            )
            self.assertEqual(res_norm_off["report"]["returncode"], 0)
            self.assertEqual(
                (work_off / "normalized_segments.json").read_bytes(),
                (work_leg / "normalized_segments.json").read_bytes(),
            )
            self.assertEqual(
                (work_off / "subtitles.normalized.srt").read_bytes(),
                (work_leg / "subtitles.normalized.srt").read_bytes(),
            )
            self.assertEqual(
                (work_off / "reports/normalize_layout.json").read_bytes(),
                (work_leg / "reports/normalize_layout.json").read_bytes(),
            )
            self.assertEqual(
                _normalize_report_paths(json.loads((work_off / "reports/program_memory.json").read_text("utf-8")), work_off),
                _normalize_report_paths(json.loads((work_leg / "reports/program_memory.json").read_text("utf-8")), work_leg),
            )

            # --- 4. stage.export byte-for-byte SRT & ASS equivalence ---
            from modules.official.stage_export.operations import Implementation as OffExportImpl

            res_leg_export = leg_finish.run_stage("export", work_leg, mem_leg, enroll_leg, None)
            res_off_export, _ = OffExportImpl({"role": "export"}).invoke(
                "run", {"work": str(work_off), "memory": mem_off, "speaker": enroll_off, "ass_reference": None}, None
            )
            self.assertEqual(res_off_export["report"]["returncode"], res_leg_export["returncode"])
            self.assertEqual(
                (work_off / "export/subtitles.srt").read_bytes(),
                (work_leg / "export/subtitles.srt").read_bytes(),
                "Exported SRT must be byte-for-byte identical to legacy",
            )
            self.assertEqual(
                (work_off / "export/subtitles.ass").read_bytes(),
                (work_leg / "export/subtitles.ass").read_bytes(),
                "Exported speaker ASS must be byte-for-byte identical to legacy",
            )
            self.assertEqual(
                _normalize_report_paths(res_off_export["report"]["post_export_quality"], work_off),
                _normalize_report_paths(res_leg_export["post_export_quality"], work_leg),
            )

            # --- 5. quality WARN and FAIL scenarios ---
            for case_status, mutator in (
                ("WARN", lambda p: _write_json(p / "split_segments.json", {
                    **json.loads((p / "split_segments.json").read_text("utf-8")),
                    "1": {**json.loads((p / "split_segments.json").read_text("utf-8"))["1"], "start_time": 100, "end_time": 400},
                })),
                ("FAIL", lambda p: _write_json(p / "translated_segments.json", {
                    **json.loads((p / "translated_segments.json").read_text("utf-8")),
                    "1": {**json.loads((p / "translated_segments.json").read_text("utf-8"))["1"], "translated_subtitle": ""},
                })),
            ):
                with self.subTest(case_status=case_status):
                    w_leg = (ROOT / f"runs/experiments/P3D1-QLEG-{uuid.uuid4().hex}" / "work").resolve()
                    w_off = (ROOT / f"runs/experiments/P3D1-QOFF-{uuid.uuid4().hex}" / "work").resolve()
                    self.addCleanup(shutil.rmtree, w_leg.parent, True)
                    self.addCleanup(shutil.rmtree, w_off.parent, True)
                    _populate_fixture_workdir(w_leg, w_leg.parent / "e.json")
                    _populate_fixture_workdir(w_off, w_off.parent / "e.json")
                    mutator(w_leg)
                    mutator(w_off)
                    r_leg = leg_eval_quality(LegWorkPaths.from_workdir(w_leg), include_export=False, require_srt=False)
                    r_off = off_eval_quality(OffWorkPaths.from_workdir(w_off), include_export=False, require_srt=False)
                    self.assertEqual(r_leg["status"], case_status)
                    self.assertEqual(_normalize_report_paths(r_off, w_off), _normalize_report_paths(r_leg, w_leg))
        finally:
            sys.path[:] = saved_sys_path


class ReferenceDiagnosticUpgradeTests(unittest.TestCase):
    def test_evaluate_v2_casefold_and_grouped_alignment(self):
        from modules.official.stage_export.reference_diagnostic import evaluate_v2

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            root = Path(tmp)
            ref_ass = root / "human.ass"
            ref_ass.write_text(
                "\n".join(
                    [
                        "[Script Info]",
                        "ScriptType: v4.00+",
                        "[Events]",
                        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
                        "Dialogue: 0,0:00:01.00,0:00:03.00,1.理名,,0,0,0,,interfmラジオです",
                        "Dialogue: 0,0:00:04.00,0:00:05.00,1.理名,,0,0,0,,今日は",
                        "Dialogue: 0,0:00:05.20,0:00:06.50,1.理名,,0,0,0,,楽しいね",
                        "Dialogue: 0,0:00:08.00,0:00:11.00,5.朱李,,0,0,0,,明日もまた聴いてね",
                        "Dialogue: 0,0:00:12.00,0:00:13.00,1.理名,,0,0,0,,？？",
                    ]
                )
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
            cands = [
                {"start_time": 1050, "end_time": 3020, "speaker": "理名", "original_subtitle": "InterFMラジオです"},
                {"start_time": 4020, "end_time": 6480, "speaker": "理名", "original_subtitle": "今日は楽しいね"},
                {"start_time": 8010, "end_time": 9400, "speaker": "朱李", "original_subtitle": "明日もまた"},
                {"start_time": 9450, "end_time": 10980, "speaker": "朱李", "original_subtitle": "聴いてね"},
            ]
            split_path = root / "split.json"
            norm_path = root / "norm.json"
            _write_json(split_path, cands)
            _write_json(norm_path, cands)
            cand_ass = root / "cand.ass"
            cand_ass.write_text(
                "\n".join(
                    [
                        "[Script Info]",
                        "ScriptType: v4.00+",
                        "[Events]",
                        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
                        "Dialogue: 0,0:00:01.05,0:00:03.02,1.理名,,0,0,0,,InterFMラジオです",
                    ]
                )
                + "\n",
                encoding="utf-8",
                newline="\n",
            )

            report = evaluate_v2(ref_ass, split_path, norm_path, cand_ass)
            self.assertEqual(report["schema"], "gold54-human-reference-diagnostic/v2")
            st = report["stages"]["normalized"]
            # Legacy strict content remains untouched for backwards compatibility (1:1 casefold line + 1:2 split line; 2:1 excluded)
            self.assertEqual(st["content"]["reference_rows"], 2)
            self.assertEqual(st["content"]["edits"], 3)

            # Optimization 4: casefold rescue + N:1 / 1:N grouped component metrics
            cf = st["content_casefold"]
            self.assertEqual(cf["reference_rows"], 2)
            self.assertEqual(cf["exact_matches"], 2)
            self.assertEqual(cf["edits"], 0)
            self.assertEqual(cf["case_only_rescues"], 1)

            gc = st["grouped_content"]
            self.assertEqual(gc["reference_rows"], 4)
            self.assertEqual(gc["exact_reference_rows"], 4)
            self.assertEqual(gc["edits"], 0)
            self.assertEqual(gc["by_topology"]["1:1"]["exact_reference_rows"], 1)
            self.assertEqual(gc["by_topology"]["N:1_merged"]["exact_reference_rows"], 2)
            self.assertEqual(gc["by_topology"]["1:N_split"]["exact_reference_rows"], 1)

            gt = st["grouped_time"]
            self.assertEqual(gt["start"]["n"], 3)
            self.assertEqual(gt["end"]["n"], 3)
            self.assertLessEqual(gt["start"]["median_absolute_ms"], 50)
            self.assertLessEqual(gt["end"]["median_absolute_ms"], 20)


class ReleaseAuditOfficialTests(unittest.TestCase):
    def test_build_release_check_passes_with_zero_legacy_sources(self):
        report = release.analyze(ROOT, release.CATALOG, release.PROFILE, None)
        self.assertEqual(report["catalog_errors"], [])
        self.assertEqual(report["policy_conflicts"], [])
        self.assertEqual(report["parse_errors"], [])
        included = {e["path"] for e in report["files"] if e["scope"] == "workspace"}
        for py_file in (ROOT / "modules/official").rglob("*.py"):
            self.assertIn(py_file.relative_to(ROOT).as_posix(), included)


if __name__ == "__main__":
    unittest.main()
