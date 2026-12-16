"""Dual-ASR phonetic diff, direction 1-3, and overlap recovery tests."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class CueSpeakerProbeTests(unittest.TestCase):
    def test_requires_three_strong_votes_and_a_constant_pair(self):
        import numpy as np
        from modules.official.stage_export.cue_review import SpeakerTrack, active_pair, stable_alternative

        votes = np.tile([.36, .44], (3, 1))
        self.assertEqual(stable_alternative(votes, 0), 1)
        self.assertEqual(stable_alternative(votes[:, ::-1], 1), 0)
        self.assertIsNone(stable_alternative(votes, 1))
        self.assertIsNone(stable_alternative(votes[:2], 0))
        for row in ([.45, .37], [.1, .25], [.36, .4099999], [.2, np.nan]):
            votes[2] = row
            self.assertIsNone(stable_alternative(votes, 0))
        track = SpeakerTrack(["A", "B", "C"], np.tile([.44, -1., .36], (100, 1)))
        self.assertEqual(active_pair(track, 100, 900), [0, 2])
        track.scores[90, 1] = .42
        self.assertEqual(active_pair(track, 100, 900), [])
        track.scores[:, 1] = .42
        self.assertEqual(active_pair(track, 100, 900), [])

    def test_probe_checks_bound_inputs_and_never_writes_subtitles(self):
        import numpy as np
        from tools.verify import probe_cue_speakers as probe
        from modules.official.common.speaker_assign import cache_key, load_enrollment
        from modules.official.stage_export.cue_review import SpeakerTrack, voiceprint

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "export").mkdir()
            ass = work / "export/subtitles.ass"
            ass.write_text(
                "[Events]\n"
                "Dialogue: 0,0:00:00.10,0:00:02.11,1.A,说话人待确认,0,0,0,,甲\\Nあ\n"
                "Dialogue: 0,0:00:02.20,0:00:02.80,1.A,说话人待确认,0,0,0,,乙\\Nい\n"
                "Dialogue: 1,0:00:02.82,0:00:03.40,2.B,,0,0,0,,丙\\Nう\n"
                "Dialogue: 0,0:00:03.50,0:00:04.20,1.A,,0,0,0,,丁\\Nえ\n",
                encoding="utf-8", newline="\n",
            )
            enrollment = work / "enroll.json"
            enrollment.write_text('{"members":{"A":[1,0],"B":[0,1]}}', encoding="utf-8")
            audio = work / "audio.wav"
            audio.write_bytes(b"mock")
            track = SpeakerTrack(["A", "B"], np.tile([.42, .41], (500, 1)))
            track.save(work / "speaker_scores.npz", cache_key(audio, load_enrollment(enrollment), None))
            snapshot = lambda: {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}
            before = snapshot()
            with (patch.object(voiceprint, "read_wav_16k", return_value=np.arange(80000)),
                  patch.object(voiceprint, "load_redimnet", return_value=object()),
                  patch.object(voiceprint, "window_embeddings", return_value=np.tile([.36, .44], (3, 1))) as embed):
                report = probe.probe(work, enrollment)
            self.assertEqual((report["pending"], report["checked"]), (2, 1))
            self.assertEqual([c["alternative"] for c in report["candidates"]], ["B"])
            embed.assert_called_once()
            self.assertEqual(int(embed.call_args.kwargs["win"] * 16000), 2010 * 16)
            clips = embed.call_args.args[0].reshape(3, 2010 * 16)
            self.assertEqual(clips[:, 0].tolist(), [1600, 960, 2240])
            self.assertEqual(snapshot(), before)
            audio.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "mismatched speaker cache"):
                probe.probe(work, enrollment)

    def test_production_review_keeps_uncertainty_and_falls_back_as_a_batch(self):
        from contextlib import nullcontext
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.common.models import WorkPaths
        from modules.official.stage_export import operations as export
        from modules.official.stage_export.speaker_export import CueSpeaker

        with tempfile.TemporaryDirectory() as tmp, patch.object(export, "limited_threads", nullcontext):
            paths = WorkPaths.from_workdir(Path(tmp))
            cues = [ASRDataSeg("質問です", i * 1200 + 104, i * 1200 + 926) for i in range(3)]
            labels = [CueSpeaker("A", .01), CueSpeaker("A", .1), CueSpeaker("A", .03, .09)]
            track = SimpleNamespace(members=["A", "B"])
            args = paths, "enroll", "weights", track, cues, labels, [], export.GENERIC
            with patch.object(export, "review_cues", return_value={"candidates": [{"cue_id": 1, "alternative": "B"}]}) as run:
                revised = export._review_uncertain_speakers(*args)
                self.assertEqual(run.call_args.args[3], [{"id": 1, "s_ms": 100, "e_ms": 930,
                                                        "current": "A", "ja": "質問です"}])
                self.assertEqual(run.call_args.args[-1], "weights")
            self.assertEqual(revised, [CueSpeaker("B", .01), *labels[1:]])
            self.assertIn(",2.B,说话人待确认,", export.build_speaker_ass(cues, revised, members=track.members))
            report = paths.workdir / "reports/cue_speaker_review.json"
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["candidates"][0]["original_margin"], .01)
            with patch.object(export, "review_cues", side_effect=RuntimeError("missing model")):
                self.assertEqual(export._review_uncertain_speakers(*args), labels)
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["status"], "degraded")


class DualAsrPhoneticDiffTests(unittest.TestCase):
    def test_local_rescan_requires_dual_evidence_and_preserves_primary(self):
        import wave
        import numpy as np
        from modules.official.common.speaker_assign import SpeakerTrack
        from modules.official.stage_audio_review import mimo_proofread as review

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "source.wav"
            with wave.open(str(audio), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                out.writeframes(bytes(16000 * 2 * 12))
            track = SpeakerTrack(["A", "B"], np.tile([.55, .51], (1200, 1)))
            track.scores[500:600] = [.51, .55]
            segments = [{"source_audio_path": str(audio), "global_start_time": 0, "global_end_time": 12}]
            secondary = {"words": [{"text": "カタカナモジ", "start_ms": 4200, "end_ms": 5000}]}
            cfg = review.MiMoConfig("", "", "test", 30, 512, 0., False, None, False)
            first = {"original_subtitle": "おめでとう", "translated_subtitle": "恭喜", "speaker": "B",
                     "parent_id": "1", "confidence": .91, "start_offset_s": .3, "end_offset_s": 1.1}
            local = dict(first, original_subtitle="すばらしい", translated_subtitle="太棒了",
                         confidence=.95, start_offset_s=1.6, end_offset_s=2.4)
            def response(*items):
                return json.dumps({"overlaps": items}), None

            def run(offset=10, sec=secondary, limit=3, **kwargs):
                branch = {str(offset + i): {"original_subtitle": text, "start_time": i * 4000,
                                              "end_time": i * 4000 + 2000, "speaker": "A"}
                          for i, text in enumerate(("最初", "本題", "最後"))}
                stats = review.run_overlap_recovery_pass(client=object(), config=cfg, segments=segments,
                    branch=branch, glossary=[], output_dir=root, speaker_track=track, secondary_payload=sec,
                    workers=1, rescan_limit=limit, **kwargs)
                items = json.loads((root / "overlap_subtitles.json").read_text(encoding="utf-8"))["items"]
                self.assertEqual(items[0]["original_subtitle"], first["original_subtitle"])
                return stats, items

            with (patch.object(review._mimo_requests, "call_mimo_overlap_audio_with_retries",
                               return_value=response(first)) as primary,
                  patch.object(review._mimo_requests, "call_mimo_overlap_audio", return_value=response(
                      local, dict(local, confidence=.89, original_subtitle="フライパン"),
                      dict(local, start_offset_s=.2, end_offset_s=.7, confidence=.99),
                      dict(local, original_subtitle="本題", confidence=.99))) as extra):
                self.assertEqual(run(limit=0)[0]["rescan_batches"], 0)
                self.assertEqual(run(sec=None)[0]["rescan_batches"], 0)
                self.assertEqual(run(max_batches=1)[0]["rescan_batches"], 0)
                self.assertEqual(run(can_rescan=lambda: False)[0]["rescan_batches"], 0)
                track.scores[500:600] = [.55, .51]
                self.assertEqual(run()[0]["rescan_batches"], 0)
                track.scores[585:600] = [.51, .55]  # Only the edge changes speaker.
                self.assertEqual(run()[0]["rescan_batches"], 0)
                track.scores[500:600] = [.51, .55]
                extra.assert_not_called()
                stats, items = run()
                self.assertEqual((stats["rescan_batches"], stats["rescan_added"]), (1, 1))
                self.assertEqual((items[1]["start_time"], items[1]["parent_id"]), (4100, "11"))
                self.assertEqual(extra.call_args.kwargs["clip_duration_s"], 5.)
                stats, items = run(20)
                self.assertEqual(stats["rescan_reused"], 1)
                self.assertEqual(items[1]["parent_id"], "21")
                extra.assert_called_once()
                primary.assert_called_once()
                extra.side_effect = TimeoutError("unavailable")
                stats, items = run(resume=False)
                self.assertEqual((stats["rescan_failed"], len(items)), (1, 1))
                primary.return_value = response(first, dict(local, parent_id="2", start_offset_s=4.1, end_offset_s=4.9))
                self.assertEqual(run(resume=False)[0]["rescan_batches"], 0)
                self.assertEqual(extra.call_count, 2)
                with self.assertRaises(ValueError):
                    run(limit=5)

    def test_audio_entry_restores_only_valid_workflow_checkpoints(self):
        from modules.official.provider_audio_llm import telemetry
        from modules.official.stage_audio_review import operations as audio
        from modules.official.workflow_pipeline.operations import _seed_partial_stage_checkpoints

        relative = Path("stages/audio-openai/experiments/mimo-proofread")
        manifest = "mimo_proofread_segments.json"
        first = "mimo_stage1_text_suspect_report.json"
        second = "mimo_stage2_nearby_audio_report.json"
        overlap = "overlap_review_report.json"
        translated = {"1": {"translated_subtitle": "原文"}, "2": {"translated_subtitle": "下一句"}}
        corrected = {**translated, "1": {"translated_subtitle": "修正"}}
        completed = [{"id": "1", "status": "completed"}]
        cases = (
            ("full", True, corrected, {manifest, first, second, overlap}),
            ("full", True, None, {first, overlap}),
            ("full", True, {"1": corrected["1"]}, {first, overlap}),
            ("full", True, {}, {first, overlap}),
            ("full", False, corrected, set()),
            ("first-batch", True, corrected, set()),
        )
        for phase, marked, branch, expected in cases:
            with self.subTest(phase=phase, marked=marked, branch=branch), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                old, new = root / "old", root / "new"
                work = new / "work"
                work.mkdir(parents=True)
                for name in audio.BOUND_FILES:
                    payload = [] if name == "segments.json" else translated
                    (work / name).write_text(json.dumps(payload), encoding="utf-8")
                (old / relative).mkdir(parents=True)
                files = {first: [], second: completed, overlap: [{"batch_id": "window"}],
                         "overlap_subtitles.json": {}, "unrelated.txt": "old"}
                if branch is not None:
                    files[manifest] = branch
                for name, payload in files.items():
                    (old / relative / name).write_text(json.dumps(payload), encoding="utf-8")
                _seed_partial_stage_checkpoints({"prev_out": old, "prev_work": old / "work",
                                                 "stages": {"stage.translate"}}, new, work)
                target = new / relative
                if not marked:
                    (target / ".resume_seed").unlink()
                with (patch.object(telemetry, "ROOT", root), patch.object(audio, "_client", return_value=object()),
                      patch.object(audio, "_review_batches", return_value=([], ["1"], [["1"]])),
                      patch.object(audio.mimo_proofread, "run_two_stage_nearby", return_value=0) as full,
                      patch.object(audio, "_run_one_batch", return_value=[]) as single):
                    result = audio._execute_audio(phase, "new", "", work, "test", [], "")
                    self.assertEqual((full.call_count, single.call_count), (1, 0) if phase == "full" else (0, 1), result)
                    self.assertEqual({p.name for p in target.iterdir()} if target.exists() else set(), expected)
                    loaded = audio.mimo_checkpoints.load_existing_branch(target / manifest, translated)
                    self.assertEqual(loaded, corrected if manifest in expected else translated)
                    self.assertEqual(result["business_ok"], second in expected)
                    if second in expected:
                        (new / "chain-state.json").write_text("{}", encoding="utf-8")
                        (work / "segments.json").write_text("[{}]", encoding="utf-8")
                        failed = audio._execute_audio("full", "new", "", work, "test", [], "")
                        self.assertEqual(failed["status"], "failed")
                        self.assertIn("bound work input mismatch", failed["detail"])
                        full.assert_called_once()

    def test_overlap_local_ids_resume_and_input_invalidation(self):
        import wave
        import numpy as np
        from modules.official.common.speaker_assign import SpeakerTrack
        from modules.official.stage_audio_review import mimo_proofread as review

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "sample.wav"

            def write_audio(value):
                with wave.open(str(audio), "wb") as target:
                    target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    target.writeframes(bytes([value, 0]) * 64000)

            write_audio(0)
            track = SpeakerTrack(["甲", "乙"], np.tile([0.65, 0.31], (400, 1)))
            segments = [{"global_start_time": 0.0, "global_end_time": 4.0, "source_audio_path": str(audio)}]
            cfg = review.MiMoConfig("", "", "test", 30, 512, 0.0, False, None, False)
            raw = {"parent_id": "2", "speaker": "乙", "original_subtitle": "マジでさ",
                   "translated_subtitle": "真的啊", "confidence": 0.94, "start_offset_s": 2.2, "end_offset_s": 3.1}
            response = json.dumps({"overlaps": [raw, {**raw, "parent_id": "94"}]})

            def run(offset, text="二つ目", model=cfg):
                branch = {str(offset + i): {"start_time": i * 1500, "end_time": i * 1500 + 1400,
                                             "speaker": "甲", "original_subtitle": t}
                          for i, t in enumerate(("最初", text))}
                review.run_overlap_recovery_pass(client=object(), config=model, segments=segments, branch=branch,
                                                 glossary=[], output_dir=root, speaker_track=track,
                                                 secondary_payload=None, workers=1, resume=True)
                row = json.loads((root / "overlap_review_report.json").read_text(encoding="utf-8"))[0]
                self.assertEqual(row["status"], "completed")
                self.assertEqual([o["parent_id"] for o in row["raw_overlaps"]], [str(offset + 1), ""])
                self.assertEqual(row["target_ids"], [str(offset), str(offset + 1)])
                return row

            with patch.object(review._mimo_requests, "call_mimo_overlap_audio_with_retries",
                              return_value=(response, None)) as call:
                first = run(93)
                self.assertEqual(list(call.call_args.kwargs["nearby_entries"]), ["1", "2"])
                second = run(103)
                self.assertTrue(second["resumed"])
                self.assertEqual(first["request_sha256"], second["request_sha256"])
                self.assertEqual(first["usage"], second["usage"])
                self.assertEqual(call.call_count, 1)
                self.assertFalse(run(103, "変更")["resumed"])
                write_audio(1)
                self.assertFalse(run(103, "変更")["resumed"])
                self.assertFalse(run(103, "変更", review.replace(cfg, model="other"))["resumed"])
                self.assertEqual(call.call_count, 4)

    def test_export_requires_consistent_spans_and_keeps_raw_margin(self):
        import numpy as np
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.stage_export.speaker_export import (
            CueSpeaker, SpeakerAssigner, SpeakerTrack, SPEAKER_UNSURE, build_speaker_ass,
        )

        track = SpeakerTrack(["甲", "乙"], np.tile([0.65, 0.53], (300, 1)))
        cue = ASRDataSeg("前後", 0, 1100, "前后")
        assigner = SpeakerAssigner(track.members, ["前", "後"], [(0, 900), (900, 1100)],
                                   np.array([[0.65, 0.53], [0.50, 0.54]]), track=track, active_indices=(0, 1))

        def render(overlays=()):
            labels = assigner.label_cues([cue])
            self.assertAlmostEqual(labels[0].margin, 0.04)
            self.assertEqual(labels[0].speaker, "甲")
            return build_speaker_ass([cue], labels, members=track.members, overlay_cues=overlays)

        self.assertNotIn(SPEAKER_UNSURE, render())
        self.assertIn(SPEAKER_UNSURE, render([(ASRDataSeg("別", 200, 800), CueSpeaker("乙", .8))]))
        track.scores[110:] = [0.2, 0.8]
        cue.end_time = 2000
        self.assertIn(SPEAKER_UNSURE, render())
        cue.end_time = 1100
        track.scores[:] = [0.5, 0.49]
        self.assertIn(SPEAKER_UNSURE, render())
        track.scores[:] = [0.65, 0.53]
        assigner.token_times = [(0, 100), (100, 200)]
        self.assertIn(SPEAKER_UNSURE, render())

    def test_homophone_and_boundary_suppression_vs_real_mismatch(self):
        from modules.official.stage_audio_review.dual_asr_diff import (
            DUAL_ASR_SUSPECT_TYPE,
            annotate_translated_with_dual_asr,
            is_phonetic_mismatch,
        )
        from modules.official.stage_audio_review.mimo_candidates import build_manifest_suspect_report
        from modules.official.provider_audio_llm.mimo_requests import _prompt_nearby_entries

        # Pure kanji/kana or InterFM equivalence must NOT flag
        flagged_eq, _ = is_phonetic_mismatch("InterFM、分かるかな。", "インターFMわかるかな", "インターFMわかるかな")
        self.assertFalse(flagged_eq)

        # Boundary shift covered in padded window must NOT flag
        flagged_shift, _ = is_phonetic_mismatch("本当に大丈夫だよ", "本当に", "本当に大丈夫だよありがとう")
        self.assertFalse(flagged_shift)

        # Real misrecognition ("お座りなのかな" vs "お座りの方が", "猫だよ" vs "デコだよ") MUST flag
        flagged_real, info = is_phonetic_mismatch("お座りなのかな", "お座りの方が", "お座りの方が")
        self.assertTrue(flagged_real, info)

        translated = {
            "1": {
                "start_time": 1000,
                "end_time": 3000,
                "original_subtitle": "お座りなのかな。",
                "translated_subtitle": "是坐着吗。",
            },
            "2": {
                "start_time": 3500,
                "end_time": 5500,
                "original_subtitle": "分かるよね。",
                "translated_subtitle": "能明白吧。",
            },
        }
        secondary_payload = {
            "schema": "dual-asr-secondary-v1",
            "words": [
                {"start_ms": 1100, "end_ms": 1800, "text": "お座りの方が", "punctuation": "。"},
                {"start_ms": 3600, "end_ms": 4800, "text": "わかるよね", "punctuation": "。"},
            ],
        }
        stats = annotate_translated_with_dual_asr(translated, secondary_payload)
        self.assertEqual(stats["mismatch_ids"], ["1"])
        self.assertIn(DUAL_ASR_SUSPECT_TYPE, translated["1"]["suspect_types"])
        self.assertEqual(translated["1"]["asr_alt_text"], "お座りの方が。")
        self.assertNotIn(DUAL_ASR_SUSPECT_TYPE, translated["2"].get("suspect_types", []))

        # Ensure funnel purification NEVER drops asr_dual_mismatch
        report = build_manifest_suspect_report(
            translated,
            confidence_threshold=0.75,
            filter_rule_only_entities=True,
        )
        self.assertEqual(report[0]["suspect_ids"], ["1"])

        # Ensure asr_alt_text is forwarded to Stage-2 audio prompt for target IDs
        compact = _prompt_nearby_entries(translated, {"1": translated["1"]})
        self.assertEqual(compact["1"]["asr_alt_text"], "お座りの方が。")
        self.assertNotIn("asr_alt_text", compact["2"])

    def test_protected_short_adjacent_same_token_does_not_clamp_to_1ms(self):
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.stage_split import bridge_guards
        from modules.official.stage_split.splitter_display import extend_protected_short_display_durations

        normalize = lambda s: re.sub(r"[\s。、！？]", "", s)
        src = [
            ASRDataSeg("はい。", 556579, 556732),
            ASRDataSeg("はい。", 556850, 556996),
            ASRDataSeg("うん", 581741, 581940),
            ASRDataSeg("うん。", 582059, 582292),
        ]
        res = [ASRDataSeg(s.text, s.start_time, s.end_time) for s in src]
        res = bridge_guards.extract_protected_short_responses(
            src, res, normalize_content=normalize,
            new_asr_data_seg=lambda cls, **kw: cls(**kw),
        )
        res = extend_protected_short_display_durations(res)
        res = bridge_guards.extract_protected_short_responses(
            src, res, normalize_content=normalize,
            new_asr_data_seg=lambda cls, **kw: cls(**kw),
        )
        for seg in res:
            self.assertGreaterEqual(seg.end_time - seg.start_time, 140, seg)

    def test_tiny_collapse_with_dual_asr_mismatch_flags_audio_review(self):
        from modules.official.stage_audio_review.dual_asr_diff import (
            DUAL_ASR_SUSPECT_TYPE,
            annotate_translated_with_dual_asr,
        )

        translated = {
            "241": {
                "start_time": 515814,
                "end_time": 515816,
                "original_subtitle": "あー、おー。",
                "translated_subtitle": "啊，哦。",
            },
            "284": {
                "start_time": 581939,
                "end_time": 581940,
                "original_subtitle": "うん",
                "translated_subtitle": "嗯",
            },
        }
        sec = {
            "words": [
                {"start_ms": 515300, "end_ms": 515540, "text": "わ", "punctuation": ""},
                {"start_ms": 515540, "end_ms": 516140, "text": "あ", "punctuation": ""},
                {"start_ms": 516140, "end_ms": 517180, "text": "おお", "punctuation": ""},
                {"start_ms": 581810, "end_ms": 582130, "text": "うん", "punctuation": ""},
            ]
        }
        stats = annotate_translated_with_dual_asr(translated, sec)
        self.assertIn("241", stats["mismatch_ids"])
        self.assertIn(DUAL_ASR_SUSPECT_TYPE, translated["241"]["suspect_types"])
        self.assertIn("timing_collapse_mismatch", translated["241"]["suspect_reason"])
        self.assertNotIn("284", stats["mismatch_ids"])

    def test_glossary_validation_whole_episode_prune_and_schema_threshold(self):
        from modules.official.resources_llm.glossary import (
            GlossaryEntry,
            build_glossary_prompt,
            filter_glossary_prompt_for_text,
            is_valid_glossary_entry,
            resolve_glossary_path,
        )
        from modules.official.stage_translate.translator import SubtitleTranslator

        self.assertFalse(is_valid_glossary_entry(GlossaryEntry("通用日语", "1", "東京ワッショイ")))
        self.assertFalse(is_valid_glossary_entry(GlossaryEntry("剧中成员名（日文）", "宮内沙弥", "s")))
        self.assertFalse(is_valid_glossary_entry(GlossaryEntry("剧中成员名（日文）", "铃木荣奈", "N/A")))
        self.assertFalse(is_valid_glossary_entry(GlossaryEntry("通用日语", "动画职位术语", "中文")))
        self.assertTrue(is_valid_glossary_entry(GlossaryEntry("通用日语", "トゲラジ", "刺刺广播")))

        prompt = build_glossary_prompt(resolve_glossary_path(config_entries={"content_context": "togeradi-v1", "glossary": ""}))
        pruned = filter_glossary_prompt_for_text(prompt, "トゲラジで絵コンテの話をした")
        self.assertIn("絵コンテ => 分镜脚本", pruned)
        self.assertNotIn("リギングスーパーバイザー", pruned)
        self.assertIn("トゲラジ => 刺刺广播", pruned)

        tr = SubtitleTranslator(
            1, 20, "gemini-4-hydrogen-xhigh", "https://ep.invalid/v1beta", "k", "简体中文", prompt_version="v2"
        )
        try:
            self.assertIsNotNone(tr._build_chunk_response_schema({str(i): "a" for i in range(1, 9)}))
            self.assertIsNone(tr._build_chunk_response_schema({str(i): "a" for i in range(1, 12)}))
        finally:
            tr.stop()

    def test_audio_review_allow_partial_degraded_and_quality_warn(self):
        from types import SimpleNamespace
        from modules.official.common.models import WorkPaths
        from modules.official.provider_audio_llm.telemetry import CircuitOpen
        from modules.official.quality.final_quality_mimo import mimo_checkpoint_check
        from modules.official.stage_audio_review import mimo_proofread, operations as ar_ops

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_rel = "runs/experiments/PARTIAL-AR-TEST"
            out_dir = ROOT / out_rel
            src = root / "upstream"
            src.mkdir()
            (src / "segments.json").write_text(json.dumps([{"segment_id": "s1", "start": 0.0, "end": 1.0, "text": "はい"}]), encoding="utf-8")
            (src / "split_segments.json").write_text(json.dumps({"1": {"start_time": 0, "end_time": 1000, "original_subtitle": "はい", "translated_subtitle": "好"}}), encoding="utf-8")
            (src / "translated_segments.json").write_text(json.dumps({
                "1": {"start_time": 0, "end_time": 1000, "original_subtitle": "はい", "translated_subtitle": "好", "asr_suspect": True, "suspect_confidence": 0.4, "suspect_types": ["semantic"], "suspect_reason": "test"}
            }), encoding="utf-8")
            backend = {
                "provider": "gemini",
                "model_sent": "gemini-4-hydrogen-xhigh",
                "base_url": "https://ep.invalid/v1beta",
                "endpoint_source": "env",
                "secrets": ["FAKE_K"],
            }
            try:
                with patch.object(mimo_proofread, "run_two_stage_nearby", side_effect=CircuitOpen("quota")):
                    rep_strict = ar_ops._execute_audio(
                        "full", out_rel, "FAKE_K", src, "upstream", [], "", backend=backend, allow_partial=False
                    )
                    self.assertEqual(rep_strict["status"], "failed")
                    rep_partial = ar_ops._execute_audio(
                        "full", out_rel, "FAKE_K", src, "upstream", [], "", backend=backend, allow_partial=True
                    )
                    self.assertEqual(rep_partial["status"], "partial")
                    self.assertTrue(rep_partial["business_ok"])
                    self.assertTrue(rep_partial["partial_degraded"])

                ar_dir = out_dir / "stages/audio-openai/experiments/mimo-proofread"
                work = root / "qwork"
                (work / "experiments/mimo-proofread").mkdir(parents=True)
                (work / "translated_segments.json").write_text((src / "translated_segments.json").read_text(encoding="utf-8"), encoding="utf-8")
                for fname in (
                    "mimo_proofread_segments.json",
                    "mimo_proofread_report.json",
                    "mimo_stage1_text_suspect_report.json",
                    "mimo_stage2_nearby_audio_report.json",
                ):
                    (work / "experiments/mimo-proofread" / fname).write_text((ar_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")
                chk = mimo_checkpoint_check(WorkPaths.from_workdir(work))
                self.assertEqual(chk["status"], "WARN")
                self.assertTrue(chk["partial_degraded"])
            finally:
                shutil.rmtree(out_dir, ignore_errors=True)

    def test_collect_dual_asr_hints_and_translator_asr_alt_user_prompt(self):
        from types import SimpleNamespace
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.stage_audio_review.dual_asr_diff import collect_dual_asr_hints
        from modules.official.stage_translate.translate_runner import attach_dual_asr_hints
        from modules.official.stage_translate.translator import SubtitleTranslator

        split_payload = {
            "1": {"start_time": 1000, "end_time": 3000, "original_subtitle": "だって香港探偵じゃないですか"},
            "2": {"start_time": 3500, "end_time": 5500, "original_subtitle": "InterFM、分かるかな"},
        }
        sec_payload = {
            "words": [
                {"start_ms": 1100, "end_ms": 2800, "text": "高校生探偵", "punctuation": ""},
                {"start_ms": 3600, "end_ms": 5000, "text": "インターFMわかるかな", "punctuation": ""},
            ]
        }
        hints = collect_dual_asr_hints(split_payload, sec_payload)
        self.assertEqual(hints, {"1": "高校生探偵"})

        segs = [
            ASRDataSeg("だって香港探偵じゃないですか", 1000, 3000),
            ASRDataSeg("InterFM、分かるかな", 3500, 5500),
        ]
        attached = attach_dual_asr_hints(split_payload, sec_payload, segs)
        self.assertEqual(attached, 1)
        self.assertEqual(segs[0].asr_alt_text, "高校生探偵")
        self.assertEqual(getattr(segs[1], "asr_alt_text", ""), "")

        captured_messages = []

        def fake_call_llm(*, messages, **kwargs):
            captured_messages.append(messages)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps({
                                "1": {
                                    "translation": "那不是高中生侦探吗",
                                    "asr_suspect": True,
                                    "needs_audio_review": True,
                                    "suspect_types": ["entity"],
                                    "reason": "likely 高校生探偵",
                                    "confidence": 0.7,
                                },
                                "2": {"translation": "InterFM、能明白吗", "confidence": 0.95},
                            }, ensure_ascii=False)
                        )
                    )
                ]
            )

        tr = SubtitleTranslator(
            1, 10, "gemini-4-hydrogen-xhigh", "https://ep.invalid/v1beta", "k", "简体中文", prompt_version="v2"
        )
        try:
            sys_before = tr._system_prompt()
            with patch("modules.official.stage_translate.translator.call_llm", side_effect=fake_call_llm):
                tr._translate_chunk(segs)
            self.assertEqual(tr._system_prompt(), sys_before)
            self.assertEqual(len(captured_messages), 1)
            user_msg = captured_messages[0][1]["content"]
            sys_msg = captured_messages[0][0]["content"]
            self.assertIn("<asr_alt>", user_msg)
            self.assertIn("高校生探偵", user_msg)
            self.assertNotIn("<asr_alt>{", sys_msg)
            self.assertTrue(getattr(segs[0], "asr_suspect", False))
        finally:
            tr.stop()

    def test_direction1_dual_asr_corroboration_and_readonly_alt_mount(self):
        from modules.official.quality.final_quality_postproofread import post_proofread_original_change_issue
        from modules.official.stage_audio_review.dual_asr_diff import annotate_translated_with_dual_asr
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_guards import is_dual_asr_corroborated_fix

        self.assertTrue(
            is_dual_asr_corroborated_fix(
                "全身タイツでやって。",
                "全身タイツじゃない？",
                "全身タイツじゃない。",
                confidence=0.90,
            )[0]
        )
        self.assertTrue(
            is_dual_asr_corroborated_fix(
                "だって香港探偵じゃないですか",
                "だって高校生探偵じゃないですか",
                "だって高校生探偵じゃないですか",
                confidence=0.90,
            )[0]
        )
        self.assertFalse(
            is_dual_asr_corroborated_fix(
                "全身タイツでやって。",
                "全身タイツじゃない？",
                "全身タイツじゃない。",
                confidence=0.85,
            )[0]
        )
        self.assertFalse(
            is_dual_asr_corroborated_fix(
                "いやーそうちょっとさ",
                "そう",
                "いやーそうちょっとさ",
                confidence=0.95,
            )[0]
        )
        self.assertFalse(
            is_dual_asr_corroborated_fix(
                "全身タイツでやって。",
                "全身タイツじゃない？",
                "",
                confidence=0.95,
            )[0]
        )

        res = evaluate_stage2_suggestion(
            subtitle_id="401",
            normalized={
                "id": "401",
                "asr_suspect": True,
                "needs_audio_review": False,
                "suggested_original": "全身タイツじゃない？",
                "suggested_translation": "不就是紧身衣吗？",
                "confidence": 0.90,
                "reason": "dual asr confirms ja nai",
            },
            current_item={
                "original_subtitle": "全身タイツでやって。",
                "translated_subtitle": "穿着紧身衣去做。",
                "asr_alt_text": "全身タイツじゃない。",
            },
            apply_confidence_threshold=0.9,
        )
        self.assertIsNone(res.rejection, res.rejection)
        self.assertEqual(res.updates.get("original_subtitle"), "全身タイツじゃない？")
        self.assertTrue(res.evidence.get("dual_asr_corroborated"))

        issue_ok = post_proofread_original_change_issue(
            "401",
            {
                "changes": {"original_subtitle": {"before": "すごく長い文で誤認識された原文です。", "after": "短い正解。"}},
                "evidence": {
                    "dual_asr_corroborated": True,
                    "ass_guard": {"accepted": True, "reason": "no-ass-dual-asr-corroborated", "current_score": None, "suggested_score": None},
                },
            },
        )
        self.assertIsNone(issue_ok)

        issue_blocked = post_proofread_original_change_issue(
            "402",
            {
                "changes": {"original_subtitle": {"before": "すごく長い文で誤認識された原文です。", "after": "短い正解。"}},
                "evidence": {
                    "dual_asr_corroborated": False,
                    "ass_guard": {"accepted": True, "reason": "no-ass-reference-original-change", "current_score": None, "suggested_score": None},
                },
            },
        )
        self.assertIsNotNone(issue_blocked)
        self.assertEqual(issue_blocked["type"], "content_regression_without_ass_support")

        translated_manifest = {
            "1": {"start_time": 1000, "end_time": 2500, "original_subtitle": "明日の予定を確認しますよ"},
        }
        sec_payload = {
            "words": [
                {"start_ms": 1000, "end_ms": 2500, "text": "明日の予定を確認しますね", "punctuation": ""},
            ]
        }
        stats = annotate_translated_with_dual_asr(translated_manifest, sec_payload)
        self.assertEqual(stats["mismatch_cues"], 0)
        self.assertFalse(translated_manifest["1"].get("asr_suspect", False))
        self.assertEqual(translated_manifest["1"].get("asr_alt_text"), "明日の予定を確認しますね")

    def test_direction2_low_margin_llm_refine_export_inheritance_and_unison_fix(self):
        from types import SimpleNamespace
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.common.models import WorkPaths
        from modules.official.common.speaker_assign import CueSpeaker
        from modules.official.stage_export import operations as export_ops
        from modules.official.stage_export.speaker_export import build_speaker_ass, is_fixed_unison_cue
        from modules.official.stage_split.semantic_boundary_merge import refine_low_margin_speakers

        segs = [
            ASRDataSeg("今日のゲストは誰ですか？", 1000, 2000),
            ASRDataSeg("はい、私です", 2100, 3000),
            ASRDataSeg("そうなんですね", 3100, 4000),
        ]
        labels = [
            CueSpeaker("理名", 0.25),
            CueSpeaker("理名", 0.012),
            CueSpeaker("夕莉", 0.040),
        ]
        top2 = [
            ["理名", "夕莉"],
            ["理名", "夕莉"],
            ["夕莉", "理名"],
        ]

        captured = []

        def fake_call_llm(messages, **kwargs):
            captured.append(messages)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "decisions": [
                                        {"id": 2, "speaker": "夕莉", "confidence": 0.90},
                                        {"id": 3, "speaker": "理名", "confidence": 0.95},
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        )
                    )
                ]
            )

        with patch("modules.official.stage_split.semantic_boundary_merge.call_llm", side_effect=fake_call_llm):
            out = refine_low_margin_speakers(
                segs,
                labels,
                top2,
                model="gemini-4-hydrogen-xhigh",
                base_url="https://ep.invalid/v1beta",
                api_key="k",
                workers=1,
                disable_thinking=False,
                llm_extra_body=None,
                timeout=30.0,
            )
        self.assertEqual(len(captured), 1)
        self.assertEqual(out, {1: ("夕莉", 0.9)})

        def fake_hallucinate_llm(messages, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {"decisions": [{"id": 2, "speaker": "朱李", "confidence": 0.99}]},
                                ensure_ascii=False,
                            )
                        )
                    )
                ]
            )

        with patch("modules.official.stage_split.semantic_boundary_merge.call_llm", side_effect=fake_hallucinate_llm):
            rejected = refine_low_margin_speakers(
                segs,
                labels,
                top2,
                model="gemini-4-hydrogen-xhigh",
                base_url="https://ep.invalid/v1beta",
                api_key="k",
                workers=1,
                disable_thinking=False,
                llm_extra_body=None,
                timeout=30.0,
            )
        self.assertEqual(rejected, {})

        with patch(
            "modules.official.stage_split.semantic_boundary_merge.call_llm",
            side_effect=RuntimeError("transient failure"),
        ), patch("modules.official.stage_split.semantic_boundary_merge.time.sleep", return_value=None):
            fallback = refine_low_margin_speakers(
                segs,
                labels,
                top2,
                model="gemini-4-hydrogen-xhigh",
                base_url="https://ep.invalid/v1beta",
                api_key="k",
                workers=1,
                disable_thinking=False,
                llm_extra_body=None,
                timeout=30.0,
            )
        self.assertEqual(fallback, {})

        # Stage export ASS inheritance from split_segments.json, with normalized_segments.json override precedence
        tmp_work = ROOT / "unit-host-dir2-export-inherit"
        shutil.rmtree(tmp_work, ignore_errors=True)
        try:
            tmp_work.mkdir(parents=True, exist_ok=True)
            wp = WorkPaths.from_workdir(tmp_work)
            wp.split_manifest.write_text(
                json.dumps(
                    {
                        "1": {"start_time": 1000, "end_time": 2000, "speaker": "理名", "speaker_source": "voiceprint"},
                        "2": {"start_time": 2100, "end_time": 3000, "speaker": "夕莉", "speaker_source": "llm", "speaker_llm_confidence": 0.91},
                        "3": {"start_time": 3100, "end_time": 4000, "speaker": "夕莉", "speaker_source": "llm", "speaker_llm_confidence": 0.92},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
                newline="\n",
            )
            wp.normalized_manifest.write_text(
                json.dumps(
                    {
                        "1": {"start_time": 1000, "end_time": 2000},
                        "2": {"start_time": 2100, "end_time": 3000},
                        "3": {"start_time": 3100, "end_time": 4000, "speaker": "理名"},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
                newline="\n",
            )
            wp.project_metadata.write_text(json.dumps({"source_name": "dir2-test"}), encoding="utf-8", newline="\n")
            fake_assigner = SimpleNamespace(
                members=["理名", "夕莉"],
                label_cues=lambda _segs: [
                    CueSpeaker("理名", 0.3),
                    CueSpeaker("理名", 0.012),
                    CueSpeaker("夕莉", 0.020),
                ],
            )
            fake_enroll = SimpleNamespace(ass={"styles": {}, "script_info": {}})
            asr_data = ASRData(
                [
                    ASRDataSeg("Line 1", 1000, 2000, "句1"),
                    ASRDataSeg("Line 2", 2100, 3000, "句2"),
                    ASRDataSeg("Line 3", 3100, 4000, "句3"),
                ]
            )
            with (
                patch.object(export_ops, "aligned_manifest_to_asr_data", return_value=ASRData([])),
                patch.object(export_ops, "load_cached_speaker_track", return_value=object()),
                patch.object(export_ops.SpeakerAssigner, "from_track", return_value=fake_assigner),
                patch.object(export_ops, "load_enrollment", return_value=fake_enroll),
            ):
                ok = export_ops._write_speaker_ass(wp, asr_data, "dummy.json")
            self.assertTrue(ok)
            ass_content = export_ops._speaker_ass_path(wp).read_text(encoding="utf-8")
            self.assertIn("Dialogue: 0,0:00:02.10,0:00:03.00,2.夕莉,", ass_content)
            self.assertIn("Dialogue: 0,0:00:03.10,0:00:04.00,1.理名,", ass_content)
        finally:
            shutil.rmtree(tmp_work, ignore_errors=True)

        # Unison misfire regression checks
        mid_conv = [
            ASRDataSeg("紹介できなかった", 278500, 279500, "没介绍到的"),
            ASRDataSeg("声ログ", 279769, 280619, "声Log"),
            ASRDataSeg("をですね", 280800, 281500, "那个啊"),
        ]
        from modules.official.common.program_rules import program_rules
        radio = program_rules("togeradi-v1")
        self.assertFalse(is_fixed_unison_cue(mid_conv, 1, radio))
        jingle_conv = [
            ASRDataSeg("トゲナシトゲアリのトゲラジ", 276000, 278000, "TogeRadi"),
            ASRDataSeg("声ログ", 278500, 279500, "声Log"),
            ASRDataSeg("お便り紹介します", 282000, 283500, "介绍来信"),
        ]
        self.assertFalse(is_fixed_unison_cue(jingle_conv, 1))
        self.assertTrue(is_fixed_unison_cue(jingle_conv, 1, radio))

        solo_otsutoge = [
            ASRDataSeg("また来週", 1614000, 1615500, "下周见"),
            ASRDataSeg("おつトゲ", 1615942, 1617074, "辛苦了刺"),
        ]
        ass_solo = build_speaker_ass(
            solo_otsutoge,
            [CueSpeaker("理名", 0.3), CueSpeaker("夕莉", 0.12)],
            members=["理名", "夕莉"],
            program=radio,
        )
        self.assertIn("Dialogue: 0,0:26:55.94,0:26:57.07,2.夕莉,,0,0,0,,辛苦了刺\\Nおつトゲ", ass_solo)

    def test_direction3_overlap_hotspot_recovery_and_ass_export(self):
        import wave
        from types import SimpleNamespace
        import numpy as np

        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.common.models import WorkPaths
        from modules.official.common.speaker_assign import CueSpeaker, SpeakerTrack
        from modules.official.provider_audio_llm.mimo_requests import OVERLAP_RESPONSE_SCHEMA
        from modules.official.provider_audio_llm.telemetry import (
            AUDIO_REVIEW_RESPONSE_SCHEMA,
            GeminiNativeAudioClient,
        )
        from modules.official.stage_audio_review.dual_asr_diff import select_overlap_hotspot_ids
        from modules.official.stage_audio_review.mimo_proofread import MiMoConfig, run_overlap_recovery_pass
        from modules.official.stage_export import operations as export_ops

        # 1. Hotspot selector: solo track -> {}, multi-speaker extra -> hit, boundary leak -> no false trigger
        solo_track = SpeakerTrack(["理名"], np.ones((500, 1), dtype=np.float32) * 0.6, step=0.01)
        translated_multi = {
            "1": {"start_time": 1000, "end_time": 2500, "original_subtitle": "今日はですね", "translated_subtitle": "今天呢"},
            "2": {"start_time": 2600, "end_time": 4200, "original_subtitle": "本当にね夏も短かった気が", "translated_subtitle": "真感觉夏天变短了"},
            "3": {"start_time": 4300, "end_time": 5200, "original_subtitle": "するよね", "translated_subtitle": "是吧"},
        }
        sec_payload = {
            "words": [
                {"start_ms": 1100, "end_ms": 2650, "text": "今日はですね本当に", "punctuation": ""},
                {"start_ms": 2700, "end_ms": 4000, "text": "本当にね夏もマジでさ短かった気が", "punctuation": ""},
                {"start_ms": 4400, "end_ms": 5000, "text": "するよね", "punctuation": ""},
            ]
        }
        self.assertEqual(select_overlap_hotspot_ids(translated_multi, sec_payload, solo_track), {})

        scores_mat = np.zeros((600, 2), dtype=np.float32)
        scores_mat[100:260, 0] = 0.70  # cue 1 solo 理名
        scores_mat[260:340, 0] = 0.60
        scores_mat[340:420, 1] = 0.62  # cue 2 has two strong speakers
        scores_mat[350:380, 0] = 0.58  # tight tie region
        multi_track = SpeakerTrack(["理名", "夕莉"], scores_mat, step=0.01)
        hotspots = select_overlap_hotspot_ids(translated_multi, sec_payload, multi_track)
        self.assertIn("2", hotspots)
        self.assertNotIn("1", hotspots)  # '本当に' exists in next cue boundary -> absorbed
        self.assertNotIn("3", hotspots)

        # 2. GeminiNativeAudioClient extra_body response_schema override without mutating default
        captured_schemas = []

        def fake_generate_content(*, payload, **kwargs):
            captured_schemas.append((payload.get("generationConfig") or {}).get("responseSchema"))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
                usage=None,
            )

        audio_client = GeminiNativeAudioClient(base_url="https://ep.invalid/v1beta", api_key="k", timeout=30.0)
        with patch("modules.official.provider_text_llm.gemini_native.generate_content", side_effect=fake_generate_content):
            audio_client.chat.completions.create(
                model="gemini-4-hydrogen-xhigh",
                messages=[{"role": "user", "content": "hi"}],
                extra_body={"response_schema": OVERLAP_RESPONSE_SCHEMA},
            )
            audio_client.chat.completions.create(
                model="gemini-4-hydrogen-xhigh",
                messages=[{"role": "user", "content": "hi2"}],
            )
        self.assertEqual(captured_schemas[0], OVERLAP_RESPONSE_SCHEMA)
        self.assertEqual(captured_schemas[1], AUDIO_REVIEW_RESPONSE_SCHEMA)

        # 3. run_overlap_recovery_pass: filters, complementary speaker, and graceful degradation
        tmp_dir = ROOT / "unit-host-dir3-overlap"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            wav_path = tmp_dir / "audio.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 6))

            segments = [
                {
                    "segment_id": "segment_000001",
                    "global_start_time": 0.0,
                    "global_end_time": 6.0,
                    "audio_path": str(wav_path),
                    "source_audio_path": str(wav_path),
                }
            ]
            out_dir = tmp_dir / "mimo-proofread"
            branch = {
                k: {**v, "speaker": "理名" if k in {"1", "2"} else "夕莉"}
                for k, v in translated_multi.items()
            }
            cfg = MiMoConfig(
                base_url="https://ep.invalid/v1beta",
                api_key="k",
                model="gemini-4-hydrogen-xhigh",
                timeout=30.0,
                max_tokens=4096,
                temperature=0.0,
                disable_thinking=False,
                extra_body=None,
                compact_output=False,
            )

            mock_resp = json.dumps(
                {
                    "has_unrecorded_overlap": True,
                    "overlaps": [
                        {
                            "parent_id": "2",
                            "start_offset_s": 2.2,
                            "end_offset_s": 3.0,
                            "speaker": "unknown",
                            "original_subtitle": "マジでさ",
                            "translated_subtitle": "真的啊",
                            "confidence": 0.90,
                            "reason": "clear overlap",
                        },
                        {
                            "parent_id": "2",
                            "start_offset_s": 2.0,
                            "end_offset_s": 2.3,
                            "speaker": "unknown",
                            "original_subtitle": "ね",
                            "translated_subtitle": "对",
                            "confidence": 0.95,
                            "reason": "too short backchannel",
                        },
                        {
                            "parent_id": "2",
                            "start_offset_s": 1.6,
                            "end_offset_s": 2.4,
                            "speaker": "unknown",
                            "original_subtitle": "本当にね夏も",
                            "translated_subtitle": "真的夏天也",
                            "confidence": 0.95,
                            "reason": "duplicate of parent",
                        },
                        {
                            "parent_id": "2",
                            "start_offset_s": 2.5,
                            "end_offset_s": 3.2,
                            "speaker": "unknown",
                            "original_subtitle": "いいねー",
                            "translated_subtitle": "真いいね",
                            "confidence": 0.95,
                            "reason": "kana in zh translation",
                        },
                    ],
                },
                ensure_ascii=False,
            )
            with patch(
                "modules.official.provider_audio_llm.mimo_requests.call_mimo_overlap_audio_with_retries",
                return_value=(mock_resp, None),
            ):
                stats = run_overlap_recovery_pass(
                    client=object(),
                    config=cfg,
                    segments=segments,
                    branch=branch,
                    glossary=[],
                    output_dir=out_dir,
                    speaker_track=multi_track,
                    secondary_payload=sec_payload,
                    workers=1,
                    resume=False,
                )
            self.assertEqual(stats["items"], 1)
            sidecar = json.loads((out_dir / "overlap_subtitles.json").read_text(encoding="utf-8"))
            self.assertEqual(len(sidecar["items"]), 1)
            self.assertEqual(sidecar["items"][0]["original_subtitle"], "マジでさ")
            self.assertEqual(sidecar["items"][0]["speaker"], "夕莉")  # complementary to parent speaker 理名

            # Graceful failure when audio call raises
            out_dir_fail = tmp_dir / "mimo-proofread-fail"
            with (
                patch(
                    "modules.official.provider_audio_llm.mimo_requests.call_mimo_overlap_audio_with_retries",
                    side_effect=RuntimeError("429 upstream"),
                ),
            ):
                stats_fail = run_overlap_recovery_pass(
                    client=object(),
                    config=cfg,
                    segments=segments,
                    branch=branch,
                    glossary=[],
                    output_dir=out_dir_fail,
                    speaker_track=multi_track,
                    secondary_payload=sec_payload,
                    workers=1,
                    max_retries=1,
                    base_delay=0.0,
                    max_delay=0.0,
                    resume=False,
                )
            self.assertEqual(stats_fail["items"], 0)
            self.assertTrue((out_dir_fail / "overlap_subtitles.json").is_file())

            # 4. stage_export ASS dual-track rendering & dedup while keeping SRT untouched
            export_work = tmp_dir / "export-work"
            export_work.mkdir(parents=True, exist_ok=True)
            wp = WorkPaths.from_workdir(export_work)
            wp.project_metadata.write_text(json.dumps({"source_name": "dir3-test"}), encoding="utf-8", newline="\n")
            ov_dir = wp.workdir / "experiments/mimo-proofread"
            ov_dir.mkdir(parents=True, exist_ok=True)
            (ov_dir / "overlap_subtitles.json").write_text(
                json.dumps(
                    {
                        "schema": "overlap-subtitles/v1",
                        "items": [
                            {
                                "id": "ov_1",
                                "start_time": 3200,
                                "end_time": 4000,
                                "speaker": "夕莉",
                                "original_subtitle": "マジでさ",
                                "translated_subtitle": "真的啊",
                                "confidence": 0.9,
                            },
                            {
                                "id": "ov_punct",
                                "start_time": 4300,
                                "end_time": 5200,
                                "speaker": "夕莉",
                                "original_subtitle": "すごいね、togeradi@interfm.jp。",
                                "translated_subtitle": "好厉害，确实！",
                                "confidence": 0.9,
                            },
                            {
                                "id": "ov_dup",
                                "start_time": 2700,
                                "end_time": 3900,
                                "speaker": "夕莉",
                                "original_subtitle": "本当にね夏も",
                                "translated_subtitle": "真的夏天也",
                                "confidence": 0.9,
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
                newline="\n",
            )
            asr_data = ASRData(
                [
                    ASRDataSeg("今日はですね", 1000, 2500, "今天呢"),
                    ASRDataSeg("本当にね夏も短かった気が", 2600, 4200, "真感觉夏天变短了"),
                ]
            )
            fake_assigner = SimpleNamespace(
                members=["理名", "夕莉"],
                label_cues=lambda _segs: [CueSpeaker("理名", 0.4), CueSpeaker("理名", 0.35)],
            )
            fake_enroll = SimpleNamespace(ass={"styles": {}, "script_info": {}})
            with (
                patch.object(export_ops, "aligned_manifest_to_asr_data", return_value=ASRData([])),
                patch.object(export_ops, "load_cached_speaker_track", return_value=object()),
                patch.object(export_ops.SpeakerAssigner, "from_track", return_value=fake_assigner),
                patch.object(export_ops, "load_enrollment", return_value=fake_enroll),
            ):
                ok = export_ops._write_speaker_ass(wp, asr_data, "dummy.json")
            self.assertTrue(ok)
            ass_bi = export_ops._speaker_ass_path(wp).read_text(encoding="utf-8")
            ass_zh = (wp.workdir / "export/subtitles.zh.ass").read_text(encoding="utf-8")
            ass_ja = (wp.workdir / "export/subtitles.ja.ass").read_text(encoding="utf-8")
            self.assertIn("Dialogue: 1,0:00:03.20,0:00:04.00,2.夕莉,重叠,0,0,190,,真的啊\\Nマジでさ", ass_bi)
            self.assertIn("Dialogue: 1,0:00:04.30,0:00:05.20,2.夕莉,重叠,0,0,190,,好厉害 确实！\\Nすごいね togeradi@interfm.jp", ass_bi)
            self.assertIn("Dialogue: 1,0:00:03.20,0:00:04.00,2.夕莉,重叠,0,0,105,,真的啊", ass_zh)
            self.assertIn("Dialogue: 1,0:00:03.20,0:00:04.00,2.夕莉,重叠,0,0,105,,マジでさ", ass_ja)
            self.assertNotIn("真的夏天也", ass_bi)
            self.assertLess(ass_bi.index("0:00:02.60"), ass_bi.index("0:00:03.20"))
            # SRT path stays strictly single-track without overlay cues
            srt_text = asr_data.to_srt()
            self.assertNotIn("マジでさ", srt_text)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_resolve_overlap_max_batches_scales_with_duration(self):
        from modules.official.stage_audio_review.mimo_proofread import (
            OVERLAP_MAX_BATCHES,
            _resolve_overlap_max_batches,
        )

        self.assertEqual(_resolve_overlap_max_batches([], None), OVERLAP_MAX_BATCHES)
        self.assertEqual(_resolve_overlap_max_batches([{"global_end_time": 600.0}], None), 20)
        self.assertEqual(_resolve_overlap_max_batches([{"global_end_time": 1680.0}], None), 42)
        self.assertEqual(_resolve_overlap_max_batches([{"global_end_time": 4200.0}], None), 64)
        self.assertEqual(_resolve_overlap_max_batches([{"global_end_time": 4200.0}], 10), 10)

    def test_overlap_hotspot_acoustic_750ms_and_backchannel_filter(self):
        import numpy as np
        from modules.official.common.speaker_assign import SpeakerTrack
        from modules.official.stage_audio_review.dual_asr_diff import select_overlap_hotspot_ids
        from modules.official.stage_audio_review.mimo_proofread import _filter_overlap_candidates

        # 800ms multi-speaker tie (tie >= 0.15) should now trigger acoustic hotspot;
        # dynamic cap scales above 80 for 500+ cues.
        translated = {
            str(i): {
                "start_time": i * 1000,
                "end_time": i * 1000 + 800,
                "original_subtitle": "テスト発話です",
                "speaker": "理名",
            }
            for i in range(1, 501)
        }
        scores = np.zeros((50500, 2), dtype=np.float32)
        scores[:, 0] = 0.65
        scores[:, 1] = 0.10
        # Make cues 1..120 have 2 strong speakers + 20% tie
        for i in range(1, 121):
            a = i * 100
            scores[a : a + 30, 0] = 0.55
            scores[a + 30 : a + 55, 1] = 0.54
            scores[a + 35 : a + 55, 0] = 0.51
        track = SpeakerTrack(["理名", "夕莉"], scores, step=0.01)
        hotspots = select_overlap_hotspot_ids(translated, None, track)
        self.assertEqual(len(hotspots), 100)  # 500 // 5 = 100 (> old 80 cap)
        self.assertIn("1", hotspots)

        # Backchannel filter: そうそうそう / なるほどね rejected; substantive 手相とか kept
        branch = {"1": {"start_time": 1000, "end_time": 3000, "original_subtitle": "タロット占いとか", "speaker": "理名"}}
        ordered_rep = [
            {
                "status": "completed",
                "clip_start_ms": 0,
                "clip_end_ms": 4000,
                "parent_speakers": {"1": "理名"},
                "raw_overlaps": [
                    {
                        "parent_id": "1",
                        "start_offset_s": 0.5,
                        "end_offset_s": 1.3,
                        "speaker": "夕莉",
                        "original_subtitle": "そうそうそう。",
                        "translated_subtitle": "对对对。",
                        "confidence": 0.95,
                        "reason": "backchannel",
                    },
                    {
                        "parent_id": "1",
                        "start_offset_s": 1.4,
                        "end_offset_s": 2.2,
                        "speaker": "夕莉",
                        "original_subtitle": "なるほどね",
                        "translated_subtitle": "原来如此",
                        "confidence": 0.95,
                        "reason": "backchannel",
                    },
                    {
                        "parent_id": "1",
                        "start_offset_s": 2.3,
                        "end_offset_s": 3.1,
                        "speaker": "夕莉",
                        "original_subtitle": "手相とか",
                        "translated_subtitle": "看手相之类的",
                        "confidence": 0.90,
                        "reason": "topic addition",
                    },
                ],
            }
        ]
        filtered = _filter_overlap_candidates(ordered_rep, branch, track, 0.85)
        self.assertEqual([c["original_subtitle"] for c in filtered], ["手相とか"])

    def test_contiguous_overlap_windows_source_audio_and_dedup_fixes(self):
        import wave
        from types import SimpleNamespace
        import numpy as np

        from modules.official.common.speaker_assign import SpeakerTrack
        from modules.official.provider_audio_llm.mimo_requests import (
            OVERLAP_RESPONSE_SCHEMA,
            call_mimo_overlap_audio,
        )
        from modules.official.stage_audio_review.mimo_audio import build_contiguous_overlap_windows
        from modules.official.stage_audio_review.mimo_proofread import (
            MiMoConfig,
            _dedupe_overlap_candidates,
            _filter_overlap_candidates,
            _overlap_is_main_duplicate,
            _parse_overlap_json,
            run_overlap_recovery_pass,
        )
        from modules.official.common.text_utils import to_kana_reading

        # Schema dropped rejection gate and parent_id is optional; legacy payload still parses
        self.assertEqual(OVERLAP_RESPONSE_SCHEMA["required"], ["overlaps"])
        self.assertNotIn("has_unrecorded_overlap", OVERLAP_RESPONSE_SCHEMA["properties"])
        self.assertNotIn("parent_id", OVERLAP_RESPONSE_SCHEMA["properties"]["overlaps"]["items"]["required"])
        self.assertIn("overlaps", _parse_overlap_json('{"has_unrecorded_overlap":true,"overlaps":[{"original_subtitle":"テスト"}]}'))

        # Non-contiguous neighbor cues must not cross-match オッケーっち
        branch_okke = {
            "672": {"start_time": 1520090, "end_time": 1521010, "original_subtitle": "オッケーっちって。", "speaker": "夕莉"},
            "673": {"start_time": 1521780, "end_time": 1522280, "original_subtitle": "オッケー？", "speaker": ""},
            "675": {"start_time": 1522780, "end_time": 1524660, "original_subtitle": "わかっち、わかっち。", "speaker": "理名"},
        }
        self.assertFalse(_overlap_is_main_duplicate(to_kana_reading("オッケーっち"), 1522750, 1523450, branch_okke))
        self.assertTrue(_overlap_is_main_duplicate(to_kana_reading("わかっち"), 1522900, 1524000, branch_okke))

        # Contiguous window builder covers >45s audio with 3s overlap and merges short tail (<8s)
        long_branch = {
            "1": {"start_time": 1000, "end_time": 20000, "original_subtitle": "前半", "speaker": "理名"},
            "2": {"start_time": 21000, "end_time": 47000, "original_subtitle": "後半", "speaker": "夕莉"},
        }
        wins = build_contiguous_overlap_windows(segments=[], branch=long_branch, window_s=45.0, overlap_s=3.0)
        self.assertEqual(len(wins), 1)  # 48s merged cleanly within tail_merge_ms=8s
        self.assertEqual(wins[0]["entry_ids"], ["1", "2"])

        long_branch["3"] = {"start_time": 48000, "end_time": 62000, "original_subtitle": "終盤", "speaker": "理名"}
        wins2 = build_contiguous_overlap_windows(segments=[], branch=long_branch, window_s=45.0, overlap_s=3.0)
        self.assertEqual(len(wins2), 2)
        self.assertEqual(wins2[0]["start_ms"] + 42000, wins2[1]["start_ms"])  # exact 3s overlap (stride=42s)

        # Multi-segment VAD cuts + full source_audio_path: slice from full audio without segment truncation
        tmp_dir = ROOT / "unit-host-contiguous-overlap"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            src_wav = tmp_dir / "source_audio.wav"
            seg1_wav = tmp_dir / "seg1.wav"
            with wave.open(str(src_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 20))
            with wave.open(str(seg1_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 6))

            segments = [
                {"segment_id": "seg1", "global_start_time": 0.0, "global_end_time": 6.0, "audio_path": str(seg1_wav), "source_audio_path": str(src_wav)},
                {"segment_id": "seg2", "global_start_time": 6.0, "global_end_time": 12.0, "audio_path": str(seg1_wav), "source_audio_path": str(src_wav)},
                {"segment_id": "seg3", "global_start_time": 12.0, "global_end_time": 20.0, "audio_path": str(seg1_wav), "source_audio_path": str(src_wav)},
            ]
            branch_full = {
                "1": {"start_time": 1000, "end_time": 5000, "original_subtitle": "最初", "speaker": "理名"},
                "2": {"start_time": 8000, "end_time": 14000, "original_subtitle": "真ん中", "speaker": "理名"},
            }
            scores = np.zeros((2000, 2), dtype=np.float32)
            scores[:, 0] = 0.65
            scores[850:1250, 1] = 0.62
            track = SpeakerTrack(["理名", "夕莉"], scores, step=0.01)

            cfg = MiMoConfig(
                base_url="https://ep.invalid/v1beta",
                api_key="k",
                model="gemini-4-hydrogen-xhigh",
                timeout=30.0,
                max_tokens=4096,
                temperature=0.0,
                disable_thinking=False,
                extra_body=None,
                compact_output=False,
            )
            seen_clips = []

            def fake_overlap_call(**kwargs):
                seen_clips.append((kwargs["clip_start_ms"], kwargs["clip_duration_s"]))
                return (
                    json.dumps(
                        {
                            "overlaps": [
                                {
                                    "parent_id": "",
                                    "start_offset_s": 9.0,
                                    "end_offset_s": 10.2,
                                    "speaker": "全員",
                                    "original_subtitle": "衝撃ですよ",
                                    "translated_subtitle": "太震撼了",
                                    "confidence": 0.84,
                                    "reason": "omitted",
                                },
                                {
                                    "parent_id": "",
                                    "start_offset_s": 10.5,
                                    "end_offset_s": 11.4,
                                    "speaker": "夕莉",
                                    "original_subtitle": "ほんとに",
                                    "translated_subtitle": "真的",
                                    "confidence": 0.92,
                                    "reason": "backchannel",
                                },
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    None,
                )

            out_dir = tmp_dir / "ov-out"
            with patch(
                "modules.official.provider_audio_llm.mimo_requests.call_mimo_overlap_audio_with_retries",
                side_effect=fake_overlap_call,
            ):
                stats = run_overlap_recovery_pass(
                    client=object(),
                    config=cfg,
                    segments=segments,
                    branch=branch_full,
                    glossary=[],
                    output_dir=out_dir,
                    speaker_track=track,
                    secondary_payload=None,
                    workers=1,
                    resume=False,
                )
            self.assertEqual(stats["batches"], 1)
            self.assertEqual(seen_clips[0][0], 0)
            self.assertGreater(seen_clips[0][1], 14.0)  # full 15s un-truncated clip, NOT clamped at seg1=6s!
            self.assertEqual(stats["items"], 1)  # conf=0.84 kept, ほんとに filtered
            sidecar = json.loads((out_dir / "overlap_subtitles.json").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["items"][0]["parent_id"], "2")
            self.assertEqual(sidecar["items"][0]["speaker"], "夕莉")

            # Cross-window 3s overlap boundary dedup
            dup_cands = _filter_overlap_candidates(
                [
                    {
                        "status": "completed",
                        "clip_start_ms": 0,
                        "clip_end_ms": 45000,
                        "parent_speakers": {},
                        "raw_overlaps": [
                            {
                                "start_offset_s": 43.0,
                                "end_offset_s": 44.2,
                                "speaker": "夕莉",
                                "original_subtitle": "衝撃ですよ",
                                "translated_subtitle": "太震撼了",
                                "confidence": 0.88,
                                "reason": "w1",
                            }
                        ],
                    },
                    {
                        "status": "completed",
                        "clip_start_ms": 42000,
                        "clip_end_ms": 87000,
                        "parent_speakers": {},
                        "raw_overlaps": [
                            {
                                "start_offset_s": 1.2,
                                "end_offset_s": 2.4,
                                "speaker": "夕莉",
                                "original_subtitle": "衝撃ですよ。",
                                "translated_subtitle": "太震撼了。",
                                "confidence": 0.92,
                                "reason": "w2",
                            }
                        ],
                    },
                ],
                {"99": {"start_time": 42500, "end_time": 44800, "original_subtitle": "想像できない", "speaker": "理名"}},
                track,
                0.80,
            )
            deduped = _dedupe_overlap_candidates(dup_cands)
            self.assertEqual(len(deduped), 1)
            self.assertEqual(deduped[0]["confidence"], 0.92)

            # Audio-first ordering in call_mimo_overlap_audio
            sent_payloads = []
            dummy_wav = tmp_dir / "seg1.wav"
            dummy_client = SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: (sent_payloads.append(kw), SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"overlaps":[]}'))], usage=None))[1]
                    )
                )
            )
            call_mimo_overlap_audio(
                client=dummy_client,
                config=cfg,
                clip_path=dummy_wav,
                clip_start_ms=0,
                clip_duration_s=6.0,
                nearby_entries={"1": branch_full["1"]},
                members=["理名", "夕莉"],
                glossary_entries=[],
            )
            parts = sent_payloads[0]["messages"][0]["content"]
            self.assertEqual(parts[0]["type"], "input_audio")
            self.assertEqual(parts[1]["type"], "text")

            # Default ASS style follows 無名字幕组通用样式(2026.11.10) (1920x1080 + 思源黑体 Heavy)
            from modules.official.common.asr_data import ASRDataSeg
            from modules.official.common.speaker_assign import OTHERS_SPEAKER
            from modules.official.stage_export.speaker_export import FALLBACK_STYLE, OTHERS_STYLE, CueSpeaker, build_speaker_ass

            self.assertIn("思源黑体 Heavy,80", FALLBACK_STYLE)
            self.assertIn("思源黑体 Heavy,72", OTHERS_STYLE)
            default_ass = build_speaker_ass(
                [ASRDataSeg("テスト", 1000, 2000, "测试"), ASRDataSeg("はい", 2500, 3000, "是的")],
                [CueSpeaker("", 0.0), CueSpeaker(OTHERS_SPEAKER, 0.9)],
                members=["理名", "夕莉"],
                ass_config={},
                title="style-check",
            )
            self.assertIn("PlayResX: 1920", default_ass)
            self.assertIn("PlayResY: 1080", default_ass)
            self.assertIn("YCbCr Matrix: None", default_ass)
            self.assertIn("Style: Default,思源黑体 Heavy,80", default_ass)
            self.assertIn("Style: others,思源黑体 Heavy,72", default_ass)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
