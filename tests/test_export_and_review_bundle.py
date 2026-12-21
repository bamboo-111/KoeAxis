"""Export, ASS layout, review bundle v2, and episode audit guard regressions."""
from __future__ import annotations

import importlib.util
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
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ISO_SITE = ROOT / "module-registry/real_chain_runner/resources/json-repair-0.58.3/site-packages"
for p in (str(ISO_SITE), str(ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _write_wav(path: Path, seconds: float = 6.5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = np.sin(np.linspace(0, 440 * 2 * np.pi * seconds, int(16000 * seconds))).astype(np.float32)
    pcm = (frames * 12000).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)


from modules.official.common.program_rules import GENERIC, program_rules, task_program

RADIO = program_rules("togeradi-v1")


class ExportAndReviewBundleTests(unittest.TestCase):
    def test_ep59_three_tier_fixes_unit_regressions(self) -> None:
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.common.models import WorkPaths
        from modules.official.common.speaker_assign import SpeakerAssigner as CommonAssigner, SpeakerTrack as CommonTrack
        from modules.official.common.text_utils import clean_asr_correction_text
        from modules.official.stage_align.aligner import trim_leading_bgm_and_gap_drift
        from modules.official.stage_audio_review.application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.candidates import build_manifest_suspect_report
        from modules.official.stage_audio_review.proofread import MiMoConfig, process_stage2_nearby_audio_batch_task
        from modules.official.stage_export import operations as export_ops
        from modules.official.stage_export.speaker_export import (
            CueSpeaker,
            build_speaker_ass,
            is_fixed_unison_cue,
        )
        from modules.official.stage_normalize.normalize import NormalizeParams, normalize_asr_data
        from modules.official.stage_normalize.program_memory import apply_to_manifest, load_program_memory
        from modules.official.stage_speaker import voiceprint
        from modules.official.stage_split.semantic_boundary_merge import (
            consolidate_same_speaker_hanging_phrases,
            consolidate_same_speaker_short_cues,
        )
        from modules.official.stage_split.split_runner import split_cross_topic_long_pauses
        from modules.official.stage_split.splitter_bunsetsu import bunsetsu_start_offsets
        from modules.official.stage_split.splitter_display import extend_protected_short_display_durations

        # Tier 1.1: Layer-1 <500ms overlay cue is padded to 500ms without overlapping neighbors.
        with tempfile.TemporaryDirectory() as tmp:
            wp = WorkPaths.from_workdir(Path(tmp))
            ov_dir = wp.workdir / "experiments/mimo-proofread"
            ov_dir.mkdir(parents=True, exist_ok=True)
            _write_json(
                ov_dir / "overlap_subtitles.json",
                {
                    "schema": "overlap-subtitles/v1",
                    "items": [
                        {
                            "start_time": 10000,
                            "end_time": 10450,
                            "speaker": "夕莉",
                            "original_subtitle": "感じで",
                            "translated_subtitle": "的感觉",
                        },
                        {
                            "start_time": 10800,
                            "end_time": 11500,
                            "speaker": "理名",
                            "original_subtitle": "すごいね",
                            "translated_subtitle": "好厉害",
                        },
                    ],
                },
            )
            ov = export_ops._load_overlay_cues(wp, [ASRDataSeg("みたいな", 9800, 10600, "这种感觉")])
            self.assertEqual(len(ov), 2)
            self.assertEqual((ov[0][0].start_time, ov[0][0].end_time), (10000, 10500))

        # Program memory remains explicit; raw names and event titles survive generic formatting.
        for raw in ("朱里は何だろう", "来月はHIROSHIMACONTINUEFEST2026ですね", "トゲナシトゲアリのワンマンライブ輪廻の輝きを"):
            self.assertEqual(clean_asr_correction_text(raw), raw)
        mem = load_program_memory(ROOT / "samples/program-memory-togeradi.json")
        manifest_pm = {
            "85": {"original_subtitle": "togeradi@interfm.jp", "translated_subtitle": "togeradi@interfm.jp"},
            "86": {"original_subtitle": "togeradi@interfm.jp", "translated_subtitle": "togeradi@interfm.jp"},
            "516": {"original_subtitle": "輪廻の輝き", "translated_subtitle": "《轮回之辉》"},
        }
        apply_to_manifest(manifest_pm, mem)
        self.assertEqual(manifest_pm["86"]["original_subtitle"], "togeradi@interfm.jp")
        self.assertEqual(manifest_pm["86"]["translated_subtitle"], "togeradi@interfm.jp")
        self.assertEqual(manifest_pm["516"]["original_subtitle"], "凛音の耀")
        self.assertEqual(manifest_pm["516"]["translated_subtitle"], "《凛音之耀》")

        # Tier 1.3b + 1.4: BGM leading VAD tightening, overlap-prefix gap shift, email+SNS re-anchoring.
        rows = [
            {
                "segment_id": "s1",
                "audio_path": "fake.wav",
                "status": "completed",
                "tokens": [
                    {"text": "InterFM", "start_time": 3.09, "end_time": 7.85},
                    {"text": "トゲラジ", "start_time": 10.0, "end_time": 10.5},
                ],
            },
            {
                "segment_id": "s2",
                "audio_path": "fake.wav",
                "status": "completed",
                "tokens": [
                    {"text": "togeraji", "start_time": 181.28, "end_time": 182.0},
                    {"text": "togerajiinterfmjpSNS", "start_time": 183.41, "end_time": 185.91},
                    {"text": "で", "start_time": 189.18, "end_time": 189.25},
                ],
            },
            {
                "segment_id": "s3",
                "audio_path": "fake.wav",
                "status": "completed",
                "tokens": [{"text": "ほしい", "start_time": 1809.51, "end_time": 1809.68}],
            },
            {
                "segment_id": "s4",
                "audio_path": "fake.wav",
                "status": "completed",
                "tokens": [
                    {"text": "宣言", "start_time": 1809.24, "end_time": 1809.55},
                    {"text": "メッセージ", "start_time": 1809.55, "end_time": 1809.64},
                    {"text": "が", "start_time": 1813.37, "end_time": 1813.50},
                ],
            },
        ]
        trim_count = trim_leading_bgm_and_gap_drift(
            rows,
            vad_detector=lambda _p, _a, _b: [(7.09, 8.20)],
            program=RADIO,
        )
        self.assertGreaterEqual(trim_count, 3)
        self.assertAlmostEqual(rows[0]["tokens"][0]["start_time"], 7.01, places=2)
        self.assertEqual([t["text"] for t in rows[1]["tokens"]], ["togeraji", "togerajiinterfmjp", "SNS", "で"])
        self.assertGreaterEqual(rows[1]["tokens"][2]["start_time"], 188.0)
        self.assertEqual(rows[1]["tokens"][2]["end_time"], 189.18)
        self.assertGreaterEqual(rows[3]["tokens"][0]["start_time"], 1812.0)
        self.assertEqual(rows[3]["tokens"][1]["end_time"], 1813.37)

        # Tier 1.3b normalize fallback fixes split email + SNS cue gap only for radio programs with mail_domains.
        email_src = ASRData(
            [
                ASRDataSeg("togeradi@interfm.jp", 181280, 183410, "togeradi@interfm.jp"),
                ASRDataSeg("togeradi@interfm.jp", 183410, 185550, "togeradi@interfm.jp"),
                ASRDataSeg("SNS", 185550, 186050, "SNS"),
                ASRDataSeg("での感想は", 189180, 192920, "上的感想"),
            ]
        )
        norm_email = normalize_asr_data(email_src, NormalizeParams(), program=RADIO)
        self.assertEqual(norm_email.segments[2].end_time, 189180)
        self.assertGreaterEqual(norm_email.segments[2].start_time, 188280)
        self.assertGreaterEqual(norm_email.segments[1].end_time, 188280)
        # Generic programs leave cue timing untouched.
        norm_email_generic = normalize_asr_data(
            ASRData([ASRDataSeg(s.text, s.start_time, s.end_time, s.translated_text) for s in email_src.segments]),
            NormalizeParams(),
        )
        self.assertLess(norm_email_generic.segments[2].end_time, 189180)

        # Tier 2.1 + 2.2: No 8000ms voice truncation, bunsetsu て+そう guard, hanging phrases, long pause topic split.
        long_voice = extend_protected_short_display_durations([ASRDataSeg("長い", 1000, 9500, "")])
        self.assertEqual(long_voice[0].end_time, 9500)
        offs = bunsetsu_start_offsets("スプラ12とかなってそう")
        if offs is not None:
            self.assertNotIn(len("スプラ12とかなって"), offs)

        def _sseg(txt, s, e, spk="理名", margin=0.25, zh=""):
            seg = ASRDataSeg(txt, s, e, zh)
            seg.speaker = spk
            seg.speaker_margin = margin
            return seg

        c_sou, m_sou = consolidate_same_speaker_short_cues(
            [
                _sseg("スプラ12とかなって", 1000, 2500),
                _sseg("そう", 2500, 2750),
                _sseg("やばい", 2750, 3400, spk="夕莉"),
            ]
        )
        self.assertEqual(m_sou, 1)
        self.assertEqual(c_sou[0].text, "スプラ12とかなって そう")

        c_hang, m_hang = consolidate_same_speaker_hanging_phrases(
            [
                _sseg("行きの", 1000, 1600),
                _sseg("車の", 2000, 2600),
                _sseg("中", 3000, 3500),
                _sseg("なんかそういう", 5000, 5800),
                _sseg("のをやってて", 6200, 7900),
                _sseg("あっちの", 9000, 9500),
                _sseg("話だけど", 11000, 12000),  # >600ms pause must NOT force-merge
            ]
        )
        self.assertEqual(m_hang, 3)
        self.assertEqual(
            [x.text for x in c_hang],
            ["行きの 車の 中", "なんかそういう のをやってて", "あっちの", "話だけど"],
        )

        topic_split = split_cross_topic_long_pauses(
            [ASRDataSeg("語ると思うんで、あんまり話さないですけど、あの、告知をさ", 10000, 16600, "")],
            [
                ASRDataSeg("語ると思うんで、", 10000, 11500),
                ASRDataSeg("あんまり話さないですけど、", 11500, 13600),
                ASRDataSeg("あの、", 14500, 14800),
                ASRDataSeg("告知をさ", 15000, 16600),
            ],
            lambda text, s, e: ASRDataSeg(text, s, e, ""),
        )
        self.assertEqual([x.text for x in topic_split], ["語ると思うんで、あんまり話さないですけど、", "あの、告知をさ"])

        # Tier 2.3: Dual-ASR numeric rewrite rescue (`737`), CoT leak retry (`409`), semantic non-rule candidate rescue.
        res_737 = evaluate_stage2_suggestion(
            subtitle_id="737",
            normalized={
                "id": "737",
                "asr_suspect": True,
                "needs_audio_review": False,
                "suggested_original": "あと裏でF27の子たちとも喋ったり",
                "suggested_translation": "还有在后台也和F27的女生们聊了天",
                "confidence": 0.95,
                "reason": "matches asr_alt",
            },
            current_item={
                "original_subtitle": "あと裏でF兄なの娘たちとも喋ったり",
                "translated_subtitle": "还有在后台也和F-nina的女生们聊了天",
                "asr_alt_text": "あと裏で、F27の子たちとも喋ったり",
            },
            apply_confidence_threshold=0.9,
            glossary_terms=set(),
        )
        self.assertIsNone(res_737.rejection, res_737.rejection)
        self.assertEqual(res_737.updates.get("original_subtitle"), "あと裏でF27の子たちとも喋ったり")

        rep_sem = build_manifest_suspect_report(
            {
                "424": {
                    "original_subtitle": "これ20年間これ生きてたら。",
                    "translated_subtitle": "这20年要是还活着的话。",
                    "asr_suspect": False,
                    "needs_audio_review": True,
                    "suspect_types": ["semantic"],
                    "suspect_reason": "talk about old sweater; 生きてたら likely 着てたら",
                    "suspect_confidence": 0.60,
                }
            },
            confidence_threshold=0.75,
            filter_rule_only_entities=True,
        )
        self.assertEqual(rep_sem[0]["suspect_ids"], ["424"])

        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "ep.wav"
            _write_wav(wav_p, seconds=6.0)
            segs_s2 = [{"segment_id": "s1", "global_start_time": 0.0, "global_end_time": 6.0, "audio_path": str(wav_p), "source_audio_path": str(wav_p)}]
            tr_s2 = {
                "409": {
                    "start_time": 1000,
                    "end_time": 3000,
                    "original_subtitle": "あの宇宙水命とか",
                    "translated_subtitle": "那个像宇宙水命之类的",
                    "asr_alt_text": "あの、四柱推命とか",
                    "asr_suspect": True,
                    "suspect_types": ["entity", "asr_dual_mismatch"],
                    "suspect_reason": "likely 四柱推命",
                }
            }
            calls_made = []
            def _fake_call(**kwargs):
                calls_made.append(kwargs["target_ids"])
                if len(calls_made) == 1:
                    return (
                        json.dumps([{"id": "409", "suggested_original": "", "translation": "那个像四柱推命（待确认）？不，译文原文是：那个", "asr_suspect": True, "confidence": 0.92}]),
                        SimpleNamespace(model_dump=lambda: {"completion_tokens": 100, "completion_tokens_details": {"reasoning_tokens": 20}}),
                    )
                return (
                    json.dumps([{"id": "409", "suggested_original": "あの四柱推命とか", "suggested_translation": "那个像四柱推命之类的", "asr_suspect": True, "needs_audio_review": False, "confidence": 0.96}]),
                    SimpleNamespace(model_dump=lambda: {"completion_tokens": 80, "completion_tokens_details": {"reasoning_tokens": 10}}),
                )

            with patch("modules.official.provider_audio_llm.audio_requests.call_mimo_nearby_audio_with_retries", side_effect=_fake_call):
                out_s2 = process_stage2_nearby_audio_batch_task(
                    target_ids=["409"],
                    client=object(),
                    config=MiMoConfig(
                        base_url="http://x",
                        api_key="k",
                        model="m",
                        timeout=30.0,
                        max_tokens=2048,
                        temperature=0.0,
                        disable_thinking=False,
                        extra_body=None,
                        compact_output=False,
                    ),
                    segments=segs_s2,
                    translated=tr_s2,
                    glossary=[],
                    clips_dir=Path(tmp) / "clips",
                    context_subtitles=1,
                    padding_s=0.5,
                    max_glossary_entries=10,
                    max_retries=1,
                    base_delay=0.0,
                    max_delay=0.0,
                    keep_raw=False,
                    apply_confidence_threshold=0.9,
                )
            self.assertEqual(len(calls_made), 2)
            self.assertEqual(out_s2[0].updates.get("409", {}).get("original_subtitle"), "あの四柱推命とか")

        # Tier 3: composed station jingles unison, high-margin solo opening protection, detached cheer unison, handoff cuts, short guest corner.
        segs_u3 = [
            ASRDataSeg("InterFMトゲナシトゲアリのトゲラジ", 3090, 10840, "InterFM 无刺有刺的刺刺广播"),
            ASRDataSeg("皆さんこんばんは", 15520, 16650, "大家晚上好"),
            ASRDataSeg("トゲナシトゲアリのトゲラジ川崎から", 1254630, 1261490, "无刺有刺的刺刺广播从川崎"),
            ASRDataSeg("世界へ", 1261490, 1262330, "走向世界"),
            ASRDataSeg("フレー フレー", 1918930, 1920820, "加油 加油"),
            ASRDataSeg("レトロンさん 頑張る", 1920820, 1924610, "Retron 加油"),
            ASRDataSeg("大好きだー", 1925220, 1925720, "最喜欢了"),
        ]
        for idx in (0, 2, 3):
            self.assertTrue(is_fixed_unison_cue(segs_u3, idx, RADIO), idx)
        ass_u3 = build_speaker_ass(
            segs_u3,
            [
                CueSpeaker("理名", 0.05),
                CueSpeaker("理名", 0.23),   # high-margin solo opening -> keep 1.理名!
                CueSpeaker("夕莉", 0.05),
                CueSpeaker("夕莉", 0.05),
                CueSpeaker("理名", 0.14),
                CueSpeaker("夕莉", 0.03),   # detached cheer low margin -> 齐声!
                CueSpeaker("理名", 0.09),   # high margin solo shout -> keep 1.理名!
            ],
            members=["理名", "夕莉"],
            program=RADIO,
        )
        self.assertIn("Default,齐声,0,0,0,,InterFM 无刺有刺的刺刺广播", ass_u3)
        self.assertIn("1.理名,,0,0,0,,大家晚上好", ass_u3)
        self.assertIn("Default,齐声,0,0,0,,Retron 加油", ass_u3)
        self.assertIn("1.理名,,0,0,0,,最喜欢了", ass_u3)

        # Handoff cuts (`Aと Bでした`, `せーの おつトゲ`) preserve bilingual Chinese splits.
        scores_h = np.zeros((1000, 2), dtype=np.float32)
        scores_h[:, 0] = 0.7
        track_h = CommonTrack(members=["理名", "夕莉"], scores=scores_h, step=0.01)
        assigner_h = CommonAssigner.from_track(
            track_h,
            [
                ASRDataSeg("理名", 1000, 1300),
                ASRDataSeg("と", 1300, 1500),
                ASRDataSeg("夕莉", 1600, 1900),
                ASRDataSeg("です", 1900, 2200),
                ASRDataSeg("せーの", 3000, 3500),
                ASRDataSeg("おつトゲ", 3600, 4500),
            ],
        )
        split_h, cuts_h = assigner_h.split_cues(
            [
                ASRDataSeg("理名と 夕莉です", 1000, 2200, "理名和夕莉"),
                ASRDataSeg("せーの おつトゲ", 3000, 4500, "预备 辛苦了刺"),
            ],
            lambda txt, s, e: ASRDataSeg(txt, s, e, ""),
            voice_runs=False,
            program=RADIO,
        )
        self.assertEqual(cuts_h, 2)
        self.assertEqual([(c.text, c.translated_text) for c in split_h], [
            ("理名と", "理名和"),
            ("夕莉です", "夕莉"),
            ("せーの", "预备"),
            ("おつトゲ", "辛苦了刺"),
        ])

        # Short 10s guest corner burst (5 windows >= 0.42 abs & > 0.12 margin) activates local region.
        ws_short = np.zeros((200, 3), dtype=np.float32)
        ws_short[:, 0] = 0.55
        ws_short[:, 1] = 0.20
        for idx_s in range(100, 105):
            ws_short[idx_s] = [0.15, 0.15, 0.45]
        regs_short = voiceprint.local_regions(ws_short, ["理名", "夕莉", "朱李"], ["理名", "夕莉"], hop=0.2, win=0.75)
        self.assertIn("朱李", regs_short)

        # Ep60 bridge_guards regression: preceding standalone うん。 within 500ms must NOT collapse next cue.
        from modules.official.common.align_validation import _new_asr_data_seg, _normalize_content
        from modules.official.stage_split import bridge_guards

        src_ep60 = [
            ASRDataSeg("うん。", 1341325, 1341600),
            ASRDataSeg("ちょっとまたね、あんな感じで全員が集まるような、", 1341608, 1345813),
            ASRDataSeg("うん。", 1345813, 1346272),
        ]
        res_pair = [
            ASRDataSeg("うん。", 1341325, 1341600),
            ASRDataSeg("ちょっとまたね、あんな感じで全員が集まるような、うん。", 1341608, 1346272),
        ]
        ext_pair = bridge_guards.extract_protected_short_responses(
            src_ep60, res_pair, normalize_content=_normalize_content, new_asr_data_seg=_new_asr_data_seg
        )
        self.assertEqual(
            [(s.text, s.start_time, s.end_time) for s in ext_pair],
            [
                ("うん。", 1341325, 1341600),
                ("ちょっとまたね、あんな感じで全員が集まるような、", 1341608, 1345813),
                ("うん。", 1345813, 1346272),
            ],
        )
        bridge_guards.validate_split_content_preserved(src_ep60, ext_pair, normalize_content=_normalize_content)
        bridge_guards.validate_split_short_responses_preserved(src_ep60, ext_pair, normalize_content=_normalize_content)
        ext_isolated = bridge_guards.extract_protected_short_responses(
            src_ep60, [res_pair[1]], normalize_content=_normalize_content, new_asr_data_seg=_new_asr_data_seg
        )
        self.assertEqual(
            [(s.text, s.start_time, s.end_time) for s in ext_isolated],
            [
                ("ちょっとまたね、あんな感じで全員が集まるような、", 1341608, 1345813),
                ("うん。", 1345813, 1346272),
            ],
        )

    def test_ep60_post_audit_p0_p2_fixes(self) -> None:
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.common.text_utils import clean_asr_correction_text, clean_subtitle_text, strip_display_punctuation
        from modules.official.stage_export.operations import resolve_same_speaker_overlay_conflicts
        from modules.official.stage_export.speaker_export import CueSpeaker, build_speaker_ass
        from modules.official.stage_normalize.normalize import (
            NormalizeParams,
            _consolidate_tiny_l0_fillers,
            _merge_split_spelled_email_cues,
            normalize_asr_data,
        )

        # Ambiguous names, address spelling and potential station echoes need context.
        for raw in ("私と由里のマイクで", "自由里さんは別の人", "t-o-g-e-r-a-d-i@interfm.jp",
                    "『InterFM』『InterFM』『", "InterFM InterFM《", "InterFM、InterFM、"):
            self.assertEqual(clean_subtitle_text(raw), raw)
            self.assertEqual(clean_asr_correction_text(raw), raw)
        self.assertEqual(strip_display_punctuation("『赤色の響祭』"), "『赤色の響祭』")
        norm_interfm = normalize_asr_data(
            ASRData([ASRDataSeg("InterFM、InterFM、", 747343, 748321, "InterFM、InterFM、")]),
            NormalizeParams(min_duration_ms=500),
        )
        self.assertEqual(norm_interfm.to_json()["1"]["original_subtitle"], "InterFM InterFM")

        # P2: split spelled email merge + spelled email hold before SNS + tiny L0 filler consolidation
        merged_email = _merge_split_spelled_email_cues(
            [
                ASRDataSeg("togeradi@interfm.jp", 1139030, 1140742, "togeradi@interfm.jp"),
                ASRDataSeg("TOGER", 1140742, 1141802, "TOGER"),
                ASRDataSeg("ADI@", 1142278, 1144588, "ADI@"),
                ASRDataSeg("interfm.jp", 1145662, 1147016, "interfm.jp"),
            ]
        )
        self.assertEqual(len(merged_email), 2)
        self.assertEqual((merged_email[1].text, merged_email[1].start_time, merged_email[1].end_time), ("togeradi@interfm.jp", 1140742, 1147016))

        norm_ep60_email = normalize_asr_data(
            ASRData(
                [
                    ASRDataSeg("togeradi@interfm.jp", 114780, 116515, "togeradi@interfm.jp"),
                    ASRDataSeg("t-o-g-e-r-a-d-i@interfm.jp", 116515, 117415, "t-o-g-e-r-a-d-i@interfm.jp"),
                    ASRDataSeg("SNSでの感想は", 123023, 126296, "SNS感想"),
                ]
            ),
            NormalizeParams(min_duration_ms=500),
            program=RADIO,
        )
        self.assertGreaterEqual(norm_ep60_email.segments[1].end_time, 122500)

        tiny_fixed = _consolidate_tiny_l0_fillers(
            [
                ASRDataSeg("すごいいい曲で", 701629, 702484, "很好的歌"),
                ASRDataSeg("うん", 702484, 702984, "嗯"),
                ASRDataSeg("うん", 702984, 703222, "嗯"),
                ASRDataSeg("うん", 703222, 703461, "嗯"),
                ASRDataSeg("よく聴いてるんです", 703961, 705930, "经常听"),
            ],
            min_duration_ms=500,
        )
        self.assertTrue(all(s.end_time - s.start_time >= 500 for s in tiny_fixed))

        # P1: solo mid-show jingle protection & L0/L1 same-speaker overlay conflict resolution
        segs_j = [
            ASRDataSeg("InterFM", 6520, 8140, "InterFM"),
            ASRDataSeg("トゲナシトゲアリのトゲラジ川崎から世界へ", 1183700, 1186600, "台呼"),
            ASRDataSeg("ここからは番組ポッドキャストです", 1186600, 1189600, "接下来"),
            ASRDataSeg("InterFM『トゲナシトゲアリの", 1684360, 1685930, "InterFM"),
            ASRDataSeg("トゲラジ川崎から世界へ』は", 1685930, 1688090, "从川崎"),
            ASRDataSeg("毎週火曜日の23時30分から放送中です", 1688090, 1691420, "每周二"),
        ]
        labels_j = [
            CueSpeaker("理名", 0.05),   # opening <=45s -> 齐声
            CueSpeaker("理名", 0.23),   # high-margin solo before ここからは -> 1.理名
            CueSpeaker("理名", 0.25),
            CueSpeaker("朱李", 0.09),   # before 毎週火曜日 -> 5.朱李
            CueSpeaker("朱李", 0.12),   # before 毎週火曜日 -> 5.朱李
            CueSpeaker("朱李", 0.28),
        ]
        ass_j = build_speaker_ass(segs_j, labels_j, members=["理名", "朱李"], program=RADIO)
        self.assertIn("Default,齐声,0,0,0,,InterFM", ass_j)
        self.assertIn("1.理名,,0,0,0,,台呼", ass_j)
        self.assertIn("2.朱李,,0,0,0,,从川崎", ass_j)
        self.assertIn("2.朱李,,0,0,0,,InterFM", ass_j.split("从川崎")[0])

        l0_segs = [ASRDataSeg("あのでっかいステージで", 1410000, 1411880, "在那个舞台")]
        l0_lbls = [CueSpeaker("朱李", 0.04)]
        ov_cues = [(ASRDataSeg("ねえ本当に", 1410200, 1411000, "是啊真的"), CueSpeaker("朱李", 0.85))]
        ov_res = resolve_same_speaker_overlay_conflicts(l0_segs, l0_lbls, ov_cues, ["理名", "朱李"], min_margin=0.1)
        self.assertEqual(l0_lbls[0].speaker, "理名")
        self.assertEqual(ov_res[0][1].speaker, "朱李")

    def test_zero_redundancy_review_bundle_zip(self) -> None:
        import io
        import tempfile
        import wave
        import zipfile
        import numpy as np
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.stage_export.review_bundle import build_review_bundle_zip
        from modules.official.stage_export.speaker_export import CueSpeaker, build_speaker_ass

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            work = run_dir / "work"
            (work / "export").mkdir(parents=True)

            # Minimal 5s mono 16kHz PCM wav
            wav_path = work / "audio.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 5))

            segs = [
                ASRDataSeg("えー ラジオネームかすみさん", 500, 2200, "呃 来自广播昵称「Kasumi」的来稿"),
                ASRDataSeg("かすみさんも頑張って", 2300, 4200, "霞也要加油"),
            ]
            lbls = [CueSpeaker("理名", 0.03), CueSpeaker("朱李", 0.25)]
            ass_txt = build_speaker_ass(segs, lbls, members=["理名", "朱李"], title="TestEp")
            ass_path = work / "export/subtitles.ass"
            ass_path.write_bytes(ass_txt.encode("utf-8"))
            (work / "export/subtitles.zh.ass").write_text("redundant", encoding="utf-8")
            (work / "export/subtitles.ja.ass").write_text("redundant", encoding="utf-8")
            (work / "export/subtitles.srt").write_text("redundant", encoding="utf-8")
            (work / "subtitles.ass").write_text("redundant", encoding="utf-8")

            scores = np.tile(np.array([[0.51, 0.49]], dtype=np.float16), (500, 1))
            scores[230:420] = np.array([0.20, 0.80], dtype=np.float16)
            np.savez(
                work / "speaker_scores.npz",
                scores=scores,
                members=np.array(["理名", "朱李"]),
                step=np.float32(0.01),
                meta=json.dumps({"info": {"detected": ["理名", "朱李"], "local": {}}}),
            )
            (work / "asr_secondary_words.json").write_text(
                json.dumps({"words": [{"text": "えーラジオネームはるみさん", "start_time": 500, "end_time": 2200}]}),
                encoding="utf-8",
            )

            raw_clips = build_review_bundle_zip(run_dir, audio_mode="clips")
            with zipfile.ZipFile(io.BytesIO(raw_clips), "r") as zf:
                names = set(zf.namelist())
                self.assertIn("subtitles.ass", names)
                self.assertIn("evidence.json", names)
                self.assertIn("glossary.csv", names)
                self.assertIn("PROMPT.md", names)
                self.assertTrue(any(n.startswith("clips/cue_") and n.endswith(".wav") for n in names))
                for forbidden in ("subtitles.zh.ass", "subtitles.ja.ass", "subtitles.srt", "speaker_scores.npz"):
                    self.assertNotIn(forbidden, names)
                ev = json.loads(zf.read("evidence.json").decode("utf-8"))
                self.assertEqual(ev["meta"]["audio_mode"], "clips")
                self.assertEqual(ev["meta"]["counts"]["total"], 2)
                self.assertIn("1", ev["borderline_scores"])
                self.assertNotIn("2", ev["borderline_scores"])
                self.assertTrue(any(e["kana"] == "かすみ" for e in ev["entity_consistency"]))

            raw_lite = build_review_bundle_zip(run_dir, audio_mode="none")
            with zipfile.ZipFile(io.BytesIO(raw_lite), "r") as zf:
                names_lite = set(zf.namelist())
                self.assertFalse(any(n.startswith("clips/") for n in names_lite))
                ev_lite = json.loads(zf.read("evidence.json").decode("utf-8"))
                self.assertEqual(ev_lite["meta"]["audio_mode"], "none")
                self.assertEqual(ev_lite["alignment_anomalies"], [])

            (work / "aligned_segments.json").write_text(
                json.dumps(
                    {
                        "segments": [
                            {
                                "segment_id": "segment_000001",
                                "global_start_time": 0.4,
                                "global_end_time": 2.3,
                                "alignment_state": "completed_exact",
                                "alignment_unknown_count": 0,
                                "tokens": [
                                    {"text": "ラジオネーム", "start_time": 0.52, "end_time": 1.15},
                                    {"text": "かすみさん", "start_time": 1.15, "end_time": 2.18},
                                ],
                            },
                            {
                                "segment_id": "segment_000002",
                                "global_start_time": 2.3,
                                "global_end_time": 4.2,
                                "alignment_state": "fallback_approximate",
                                "alignment_unknown_count": 2,
                                "alignment_coverage": 0.72,
                                "alignment_failure_reason": "low_ratio",
                                "tokens": [
                                    {"text": "かすみさんも", "start_time": 2.35, "end_time": 3.10},
                                    {"text": "頑張って", "start_time": 3.12, "end_time": 4.15},
                                ],
                            },
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            raw_aligned = build_review_bundle_zip(run_dir, audio_mode="none")
            with zipfile.ZipFile(io.BytesIO(raw_aligned), "r") as zf:
                ev_al = json.loads(zf.read("evidence.json").decode("utf-8"))
                self.assertTrue(ev_al["suspect_queue"])
                wt = ev_al["suspect_queue"][0].get("word_timings")
                self.assertTrue(wt)
                self.assertEqual(wt[0], ["ラジオネーム", 0.52, 1.15])
                self.assertEqual(len(ev_al["alignment_anomalies"]), 1)
                self.assertEqual(ev_al["alignment_anomalies"][0]["segment_id"], "segment_000002")
                self.assertEqual(ev_al["alignment_anomalies"][0]["unknown_count"], 2)


    def test_ass_canvas_guard_and_layer1_margin_separation(self):
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.stage_export.speaker_export import CueSpeaker, build_speaker_ass

        segs = [ASRDataSeg("こんにちは", 1000, 3000, "你好")]
        lbls = [CueSpeaker("理名", 0.3)]
        overlays = [(ASRDataSeg("そうだね", 1500, 2400, "是啊"), CueSpeaker("夕莉", 0.25))]
        legacy_ass_cfg = {
            "script_info": {"WrapStyle": "0", "PlayResX": "640", "PlayResY": "480", "ScaledBorderAndShadow": "yes"},
            "styles": {
                "理名": "Style: 1.理名,方正大黑_GBK,75,&H00FFFFFF,&H002300A8,&H002D0ECA,&H91190B53,-1,0,0,0,100,100,0,0,1,5,1.2,2,10,10,10,1",
                "夕莉": "Style: 2.夕莉,方正大黑_GBK,75,&H00FFFFFF,&H00994A21,&H00FFA500,&H00672F12,-1,0,0,0,100,100,0,0,1,5,1.2,2,10,10,10,1",
            },
        }
        bi_ass = build_speaker_ass(
            segs, lbls, members=["理名", "夕莉"], ass_config=legacy_ass_cfg, overlay_cues=overlays
        )
        self.assertIn("PlayResX: 1920", bi_ass)
        self.assertIn("PlayResY: 1080", bi_ass)
        self.assertNotIn("PlayResX: 640", bi_ass)
        self.assertIn("Dialogue: 1,0:00:01.50,0:00:02.40,2.夕莉,重叠,0,0,190,,是啊\\Nそうだね", bi_ass)

        ja_ass = build_speaker_ass(
            segs, lbls, members=["理名", "夕莉"], ass_config=legacy_ass_cfg, language_mode="ja", overlay_cues=overlays
        )
        self.assertIn("Dialogue: 1,0:00:01.50,0:00:02.40,2.夕莉,重叠,0,0,105,,そうだね", ja_ass)

    def test_normalize_default_display_extension_preserved(self):
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.stage_normalize.normalize import NormalizeParams, normalize_asr_data

        params = NormalizeParams()
        self.assertEqual((params.extend_ms, params.snap_gap_ms, params.min_blank_ms), (350, 200, 300))
        data = ASRData(
            [
                ASRDataSeg("テストです", 1000, 2200, "这是测试"),
                ASRDataSeg("次です", 3200, 4400, "下一句"),
            ]
        )
        out = normalize_asr_data(data)
        self.assertEqual(out.segments[0].start_time, 1000)
        self.assertEqual(out.segments[0].end_time, 2550)

    def test_review_bundle_v2_hotspots_anchors_and_cue_review(self):
        import io
        import json
        import tempfile
        import zipfile
        import numpy as np
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.stage_export.review_bundle import build_review_bundle_zip
        from modules.official.stage_export.speaker_export import CueSpeaker, build_speaker_ass

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            work = run_dir / "work"
            (work / "export").mkdir(parents=True)
            (work / "reports").mkdir(parents=True)

            segs = [
                ASRDataSeg("はい 今日は大阪公演の話をします", 1000, 4200, "好的 今天来聊聊大阪公演"),
                ASRDataSeg("ええと 次のコーナーに行きます", 12000, 15000, "那个 进入下一个环节"),
            ]
            lbls = [CueSpeaker("理名", 0.35), CueSpeaker("夕莉", 0.03)]
            overlays = [(ASRDataSeg("楽しみだね", 13000, 14200, "好期待啊"), CueSpeaker("理名", 0.28))]
            ass_txt = build_speaker_ass(segs, lbls, members=["理名", "夕莉"], overlay_cues=overlays)
            (work / "export/subtitles.ass").write_bytes(ass_txt.encode("utf-8"))

            scores = np.tile(np.array([[0.48, 0.52]], dtype=np.float16), (1600, 1))
            scores[100:420] = np.array([0.85, 0.25], dtype=np.float16)
            scores[1200:1350] = np.array([0.52, 0.48], dtype=np.float16)
            scores[1350:1500] = np.array([0.45, 0.55], dtype=np.float16)
            np.savez(
                work / "speaker_scores.npz",
                scores=scores,
                members=np.array(["理名", "夕莉"]),
                step=np.float32(0.01),
                meta=json.dumps({"info": {"detected": ["理名", "夕莉"], "local": {}}}),
            )
            (work / "reports/cue_speaker_review.json").write_text(
                json.dumps(
                    {
                        "schema": "cue-speaker-review/v1",
                        "status": "completed",
                        "checked": 4,
                        "applied": 1,
                        "candidates": [
                            {
                                "main_index": 2,
                                "start_ms": 12000,
                                "end_ms": 15000,
                                "current": "理名",
                                "alternative": "夕莉",
                                "original_margin": 0.02,
                                "margins": [0.08, 0.09, 0.10],
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            raw = build_review_bundle_zip(run_dir, audio_mode="none")
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                names_v2 = set(zf.namelist())
                ev = json.loads(zf.read("evidence.json").decode("utf-8"))
                prompt = zf.read("PROMPT.md").decode("utf-8")
                agents_md = zf.read("AGENTS.md").decode("utf-8")
                listen_py = zf.read("listen.py").decode("utf-8")
            self.assertEqual(names_v2, {"subtitles.ass", "evidence.json", "glossary.csv", "AGENTS.md", "PROMPT.md", "listen.py"})
            self.assertEqual(agents_md, prompt)
            self.assertIn("def listen(", listen_py)
            self.assertEqual(ev["schema"], "koeaxis-review-evidence/v2")
            self.assertIn("理名", ev["speaker_anchors"])
            self.assertTrue(len(ev["overlap_hotspots"]) >= 1)
            self.assertEqual(ev["cue_speaker_review"]["applied"], 1)
            self.assertEqual(ev["cue_speaker_review"]["changes"][0]["to"], "夕莉")
            self.assertIn("overlap_hotspots", prompt)
            self.assertIn("speaker_anchors", prompt)
            self.assertIn("完整编辑自主权", prompt)

    def test_ep61_generalized_engineering_guards(self):
        import numpy as np
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.stage_audio_review.candidates import build_manifest_suspect_report, has_asr_repetition_loop
        from modules.official.stage_export.operations import _demote_singleton_local_speakers
        from modules.official.stage_export.speaker_export import CueSpeaker, build_speaker_ass
        from modules.official.stage_normalize.normalize import normalize_asr_data

        # 1. Symmetric tiny filler merge + immediate-neighbor borrow (without multi-hop ripple drifting distant cues)
        data = ASRData(
            [
                ASRDataSeg("うん", 1000, 1500, "嗯"),
                ASRDataSeg("うん", 1500, 1720, "嗯"),
                ASRDataSeg("これで", 1720, 2220, "这样就"),
                ASRDataSeg("行きましょう", 2220, 2700, "开始吧"),
                ASRDataSeg("はい", 2700, 3200, "好"),
                ASRDataSeg("次です", 3600, 4800, "下一句"),
            ]
        )
        norm = normalize_asr_data(data)
        self.assertIn("うんうん", [s.text for s in norm.segments])
        # Distant normal cue `次です` keeps its exact start_time instead of being ripple-shifted.
        self.assertEqual(norm.segments[-1].start_time, 3600)

        # 2. Orphan singleton quote stripping in normalize (preserving cross-cue pairs) + doubled email dedupe in ASS export
        data2 = ASRData(
            [
                ASRDataSeg("togeradi@interfm.jp togeradi@interfm.jp", 1000, 3500, "togeradi@interfm.jp togeradi@interfm.jp"),
                ASRDataSeg("お風呂行こう」とか言って", 4000, 6000, "去洗澡吧」这样说着"),
                ASRDataSeg("「もしあなたが", 7000, 9000, "「如果你"),
                ASRDataSeg("試してみて」", 9100, 11000, "试试看吧」"),
            ]
        )
        norm2 = normalize_asr_data(data2)
        self.assertNotIn("」", norm2.segments[1].text)
        self.assertNotIn("」", norm2.segments[1].translated_text)
        # Cross-cue pair stays intact
        self.assertIn("「", norm2.segments[2].text)
        self.assertIn("」", norm2.segments[3].text)
        ass_email = build_speaker_ass(norm2.segments[:1], [CueSpeaker("理名", 0.3)], members=["理名"])
        self.assertIn(",0,0,0,,togeradi@interfm.jp\\Ntogeradi@interfm.jp", ass_email)
        self.assertNotIn("togeradi@interfm.jp togeradi@interfm.jp", ass_email)

        # 3. Singleton <2s local-only speaker hallucination is demoted back to detected hosts
        fake_track = SimpleNamespace(
            members=["理名", "夕莉", "朱李"],
            info={"detected": ["理名", "朱李"], "local": {"夕莉": [[793.6, 799.2]]}},
            span_scores=lambda _s, _e: np.array([0.52, 0.58, 0.45], dtype=np.float32),
        )
        segs_loc = [
            ASRDataSeg("理名です", 1000, 3000, "我是理名"),
            ASRDataSeg("爆発", 796080, 796930, "爆发"),
        ]
        lbls_loc = [CueSpeaker("理名", 0.3), CueSpeaker("夕莉", 0.12)]
        demoted = _demote_singleton_local_speakers(fake_track, segs_loc, lbls_loc)
        self.assertEqual(demoted[1].speaker, "理名")
        self.assertLess(demoted[1].margin, 0.05)

        # 4. Auto local {\fsNN} shrink ONLY on extra-wide lines (normal lines keep zero override tags)
        wide_segs = [
            ASRDataSeg("こんにちは", 1000, 2500, "你好"),
            ASRDataSeg(
                "そして今週末は広島で開催されるHIROSHIMA CONTI-NeW FeS 2026 トゲナシトゲアリは12月6日",
                3000,
                7000,
                "然后本周末在广岛举办的 HIROSHIMA CONTI-NeW FeS 2026 无刺有刺将于12月6日",
            ),
        ]
        ass_wide = build_speaker_ass(wide_segs, [CueSpeaker("理名", 0.3), CueSpeaker("理名", 0.3)], members=["理名"])
        self.assertIn(",0,0,0,,你好\\Nこんにちは", ass_wide)
        self.assertRegex(ass_wide, r"\{\\fs\d+\}然后本周末在广岛举办的")

        # 5. ASR mechanical syllable repetition loop flagged in Stage 1 suspect report
        self.assertTrue(has_asr_repetition_loop("あ テンテンテンテンテンテンテンテン"))
        self.assertFalse(has_asr_repetition_loop("そう そう そう"))
        rep = build_manifest_suspect_report(
            {
                "1": {
                    "original_subtitle": "あ テンテンテンテンテンテンテンテン",
                    "translated_subtitle": "啊",
                    "suspect_confidence": 0.99,
                    "asr_suspect": False,
                    "needs_audio_review": False,
                    "suspect_types": [],
                    "suspect_reason": "",
                }
            },
            confidence_threshold=0.80,
            filter_rule_only_entities=True,
        )
        self.assertEqual(rep[0]["suspect_ids"], ["1"])

    def test_jpop_utagassen_feedback_guards(self):
        import io
        import zipfile
        import numpy as np
        from modules.official.stage_audio_review.candidates import has_asr_repetition_loop
        from modules.official.stage_export.review_bundle import build_review_bundle_zip
        from modules.official.stage_speaker import voiceprint

        # 1. Open-set low-abs stranger voice must NOT trigger local_regions (e.g. non-present 朱李 at 0.25-0.35)
        ws = np.zeros((300, 3), dtype=np.float32)
        ws[:, 0] = 0.65  # 理名 present
        # Stranger segment (t=20..50s): 朱李 wins relative gap (+0.15) but absolute score is only 0.32 (< 0.40)
        ws[50:125, :] = [0.15, 0.17, 0.32]
        self.assertEqual(voiceprint.local_regions(ws, ["理名", "夕莉", "朱李"], ["理名"], hop=0.4), {})
        # Real local speaker (>=0.48) MUST still be detected
        ws[150:230, :] = [0.15, 0.17, 0.56]
        regs = voiceprint.local_regions(ws, ["理名", "夕莉", "朱李"], ["理名"], hop=0.4)
        self.assertIn("朱李", regs)

        # 2. Latin repetition loop caught by both Stage 1 and review_bundle
        self.assertTrue(has_asr_repetition_loop("大正解DarlingDarlingDarlingDarlingDarlingDarling"))
        self.assertFalse(has_asr_repetition_loop("Hold on, hold on"))

        # 3. review_bundle surfaces missing-translation cue, Latin loop, same-role-prefix surname conflict & lyric guidance
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (run / "work/export").mkdir(parents=True)
            ass = (
                "[Script Info]\r\nTitle: test\r\nScriptType: v4.00+\r\nPlayResX: 1920\r\nPlayResY: 1080\r\n\r\n"
                "[V4+ Styles]\r\n"
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\r\n"
                "Style: others,思源黑体 Heavy,72,&H00F2F4F8,&H000000FF,&H00181C24,&H64000000,0,0,0,0,100,100,0,0,1,3.2,1.0,2,20,20,18,1\r\n\r\n"
                "[Events]\r\n"
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\r\n"
                "Dialogue: 0,0:00:01.00,0:00:04.00,others,,0,0,0,,音乐记者柴田元子女士\\N音楽ジャーナリストの柴田元子さんと\r\n"
                "Dialogue: 0,0:00:05.00,0:00:08.00,others,,0,0,0,,って初めて思いました\r\n"
                "Dialogue: 0,0:00:10.00,0:00:13.00,others,,0,0,0,,达令\\NDarlingDarlingDarlingDarlingDarling\r\n"
                "Dialogue: 0,0:00:20.00,0:00:23.00,others,,0,0,0,,音乐记者柴那典先生\\N音楽ジャーナリストの柴那典さんでした\r\n"
            )
            (run / "work/export/subtitles.ass").write_bytes(b"\xef\xbb\xbf" + ass.encode("utf-8"))
            raw_zip = build_review_bundle_zip(run, audio_mode="none")
            with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
                ev = json.loads(zf.read("evidence.json").decode("utf-8"))
                agents_md = zf.read("AGENTS.md").decode("utf-8")
            q_by_id = {it["id"]: it["reasons"] for it in ev["suspect_queue"]}
            self.assertIn("missing_translation", q_by_id.get(2, []))
            self.assertIn("asr_repetition_loop", q_by_id.get(3, []))
            ec_forms = [set(item["ja_forms"]) for item in ev["entity_consistency"]]
            self.assertIn({"柴田元子", "柴那典"}, ec_forms)
            self.assertIn("官方歌词", agents_md)
            self.assertIn("Layer 1", agents_md)

    def test_codex_review_prompt_doc_matches_bundle_template(self):
        from modules.official.stage_export.review_bundle_templates import _REVIEW_PROMPT_MD

        doc_text = (ROOT / "docs/codex-review-prompt.md").read_text(encoding="utf-8").strip()
        self.assertEqual(doc_text, _REVIEW_PROMPT_MD.strip())
        self.assertIn("CHECK:听辨存疑", doc_text)
        self.assertIn("Effect", doc_text)

    def test_ass_effect_tags_only_mark_unresolved_cues_and_sanitize_reserved_effects(self):
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.common.models import WorkPaths
        from modules.official.stage_export.operations import _derive_unresolved_cue_effects
        from modules.official.stage_export.speaker_export import CueSpeaker, build_speaker_ass, sanitize_ass_effect

        self.assertEqual(sanitize_ass_effect("CHECK:听辨存疑,专名待核"), "CHECK:听辨存疑;专名待核")
        self.assertEqual(sanitize_ass_effect("Banner;20"), "CHECK:Banner;20")
        self.assertEqual(sanitize_ass_effect("Scroll up;10;20;30"), "CHECK:Scroll up;10;20;30")

        segs = [
            ASRDataSeg("こんにちは", 1000, 2500, "你好"),
            ASRDataSeg("テストです", 3000, 4500, "这是测试"),
            ASRDataSeg("香港リンネ", 5000, 6500, "香港Rinne"),
            ASRDataSeg("DarlingDarlingDarlingDarlingDarling", 7000, 8500, "达令"),
        ]
        with tempfile.TemporaryDirectory() as td:
            wp = WorkPaths.from_workdir(Path(td))
            pr_dir = wp.workdir / "experiments/mimo-proofread"
            pr_dir.mkdir(parents=True, exist_ok=True)
            # Cue 1: legacy translate needs_audio_review=True, already resolved in stage2 -> MUST stay empty!
            # Cue 2: stage2 explicitly returned needs_audio_review=True -> CHECK:听辨存疑
            # Cue 3: stage1 suspect skipped/unreviewed by stage2 with entity type -> CHECK:专名待核
            # Cue 4: repetition loop still present -> CHECK:听辨存疑
            manifest = {
                "1": {"start_time": 1000, "end_time": 2500, "original_subtitle": "こんにちは", "translated_subtitle": "你好", "needs_audio_review": True},
                "2": {"start_time": 3000, "end_time": 4500, "original_subtitle": "テストです", "translated_subtitle": "这是测试", "needs_audio_review": True},
                "3": {"start_time": 5000, "end_time": 6500, "original_subtitle": "香港リンネ", "translated_subtitle": "香港Rinne", "needs_audio_review": True, "suspect_types": ["entity"]},
                "4": {"start_time": 7000, "end_time": 8500, "original_subtitle": "DarlingDarlingDarlingDarlingDarling", "translated_subtitle": "达令"},
            }
            wp.mimo_proofread_manifest.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            (pr_dir / "mimo_stage1_text_suspect_report.json").write_text(
                json.dumps([{"suspect_ids": ["1", "2", "3"]}], ensure_ascii=False), encoding="utf-8"
            )
            (pr_dir / "mimo_stage2_nearby_audio_report.json").write_text(
                json.dumps([
                    {"status": "completed", "target_ids": ["1"], "suggestions": []},
                    {"status": "completed", "target_ids": ["2"], "suggestions": [{"id": "2", "needs_audio_review": True}]},
                ], ensure_ascii=False),
                encoding="utf-8",
            )
            effects = _derive_unresolved_cue_effects(wp, segs)
            self.assertEqual(effects, ["", "CHECK:听辨存疑", "CHECK:专名待核", "CHECK:听辨存疑"])

            ass_txt = build_speaker_ass(
                segs,
                [CueSpeaker("理名", 0.9)] * 4,
                members=["理名"],
                cue_effects=effects,
            )
            self.assertIn(",0,0,0,,你好\\Nこんにちは", ass_txt)
            self.assertIn(",0,0,0,CHECK:听辨存疑,这是测试\\Nテストです", ass_txt)
            self.assertIn(",0,0,0,CHECK:专名待核,香港Rinne\\N香港リンネ", ass_txt)
            self.assertNotIn("Comment:", ass_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
