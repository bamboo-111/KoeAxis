"""Program memory, guard, speaker-v2, and audio-review regression tests."""
from __future__ import annotations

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


class ProgramPromptTests(unittest.TestCase):
    def test_short_realign_limits_context_and_clamps_small_overlaps(self):
        from modules.official.stage_proofread_realign.realign import _realign_one

        manifest = {"1": {"start_time": 0, "end_time": 1000},
                    "2": {"start_time": 1000, "end_time": 1760, "original_subtitle": "別の日か。"},
                    "3": {"start_time": 1760, "end_time": 2300}}
        token = SimpleNamespace(text="別の日か", start_time=0.989, end_time=1.801)
        aligner = SimpleNamespace(run_segment=lambda *a, **kw: SimpleNamespace(status="completed", tokens=[token]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_wav(root / "audio.wav", 3)
            result = _realign_one(aligner, root / "audio.wav", root, "2", manifest["2"], language="Japanese",
                                  padding_ms=800, fallback="original-timing", mfa_fallback="off", mfa_padding_ms=700,
                                  mfa_min_content_score=0.7, work_paths=SimpleNamespace(), manifest=manifest)
            with wave.open(str(root / "2.wav")) as clip:
                self.assertEqual(clip.getnframes(), clip.getframerate())
        self.assertEqual(result["status"], "completed")
        self.assertEqual((result["after_start_time"], result["after_end_time"]), (1000, 1760))
        self.assertEqual(result["timing_guard"]["reason"], "timing-clamped-to-neighbors")

    def test_collapsed_name_reanchors_only_with_timed_honorific_and_profile(self):
        from modules.official.stage_align.aligner import repair_collapsed_name_timing

        tokens = [{"text": text, "start_time": start, "end_time": end} for text, start, end in (
            ("怒り", 1.0, 1.5), ("怒り", 1.5, 1.501), ("朱里", 1.51, 1.51), ("さん", 3.2, 3.5))]
        words = [{"text": text, "start_ms": start, "end_ms": end} for text, start, end in (
            ("怒", 1900, 2100), ("り", 2100, 2400), ("ゆ", 3000, 3150), ("り", 3150, 3250), ("さんは", 3250, 3550))]
        rows = [{"tokens": tokens}]
        self.assertEqual(repair_collapsed_name_timing(rows, words, GENERIC), 0)
        self.assertEqual(repair_collapsed_name_timing(rows, words[:-1], RADIO), 0)
        self.assertEqual(repair_collapsed_name_timing(rows, words[:2] + words[3:], RADIO), 0)
        self.assertEqual(repair_collapsed_name_timing(rows, words, RADIO), 2)
        self.assertEqual((tokens[1]["start_time"], tokens[1]["end_time"]), (1.9, 2.4))
        self.assertEqual(tokens[2], {"text": "朱里", "start_time": 3.0, "end_time": 3.2})
        self.assertEqual(repair_collapsed_name_timing(rows, words, RADIO), 0)

    def test_email_domain_repair_preserves_repeats_case_and_next_cue(self):
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.stage_split.split_runner import join_split_email_domains as join

        left = ASRDataSeg("Post+1@Radio.fm、Post+1@", 1000, 2600)
        domain = ASRDataSeg("Radio.fm。", 3400, 5000)
        sns = ASRDataSeg("SNSの話", 5200, 6100)
        result = join([left, domain, sns])
        self.assertEqual([s.text for s in result], ["Post+1@Radio.fm、Post+1@Radio.fm。", sns.text])
        self.assertEqual((result[0].start_time, result[0].end_time), (1000, 5000))
        for text in ("Radio", "Radio.fm。SNS", "@Radio.fm", "bad..fm"):
            self.assertEqual(len(join([left, ASRDataSeg(text, 3400, 5000)])), 2)
        self.assertEqual(len(join([ASRDataSeg("A,D,I@", 1000, 2600), domain])), 2)
        self.assertEqual(len(join([left, ASRDataSeg("Radio.fm", 4300, 5000)])), 2)

    def test_secondary_prefix_does_not_license_unrelated_edits(self):
        from modules.official.stage_audio_review.mimo_guards import is_grounded_no_ass_original_fix as check

        original = "ミニオンで真っ黄色の二人で「開けて」って言って、朱里と。"
        suggestion = "本気の" + original.replace("朱里", "朱李")
        alt = "本気のミニオンで真っ黄色の二人で開けてーって言って。"

        def verify(text=suggestion, secondary=alt, terms=frozenset({"朱李"}), confidence=0.95):
            return check(original, text, terms, confidence=confidence, secondary_asr_alt=secondary)

        # The portable suite has no Japanese dictionary; isolate local readings from whole-cue scoring.
        readings = {"朱里": "じゅり", "朱李": "しゅり"}
        with patch("modules.official.stage_audio_review.mimo_guards.to_kana_reading",
                   side_effect=lambda text: readings.get(text, text)):
            self.assertEqual(verify(), (True, "secondary-prefix-and-local-glossary-fix"))
            self.assertFalse(verify(terms=set())[0])
            self.assertFalse(verify(confidence=0.9)[0])
            self.assertFalse(verify(secondary="")[0])
            self.assertFalse(verify(text=suggestion.replace("本気", "本物"))[0])
            self.assertFalse(verify(text=suggestion.replace("朱李", "夕莉"))[0])
            readings.clear()
            self.assertFalse(verify()[0])

    def test_program_rules_are_task_local(self):
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.common.speaker_assign import _deterministic_handoff_cut_offsets as cuts
        from modules.official.stage_split.splitter import SubtitleSplitter

        with patch.dict(os.environ, {"OPT54_CONTENT_CONTEXT": RADIO.name}):
            for selected in ("", RADIO.name, ""):
                rules = task_program(SimpleNamespace(config_view={"entries": {"content_context": selected}}))
                self.assertEqual(rules.name, selected)
                self.assertEqual(cuts("りなと ユリです", ["理名", "夕莉"], rules), [4] if selected else [])
                self.assertEqual(cuts("せーの おつトゲ", ["甲", "乙"], rules), [4] if selected else [])
                self.assertEqual(cuts("甲と乙でした", ["甲", "乙"], rules), [2])
                splitter = SubtitleSplitter(1, "", "", "", program=rules)
                try:
                    for left, right in (("声", "ログ"), ("TOGERADI", "アットインターFM")):
                        parts = [ASRDataSeg(left, 0, 500), ASRDataSeg(right, 900, 1600)]
                        self.assertEqual(len(splitter._merge_split_compound_jingles(parts)), 1 if selected else 2)
                finally:
                    splitter.stop()

    def test_only_translator_supported_candidates_reach_audio_without_rewriting(self):
        from modules.official.stage_translate.translate_runner import mark_program_disagreements
        from modules.official.stage_audio_review.mimo_audio import filter_glossary
        from modules.official.stage_audio_review.mimo_candidates import build_manifest_suspect_report

        cues = {"1": {"original_subtitle": "朱里は？", "translated_subtitle": "朱李呢？"},
                "2": {"original_subtitle": "朱里さん", "translated_subtitle": "朱里小姐"}}
        mark_program_disagreements(cues, GENERIC)
        self.assertNotIn("needs_audio_review", cues["1"])
        mark_program_disagreements(cues, RADIO)
        self.assertEqual(cues["1"]["original_subtitle"], "朱里は？")
        self.assertEqual(cues["1"]["translated_subtitle"], "朱李呢？")
        self.assertIn("朱李", cues["1"]["suspect_reason"])
        self.assertNotIn("needs_audio_review", cues["2"])
        report = build_manifest_suspect_report(cues, confidence_threshold=0.75, filter_rule_only_entities=True)
        self.assertEqual(report[0]["suspect_ids"], ["1"])
        terms = [{"group": "names", "source": name, "target": ""} for name in ("甲", "朱李")]
        self.assertEqual(filter_glossary(terms, cues, 1)[0]["source"], "朱李")

    def test_memory_scope_and_prompt_only_rules(self):
        from modules.official.stage_normalize.program_memory import apply_to_cue, load_program_memory

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "memory.json"
            for name in ("program-memory-togeradi.json", "togeradi-v2.json"):
                shutil.copyfile(ROOT / "experiments/references/togeradi-memory" / name, path)
                self.assertFalse(load_program_memory(path, program=GENERIC).rules)
                active = load_program_memory(path, program=RADIO)
                self.assertTrue(active.rules)
                raw = "朱里と由里さん、輪廻の輝き"
                self.assertEqual(apply_to_cue(raw, "", active).source, raw)
            data = {"rules": [{"id": "typography", "field": "source", "pattern": "xx", "replace": "x"}]}
            _write_json(path, data)
            self.assertEqual(apply_to_cue("xx", "", load_program_memory(path, program=GENERIC)).source, "x")
            _write_json(path, {**data, "program_context": "other"})
            self.assertFalse(load_program_memory(path, program=RADIO).rules)

    def test_download_bundle_uses_task_snapshot_and_dynamic_speakers(self):
        import io
        import zipfile
        from modules.official.service_jobs.downloads import render_export_bytes
        from modules.official.stage_export.review_bundle import snapshot_glossary, _speaker_label

        self.assertEqual(_speaker_label({"style": "12.青山", "name": "说话人待确认"}), "青山(待确认)")
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            (work / "export").mkdir(parents=True)
            (work / "export/subtitles.ass").write_text(
                "Style: 12.青山,Arial\nStyle: Default,Arial\n"
                "Dialogue: 0,0:00:01.00,0:00:02.00,12.青山,说话人待确认,0,0,0,,早\\Nおはよう\n",
                encoding="utf-8", newline="\n")
            custom = Path(td) / "custom.csv"
            custom.write_bytes(b"group,source,target,note\ncustom,abc,def,\n")
            for program, option, expected in ((GENERIC, "", b"group,source,target,note\n"),
                                               (RADIO, "", RADIO.glossary.read_bytes()),
                                               (RADIO, "none", b"group,source,target,note\n"),
                                               (GENERIC, str(custom), custom.read_bytes())):
                _write_json(work / "project.json", {"content_context": program.name})
                snapshot_glossary(work, option, program)
                raw, _ = render_export_bytes(Path(td), "review_bundle", audio_mode="none")
                with zipfile.ZipFile(io.BytesIO(raw)) as bundle:
                    self.assertEqual(bundle.read("glossary.csv"), expected)
                    self.assertNotIn("トゲ", bundle.read("PROMPT.md").decode())
                    meta = json.loads(bundle.read("evidence.json"))["meta"]
                    self.assertEqual(meta["valid_speakers"], ["12.青山", "齐声"])

    def test_bilingual_sentence_split_keeps_closing_quote_with_question(self):
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.stage_normalize.normalize import normalize_asr_data

        source = ASRData([ASRDataSeg("青山は？みたいな。", 1000, 3100, "“青山呢？”之类的。")])
        cues = normalize_asr_data(source).segments
        self.assertEqual([c.translated_text for c in cues], ["“青山呢？”", "之类的"])
        self.assertEqual([c.text for c in cues], ["青山は？", "みたいな"])
        # A quote at the very end must not introduce a new half-second fragment.
        intact = ASRData([ASRDataSeg("とかね。で、何になりたいの？", 0, 2530, "之类的呢。然后“你想当什么？”")])
        self.assertEqual(len(normalize_asr_data(intact).segments), 1)

    def test_generic_cleanup_preserves_names_and_station_words(self):
        from modules.official.common.text_utils import clean_asr_correction_text, clean_subtitle_text

        for name in ("", "togeradi-v1"):
            with patch.dict(os.environ, {"OPT54_CONTENT_CONTEXT": name}):
                for text in ("由里さんは今日お休みです。", "ゲアリーさんです。", "朱里とシュリー",
                             "ビナ", "修理さん", "トゲラシ", "togeraji@interfm.jp", "InterFM、InterFM、"):
                    with self.subTest(preset=name, text=text):
                        self.assertEqual(clean_subtitle_text(text), text)
                        self.assertEqual(clean_asr_correction_text(text), text)
        self.assertEqual(clean_subtitle_text(" 2 0 2 6 年 1 2 月 "), "2026年12月")
        self.assertEqual(clean_subtitle_text("send a-b @ mail.example . j p now"), "send a-b@mail.example.jp now")
        self.assertEqual(clean_subtitle_text("hello @ guest"), "hello @ guest")

    def test_only_selected_program_reaches_text_review_and_batch_signature(self):
        from modules.official.resources_llm.program_context import resolve_content_context
        from modules.official.stage_translate.translator import SubtitleTranslator

        self.assertEqual(resolve_content_context(""), ("", ""))
        context, _ = resolve_content_context("togeradi-v1")
        for version in ("v1", "v2"):
            translator = SubtitleTranslator(1, 2, "offline", "", "", "简体中文", prompt_version=version,
                                            custom_prompt="自定义词表")
            plain = translator._system_prompt()
            signature = translator._batch_context_sig()
            translator.program_context = context
            selected = translator._system_prompt()
            for hint in ("由里", "夕莉", "ゲアリー", "朱李", "奏檄の叫", "凛音の耀", "togeradi@interfm.jp"):
                self.assertNotIn(hint, plain)
                self.assertIn(hint, selected)
            self.assertIn("不是替换表", selected)
            self.assertIn("needs_audio_review", selected)
            self.assertIn("自定义词表", selected)
            self.assertNotEqual(signature, translator._batch_context_sig())
            translator.program_context = ""
            self.assertEqual(translator._system_prompt(), plain)


class RinaFlashAndGuardRegressionTests(unittest.TestCase):
    def test_boundary_dedup_preserves_reduplicated_word_after_sentence_end(self):
        from modules.official.common.align_validation import _remove_exact_boundary_duplicate

        pieces = [
            {"text": "バイバイ", "start_ms": 48118, "end_ms": 48400},
            {"text": "バイバイ", "start_ms": 49398, "end_ms": 49718},
            {"text": "し", "start_ms": 49718, "end_ms": 49878},
            {"text": "て", "start_ms": 49878, "end_ms": 49958},
            {"text": "ます", "start_ms": 49958, "end_ms": 50118},
        ]
        deduped = _remove_exact_boundary_duplicate("バイバイ。バイバイ。", pieces)
        self.assertEqual("".join(p["text"] for p in deduped), "バイバイバイバイしてます")

        # Partial unpunctuated overlap still strips only the complete sentence-ending prefix if matched
        pieces_with_punc = [
            {"text": "バイバイ。", "start_ms": 48118, "end_ms": 48400},
            {"text": "バイバイ", "start_ms": 49398, "end_ms": 49718},
            {"text": "してます。", "start_ms": 49718, "end_ms": 50118},
        ]
        deduped2 = _remove_exact_boundary_duplicate("バイバイ。バイバイ。", pieces_with_punc)
        self.assertEqual("".join(p["text"] for p in deduped2), "バイバイしてます。")

    def test_translate_schema_and_sanitizer_block_suspect_types_explosion(self):
        from modules.official.provider_audio_llm.mimo_requests import _prompt_nearby_entries
        from modules.official.stage_translate.translator import (
            ALLOWED_LLM_SUSPECT_TYPES,
            MAX_LLM_SUSPECT_TYPES,
            SubtitleTranslator,
            _normalize_translation_payload,
        )

        tr = SubtitleTranslator(
            thread_num=1,
            batch_num=5,
            model="gemini-4-hydrogen-xhigh",
            base_url="https://example.invalid/v1beta",
            api_key="k",
            target_language="Simplified Chinese",
            prompt_version="v2",
        )
        schema = tr._build_chunk_response_schema({"1": "テスト"})
        st_schema = schema["properties"]["1"]["properties"]["suspect_types"]
        self.assertEqual(st_schema["maxItems"], MAX_LLM_SUSPECT_TYPES)
        self.assertEqual(st_schema["items"]["enum"], list(ALLOWED_LLM_SUSPECT_TYPES))

        junk = ["name"] + [f"junk_{i}" for i in range(1588)] + ["semantic_contradiction", "entity", "question", "time", "fragment"]
        text, meta = _normalize_translation_payload({
            "translation": "测试",
            "confidence": 0.7,
            "asr_suspect": True,
            "needs_audio_review": True,
            "suspect_types": junk,
            "reason": "x" * 400,
        })
        self.assertEqual(text, "测试")
        self.assertEqual(meta["suspect_types"], ["name", "semantic_contradiction", "entity", "question", "time"])
        self.assertLessEqual(len(meta["suspect_reason"]), 240)

        compact = _prompt_nearby_entries(
            {
                "2": {"start_time": 1000, "end_time": 2000, "original_subtitle": "A", "translated_subtitle": "甲", "suspect_types": junk, "suspect_reason": "ctx"},
                "3": {"start_time": 2000, "end_time": 3000, "original_subtitle": "B", "translated_subtitle": "乙", "suspect_types": junk, "suspect_reason": "y" * 300},
            },
            {"3": {"start_time": 2000, "end_time": 3000, "original_subtitle": "B", "translated_subtitle": "乙", "suspect_types": junk, "suspect_reason": "y" * 300}},
        )
        self.assertNotIn("suspect_types", compact["2"])
        self.assertEqual(len(compact["3"]["suspect_types"]), 5)
        self.assertLessEqual(len(compact["3"]["suspect_reason"]), 160)

    def test_no_ass_guards_accept_reduplication_and_local_phonetic_fixes_and_keep_blocks(self):
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_candidates import build_manifest_suspect_report

        allowed_cases = [
            ("バイしてます。でもこっちには誰もいないんです。", "バイバイしてます。でもこっちには誰もいないんです。"),
            ("楽しい。", "悲しい。"),
            ("行こうかな。", "撮ろうかな。"),
            ("カメラマンのしゅうりさん。", "カメラマンの朱李さん。"),
            ("いいじゃん、き、イメージから黄色だからね、", "いいじゃん、き、イメージカラー黄色だからね、"),
            ("でもトゲでユニオンやるか。結構喜びそう、しゅり。", "でもトゲでミニオンやるか。結構喜びそう、しゅり。"),
            ("じゃあ私ボボやるわ、一番ちっちゃい", "じゃあ私ボブやるわ、一番ちっちゃい"),
            ("トランムに乗ったね。", "トラムに乗ったね。"),
        ]
        for cur, sug in allowed_cases:
            res = evaluate_stage2_suggestion(
                subtitle_id="1",
                normalized={
                    "id": "1",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug,
                    "suggested_translation": "译文",
                    "confidence": 0.96,
                    "reason": "audio",
                },
                current_item={"original_subtitle": cur, "translated_subtitle": "原译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=set(),
            )
            self.assertIsNone(res.rejection, (cur, sug, res.rejection))
            self.assertEqual(res.updates.get("original_subtitle"), sug)

        for cur, sug in (
            ("ミニオンだから。結構", "ミニオンだから。"),
            ("でもそれならさ、ミニオンやりたくない。", "でもそれならさ、みんなでやりたくない？"),
            ("あの日じゃないか。あ、今回の旅、ずっと話して。", "あの日じゃないか。あ、今回の旅、通して。"),
        ):
            blocked = evaluate_stage2_suggestion(
                subtitle_id="2",
                normalized={
                    "id": "2",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug,
                    "suggested_translation": "译文",
                    "confidence": 0.96,
                    "reason": "hallucination",
                },
                current_item={"original_subtitle": cur, "translated_subtitle": "原译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=set(),
            )
            self.assertIsNotNone(blocked.rejection, (cur, sug))

        manifest = {
            "1": {
                "original_subtitle": "楽しい。",
                "translated_subtitle": "好开心。",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["semantic_contradiction"],
                "suspect_reason": "前句无人却说开心，疑为悲しい",
                "suspect_confidence": 0.72,
            }
        }
        report = build_manifest_suspect_report(manifest, confidence_threshold=0.75, filter_rule_only_entities=True)
        self.assertEqual(report[0]["suspect_ids"], ["1"])

    def test_ep55_itn_quotes_ascii_glossary_guards_and_split_overlap_clamp(self):
        import csv
        import re
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_guards import extract_glossary_term_signals
        from modules.official.stage_normalize.program_memory import apply_to_manifest, parse_program_memory

        mem = parse_program_memory(json.loads((ROOT / "experiments/references/togeradi-memory/togeradi-v2.json").read_text(encoding="utf-8")))
        manifest_mem = {
            "1": {"start_time": 0, "end_time": 2000, "original_subtitle": "ガールズバンドクライスペシャルライブ赤色の響祭を", "translated_subtitle": "《Girls Band Cry》特别演唱会“赤色响祭”"},
            "2": {"start_time": 2000, "end_time": 3000, "original_subtitle": "おつとげー！", "translated_subtitle": "辛苦了刺！"},
        }
        apply_to_manifest(manifest_mem, mem)
        self.assertEqual(manifest_mem["1"]["translated_subtitle"], "《Girls Band Cry》特别演唱会《赤色响祭》")
        self.assertEqual(manifest_mem["2"]["original_subtitle"], "おつトゲー！")

        with (ROOT / "experiments/references/glossary/翻译对照.csv").open("r", encoding="utf-8-sig") as f:
            entries = list(csv.DictReader(f))
        terms = extract_glossary_term_signals(entries)
        self.assertIn("radiko", terms)
        self.assertIn("ガルクラ", terms)
        self.assertIn("傘村トータ", terms)

        for cur, sug in (
            ("結構、なんかYouTubeとかでも、ECラジオとかでもいいし、", "結構、なんかYouTubeとかでもいいし、radikoとかでもいいし、"),
            ("笠村斗太さんで18歳の責任。", "傘村トータさんで18歳の責任。"),
            ("今、明る倉のポップアップストアにいます。", "今、ガルクラのポップアップストアにいます。"),
        ):
            res = evaluate_stage2_suggestion(
                subtitle_id="1",
                normalized={
                    "id": "1",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug,
                    "suggested_translation": "",
                    "confidence": 0.95,
                    "reason": "glossary term grounded",
                },
                current_item={"original_subtitle": cur, "translated_subtitle": "译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=terms,
            )
            self.assertIsNone(res.rejection, (cur, sug, res.rejection))
            self.assertEqual(res.updates.get("original_subtitle"), sug)

        # High-confidence (>=0.92) local audio fixes without hallucination or sentence-boundary drops are accepted
        for cur_fix, sug_fix in (
            ("長いよね。", "やばいよね。"),
            ("ねえ。日本に帰ってきて、見張りのスクイズを探そうと思って。", "ねえ。日本に帰ってきて、身代わりのスクイーズを探そうと思って。"),
            ("ありがとうございます。", "おめでとうございます。"),
        ):
            accepted_fix = evaluate_stage2_suggestion(
                subtitle_id="2",
                normalized={
                    "id": "2",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug_fix,
                    "suggested_translation": "",
                    "confidence": 0.95,
                    "reason": "audio verified",
                },
                current_item={"original_subtitle": cur_fix, "translated_subtitle": "译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=terms,
            )
            self.assertIsNone(accepted_fix.rejection, (cur_fix, sug_fix, accepted_fix.rejection))
            self.assertEqual(accepted_fix.updates.get("original_subtitle"), sug_fix)

        # Low-confidence, pure-kanji phonetic hallucinations, and cross-sentence drops stay blocked
        for cur_blk, sug_blk, conf_blk in (
            ("長いよね。", "やばいよね。", 0.85),
            ("共催を11月3日火曜日祝日に開催します。", "咆哮を11月3日火曜日祝日に開催します。", 0.95),
            ("みたいな。クドスチ", "工藤新一", 0.95),
            ("美味しいものもね、たくさん食べて。食べました。", "美味しいものもね、たくさん食べて。", 0.95),
        ):
            blocked = evaluate_stage2_suggestion(
                subtitle_id="2",
                normalized={
                    "id": "2",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "suggested_original": sug_blk,
                    "suggested_translation": "",
                    "confidence": conf_blk,
                    "reason": "blocked candidate",
                },
                current_item={"original_subtitle": cur_blk, "translated_subtitle": "译文"},
                apply_confidence_threshold=0.9,
                glossary_terms=terms,
            )
            self.assertIsNotNone(blocked.rejection, (cur_blk, sug_blk, conf_blk))

        # Verify split_runner clamps 1ms neighbor overlap
        from modules.official.stage_split import split_runner
        from modules.official.common.models import WorkPaths

        tmp_root = Path(tempfile.mkdtemp(prefix="ep55-split-clamp-", dir=str(ROOT / "runs/experiments")))
        self.addCleanup(shutil.rmtree, tmp_root, True)
        wp = WorkPaths.from_workdir(tmp_root)
        aligned_rows = [
            {
                "segment_id": "seg_1",
                "audio_path": str(tmp_root / "seg_1.wav"),
                "global_start_time": 0.0,
                "global_end_time": 2.0,
                "text": "はい。わかりました。",
                "language": "Japanese",
                "status": "completed",
                "tokens": [
                    {"text": "はい", "start_time": 0.0, "end_time": 0.25},
                    {"text": "。", "start_time": 0.25, "end_time": 0.30},
                    {"text": "わかりました", "start_time": 0.299, "end_time": 1.5},
                ],
            }
        ]
        wp.transcript_manifest.write_text(
            json.dumps([{"segment_id": "seg_1", "status": "completed", "text": "はい。わかりました。"}], ensure_ascii=False),
            encoding="utf-8",
        )
        wp.aligned_manifest.write_text(json.dumps(aligned_rows, ensure_ascii=False), encoding="utf-8")
        split_runner.run_split_stage(wp, llm_model=None, split_mode="rule", split_boundaries="off")
        sp_data = json.loads(wp.split_manifest.read_text(encoding="utf-8"))
        cues = [sp_data[k] for k in sorted(sp_data, key=int)]
        for a, b in zip(cues, cues[1:]):
            self.assertLessEqual(a["end_time"], b["start_time"])

    def test_ep55_unison_short_speaker_and_bunsetsu_split_protections(self):
        import numpy as np
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.common.speaker_assign import SpeakerAssigner, SpeakerTrack
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_export.speaker_export import (
            CueSpeaker,
            SpeakerAssigner as ExportSpeakerAssigner,
            build_speaker_ass,
            is_fixed_unison_cue,
        )
        from modules.official.stage_split.splitter import SubtitleSplitter
        from modules.official.stage_split.splitter_bunsetsu import bunsetsu_start_offsets, speaker_cut_offsets

        # 1. Fixed unison cues mark Default/unison with Name="齐声", while mid-show solo reads & ordinary speech stay normal
        segs_unison = [
            ASRDataSeg("InterFM", 6900, 8200, "InterFM"),
            ASRDataSeg("皆さんこんばんは", 15500, 16700, "大家晚上好"),
            ASRDataSeg("せーの", 1199000, 1200000, "预备"),
            ASRDataSeg("おつトゲー！", 1200200, 1201800, "辛苦了刺！"),
            ASRDataSeg("フレー フレー 優作さん", 1675000, 1678000, "加油 加油 优作"),
            ASRDataSeg("今夜はこの曲からスタートです", 300000, 302000, "今晚从这首歌开始"),
            ASRDataSeg("川崎から世界へ", 302300, 304000, "从川崎走向世界"),
            ASRDataSeg("今日はオフの日でした", 222000, 224000, "今天是休息日"),
            ASRDataSeg("皆さんこんばんはって書いてあります", 800000, 803000, "上面写着大家晚上好"),
        ]
        self.assertFalse(is_fixed_unison_cue(segs_unison, 0))
        self.assertFalse(is_fixed_unison_cue(segs_unison, 3))
        for idx in (0, 1, 3, 4):
            self.assertTrue(is_fixed_unison_cue(segs_unison, idx, RADIO), idx)
        for idx in (2, 6, 7, 8):
            self.assertFalse(is_fixed_unison_cue(segs_unison, idx, RADIO), idx)

        ass_out = build_speaker_ass(
            segs_unison,
            [CueSpeaker("理名", 0.5) for _ in segs_unison],
            members=["理名", "夕莉"],
            program=RADIO,
        )
        self.assertIn("Dialogue: 0,0:00:06.90,0:00:08.20,Default,齐声,0,0,0,,InterFM", ass_out)
        self.assertIn("Dialogue: 0,0:20:00.20,0:20:01.80,Default,齐声,0,0,0,,辛苦了刺！\\Nおつトゲー！", ass_out)
        self.assertIn("Dialogue: 0,0:03:42.00,0:03:44.00,1.理名,,0,0,0,,今天是休息日\\N今日はオフの日でした", ass_out)

        # Neighbor guard: in-place polite replacement (id=223) allowed even if prev ends with おめでとう, real prepend still blocked
        r223 = evaluate_stage2_suggestion(
            subtitle_id="223",
            normalized={
                "id": "223",
                "asr_suspect": True,
                "needs_audio_review": False,
                "suggested_original": "おめでとうございます。",
                "suggested_translation": "恭喜。",
                "confidence": 0.95,
                "reason": "audio",
            },
            current_item={"original_subtitle": "ありがとうございます。", "translated_subtitle": "谢谢。"},
            previous_item={"original_subtitle": "まずはおめでとう。", "translated_subtitle": "首先恭喜。"},
            apply_confidence_threshold=0.9,
            glossary_terms=set(),
        )
        self.assertIsNone(r223.rejection, r223.rejection)
        self.assertEqual(r223.updates.get("original_subtitle"), "おめでとうございます。")

        r_prepend_blk = evaluate_stage2_suggestion(
            subtitle_id="224",
            normalized={
                "id": "224",
                "asr_suspect": True,
                "needs_audio_review": False,
                "suggested_original": "世界へトゲラジ",
                "suggested_translation": "向世界刺刺广播",
                "confidence": 0.95,
                "reason": "merge leak",
            },
            current_item={"original_subtitle": "トゲラジ", "translated_subtitle": "刺刺广播"},
            previous_item={"original_subtitle": "川崎から世界へ", "translated_subtitle": "从川崎走向世界"},
            apply_confidence_threshold=0.9,
            glossary_terms=set(),
        )
        self.assertIsNotNone(r_prepend_blk.rejection)

        # 2. Short cue scoring: tight boundary + background differential rescue on non-same-speaker surroundings
        scores = np.zeros((450, 2), dtype=np.float32)  # 4.5s at 10ms step
        scores[:150, 0] = 0.36   # speaker 0 dominates 0..1.5s
        scores[:150, 1] = 0.24
        scores[150:, 0] = 0.24   # speaker 1 dominates after 1.5s
        scores[150:, 1] = 0.38
        # Short cue at 1.00s..1.40s: speaker 1 speaks in 1.05..1.35 (margin masked by 50ms edge pad -> base=理名, margin=0.012)
        scores[105:135, 0] = 0.24
        scores[105:135, 1] = 0.30
        track = SpeakerTrack(members=["理名", "夕莉"], scores=scores, step=0.01)
        tok_short = [
            ASRDataSeg("えーとですね", 100, 900),
            ASRDataSeg("うん", 1000, 1400),
            ASRDataSeg("はいそうですね", 2000, 3200),
        ]
        for cls in (SpeakerAssigner, ExportSpeakerAssigner):
            assigner = cls.from_track(track, tok_short, min_margin=0.05)
            lbls = assigner.label_cues(tok_short)
            self.assertEqual(lbls[0].speaker, "理名")
            self.assertEqual(lbls[1].speaker, "夕莉")
            self.assertEqual(lbls[2].speaker, "夕莉")

        # 3. SpeakerAssigner.split_cues must not slice inside words like 高校3年生 / 18歳 / 歩いていきましょう
        scores_cut = np.zeros((300, 2), dtype=np.float32)
        scores_cut[:60, 0] = 0.80  # first token scored strongly to speaker 0
        scores_cut[60:, 1] = 0.80  # remaining tokens scored strongly to speaker 1
        track_cut = SpeakerTrack(members=["理名", "夕莉"], scores=scores_cut, step=0.01)
        bad_split_tokens = [
            ASRDataSeg("高校", 0, 250),
            ASRDataSeg("3", 250, 400),
            ASRDataSeg("年", 400, 600),
            ASRDataSeg("生", 600, 900),
        ]
        assigner_cut = SpeakerAssigner.from_track(track_cut, bad_split_tokens, min_margin=0.05)
        res_cues, res_cuts = assigner_cut.split_cues(
            [ASRDataSeg("高校3年生", 0, 900)],
            lambda t, s, e: ASRDataSeg(t, s, e),
        )
        self.assertEqual(res_cuts, 0)
        self.assertEqual([c.text for c in res_cues], ["高校3年生"])

        # 4. Bunsetsu & tail merge protections: no split after opening bracket, no split inside 面白すぎて, no cross-silence merge
        if bunsetsu_start_offsets("リスナーの皆さんからいただいた「もし〇〇だったら」") is not None:
            starts_b = bunsetsu_start_offsets("リスナーの皆さんからいただいた「もし〇〇だったら」")
            self.assertNotIn(len("リスナーの皆さんからいただいた「"), starts_b)
            starts_omo = bunsetsu_start_offsets("面白すぎて")
            self.assertNotIn(2, starts_omo)
            self.assertNotIn(len("高校3年"), speaker_cut_offsets("高校3年生") or set())
            self.assertNotIn(len("18"), speaker_cut_offsets("18歳も聞いたでしょ？") or set())
            self.assertNotIn(len("歩い"), speaker_cut_offsets("歩いていきましょう") or set())

        splitter = SubtitleSplitter(1, "", "", "", bunsetsu_boundaries=True)
        try:
            merged = splitter._merge_tail_fragments([
                ASRDataSeg("聞こえる？これ。", 1000, 2000),
                ASRDataSeg("と", 5600, 5800),
            ])
            self.assertEqual(len(merged), 2)
        finally:
            splitter.stop()

        # 5. bridge_guards must extract protected short response even when preceded/followed by punctuation
        from modules.official.common.align_validation import _new_asr_data_seg, _normalize_content
        from modules.official.stage_split import bridge_guards

        src_punc = [
            ASRDataSeg("。え、", 340135, 341537),
            ASRDataSeg("えって", 341731, 341894),
            ASRDataSeg("羊", 342404, 344294),
        ]
        merged_punc = [ASRDataSeg("。え、えって羊", 340135, 344294)]
        extracted = bridge_guards.extract_protected_short_responses(
            src_punc,
            merged_punc,
            normalize_content=_normalize_content,
            new_asr_data_seg=_new_asr_data_seg,
        )
        self.assertEqual([s.text for s in extracted], ["。え、", "えって羊"])
        bridge_guards.validate_split_content_preserved(src_punc, extracted, normalize_content=_normalize_content)
        bridge_guards.validate_split_short_responses_preserved(src_punc, extracted, normalize_content=_normalize_content)

    def test_ep56_program_memory_guards_splitter_and_unison(self) -> None:
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_guards import (
            extract_glossary_term_signals,
            normalize_qa_item,
        )
        from modules.official.stage_export.speaker_export import is_fixed_unison_cue
        from modules.official.stage_normalize.program_memory import (
            apply_to_manifest,
            load_program_memory,
        )
        from modules.official.stage_split.splitter import SubtitleSplitter
        from modules.official.stage_split.splitter_bunsetsu import bunsetsu_start_offsets

        memory = load_program_memory(
            ROOT / "experiments" / "references" / "togeradi-memory" / "togeradi-v2.json"
        )
        manifest = {
            "27": {
                "original_subtitle": "ガールズバンドクライスペシャルライブ 赤色の響祭",
                "translated_subtitle": "是《Girls Band Cry》特别演唱会 赤色之共催",
            },
            "657": {
                "original_subtitle": "クライスペシャルライブ赤色の響祭を来週11月3日",
                "translated_subtitle": "Cry 特别演唱会「赤色之共催」将于下周11月3日",
            },
            "678": {
                "original_subtitle": "赤色の響祭の予習のためにもぜひチェックしてください",
                "translated_subtitle": "为了预习赤色共催也请务必关注一下",
            },
            "115": {
                "original_subtitle": "もうね、そのピュアアリーナMMが間近に迫っているという",
                "translated_subtitle": "那个啊，毕竟Pia Arena MM已经近在眼前了，",
            },
            "690": {
                "original_subtitle": "トゲラジ at インターフェム jp",
                "translated_subtitle": "togeradi@interfm.jp",
            },
            "188": {
                "original_subtitle": "皆様おつとけです。",
                "translated_subtitle": "大家辛苦了刺。",
            },
            "714": {
                "original_subtitle": "そしてもう来週にはガールズバンドクライスペシャルライブ赤色の",
                "translated_subtitle": "而且到了下周《Girls Band Cry》特别演唱会赤色的",
            },
            "715": {
                "original_subtitle": "教材が終わってます",
                "translated_subtitle": "教材就已经结束了",
            },
        }
        mem_report = apply_to_manifest(manifest, memory)
        self.assertEqual(manifest["27"]["translated_subtitle"], "是《Girls Band Cry》特别演唱会 《赤色响祭》")
        self.assertEqual(manifest["657"]["translated_subtitle"], "Cry 特别演唱会《赤色响祭》将于下周11月3日")
        self.assertEqual(manifest["678"]["translated_subtitle"], "为了预习《赤色响祭》也请务必关注一下")
        self.assertEqual(manifest["115"]["original_subtitle"], "もうね、そのぴあアリーナMMが間近に迫っているという")
        self.assertEqual(manifest["690"]["original_subtitle"], "togeradi@interfm.jp")
        self.assertEqual(manifest["188"]["original_subtitle"], "皆様おつトゲです。")
        self.assertEqual(manifest["715"]["original_subtitle"], "響祭が終わってます")
        self.assertEqual(mem_report["flagged_cue_count"], 0)

        glossary = extract_glossary_term_signals([{"source": "おつトゲです"}, {"source": "トベナイゾウ"}])
        positives = [
            (
                "484",
                {"original_subtitle": "アPadとかは。", "translated_subtitle": "iPad之类的呢。"},
                None,
                None,
                {"id": "484", "original": "アPadとかは。", "translation": "iPad之类的呢。", "suggested_original": "iPadとかは。", "asr_suspect": True, "confidence": 0.98},
                "iPadとかは。",
            ),
            (
                "115",
                {"original_subtitle": "もうね、そのピュアアリーナMMが間近に迫っているという", "translated_subtitle": "那个啊"},
                None,
                None,
                {"id": "115", "original": "もうね、そのピュアアリーナMMが間近に迫っているという", "translation": "那个啊", "suggested_original": "もうね、そのぴあアリーナMMが間近に迫っているという", "asr_suspect": True, "confidence": 0.98},
                "もうね、そのぴあアリーナMMが間近に迫っているという",
            ),
            (
                "214",
                {"original_subtitle": "まんじゅう1でした、まんじゅう1でした。", "translated_subtitle": "全票一致，全票一致。"},
                None,
                None,
                {"id": "214", "original": "まんじゅう1でした、まんじゅう1でした。", "translation": "全票一致，全票一致。", "suggested_original": "満場一致でした、満場一致でした。", "asr_suspect": True, "confidence": 0.95},
                "満場一致でした、満場一致でした。",
            ),
            (
                "188",
                {"original_subtitle": "皆様おつとけです。", "translated_subtitle": "大家辛苦了刺。"},
                {"original_subtitle": "ラジオネーム飛べないゾさん。"},
                {"original_subtitle": "おつトゲです。"},
                {"id": "188", "original": "皆様おつとけです。", "translation": "大家辛苦了刺。", "suggested_original": "皆様おつトゲです。", "asr_suspect": True, "confidence": 0.98},
                "皆様おつトゲです。",
            ),
            (
                "235",
                {"original_subtitle": "しり様は。", "translated_subtitle": "朱李大人呢？"},
                {"original_subtitle": "うん。"},
                {"original_subtitle": "しゅり様は"},
                {"id": "235", "original": "しり様は。", "translation": "朱李大人呢？", "suggested_original": "しゅり様は。", "asr_suspect": True, "confidence": 0.98},
                "しゅり様は。",
            ),
            (
                "348",
                {"original_subtitle": "けれどもトゲナエゾウさん、", "translated_subtitle": "不过Togenaezou，"},
                None,
                None,
                {"id": "348", "original": "けれどもトゲナエゾウさん、", "translation": "不过Togenaezou，", "suggested_original": "けれどもトベナイゾウさん、", "suggested_translation": "不过Tobenaizou，", "asr_suspect": True, "confidence": 0.90},
                "けれどもトベナイゾウさん、",
            ),
            (
                "486",
                {"original_subtitle": "タブレットっタレどッてどうなんですかね。", "translated_subtitle": "平板电脑怎么样呢。"},
                None,
                None,
                {"id": "486", "original": "タブレットっタレどッてどうなんですかね。", "translation": "平板电脑怎么样呢。", "suggested_original": "タブレットってどうなんですかね。", "asr_suspect": True, "confidence": 0.95},
                "タブレットってどうなんですかね。",
            ),
        ]
        for sid, cur_item, prev_item, next_item, raw_sug, expected_orig in positives:
            res = evaluate_stage2_suggestion(
                subtitle_id=sid,
                normalized=normalize_qa_item(raw_sug),
                current_item=cur_item,
                previous_item=prev_item,
                next_item=next_item,
                apply_confidence_threshold=0.75,
                glossary_terms=glossary,
            )
            self.assertIsNone(res.rejection, f"Unexpected rejection for {sid}: {res.rejection}")
            self.assertEqual(res.updates.get("original_subtitle"), expected_orig)

        negatives = [
            (
                "neg1",
                {"original_subtitle": "ミニオンで頑張ろう。", "translated_subtitle": "一起加油吧。"},
                None,
                None,
                {"id": "neg1", "original": "ミニオンで頑張ろう。", "translation": "一起加油吧。", "suggested_original": "みんなで頑張ろう。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "neg2",
                {"original_subtitle": "赤色の共催でした。", "translated_subtitle": "是赤色响祭。"},
                None,
                None,
                {"id": "neg2", "original": "赤色の共催でした。", "translation": "是赤色响祭。", "suggested_original": "赤色の咆哮でした。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "neg3",
                {"original_subtitle": "10月20日に開催します。", "translated_subtitle": "将于10月20日举办。"},
                None,
                None,
                {"id": "neg3", "original": "10月20日に開催します。", "translation": "将于10月20日举办。", "suggested_original": "10月27日に開催します。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "363",
                {"original_subtitle": "俺だ俺だ俺だ。キルキルキル。", "translated_subtitle": "是我，是我，是我。朱李朱李朱李。"},
                None,
                None,
                {"id": "363", "original": "俺だ俺だ俺だ。キルキルキル。", "translation": "是我，是我，是我。朱李朱李朱李。", "suggested_original": "朱李だ。", "suggested_translation": "是朱李。", "asr_suspect": True, "confidence": 0.90},
            ),
            (
                "neg5",
                {"original_subtitle": "川崎から世界へ。", "translated_subtitle": "从川崎走向世界。"},
                None,
                {"original_subtitle": "トゲラジ。"},
                {"id": "neg5", "original": "川崎から世界へ。", "translation": "从川崎走向世界。", "suggested_original": "川崎から世界へトゲラジ。", "asr_suspect": True, "confidence": 0.98},
            ),
        ]
        for sid, cur_item, prev_item, next_item, raw_sug in negatives:
            res = evaluate_stage2_suggestion(
                subtitle_id=sid,
                normalized=normalize_qa_item(raw_sug),
                current_item=cur_item,
                previous_item=prev_item,
                next_item=next_item,
                apply_confidence_threshold=0.75,
                glossary_terms=glossary,
            )
            self.assertIsNotNone(res.rejection, f"Expected rejection for {sid}")

        domain_text = "トゲラジ at インターフェム.jp，SNSでの感想はお願いします"
        domain_starts = bunsetsu_start_offsets(domain_text)
        if domain_starts is not None:
            self.assertNotIn(domain_text.index("jp"), domain_starts)

        splitter = SubtitleSplitter(1, "", "", "", bunsetsu_boundaries=True, program=RADIO)
        try:
            tokens = [
                ASRDataSeg("トゲラジ", 1000, 1400),
                ASRDataSeg(" ", 1400, 1400),
                ASRDataSeg("at", 1400, 1600),
                ASRDataSeg(" ", 1600, 1600),
                ASRDataSeg("インターフェム.", 1600, 2250),
                ASRDataSeg("jp，", 2250, 2550),
                ASRDataSeg("SNS", 2550, 2900),
                ASRDataSeg("で", 2900, 3000),
                ASRDataSeg("の", 3000, 3100),
                ASRDataSeg("感想", 3100, 3400),
                ASRDataSeg("は", 3400, 3500),
                ASRDataSeg("よろしく", 3500, 3900),
                ASRDataSeg("お", 3900, 4000),
                ASRDataSeg("願", 4000, 4150),
                ASRDataSeg("い", 4150, 4250),
                ASRDataSeg("し", 4250, 4350),
                ASRDataSeg("ます", 4350, 4600),
            ]
            split_res = splitter.split_subtitle(ASRData(tokens)).segments
            self.assertTrue(any("インターフェム.jp" in s.text for s in split_res), [s.text for s in split_res])

            jingle_merged = splitter._merge_split_compound_jingles([
                ASRDataSeg("声", 179620, 180120),
                ASRDataSeg("ログ。", 181960, 182460),
                ASRDataSeg("インター", 703280, 704090),
                ASRDataSeg("FM。", 705640, 706580),
                ASRDataSeg("声", 800000, 800500),
                ASRDataSeg("ログ。", 804000, 804500),
            ])
            self.assertEqual([s.text for s in jingle_merged], ["声ログ。", "インターFM。", "声", "ログ。"])
            from modules.official.stage_split.split_runner import postprocess_split_segments

            runner_jingle = postprocess_split_segments(
                splitter,
                [ASRDataSeg("声", 179620, 180120), ASRDataSeg("ログ。", 181960, 182460)],
            )
            self.assertEqual([s.text for s in runner_jingle], ["声ログ。"])
        finally:
            splitter.stop()

        self.assertTrue(is_fixed_unison_cue([ASRDataSeg("せーの おつトゲー！", 1553770, 1556730)], 0, RADIO))

    def test_ep57_program_memory_guards_and_splitter(self) -> None:
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_guards import (
            extract_glossary_term_signals,
            normalize_qa_item,
        )
        from modules.official.stage_normalize.program_memory import (
            apply_to_manifest,
            load_program_memory,
        )
        from modules.official.stage_split.splitter import SubtitleSplitter
        from modules.official.stage_split.splitter_bunsetsu import (
            bunsetsu_start_offsets,
            speaker_cut_offsets,
        )

        memory = load_program_memory(
            ROOT / "experiments" / "references" / "togeradi-memory" / "togeradi-v2.json"
        )
        manifest = {
            "102": {
                "original_subtitle": "トゲナシトゲアリライブイン",
                "translated_subtitle": "《无刺有刺 LIVE in",
            },
            "103": {
                "original_subtitle": "日本武道館 衝撃の叫びのブルーレイ＆DVDに封入されていますので",
                "translated_subtitle": "日本武道馆 奏檄的呐喊》的蓝光与DVD中",
            },
            "104": {
                "original_subtitle": "奏檄の叫びのライブ",
                "translated_subtitle": "奏檄的呐喊演唱会",
            },
            "615": {
                "original_subtitle": "togeradi@interfm.jp",
                "translated_subtitle": "togeradi@interfm.jp",
            },
            "616": {
                "original_subtitle": "TOGERADI",
                "translated_subtitle": "TOGERADI",
            },
            "699": {
                "original_subtitle": "先週今週で紹介できなかった恋ログを",
                "translated_subtitle": "上周和这周没能介绍的「声log」",
            },
            "213": {
                "original_subtitle": "本番トゲです",
                "translated_subtitle": "晚上好刺",
            },
            "609": {
                "original_subtitle": "せーの、オストゲ！",
                "translated_subtitle": "预备，辛苦了刺！",
            },
            "953": {
                "original_subtitle": "世界へは毎週火曜日の2時30分から放送中です",
                "translated_subtitle": "走向世界 每周二2点30分正在播出",
            },
        }
        apply_to_manifest(manifest, memory)
        self.assertEqual(manifest["616"]["original_subtitle"], "TOGERADI")
        self.assertEqual(manifest["103"]["original_subtitle"], "日本武道館 奏檄の叫びのブルーレイ＆DVDに封入されていますので")
        self.assertEqual(manifest["103"]["translated_subtitle"], "日本武道馆 奏檄之叫》的蓝光与DVD中")
        self.assertEqual(manifest["104"]["translated_subtitle"], "《奏檄之叫》演唱会")
        self.assertEqual(manifest["699"]["original_subtitle"], "先週今週で紹介できなかった声ログを")
        self.assertEqual(manifest["213"]["original_subtitle"], "こんばんトゲです")
        self.assertEqual(manifest["609"]["original_subtitle"], "せーの、おつトゲ！")
        self.assertEqual(manifest["953"]["original_subtitle"], "世界へは毎週火曜日の23時30分から放送中です")
        self.assertEqual(manifest["953"]["translated_subtitle"], "走向世界 每周二23点30分正在播出")

        for phrase in ("ということで、ありがとうございます。", "おめでとうございます。"):
            starts = bunsetsu_start_offsets(phrase)
            spk_cuts = speaker_cut_offsets(phrase)
            if starts is not None and spk_cuts is not None:
                cut_idx = phrase.index("ござい")
                self.assertNotIn(cut_idx, starts)
                self.assertNotIn(cut_idx, spk_cuts)

        splitter = SubtitleSplitter(1, "", "", "", bunsetsu_boundaries=True, program=RADIO)
        try:
            merged_email = splitter._merge_split_compound_jingles([
                ASRDataSeg("TOGERADI", 1234650, 1235510),
                ASRDataSeg("アットインターFMドットJP", 1236620, 1238520),
            ])
            self.assertEqual([s.text for s in merged_email], ["TOGERADIアットインターFMドットJP"])
        finally:
            splitter.stop()

        glossary = extract_glossary_term_signals([])
        positives = [
            (
                "696",
                {"original_subtitle": "削りましたね。", "translated_subtitle": "稍微削减了一下呢。"},
                {"id": "696", "original": "削りましたね。", "translation": "稍微削减了一下呢。", "suggested_original": "引きずりましたね。", "suggested_translation": "稍微拖延了一下呢。", "asr_suspect": True, "confidence": 0.95},
                "引きずりましたね。",
            ),
            (
                "798",
                {"original_subtitle": "いあシり見てかちゃんシり見てで見るので。", "translated_subtitle": "不，发在“朱李看”或者“小朱李看”我都会看的。"},
                {"id": "798", "original": "いあシり見てかちゃんシり見てで見るので。", "translation": "不，发在“朱李看”或者“小朱李看”我都会看的。", "suggested_original": "はい、しゅり見てかちゃんしゅり見てで見るので。", "suggested_translation": "嗯，发在“朱李看”或者“小朱李看”我都会看的。", "asr_suspect": True, "confidence": 0.95},
                "はい、しゅり見てかちゃんしゅり見てで見るので。",
            ),
            (
                "557",
                {"original_subtitle": "デュオリンゴ。デュオリンゴやろう、3年後ね。", "translated_subtitle": "多邻国。来用多邻国吧，3年后呢。"},
                {"id": "557", "original": "デュオリンゴ。デュオリンゴやろう、3年後ね。", "translation": "多邻国。来用多邻国吧，3年后呢。", "suggested_original": "デュオリンゴやろう、3年後ね。", "suggested_translation": "来用多邻国吧，3年后呢。", "asr_suspect": True, "confidence": 0.92},
                "デュオリンゴやろう、3年後ね。",
            ),
        ]
        for sid, cur_item, raw_sug, expected_orig in positives:
            res = evaluate_stage2_suggestion(
                subtitle_id=sid,
                normalized=normalize_qa_item(raw_sug),
                current_item=cur_item,
                apply_confidence_threshold=0.75,
                glossary_terms=glossary,
            )
            self.assertIsNone(res.rejection, f"Unexpected rejection for {sid}: {res.rejection}")
            self.assertEqual(res.updates.get("original_subtitle"), expected_orig)

        negatives = [
            (
                "neg1",
                {"original_subtitle": "ミニオンで頑張ろう。", "translated_subtitle": "一起加油吧。"},
                {"id": "neg1", "original": "ミニオンで頑張ろう。", "translation": "一起加油吧。", "suggested_original": "みんなで頑張ろう。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "neg2",
                {"original_subtitle": "赤色の共催でした。", "translated_subtitle": "是赤色响祭。"},
                {"id": "neg2", "original": "赤色の共催でした。", "translation": "是赤色响祭。", "suggested_original": "赤色の咆哮でした。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "neg3",
                {"original_subtitle": "10月20日に開催します。", "translated_subtitle": "将于10月20日举办。"},
                {"id": "neg3", "original": "10月20日に開催します。", "translation": "将于10月20日举办。", "suggested_original": "10月27日に開催します。", "asr_suspect": True, "confidence": 0.98},
            ),
            (
                "363",
                {"original_subtitle": "俺だ俺だ俺だ。キルキルキル。", "translated_subtitle": "是我，是我，是我。朱李朱李朱李。"},
                {"id": "363", "original": "俺だ俺だ俺だ。キルキルキル。", "translation": "是我，是我，是我。朱李朱李朱李。", "suggested_original": "朱李だ。", "suggested_translation": "是朱李。", "asr_suspect": True, "confidence": 0.90},
            ),
            (
                "neg_short_dup",
                {"original_subtitle": "美味しい、美味しい。", "translated_subtitle": "好吃，好吃。"},
                {"id": "neg_short_dup", "original": "美味しい、美味しい。", "translation": "好吃，好吃。", "suggested_original": "美味しい。", "asr_suspect": True, "confidence": 0.95},
            ),
        ]
        for sid, cur_item, raw_sug in negatives:
            res = evaluate_stage2_suggestion(
                subtitle_id=sid,
                normalized=normalize_qa_item(raw_sug),
                current_item=cur_item,
                apply_confidence_threshold=0.75,
                glossary_terms=glossary,
            )
            self.assertIsNotNone(res.rejection, f"Expected rejection for {sid}")

        # Ep17 edge-nudge regression: redistributed start_time must not swallow protected short response え、
        from modules.official.common.align_validation import _new_asr_data_seg, _normalize_content
        from modules.official.stage_split import bridge_guards

        src_nudge = [
            ASRDataSeg("すごい。", 591684, 591984),
            ASRDataSeg("え、", 592070, 592198),
            ASRDataSeg("いいのかい？", 592251, 592719),
        ]
        nudged_split = [
            ASRDataSeg("すごい。", 591684, 592184),
            ASRDataSeg("え、いいのかい？", 592184, 592719),
        ]
        extracted_nudge = bridge_guards.extract_protected_short_responses(
            src_nudge,
            nudged_split,
            normalize_content=_normalize_content,
            new_asr_data_seg=_new_asr_data_seg,
        )
        self.assertEqual([s.text for s in extracted_nudge], ["すごい。", "え、", "いいのかい？"])
        self.assertTrue(all(a.end_time <= b.start_time for a, b in zip(extracted_nudge, extracted_nudge[1:])))
        bridge_guards.validate_split_content_preserved(src_nudge, extracted_nudge, normalize_content=_normalize_content)
        bridge_guards.validate_split_short_responses_preserved(src_nudge, extracted_nudge, normalize_content=_normalize_content)

    def test_speaker_v2_multiprototype_and_ep17_deterministic_fixes(self) -> None:
        import numpy as np

        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.common.speaker_assign import (
            _voiceprint_digest as assign_digest,
            load_enrollment as load_assign_enrollment,
        )
        from modules.official.common.text_utils import clean_asr_correction_text
        from modules.official.service_jobs.jobconfig import validate_enrollment
        from modules.official.stage_export.speaker_export import (
            _voiceprint_digest as export_digest,
            is_fixed_unison_cue,
            load_enrollment as load_export_enrollment,
        )
        from modules.official.stage_normalize.program_memory import (
            apply_to_manifest,
            load_program_memory,
        )
        from modules.official.stage_speaker import voiceprint

        # 1. Backward compatibility & multi-prototype scoring in common + stage_export + stage_speaker.
        legacy_raw = json.loads(
            (ROOT / "experiments" / "references" / "speaker" / "enrollment-cpu-hop0.4.json").read_text(encoding="utf-8-sig")
        )
        for v2_name in ("enrollment-togeradi-v2.json", "enrollment-cpu-hop0.4-v2.json"):
            v2_path = ROOT / "experiments" / "references" / "speaker" / v2_name
            v2_raw = json.loads(v2_path.read_text(encoding="utf-8-sig"))
            info = validate_enrollment(v2_raw, legacy_raw)
            self.assertEqual(info["members"], ["夕莉", "朱李", "理名"])

        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            tmp_dir = Path(tmp)
            single_path = tmp_dir / "single.json"
            single_payload = {
                "model": "redimnet_m",
                "weights": "M-vb2+vox2+cnc-ft_mix.pt",
                "win": 0.75,
                "hop": 0.4,
                "members": {"理名": [1.0, 0.0], "夕莉": [0.0, 1.0]},
            }
            _write_json(single_path, single_payload)
            single_a = load_assign_enrollment(single_path)
            single_e = load_export_enrollment(single_path)
            self.assertIsNone(single_a.prototypes)
            self.assertIsNone(single_e.prototypes)
            self.assertEqual(assign_digest(single_payload), export_digest(single_payload))

            proto_path = tmp_dir / "proto.json"
            proto_payload = {
                **single_payload,
                "hop": 0.2,
                "prototypes": {
                    "理名": [[1.0, 0.0], [0.8, 0.6]],
                    "夕莉": [[0.0, 1.0], [-0.6, 0.8]],
                },
                "prototype_agg": "blend80",
            }
            _write_json(proto_path, proto_payload)
            proto_a = load_assign_enrollment(proto_path)
            proto_e = load_export_enrollment(proto_path)
            self.assertIsNotNone(proto_a.prototypes)
            self.assertEqual(proto_a.digest, proto_e.digest)
            self.assertNotEqual(proto_a.digest, single_a.digest)
            sub_a = proto_a.subset(["理名"])
            self.assertIsNotNone(sub_a.prototypes)
            self.assertEqual(sub_a.prototype_agg, "blend80")

            emb = np.array([[0.8, 0.6], [0.0, 1.0]], dtype=np.float32)
            scored = voiceprint.score_windows(emb, proto_a)
            # Window 0: centroid(理名)=0.8, max_proto(理名)=1.0 => 0.8*0.8 + 0.2*1.0 = 0.84
            self.assertAlmostEqual(float(scored[0, 0]), 0.84, places=5)
            self.assertGreater(float(scored[1, 1]), float(scored[1, 0]))

            # local_regions uses max(win, hop*4) so fine hop doesn't shrink tail
            ws = np.zeros((160, 2), dtype=np.float32)
            ws[:, 0] = 0.9
            ws[20:120, 0] = 0.0
            ws[20:120, 1] = 0.9
            regions = voiceprint.local_regions(ws, ["理名", "夕莉"], ["理名"], hop=0.2, win=0.75)
            self.assertIn("夕莉", regions)
            self.assertGreaterEqual(regions["夕莉"][0][1], 119 * 0.2 + 0.75 + voiceprint.LOCAL_PAD - 0.05)

        # ASR cleanup can compact spacing but cannot guess a show's entities or addresses.
        self.assertEqual(clean_asr_correction_text("トゲラシ togeradi @ interfm . j p"), "トゲラシ togeradi@interfm.jp")
        for raw in ("InterFMトゲなしトゲありのトゲラジ", "togeraji@interfm.jp", "togerati@interfm.jp",
                    "日本武道館『衝撃の叫び』と普通の衝撃の叫び", "interfm jp"):
            self.assertEqual(clean_asr_correction_text(raw), raw)

        memory = load_program_memory(ROOT / "experiments" / "references" / "togeradi-memory" / "togeradi-v2.json")
        manifest = {
            "1": {"original_subtitle": "とゆりでした。おつとげ。", "translated_subtitle": "和夕莉。辛苦了刺。"},
            "2": {"original_subtitle": "せーの、おつトゲー！", "translated_subtitle": "预备，辛苦了刺！"},
        }
        apply_to_manifest(manifest, memory)
        self.assertEqual(manifest["1"]["original_subtitle"], "とゆりでした。おつトゲ。")
        self.assertEqual(manifest["2"]["original_subtitle"], "せーの、おつトゲー！")

        for text in ("おつトゲ。", "おつとげ。", "おつとげー。"):
            self.assertTrue(is_fixed_unison_cue([ASRDataSeg(text, 668000, 669200)], 0, RADIO))

    def test_audio_review_options_2_and_3_funnel_batching_and_neighbor_fixes(self) -> None:
        from types import SimpleNamespace

        from modules.official.stage_audio_review.mimo_audio import build_nearby_audio_batches
        from modules.official.stage_audio_review.mimo_candidates import build_manifest_suspect_report
        from modules.official.stage_audio_review.mimo_proofread import MiMoConfig, process_stage2_nearby_audio_batch_task

        # Option 3: filter rule-only alignment_repaired/content_conservation, rescue LLM-reasoned semantic/substantive suspects,
        # and still drop short <=2-char pure fragment fillers.
        manifest = {
            "1": {
                "original_subtitle": "待ってるんだよー。",
                "translated_subtitle": "一直在等啊。",
                "asr_suspect": False,
                "needs_audio_review": True,
                "suspect_types": ["alignment_repaired"],
                "suspect_reason": "对齐局部塌缩已修补，可能有未说出的文本",
                "suspect_confidence": 0.90,
            },
            "2": {
                "original_subtitle": "そうですか。",
                "translated_subtitle": "这样啊。",
                "asr_suspect": False,
                "needs_audio_review": True,
                "suspect_types": ["content_conservation"],
                "suspect_reason": "translation may have dropped source content",
                "suspect_confidence": 0.75,
            },
            "3": {
                "original_subtitle": "バカだ！",
                "translated_subtitle": "笨蛋！",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["short_response", "semantic"],
                "suspect_reason": "接在妄想问题后语义突兀，可能是爆発だ的ASR误识",
                "suspect_confidence": 0.65,
            },
            "4": {
                "original_subtitle": "各帯によって",
                "translated_subtitle": "根据各带",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["semantic"],
                "suspect_reason": "各带疑为価格帯误识",
                "suspect_confidence": 0.70,
            },
            "5": {
                "original_subtitle": "え、",
                "translated_subtitle": "哎？",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["fragment"],
                "suspect_reason": "短促语气词",
                "suspect_confidence": 0.72,
            },
        }
        report = build_manifest_suspect_report(manifest, confidence_threshold=0.75, filter_rule_only_entities=True)
        self.assertEqual(report[0]["suspect_ids"], ["3", "4"])
        self.assertEqual(report[0]["filtered_low_signal_count"], 2)

        # Option 2a: cross-segment batching when sharing source_audio_path, capped by max_span_s.
        with tempfile.TemporaryDirectory(dir=os.environ.get("PI_SCRATCH_DIR")) as tmp:
            tmp_dir = Path(tmp)
            shared_wav = tmp_dir / "audio.wav"
            _write_wav(shared_wav, seconds=45.0)
            segs = [
                {"segment_id": "seg1", "global_start_time": 0.0, "global_end_time": 12.0, "audio_path": str(shared_wav), "source_audio_path": str(shared_wav)},
                {"segment_id": "seg2", "global_start_time": 12.0, "global_end_time": 26.0, "audio_path": str(shared_wav), "source_audio_path": str(shared_wav)},
                {"segment_id": "seg3", "global_start_time": 26.0, "global_end_time": 44.0, "audio_path": str(shared_wav), "source_audio_path": str(shared_wav)},
            ]
            tr = {
                "1": {"start_time": 1000, "end_time": 3000, "original_subtitle": "一", "translated_subtitle": "一"},
                "2": {"start_time": 13000, "end_time": 15000, "original_subtitle": "二", "translated_subtitle": "二"},
                "3": {"start_time": 39000, "end_time": 41000, "original_subtitle": "三", "translated_subtitle": "三"},
            }
            batches = build_nearby_audio_batches(
                subtitle_ids=["1", "2", "3"],
                segments=segs,
                translated=tr,
                context_subtitles=0,
                batch_size=5,
                max_gap_s=12.0,
                max_span_s=32.0,
            )
            self.assertEqual(batches, [["1", "2"], ["3"]])

            # Option 2b: high-confidence neighbor ASR fix accepted; low-conf and translation-only neighbor edits rejected.
            tr_stage2 = {
                "1": {"start_time": 1000, "end_time": 3000, "original_subtitle": "バカだ！", "translated_subtitle": "笨蛋！", "asr_suspect": True},
                "2": {"start_time": 3200, "end_time": 6000, "original_subtitle": "分けやすいか。", "translated_subtitle": "是不是好分啊。", "asr_suspect": False},
                "3": {"start_time": 6200, "end_time": 8500, "original_subtitle": "美味しいね。", "translated_subtitle": "真好吃呢。", "asr_suspect": False},
                "4": {"start_time": 8600, "end_time": 10500, "original_subtitle": "大丈夫です。", "translated_subtitle": "没问题。", "asr_suspect": False},
            }
            fake_response = json.dumps([
                {
                    "id": "1",
                    "error_type": "asr_suspect",
                    "original": "バカだ！",
                    "translation": "笨蛋！",
                    "suggested_original": "爆発だ！",
                    "suggested_translation": "爆炸吧！",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "reason": "audio says bakuhatsu da",
                    "confidence": 0.96,
                },
                {
                    "id": "2",
                    "error_type": "asr_suspect",
                    "original": "分けやすいか。",
                    "translation": "是不是好分啊。",
                    "suggested_original": "開けやすいか。",
                    "suggested_translation": "是不是好开啊。",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "reason": "audio says akeyasui ka",
                    "confidence": 0.97,
                },
                {
                    "id": "3",
                    "error_type": "translation_error",
                    "original": "美味しいね。",
                    "translation": "真好吃呢。",
                    "suggested_original": "",
                    "suggested_translation": "好好吃啊。",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "reason": "style only",
                    "confidence": 0.98,
                },
                {
                    "id": "4",
                    "error_type": "asr_suspect",
                    "original": "大丈夫です。",
                    "translation": "没问题。",
                    "suggested_original": "大丈夫だよ。",
                    "suggested_translation": "没问题啦。",
                    "asr_suspect": True,
                    "needs_audio_review": False,
                    "reason": "low conf",
                    "confidence": 0.88,
                },
            ], ensure_ascii=False)

            class _FakeClient:
                class _Completions:
                    @staticmethod
                    def create(**_kwargs):
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content=fake_response))],
                            usage=None,
                        )
                chat = SimpleNamespace(completions=_Completions())

            cfg = MiMoConfig("", "k", "gemini-4-hydrogen-xhigh", 30.0, 2048, 0.0, False, None, False)
            res = process_stage2_nearby_audio_batch_task(
                target_ids=["1"],
                client=_FakeClient(),
                config=cfg,
                segments=segs[:1],
                translated=tr_stage2,
                glossary=[],
                clips_dir=tmp_dir / "clips",
                context_subtitles=3,
                padding_s=0.5,
                max_glossary_entries=20,
                max_retries=1,
                base_delay=0.1,
                max_delay=0.2,
                keep_raw=False,
                apply_confidence_threshold=0.9,
                allow_neighbor_asr_fixes=True,
                neighbor_apply_threshold=0.95,
            )
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0].updates["1"]["original_subtitle"], "爆発だ！")
            self.assertEqual(res[0].updates["2"]["original_subtitle"], "開けやすいか。")
            self.assertNotIn("3", res[0].updates)
            self.assertNotIn("4", res[0].updates)
            self.assertEqual(res[0].report_item.get("neighbor_applied_ids"), ["2"])

    def test_copy_mfa_root_uses_hardlink_and_falls_back_on_os_error(self):
        from modules.official.provider_mfa.operations import copy_mfa_root

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_dict = tmp_dir / "src/japanese_mfa.dict"
            src_zip = tmp_dir / "src/japanese_mfa.zip"
            src_dict.parent.mkdir(parents=True, exist_ok=True)
            src_dict.write_text("a a\n", encoding="utf-8", newline="\n")
            src_zip.write_bytes(b"PK-dummy-acoustic-model")

            work_link = tmp_dir / "work_link"
            root_link = copy_mfa_root(work_link, src_dict, src_zip)
            dst_dict = root_link / "pretrained_models/dictionary/japanese_mfa.dict"
            dst_zip = root_link / "pretrained_models/acoustic/japanese_mfa.zip"
            self.assertTrue(os.path.samefile(src_dict, dst_dict))
            self.assertTrue(os.path.samefile(src_zip, dst_zip))

            work_fallback = tmp_dir / "work_fallback"
            with patch("modules.official.provider_mfa.operations.os.link", side_effect=PermissionError("legacy write forbidden: os.link")):
                root_fb = copy_mfa_root(work_fallback, src_dict, src_zip)
            fb_dict = root_fb / "pretrained_models/dictionary/japanese_mfa.dict"
            fb_zip = root_fb / "pretrained_models/acoustic/japanese_mfa.zip"
            self.assertFalse(os.path.samefile(src_dict, fb_dict))
            self.assertFalse(os.path.samefile(src_zip, fb_zip))
            self.assertEqual(fb_dict.read_text(encoding="utf-8"), "a a\n")
            self.assertEqual(fb_zip.read_bytes(), b"PK-dummy-acoustic-model")

    def test_prepare_aligner_text_splits_email_without_breaking_decimals(self):
        from modules.official.stage_align.aligner import _prepare_aligner_text

        self.assertEqual(
            _prepare_aligner_text("アドレスは、togeradi@interfm.jp。togeradi@interfm.jp。SNS"),
            "アドレスは、togeradi @ interfm . jp 。 togeradi @ interfm . jp 。 SNS",
        )
        self.assertEqual(_prepare_aligner_text("3.5秒とBlu-rayです。"), "3.5秒とBlu-rayです。")

    def test_detect_guest_corner_spans_and_local_recovery(self):
        from modules.official.stage_speaker import voiceprint

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            _write_json(
                work / "alignment/aligned_segments.json",
                [
                    {
                        "segment_id": "s1",
                        "global_start_time": 209.0,
                        "global_end_time": 213.0,
                        "text": "声ログ。こんにちは。",
                        "tokens": [
                            {"text": "声", "start_time": 209.2, "end_time": 209.4},
                            {"text": "ログ", "start_time": 210.7, "end_time": 211.1},
                            {"text": "こんにちは", "start_time": 211.2, "end_time": 212.5},
                        ],
                    },
                    {
                        "segment_id": "s2",
                        "global_start_time": 236.0,
                        "global_end_time": 242.0,
                        "text": "バイバーイ。声ログ。",
                        "tokens": [
                            {"text": "バイバーイ", "start_time": 237.0, "end_time": 238.5},
                            {"text": "声", "start_time": 240.8, "end_time": 241.0},
                            {"text": "ログ", "start_time": 241.0, "end_time": 241.3},
                        ],
                    },
                ],
            )
            spans = voiceprint.detect_guest_corner_spans(work)
            self.assertEqual(spans, [(211.1, 240.8)])

            # 1250 windows at hop=0.2 (0..250s). Member 2 ("朱李") only has a 6-window burst inside 211..241s,
            # plus 3 scattered false-positive windows in studio (50..180s) that must stay ignored.
            ws = np.zeros((1250, 3), dtype=np.float32)
            ws[:, 0] = 0.50
            ws[:, 1] = 0.25
            ws[60:200, 1] = 0.65
            # False-positive studio jitter (non-consecutive)
            for idx in (250, 400, 700):
                ws[idx] = [0.20, 0.20, 0.35]
            # Real consecutive burst inside 声ログ corner (t = 213.0..214.0 -> idx 1065..1070)
            for idx in range(1065, 1071):
                ws[idx] = [0.10, 0.10, 0.35]

            present, _ = voiceprint.detect_members(ws, ["理名", "夕莉", "朱李"])
            self.assertEqual(present, ["理名", "夕莉"])
            self.assertEqual(voiceprint.local_regions(ws, ["理名", "夕莉", "朱李"], present, 0.2, win=0.75), {})
            chosen, scores, info = voiceprint.member_scores(
                ws, ["理名", "夕莉", "朱李"], n_frames=25000, win=0.75, hop=0.2, guest_spans=spans
            )
            self.assertEqual(chosen, ["理名", "夕莉", "朱李"])
            self.assertIn("朱李", info["local"])
            self.assertLess(scores[5000, 2], -0.5)   # t=50s studio must remain blocked
            self.assertGreater(scores[21340, 2], 0.2)  # t=213.4s inside corner is preserved

    def test_consolidate_same_speaker_short_cues_guards_and_merges(self):
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.stage_split.semantic_boundary_merge import consolidate_same_speaker_short_cues

        def _seg(text, s, e, spk, margin=0.25):
            seg = ASRDataSeg(text, s, e, "")
            seg.speaker = spk
            seg.speaker_margin = margin
            return seg

        cues = [
            _seg("そう", 1000, 1500, "夕莉"),                   # short flash -> should merge NEXT with "ないんです"
            _seg("ないんです", 1500, 2600, "夕莉"),
            _seg("でもいいんじゃない？", 3000, 3560, "夕莉"),    # short flash -> should merge with "安全 安全で"
            _seg("安全 安全で", 3560, 4600, "夕莉"),
            _seg("はい", 5000, 5400, "夕莉"),                   # protected short response -> NEVER merge
            _seg("すごいですね", 5400, 6500, "夕莉"),
            _seg("なるほど", 7000, 7450, "理名", margin=0.25),   # different speaker vs next -> NEVER merge
            _seg("そうだね", 7450, 8600, "夕莉", margin=0.25),
            _seg("えっと", 9000, 9450, "理名", margin=0.04),     # low margin < 0.08 -> NEVER merge
            _seg("行こうか", 9450, 10800, "理名", margin=0.25),
            _seg("また", 11150, 11400, "理名", margin=0.25),     # gaps 350ms/400ms > 240ms -> NEVER merge
            _seg("明日ね", 11800, 12900, "理名", margin=0.25),
        ]
        merged, count = consolidate_same_speaker_short_cues(cues)
        self.assertEqual(count, 2)
        texts = [c.text for c in merged]
        self.assertEqual(
            texts,
            [
                "そう ないんです",
                "でもいいんじゃない？ 安全 安全で",
                "はい",
                "すごいですね",
                "なるほど",
                "そうだね",
                "えっと",
                "行こうか",
                "また",
                "明日ね",
            ],
        )
        self.assertEqual((merged[0].start_time, merged[0].end_time), (1000, 2600))
        self.assertEqual((merged[1].start_time, merged[1].end_time), (3000, 4600))

    def test_ep59_three_tier_fixes_unit_regressions(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.common.models import WorkPaths
        from modules.official.common.speaker_assign import SpeakerAssigner as CommonAssigner, SpeakerTrack as CommonTrack
        from modules.official.common.text_utils import clean_asr_correction_text
        from modules.official.stage_align.aligner import trim_leading_bgm_and_gap_drift
        from modules.official.stage_audio_review.mimo_application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.mimo_candidates import build_manifest_suspect_report
        from modules.official.stage_audio_review.mimo_proofread import MiMoConfig, process_stage2_nearby_audio_batch_task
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

        # Tier 1.3b normalize fallback also fixes split email + SNS cue gap.
        norm_email = normalize_asr_data(
            ASRData(
                [
                    ASRDataSeg("togeradi@interfm.jp", 181280, 183410, "togeradi@interfm.jp"),
                    ASRDataSeg("togeradi@interfm.jp", 183410, 185550, "togeradi@interfm.jp"),
                    ASRDataSeg("SNS", 185550, 186050, "SNS"),
                    ASRDataSeg("での感想は", 189180, 192920, "上的感想"),
                ]
            ),
            NormalizeParams(),
        )
        self.assertEqual(norm_email.segments[2].end_time, 189180)
        self.assertGreaterEqual(norm_email.segments[2].start_time, 188280)
        self.assertGreaterEqual(norm_email.segments[1].end_time, 188280)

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
                _sseg("車の", 2600, 3200),
                _sseg("中", 3900, 4400),
                _sseg("なんかそういう", 5000, 5800),
                _sseg("のをやってて", 7100, 8800),
            ]
        )
        self.assertEqual(m_hang, 3)
        self.assertEqual([x.text for x in c_hang], ["行きの 車の 中", "なんかそういう のをやってて"])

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

            with patch("modules.official.provider_audio_llm.mimo_requests.call_mimo_nearby_audio_with_retries", side_effect=_fake_call):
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

    def test_dual_mode_failover_pool_and_ai_studio_safety(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        from modules.official.provider_text_llm import gemini_native, llm_client
        from modules.official.provider_text_llm.exceptions import LLMAuthError, LLMRateLimitError
        from modules.official.provider_text_llm.telemetry import (
            GeminiSlotPool,
            is_accepted_gemini_model,
            read_gemini_slots,
            resolve_llm_workers,
        )

        self.assertTrue(is_accepted_gemini_model("gemini-4-hydrogen"))
        self.assertTrue(is_accepted_gemini_model("gemini-4-hydrogen-xhigh"))
        self.assertTrue(is_accepted_gemini_model("gemini-3.1-pro-preview"))
        self.assertFalse(is_accepted_gemini_model("gpt-4o"))

        ai_payload = gemini_native.build_payload(
            [{"role": "user", "content": "hi"}],
            temperature=0.0,
            require_json=False,
            disable_thinking=False,
            extra_body={"reasoning_effort": "medium"},
            max_tokens=16,
            base_url="https://generativelanguage.googleapis.com/v1beta",
        )
        self.assertIn("safetySettings", ai_payload)
        self.assertEqual(ai_payload["generationConfig"]["thinkingConfig"]["thinkingLevel"], "medium")
        relay_payload = gemini_native.build_payload(
            [{"role": "user", "content": "hi"}],
            temperature=0.0,
            require_json=False,
            disable_thinking=False,
            extra_body={"reasoning_effort": "medium"},
            max_tokens=16,
            base_url="https://113.20.8.48/v1beta",
        )
        self.assertNotIn("safetySettings", relay_payload)

        fake_env = {
            "GEMINI_API_KEY": "ai-k1",
            "GEMINI_BASE_URL": "https://generativelanguage.googleapis.com/v1beta",
            "GEMINI_MODEL": "gemini-4-hydrogen",
            "GEMINI_CONCURRENCY": "2",
            "GEMINI_API_KEY_1": "ai-k2",
            "GEMINI_CONCURRENCY_1": "2",
            "GEMINI_API_KEY_2": "relay-k1",
            "GEMINI_BASE_URL_2": "https://113.20.8.48/v1beta",
            "GEMINI_MODEL_2": "gemini-4-hydrogen-xhigh",
            "GEMINI_CONCURRENCY_2": "4",
        }
        fake_api = SimpleNamespace(
            declaration={"environment": list(fake_env.keys())},
            environment=lambda k, d="": fake_env.get(k, d),
            config_view={"entries": {}},
        )
        slots, before = read_gemini_slots(fake_api)
        self.assertEqual(before, "gemini-4-hydrogen")
        self.assertEqual(len(slots), 3)
        self.assertEqual(slots[1]["base"], "https://generativelanguage.googleapis.com/v1beta")
        self.assertEqual(slots[1]["model"], "gemini-4-hydrogen")
        self.assertEqual(slots[2]["model"], "gemini-4-hydrogen-xhigh")
        # Tier 0 concurrency is 2 + 2 = 4 (does not add relay concurrency=4)
        self.assertEqual(resolve_llm_workers(fake_api, slots), 4)

        now = [100.0]
        pool = GeminiSlotPool(
            [
                {
                    "name": "gemini",
                    "base": "https://generativelanguage.googleapis.com/v1beta",
                    "key": "ai-secret-1",
                    "model": "gemini-4-hydrogen",
                    "concurrency": 2,
                },
                {
                    "name": "gemini_1",
                    "base": "https://113.20.8.48/v1beta",
                    "key": "relay-secret-1",
                    "model": "gemini-4-hydrogen-xhigh",
                    "concurrency": 4,
                },
            ],
            time_fn=lambda: now[0],
        )

        called: list[tuple[str, str]] = []

        def fake_gen(*, base_url, api_key, model, payload, timeout, transport=None):
            called.append((base_url, model))
            if "googleapis.com" in base_url:
                raise LLMRateLimitError(detail="429 quota")
            msg = SimpleNamespace(content='{"ok": true}', role="assistant")
            ch = SimpleNamespace(index=0, finish_reason="stop", message=msg)
            usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2)
            return SimpleNamespace(id="1", model=model, choices=[ch], usage=usage)

        with mock.patch.object(llm_client, "gemini_generate_content", side_effect=fake_gen):
            resp = llm_client.call_llm(
                [{"role": "user", "content": "hi"}],
                model="gemini-4-hydrogen",
                temperature=0.0,
                base_url="https://generativelanguage.googleapis.com/v1beta",
                api_key="ai-secret-1",
                slot_pool=pool,
            )
            self.assertEqual(resp.model, "gemini-4-hydrogen-xhigh")
            # Primary is now in 60s cooldown, so next call goes directly to relay without hitting AI Studio
            resp2 = llm_client.call_llm(
                [{"role": "user", "content": "hi2"}],
                model="gemini-4-hydrogen",
                temperature=0.0,
                base_url="https://generativelanguage.googleapis.com/v1beta",
                api_key="ai-secret-1",
                slot_pool=pool,
            )
            self.assertEqual(resp2.model, "gemini-4-hydrogen-xhigh")
        self.assertEqual(
            called,
            [
                ("https://generativelanguage.googleapis.com/v1beta", "gemini-4-hydrogen"),
                ("https://113.20.8.48/v1beta", "gemini-4-hydrogen-xhigh"),
                ("https://113.20.8.48/v1beta", "gemini-4-hydrogen-xhigh"),
            ],
        )
        self.assertEqual(pool.summary()["fallback_count"], 1)

        # After cooldown expires, AI Studio is retried first
        now[0] += 65.0
        pool2_calls: list[str] = []

        def fake_ok(*, base_url, api_key, model, payload, timeout, transport=None):
            pool2_calls.append(model)
            msg = SimpleNamespace(content='{"ok": true}', role="assistant")
            ch = SimpleNamespace(index=0, finish_reason="stop", message=msg)
            usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2)
            return SimpleNamespace(id="2", model=model, choices=[ch], usage=usage)

        with mock.patch.object(llm_client, "gemini_generate_content", side_effect=fake_ok):
            resp3 = llm_client.call_llm(
                [{"role": "user", "content": "hi3"}],
                model="gemini-4-hydrogen",
                temperature=0.0,
                base_url="https://generativelanguage.googleapis.com/v1beta",
                api_key="ai-secret-1",
                slot_pool=pool,
            )
            self.assertEqual(resp3.model, "gemini-4-hydrogen")
        self.assertEqual(pool2_calls, ["gemini-4-hydrogen"])

        # content_filter empty primary also fails over to backup
        cf_calls: list[str] = []
        pool_cf = GeminiSlotPool(
            [
                {"name": "g0", "base": "https://generativelanguage.googleapis.com/v1beta", "key": "k0", "model": "gemini-4-hydrogen", "concurrency": 2},
                {"name": "g1", "base": "https://113.20.8.48/v1beta", "key": "k1", "model": "gemini-4-hydrogen-xhigh", "concurrency": 4},
            ]
        )

        def run_cf(slot):
            cf_calls.append(slot["model"])
            if "googleapis.com" in slot["base"]:
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason="content_filter", message=SimpleNamespace(content=None))])
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok"))])

        self.assertEqual(pool_cf.execute(run_cf).choices[0].message.content, "ok")
        self.assertEqual(cf_calls, ["gemini-4-hydrogen", "gemini-4-hydrogen-xhigh"])

        # Auth error cools down for 600s
        self.assertGreaterEqual(pool_cf.record_failure(0, LLMAuthError(detail="HTTP 403")), 600.0)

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
        from types import SimpleNamespace
        import numpy as np
        from modules.official.common.asr_data import ASRData, ASRDataSeg
        from modules.official.stage_audio_review.mimo_candidates import build_manifest_suspect_report, has_asr_repetition_loop
        from modules.official.stage_export.operations import _demote_singleton_local_speakers
        from modules.official.stage_export.speaker_export import CueSpeaker, build_speaker_ass
        from modules.official.stage_normalize.normalize import normalize_asr_data

        # 1. Symmetric tiny filler merge + multi-hop ripple shift -> zero <500ms cues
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
        self.assertTrue(all((s.end_time - s.start_time) >= 500 for s in norm.segments))
        self.assertIn("うんうん", [s.text for s in norm.segments])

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
        from modules.official.stage_audio_review.mimo_candidates import has_asr_repetition_loop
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

    def test_batch1_server_perf_optimizations(self):
        import wave
        import numpy as np
        from modules.official.service_jobs import llm_routes_store
        from modules.official.stage_audio_review import mimo_audio
        from modules.official.stage_proofread_realign.realign import _clear_punctuation_only_realign_flags
        from modules.official.stage_speaker import voiceprint

        # 1. Default AI Studio / relay concurrency raised to 6
        self.assertEqual(llm_routes_store.DEFAULT_AISTUDIO_CONCURRENCY, 6)
        self.assertEqual(llm_routes_store.DEFAULT_RELAY_CONCURRENCY, 6)

        # 2. Same-reading homophone edits skip forced realignment while true phonetic edits stay pending
        manifest = {
            "1": {
                "original_subtitle": "理名さん、夕莉さん",
                "needs_realign": True,
                "proofread_history": [{"changes": {"original_subtitle": {"before": "理名さん、由里さん", "after": "理名さん、夕莉さん"}}}],
            },
            "2": {
                "original_subtitle": "柴那典さん",
                "needs_realign": True,
                "proofread_history": [{"changes": {"original_subtitle": {"before": "柴田元子さん", "after": "柴那典さん"}}}],
            },
        }
        _clear_punctuation_only_realign_flags(manifest)
        self.assertFalse(manifest["1"]["needs_realign"])
        self.assertEqual(manifest["1"]["realign_method"], "same-reading")
        self.assertTrue(manifest["2"]["needs_realign"])

        # 3. Nearby & time-range audio clips write compact MP3 (when ffmpeg exists) and fall back to WAV when forced
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "audio.wav"
            with wave.open(str(wav_p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes((np.sin(np.linspace(0, 200, 32000)) * 8000).astype("<i2").tobytes())
            clips = Path(td) / "clips"
            clip_p, meta = mimo_audio.write_time_range_audio_clip(
                clip_name="t1", audio_path=wav_p, clips_dir=clips, start_ms=0, end_ms=1500
            )
            self.assertTrue(clip_p.is_file())
            self.assertGreater(meta["duration_s"], 1.0)
            if shutil.which("ffmpeg"):
                self.assertEqual(clip_p.suffix, ".mp3")
                self.assertLess(clip_p.stat().st_size, 20000)

        # 4. Silence windows in window_embeddings emit exact zero vectors without calling model on silent frames
        calls = []

        class _FakeModel:
            def __call__(self, batch):
                import torch
                calls.append(len(batch))
                return torch.ones((len(batch), 4), dtype=torch.float32)

        # 2.0s audio: first 1.0s digital silence, next 1.0s non-silent tone (win=0.75, hop=0.4 -> 4 windows)
        sr = voiceprint.SAMPLE_RATE
        sig = np.concatenate([np.zeros(sr, dtype=np.float32), np.full(sr, 0.1, dtype=np.float32)])
        emb = voiceprint.window_embeddings(sig, _FakeModel(), win=0.75, hop=0.4, device="cpu", silence_rms=1e-3)
        self.assertEqual(emb.shape[0], 4)
        self.assertTrue(np.allclose(emb[0], 0.0))  # 0.00..0.75s is pure silence -> skipped
        self.assertGreater(float(np.linalg.norm(emb[-1])), 0.99)
        self.assertLess(sum(calls), 4)

    def test_batch2_align_and_realign_zero_quant_optimizations(self):
        import numpy as np
        import torch
        from modules.official.common.models import TranscriptSegment
        from modules.official.stage_align.aligner import QwenForcedAligner
        from modules.official.stage_align.cpu_loader import _validate_stream_buffer
        from modules.official.stage_proofread_realign.realign import _prefetch_batched_short_realign

        # 1. Cross-platform libm 1-ULP buffer validation passes exact & 1-ULP shifted sinusoidal buffers, rejects corrupted ones
        length, channels = 1500, 1024
        half = channels // 2
        log_inc = np.log(10000.0) / (half - 1)
        inv_ts = np.exp(-log_inc * np.arange(half, dtype=np.float64))
        scaled = np.arange(length, dtype=np.float64)[:, None] * inv_ts[None, :]
        ref_pos = torch.from_numpy(np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1).astype(np.float32))
        pos_name = "thinker.audio_tower.positional_embedding.positional_embedding"
        self.assertTrue(_validate_stream_buffer(pos_name, ref_pos, torch))
        self.assertTrue(_validate_stream_buffer(pos_name, ref_pos + 5e-7, torch))
        self.assertFalse(_validate_stream_buffer(pos_name, ref_pos + 1e-3, torch))
        self.assertFalse(_validate_stream_buffer(pos_name, ref_pos.to(torch.bfloat16), torch))
        bad_nan = ref_pos.clone()
        bad_nan[0, 0] = float("nan")
        self.assertFalse(_validate_stream_buffer(pos_name, bad_nan, torch))

        inv_name = "thinker.model.rotary_emb.inv_freq"
        ref_inv = torch.from_numpy((1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0))).astype(np.float32))
        self.assertTrue(_validate_stream_buffer(inv_name, ref_inv, torch))
        self.assertFalse(_validate_stream_buffer(inv_name, ref_inv * 2.0, torch))

        # 2. Isolated proxy (align_dp / align_dp_batch) runs DP decoder instead of falling back to argmax align()
        dp_calls = []
        batch_calls = []
        argmax_calls = []

        class _FakeIsolatedProxy:
            def align_dp(self, **kwargs):
                dp_calls.append(kwargs)
                return {"tokens": [{"text": kwargs["text"], "start_time": 0.1, "end_time": 0.9}]}

            def align_dp_batch(self, *, items, zero_dur_penalty=None, subbin_mode="zero", padding_side="left"):
                batch_calls.append((len(items), padding_side, [x["segment_id"] for x in items]))
                out = []
                for it in items:
                    if it["segment_id"] == "fallback_item":
                        out.append(None)
                    else:
                        out.append({"tokens": [{"text": it["text"], "start_time": 0.1, "end_time": 0.9}]})
                return out

            def align(self, **kwargs):
                argmax_calls.append(kwargs)
                return [{"text": kwargs["text"], "start_time": 0.1, "end_time": 0.9}]

        aligner = QwenForcedAligner("dummy", device="cpu")
        aligner._model = _FakeIsolatedProxy()
        seg1 = TranscriptSegment("s1", "a.wav", 10.0, 12.0, "テスト", "Japanese")
        res1 = aligner.run_segment(seg1, cleanup=False)
        self.assertEqual(res1.status, "completed")
        self.assertEqual(len(dp_calls), 1)
        self.assertEqual(len(argmax_calls), 0)

        # 3. run_segments_batch buckets by duration, preserves original order, and falls back single None item safely
        segs = [
            TranscriptSegment("long_short", "a.wav", 0.0, 4.0, "長め", "Japanese"),
            TranscriptSegment("tiny_a", "b.wav", 0.0, 2.0, "短い", "Japanese"),
            TranscriptSegment("fallback_item", "c.wav", 0.0, 2.2, "回退", "Japanese"),
            TranscriptSegment("tiny_b", "d.wav", 0.0, 2.1, "同じ", "Japanese"),
        ]
        batch_res = aligner.run_segments_batch(segs, max_batch_size=4, cleanup=False)
        self.assertEqual([r.segment_id for r in batch_res], ["long_short", "tiny_a", "fallback_item", "tiny_b"])
        self.assertTrue(all(r.status == "completed" for r in batch_res))
        self.assertEqual(len(batch_calls), 1)
        self.assertEqual(batch_calls[0][1], "left")
        self.assertEqual(len(batch_calls[0][2]), 3)  # 2.0, 2.1, 2.2 bucketed together; 4.0 > 2.0*1.6 runs single
        self.assertEqual(len(dp_calls), 3)  # initial seg1 + single long_short + fallback_item

        # 4. _prefetch_batched_short_realign only batches short clips <= MAX_BATCHED_REALIGN_CLIP_MS and skips longer clips
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "src.wav"
            with wave.open(str(wav_p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(np.zeros(16000 * 16, dtype="<i2").tobytes())
            pending = [
                ("1", {"start_time": 1000, "end_time": 2500, "original_subtitle": "短い一"}),
                ("2", {"start_time": 3000, "end_time": 4600, "original_subtitle": "短い二"}),
                ("3", {"start_time": 5000, "end_time": 14000, "original_subtitle": "長すぎる文"}),
            ]
            pre = _prefetch_batched_short_realign(
                aligner, wav_p, Path(td) / "diag", pending, language="Japanese", padding_ms=800
            )
            self.assertEqual(set(pre.keys()), {"1", "2"})
            self.assertNotIn("3", pre)

    def test_batch3_vad_speaker_quality_and_prefetch_optimizations(self):
        from modules.official.common.models import WorkPaths
        from modules.official.quality.content_quality import Cue, _compare_stages
        from modules.official.quality.final_quality import (
            _pre_export_gate_signature,
            _write_pre_export_gate_signature,
            require_quality_gate_before_formal_output,
        )
        from modules.official.workflow_pipeline.operations import _should_prefetch_speaker

        # 1. _should_prefetch_speaker enables speaker prefetch for ElevenLabs-only cloud ASR too
        fake_api = SimpleNamespace(declaration={"calls": ["stage.speaker/start_bound", "stage.speaker/collect_bound"]})
        cfg = {"device": "cpu", "parallel_speaker": True, "cloud_asr": {"backend": "cloud"}}
        view_el = {
            "entries": {
                "stage_isolation": True,
                "secret_refs": {"ELEVENLABS_API_KEY": {"present": True}, "QIANWEN_API_KEY": {"present": False}},
            }
        }
        view_none = {
            "entries": {
                "stage_isolation": True,
                "secret_refs": {"ELEVENLABS_API_KEY": {"present": False}, "QIANWEN_API_KEY": {"present": False}},
            }
        }
        self.assertTrue(_should_prefetch_speaker(cfg, view_el, fake_api))
        self.assertFalse(_should_prefetch_speaker(cfg, view_none, fake_api))

        # 2. _compare_stages indexed lookup preserves short-response shift, missing unique text, and exact retention
        src = [
            Cue("はい", 1000, 1400, "s1"),
            Cue("今日は晴れですね。", 2000, 4000, "s2"),
            Cue("珍奇な固有名詞", 5000, 6200, "s3"),
        ]
        tgt_shifted = [
            Cue("はい", 9000, 9400, "t1"),  # shifted far outside 500ms window
            Cue("今日は晴れですね。", 2000, 4000, "t2"),
        ]
        comp = _compare_stages("split", src, "proofread", tgt_shifted)
        issue_types = {it["type"] for it in comp["issues"]}
        self.assertIn("short_response_timing_shifted", issue_types)
        self.assertIn("missing_unique_text", issue_types)

        comp_exact = _compare_stages("split", src, "proofread", src)
        self.assertEqual(comp_exact["content_retention"], 1.0)
        self.assertEqual(comp_exact["issues"], [])

        # 3. Pre-export quality gate signature reuses cached PASS when inputs unchanged, re-runs when mutated
        with tempfile.TemporaryDirectory() as td:
            wp = WorkPaths.from_workdir(Path(td))
            wp.final_quality_report.parent.mkdir(parents=True, exist_ok=True)
            wp.transcript_manifest.write_text("[]\n", encoding="utf-8", newline="\n")
            wp.final_quality_report.write_text('{"status": "PASS"}\n', encoding="utf-8", newline="\n")
            _write_pre_export_gate_signature(wp, status="PASS")
            with patch("modules.official.quality.final_quality.run_quality_gate") as mock_gate:
                code = require_quality_gate_before_formal_output(wp)
                self.assertEqual(code, 0)
                mock_gate.assert_not_called()
            # Mutate input file -> signature mismatch must trigger full run_quality_gate
            wp.transcript_manifest.write_text('[{"text": "changed"}]\n', encoding="utf-8", newline="\n")
            with patch("modules.official.quality.final_quality.run_quality_gate", return_value=(0, {"status": "PASS"})) as mock_gate:
                code = require_quality_gate_before_formal_output(wp)
                self.assertEqual(code, 0)
                mock_gate.assert_called_once()

    def test_batch4_vad_speaker_skip_and_sha256_cache(self):
        import numpy as np
        from modules.official.stage_align.cpu_loader import _file_sha256_cached
        from modules.official.stage_speaker import voiceprint

        # 1. VAD speech_regions mask skips non-speech gaps outside +-0.5s pad while keeping all speech windows intact
        # 10s audio, speech only in [0.0, 2.0] and [7.0, 10.0] (50% coverage >= 20%)
        mask = voiceprint._vad_active_window_mask(
            47, win=0.75, hop=0.2, speech_regions=[(0.0, 2.0), (7.0, 10.0)], pad_s=0.5
        )
        self.assertIsNotNone(mask)
        assert mask is not None
        self.assertTrue(bool(mask[0]))      # [0.0, 0.75] inside speech
        self.assertFalse(bool(mask[20]))    # [4.0, 4.75] well outside [0, 2.5] and [6.5, 10]
        self.assertTrue(bool(mask[-1]))     # tail inside speech
        # Degenerate tiny coverage (< 20%) falls back to None (run all windows safely)
        self.assertIsNone(voiceprint._vad_active_window_mask(100, win=0.75, hop=0.2, speech_regions=[(1.0, 1.5)]))

        # 2. _file_sha256_cached returns identical digest on cache hit and invalidates immediately when file changes
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "weights.bin"
            p.write_bytes(b"hello-world-checkpoint-v1")
            h1 = _file_sha256_cached(p)
            with patch("modules.official.stage_align.cpu_loader._file_sha256", side_effect=AssertionError("should hit cache")):
                h2 = _file_sha256_cached(p)
            self.assertEqual(h1, h2)
            # Mutate content & size -> must recompute instead of serving stale cache
            p.write_bytes(b"hello-world-checkpoint-v2-modified")
            h3 = _file_sha256_cached(p)
            self.assertNotEqual(h1, h3)

    def test_llm_routes_relay_concurrency_override_with_server_env(self):
        from modules.official.service_jobs.llm_routes_store import LlmRoutesStore

        base_env = {
            "GEMINI_API_KEY": "relay-secret-key-1234",
            "GEMINI_BASE_URL": "https://relay.example.com/v1beta",
            "GEMINI_MODEL": "gemini-4-hydrogen-xhigh",
            "GEMINI_CONCURRENCY": "5",
        }
        with tempfile.TemporaryDirectory() as td:
            store = LlmRoutesStore(Path(td) / "llm_routes.json")
            # Untouched store keeps server env concurrency
            env_default = store.build_runtime_env(base_env)
            self.assertEqual(env_default["GEMINI_CONCURRENCY"], "5")
            # Admin explicitly sets relay.concurrency=8 while keeping use_server_env=True
            store.update(
                {"mode": "relay_only", "relay": {"use_server_env": True, "concurrency": 8}},
                updated_by="admin",
            )
            env_custom = store.build_runtime_env(base_env)
            self.assertEqual(env_custom["GEMINI_CONCURRENCY"], "8")
            self.assertEqual(env_custom["GEMINI_MODEL"], "gemini-4-hydrogen-xhigh")

    def test_cpu_loader_sha256_cache_uses_extra_cache_dir(self):
        from modules.official.stage_align.cpu_loader import _file_sha256_cached

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "model"
            cache_dir = root / "cache"
            model_dir.mkdir()
            cache_dir.mkdir()
            p = model_dir / "model.safetensors"
            p.write_bytes(b"fake-safetensors-weights")
            h1 = _file_sha256_cached(p, cache_dir=cache_dir)
            # Remove sibling sidecar to simulate read-only model dir, write into cache_dir instead
            sidecar = model_dir / "model.safetensors.koeaxis.sha256.json"
            self.assertTrue(sidecar.is_file())
            payload = sidecar.read_text(encoding="utf-8")
            sidecar.unlink()
            import hashlib
            cname = f".koeaxis_sha256_{hashlib.sha256(str(p.resolve()).encode('utf-8')).hexdigest()[:16]}.json"
            (cache_dir / cname).write_text(payload, encoding="utf-8", newline="\n")
            with patch("modules.official.stage_align.cpu_loader._file_sha256", side_effect=AssertionError("must hit cache_dir")):
                h2 = _file_sha256_cached(p, cache_dir=cache_dir)
            self.assertEqual(h1, h2)

    def test_tail_cue_preservation_segmenter_and_whole_asr(self):
        import wave
        from modules.official.provider_asr_cloud.operations import _mapped_rows, _preserve_whole_tail_words
        from modules.official.stage_prepare.segmenter import EnergyProfile, _extend_audible_tail

        # 1. Segmenter extends final_end when audible tail continues past VAD end
        # 500 frames * 0.02s = 10.0s; speech loud (-18 dB) up to 8.6s then silent (-65 dB)
        db = [-18.0] * 430 + [-65.0] * 70
        profile = EnergyProfile(db=db, frame_seconds=0.02)
        ext = _extend_audible_tail(6.0, 10.0, profile)
        self.assertGreater(ext, 8.4)
        self.assertLessEqual(ext, 9.0)
        # Pure silence after VAD end -> no extension
        db_silent = [-18.0] * 300 + [-65.0] * 200
        self.assertEqual(_extend_audible_tail(6.0, 10.0, EnergyProfile(db=db_silent, frame_seconds=0.02)), 6.0)

        # 2. Whole-mode ASR extends final segment + re-crops WAV + updates segments.json for trailing words
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            seg_dir = work / "segments"
            seg_dir.mkdir()
            source_wav = work / "audio.wav"
            with wave.open(str(source_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 12))
            seg_wav = seg_dir / "segment_000001.wav"
            seg_wav.write_bytes(source_wav.read_bytes())
            segments = [
                {
                    "segment_id": "segment_000001",
                    "audio_path": str(seg_wav),
                    "global_start_time": 0.0,
                    "global_end_time": 8.0,
                    "logical_start_time": 0.0,
                    "logical_end_time": 8.0,
                    "duration": 8.0,
                }
            ]
            (work / "segments.json").write_text(json.dumps(segments) + "\n", encoding="utf-8", newline="\n")
            all_words = [
                (1.0, 2.0, 1.5, "ニュース", ""),
                (8.5, 9.8, 9.15, "を挟んで聴いてください", "。"),
            ]
            updated = _preserve_whole_tail_words(segments, seg_dir, source_wav, 12.0, all_words)
            self.assertGreaterEqual(updated[0]["global_end_time"], 10.0)
            rows = _mapped_rows(updated, seg_dir, all_words, [], [])
            self.assertIn("を挟んで聴いてください", rows[0]["text"])
            persisted = json.loads((work / "segments.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted[0]["global_end_time"], updated[0]["global_end_time"])

    def test_auto_glossary_extract_parse_write_and_snapshot_fallback(self):
        from types import SimpleNamespace
        from modules.official.common.program_rules import GENERIC
        from modules.official.resources_llm.glossary import (
            extract_episode_glossary_digest,
            maybe_build_auto_glossary,
            parse_auto_glossary_response,
        )
        from modules.official.stage_export.review_bundle import _resolve_glossary_path, snapshot_glossary

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            work = run_dir / "work"
            (work / "export").mkdir(parents=True)
            split_path = work / "split_segments.json"
            split_data = {
                str(i): {
                    "start_time": i * 3000,
                    "end_time": (i + 1) * 3000,
                    "original_subtitle": (
                        "音楽評論家の柴那典さんをお迎えしています"
                        if i == 1
                        else ("お聴きいただいているのはSCANDALで『少女S』" if i == 12 else f"テスト発話{i}")
                    ),
                }
                for i in range(1, 16)
            }
            split_path.write_text(json.dumps(split_data, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

            digest = extract_episode_glossary_digest(split_path)
            self.assertIn("柴那典", digest)
            self.assertIn("SCANDAL", digest)

            fake_json = json.dumps(
                {
                    "entries": [
                        {"group": "人名", "source": "柴那典", "target": "柴那典", "note": "音乐评论家"},
                        {"group": "艺人/乐队", "source": "SCANDAL", "target": "SCANDAL", "note": "日本女子摇滚乐队"},
                        {"group": "曲名/作品", "source": "少女S", "target": "少女S", "note": "SCANDAL代表曲"},
                        {"group": "术语", "source": "1", "target": "无", "note": "invalid digit"},
                    ]
                },
                ensure_ascii=False,
            )
            parsed = parse_auto_glossary_response(f"```json\n{fake_json}\n```")
            self.assertEqual(len(parsed), 3)

            calls = {"n": 0}
            def _fake_caller(**kwargs):
                calls["n"] += 1
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=fake_json))])

            out_csv = work / "stages_auto.csv"
            mirror_csv = work / "auto_glossary.csv"
            entries, prompt = maybe_build_auto_glossary(
                split_manifest_path=split_path,
                output_csv_path=out_csv,
                model="gemini-4-hydrogen",
                base_url="https://example.com/v1beta",
                api_key="dummy-key",
                source_mirror_path=mirror_csv,
                llm_caller=_fake_caller,
            )
            self.assertEqual(len(entries), 3)
            self.assertIn("柴那典 => 柴那典", prompt)
            self.assertTrue(mirror_csv.is_file())
            self.assertEqual(calls["n"], 1)

            # Second invocation reuses cached CSV without calling LLM
            entries2, _ = maybe_build_auto_glossary(
                split_manifest_path=split_path,
                output_csv_path=out_csv,
                model="gemini-4-hydrogen",
                base_url="https://example.com/v1beta",
                api_key="dummy-key",
                source_mirror_path=mirror_csv,
                llm_caller=_fake_caller,
            )
            self.assertEqual(len(entries2), 3)
            self.assertEqual(calls["n"], 1)

            # snapshot_glossary picks up work/auto_glossary.csv when override is "none"
            snapshot_glossary(work, "none", GENERIC)
            snapped = (work / "export/review_glossary.csv").read_text(encoding="utf-8")
            self.assertIn("柴那典", snapped)
            self.assertEqual(_resolve_glossary_path(run_dir, None, GENERIC), work / "export/review_glossary.csv")

            # Safe degradation when LLM call raises
            out_fail = work / "fail_auto.csv"
            e_fail, p_fail = maybe_build_auto_glossary(
                split_manifest_path=split_path,
                output_csv_path=out_fail,
                model="gemini-4-hydrogen",
                base_url="https://example.com/v1beta",
                api_key="dummy-key",
                llm_caller=lambda **kw: (_ for _ in ()).throw(RuntimeError("network down")),
            )
            self.assertEqual(e_fail, [])
            self.assertEqual(p_fail, "")

    def test_music_segments_detection_voiceprint_guard_and_open_set_hotspots(self):
        from types import SimpleNamespace
        from modules.official.common.asr_data import ASRDataSeg
        from modules.official.common.models import WorkPaths
        from modules.official.common.program_rules import GENERIC, ProgramRules
        from modules.official.stage_export.operations import _suppress_music_segment_voiceprint_mislabels
        from modules.official.stage_export.review_bundle import _build_overlap_hotspots, detect_music_segments
        from modules.official.common.speaker_assign import OTHERS_SPEAKER
        from modules.official.stage_export.speaker_export import CueSpeaker

        cues = [
            {"id": 1, "layer": 0, "s_ms": 1000, "e_ms": 2000, "name": "说话人待确认", "ja": "最初の会話"},
            {"id": 2, "layer": 0, "s_ms": 2100, "e_ms": 3000, "name": "说话人待确认", "ja": "そうですよね"},
            {"id": 3, "layer": 0, "s_ms": 3100, "e_ms": 4000, "name": "", "ja": "うん本当に"},
            {"id": 4, "layer": 0, "s_ms": 10000, "e_ms": 13000, "name": "", "ja": "早速聴いてみましょう"},
            {"id": 5, "layer": 0, "s_ms": 25000, "e_ms": 31000, "name": "", "ja": "見えない幻想愛あるなら"},
            {"id": 6, "layer": 0, "s_ms": 42000, "e_ms": 46000, "name": "", "ja": "お聴きいただいたのはBAND-MAIDで『Choose me』"},
        ]
        anomalies = [{"s_ms": 24000, "e_ms": 33000, "state": "completed_coarse"}]
        ms = detect_music_segments(cues, alignment_anomalies=anomalies)
        self.assertEqual(len(ms), 1)
        self.assertFalse(ms[0]["own_band_hint"])
        self.assertIn("BAND-MAID", ms[0].get("outro_hint", ""))

        # Open-set fallback produces talk hotspots (rapid turn burst / pending spk) outside music_segments
        hotspots = _build_overlap_hotspots(
            cues, [], {}, {}, [], {1, 2}, 60.0, alignment_anomalies=anomalies, music_segments=ms
        )
        self.assertTrue(hotspots)
        self.assertLess(hotspots[0]["s_ms"], 10000)

        # Voiceprint mislabel guard demotes external song vocal on GENERIC, leaves GIRLS_BAND_CRY untouched
        with tempfile.TemporaryDirectory() as td:
            wp = WorkPaths.from_workdir(Path(td))
            wp.aligned_manifest.parent.mkdir(parents=True, exist_ok=True)
            wp.aligned_manifest.write_text(
                json.dumps([{"global_start_time": 24.0, "global_end_time": 33.0, "alignment_state": "completed_coarse"}]) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            segs = [ASRDataSeg(c["ja"], c["s_ms"], c["e_ms"], "") for c in cues]
            labels = [CueSpeaker("理名", 0.42) for _ in segs]
            track = SimpleNamespace(members=["理名", OTHERS_SPEAKER])

            guarded = _suppress_music_segment_voiceprint_mislabels(wp, segs, labels, track, program=GENERIC)
            self.assertEqual(guarded[4].speaker, OTHERS_SPEAKER)  # interior song vocal demoted
            self.assertEqual(guarded[3].speaker, "理名")          # intro cue preserved
            self.assertEqual(guarded[5].speaker, "理名")          # outro cue preserved

            gbc_unchanged = _suppress_music_segment_voiceprint_mislabels(
                wp, segs, labels, track, program=ProgramRules(name="gbc-radio")
            )
            self.assertEqual(gbc_unchanged[4].speaker, "理名")


if __name__ == "__main__":
    unittest.main(verbosity=2)
