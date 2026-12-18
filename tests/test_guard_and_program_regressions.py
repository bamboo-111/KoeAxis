"""Program memory, guard, speaker-v2, and audio-review regression tests."""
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
        from modules.official.stage_audio_review.guards import is_grounded_no_ass_original_fix as check

        original = "ミニオンで真っ黄色の二人で「開けて」って言って、朱里と。"
        suggestion = "本気の" + original.replace("朱里", "朱李")
        alt = "本気のミニオンで真っ黄色の二人で開けてーって言って。"

        def verify(text=suggestion, secondary=alt, terms=frozenset({"朱李"}), confidence=0.95):
            return check(original, text, terms, confidence=confidence, secondary_asr_alt=secondary)

        # The portable suite has no Japanese dictionary; isolate local readings from whole-cue scoring.
        readings = {"朱里": "じゅり", "朱李": "しゅり"}
        with patch("modules.official.stage_audio_review.guard_signals.to_kana_reading",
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
        from modules.official.stage_audio_review.audio_clips import filter_glossary
        from modules.official.stage_audio_review.candidates import build_manifest_suspect_report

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
        from modules.official.provider_audio_llm.audio_requests import _prompt_nearby_entries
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
        from modules.official.stage_audio_review.application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.candidates import build_manifest_suspect_report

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
        from modules.official.stage_audio_review.application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.guards import extract_glossary_term_signals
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
        from modules.official.stage_audio_review.application import evaluate_stage2_suggestion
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
        self.assertFalse(is_fixed_unison_cue(segs_unison, 4))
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
        from modules.official.stage_audio_review.application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.guards import (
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
        from modules.official.stage_audio_review.application import evaluate_stage2_suggestion
        from modules.official.stage_audio_review.guards import (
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

        from modules.official.stage_audio_review.audio_clips import build_nearby_audio_batches
        from modules.official.stage_audio_review.candidates import build_manifest_suspect_report
        from modules.official.stage_audio_review.proofread import MiMoConfig, process_stage2_nearby_audio_batch_task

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
