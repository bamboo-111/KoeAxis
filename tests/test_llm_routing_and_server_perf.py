"""LLM failover routing, zero-quant server optimizations, auto-glossary, and music guard regressions."""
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


class LlmRoutingAndServerPerfTests(unittest.TestCase):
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

        self.assertTrue(is_accepted_gemini_model("gemini-helium"))
        self.assertTrue(is_accepted_gemini_model("gemini-helium-medium"))
        self.assertTrue(is_accepted_gemini_model("gemini-helium-high"))
        self.assertTrue(is_accepted_gemini_model("gemini-4-helium"))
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
            base_url="https://198.51.100.48/v1beta",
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
            "GEMINI_BASE_URL_2": "https://198.51.100.48/v1beta",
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
                    "base": "https://198.51.100.48/v1beta",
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
                ("https://198.51.100.48/v1beta", "gemini-4-hydrogen-xhigh"),
                ("https://198.51.100.48/v1beta", "gemini-4-hydrogen-xhigh"),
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
                {"name": "g1", "base": "https://198.51.100.48/v1beta", "key": "k1", "model": "gemini-4-hydrogen-xhigh", "concurrency": 4},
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


    def test_batch1_server_perf_optimizations(self):
        import wave
        import numpy as np
        from modules.official.service_jobs import llm_routes_store
        from modules.official.stage_audio_review import audio_clips
        from modules.official.stage_proofread_realign.realign import _clear_punctuation_only_realign_flags
        from modules.official.stage_speaker import voiceprint

        # 1. Default AI Studio concurrency=6, single-account relay concurrency=4 (tuned for helium throughput)
        self.assertEqual(llm_routes_store.DEFAULT_AISTUDIO_CONCURRENCY, 6)
        self.assertEqual(llm_routes_store.DEFAULT_RELAY_CONCURRENCY, 4)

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
            clip_p, meta = audio_clips.write_time_range_audio_clip(
                clip_name="t1", audio_path=wav_p, clips_dir=clips, start_ms=0, end_ms=1500
            )
            self.assertTrue(clip_p.is_file())
            self.assertGreater(meta["duration_s"], 1.0)
            if shutil.which("ffmpeg"):
                self.assertEqual(clip_p.suffix, ".mp3")
                self.assertLess(clip_p.stat().st_size, 20000)

        # 4. Silence windows in window_embeddings emit exact zero vectors without calling model on silent frames
        if importlib.util.find_spec("torch") is not None:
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

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed in lightweight CI")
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
        from modules.official.common.program_rules import ProgramRules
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


class ArchitectureBoundaryTests(unittest.TestCase):
    def test_common_package_has_no_reverse_imports_to_upper_official_packages(self):
        import ast

        offenders: list[str] = []
        common_dir = ROOT / "modules/official/common"
        for py_file in sorted(common_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            rel = py_file.relative_to(ROOT).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                else:
                    continue
                for name in names:
                    if name.startswith("modules.official.") and not name.startswith("modules.official.common"):
                        offenders.append(f"{rel}:{node.lineno} -> {name}")
        self.assertEqual(offenders, [], f"modules/official/common must not import upper packages: {offenders}")

    def test_official_packages_have_no_static_cyclic_dependencies(self):
        import ast

        official_dir = ROOT / "modules/official"
        graph: dict[str, set[str]] = {}
        for py_file in sorted(official_dir.rglob("*.py")):
            parts = py_file.relative_to(official_dir).parts
            if len(parts) < 2:
                continue
            pkg = parts[0]
            targets = graph.setdefault(pkg, set())
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mod = node.module
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("modules.official."):
                            segs = alias.name.split(".")
                            if len(segs) >= 3 and segs[2] != pkg:
                                targets.add(segs[2])
                    continue
                else:
                    continue
                if mod.startswith("modules.official."):
                    segs = mod.split(".")
                    if len(segs) >= 3 and segs[2] != pkg:
                        targets.add(segs[2])

        # Detect any cycle via DFS (0=unvisited, 1=visiting, 2=done).
        state: dict[str, int] = {}
        cycles: list[list[str]] = []

        def dfs(node: str, stack: list[str]) -> None:
            state[node] = 1
            for nxt in sorted(graph.get(node, ())):
                st = state.get(nxt, 0)
                if st == 1:
                    idx = stack.index(nxt)
                    cycles.append(stack[idx:] + [nxt])
                elif st == 0:
                    dfs(nxt, stack + [nxt])
            state[node] = 2

        for pkg in sorted(graph):
            if state.get(pkg, 0) == 0:
                dfs(pkg, [pkg])
        self.assertEqual(cycles, [], f"Cyclic package imports found in modules/official: {cycles}")

    def test_workflow_pipeline_auto_glossary_copy_guards_existing_mirror(self):
        # Regression: stage.translate mirrors auto_glossary.csv into work/ directly;
        # workflow_pipeline must guard its copy check so fresh runs never raise ArtifactExists.
        src = (ROOT / "modules/official/workflow_pipeline/operations.py").read_text(encoding="utf-8")
        self.assertIn(
            'if (tr_out.parent / "auto_glossary.csv").is_file() and not (work / "auto_glossary.csv").is_file():',
            src,
        )

    def test_workflow_pipeline_resume_rejects_escaping_dir_and_uses_posix_attempt_path(self):
        from modules.official.workflow_pipeline import operations as wp_ops

        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            prev = root / "prev"
            prev.mkdir()
            (root / "escape" / "work").mkdir(parents=True)
            state = {
                "signature": "sig",
                "attempts": [{"directory": "../escape", "stages": [{"name": "stage.prepare", "artifacts": {}}]}],
            }
            (prev / "fixed-chain-state.json").write_text(json.dumps(state), encoding="utf-8")
            plan = wp_ops._resolve_resume_plan(root / "cur", {"signature": "sig", "attempts": []}, "sig", {"_resume_from": str(prev)})
            self.assertEqual(plan["stages"], set())
        src = (ROOT / "modules/official/workflow_pipeline/operations.py").read_text(encoding="utf-8")
        self.assertIn('f"{host_output_name.rstrip(\'/\')}/{relative}"', src)

    def test_helium_post_switch_tuning_prompt_suspects_timeouts_and_stage_models(self):
        from types import SimpleNamespace
        from modules.official.provider_audio_llm import telemetry as audio_tel
        from modules.official.provider_text_llm import telemetry as text_tel
        from modules.official.resources_llm.prompts import resolve_translate_prompt
        from modules.official.stage_audio_review.candidates import build_manifest_suspect_report
        from modules.official.stage_audio_review import operations as audio_ops

        # 1. Translate v2 prompt guards unfamiliar proper nouns against guessing (e.g. LINNE -> LIVE)
        v2 = resolve_translate_prompt("v2")["text"]
        self.assertIn("do NOT guess or replace it with a generic common word", v2)
        self.assertIn("needs_audio_review", v2)

        # 2. Relay & audio default concurrency aligned to 4; audio timeout tightened to 180s
        self.assertEqual(audio_tel.WORKERS, 4)
        self.assertEqual(audio_tel.TIMEOUT_S, 180.0)
        self.assertEqual(audio_ops._stage_args(False).stage1_confidence_threshold, 0.80)

        # 3. Widened suspect admission: 2-char LLM-flagged homophone & 0.68 rule-only entity admitted,
        #    while 1-char filler and high-confidence rule-only noise remain filtered
        manifest = {
            "1": {
                "original_subtitle": "相性",
                "translated_subtitle": "契合度",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["short_response"],
                "suspect_reason": "likely ナイスショット mishearing",
                "suspect_confidence": 0.60,
            },
            "2": {
                "original_subtitle": "あ",
                "translated_subtitle": "啊",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["short_response"],
                "suspect_reason": "short exclamation",
                "suspect_confidence": 0.60,
            },
            "3": {
                "original_subtitle": "渋谷公演",
                "translated_subtitle": "涩谷公演",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["entity"],
                "suspect_reason": "source contains an entity-like expression",
                "suspect_confidence": 0.68,
            },
            "4": {
                "original_subtitle": "渋谷公演",
                "translated_subtitle": "涩谷公演",
                "asr_suspect": True,
                "needs_audio_review": True,
                "suspect_types": ["entity"],
                "suspect_reason": "source contains an entity-like expression",
                "suspect_confidence": 0.76,
            },
        }
        rep = build_manifest_suspect_report(manifest, confidence_threshold=0.80, filter_rule_only_entities=True)
        self.assertEqual(rep[0]["suspect_ids"], ["1", "3"])

        # 4. Tightened cooldown schedule & per-stage model override helper
        self.assertEqual(text_tel._cooldown_duration_s(RuntimeError("HTTP 429"), 1), 30.0)
        self.assertEqual(text_tel._cooldown_duration_s(TimeoutError("timeout"), 1), 10.0)
        fake_api = SimpleNamespace(
            config={"entries": {}},
            environment=lambda k, d="": "gemini-helium-high" if k == "KOEAXIS_TRANSLATE_MODEL" else d,
        )
        slots_in = [
            {"name": "g0", "base": "https://relay.invalid/v1beta", "key": "k0", "model": "gemini-helium-medium", "tier": 0},
            {"name": "g1", "base": "https://backup.invalid/v1beta", "key": "k1", "model": "gemini-4-hydrogen-xhigh", "tier": 1},
        ]
        slots_out, raw_m, sent_m = text_tel.resolve_stage_model_slots(
            fake_api, slots_in, "gemini-helium-medium", stage_key="translate_model", stage_env="KOEAXIS_TRANSLATE_MODEL"
        )
        self.assertEqual(raw_m, "gemini-helium-high")
        self.assertEqual(sent_m, "gemini-helium-high")
        self.assertEqual(slots_out[0]["model"], "gemini-helium-high")
        self.assertEqual(slots_out[1]["model"], "gemini-4-hydrogen-xhigh")


if __name__ == "__main__":
    unittest.main(verbosity=2)
