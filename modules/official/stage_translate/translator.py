"""Official LLM subtitle translator (zero qwen_asr/optimizer imports)."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import json_repair

from modules.official.common.asr_data import ASRData, ASRDataSeg
from modules.official.common.storage import write_json_atomic
from modules.official.provider_text_llm.exceptions import LLMConnectionError, LLMRateLimitError
from modules.official.provider_text_llm.gemini_native import SmoothPacer
from modules.official.provider_text_llm.llm_client import DEFAULT_TIMEOUT, call_llm
from modules.official.provider_text_llm.llm_config import LLMConfig
from modules.official.resources_llm.program_context import program_context_block
from modules.official.resources_llm.prompts import TRANSLATE_PROMPTS, get_prompt

logger = logging.getLogger("optimizer.translator")

MAX_STEPS = 5

RATE_LIMIT_BASE_DELAY = 5.0
CONNECTION_BASE_DELAY = 3.0
MAX_DELAY = 60.0
BACKOFF_FACTOR = 2.0

GLOBAL_COOLDOWN_SECONDS = 10.0
SUBMIT_INTERVAL = 0.5
PREWARM_DELAY = 2.0
PREWARM_MAX_TOKENS = 16

_HIRAGANA_KATAKANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_DIGIT_RE = re.compile(r"\d+")
_LATIN_ENTITY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{1,}")
_KATAKANA_ENTITY_RE = re.compile(r"[\u30a1-\u30ff]{3,}")
_NAME_SUFFIX_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u9fff]{2,}(?:\u3055\u3093|\u541b|\u3061\u3083\u3093|\u5148\u751f)"
)
_QUESTION_SOURCE_RE = re.compile(r"[?？]\s*$|(?:\u304b|\u306e)\s*[?？]?\s*$")
_QUESTION_TARGET_RE = re.compile(r"[?？]|[\u5417\u5462\u5427\u4e48]\s*$")
_NEGATION_SOURCE_RE = re.compile(
    r"\u306a\u3044|\u307e\u305b\u3093|\u306c|\u3058\u3083\u306a\u3044|"
    r"\u3067\u306f\u306a\u3044|\u5acc|\u30c0\u30e1|\u3060\u3081"
)
_NEGATION_TARGET_RE = re.compile(r"\u4e0d|\u6ca1|\u7121|\u65e0|\u522b|\u975e|\u5426|\u672a")
_SHORT_RESPONSE_NORMALIZED = {
    "\u306f\u3044",
    "\u3046\u3093",
    "\u3048\u3048",
    "\u3044\u3044\u3048",
    "\u3044\u3084",
    "\u3046\u3046\u3093",
    "\u3060\u3081",
    "\u30c0\u30e1",
}
_FRAGMENT_NORMALIZED = {
    "\u3042",
    "\u3048",
    "\u3093",
    "\u3042\u306e",
    "\u305d\u306e",
    "\u3067\u3082",
    "\u3058\u3083\u3042",
    "\u3051\u3069",
    "\u3063\u3066",
}

ALLOWED_LLM_SUSPECT_TYPES: tuple[str, ...] = (
    "name",
    "entity",
    "negation",
    "question",
    "quantity",
    "subject_object",
    "fragment",
    "semantic",
    "semantic_contradiction",
    "untranslated",
    "context_linkage",
    "short_response",
    "time",
    "content_conservation",
)
_ALLOWED_LLM_SUSPECT_TYPE_SET = frozenset(ALLOWED_LLM_SUSPECT_TYPES)
MAX_LLM_SUSPECT_TYPES = 5
MAX_SUSPECT_REASON_CHARS = 240


def _is_simplified_chinese_target(value: str) -> bool:
    normalized = str(value or "").strip().lower().replace("_", "-")
    return normalized in {
        "\u7b80\u4f53\u4e2d\u6587",
        "simplified chinese",
        "zh-cn",
        "zh-hans",
    }


class SubtitleTranslator:
    """Concurrent batched LLM subtitle translator with validation feedback loop."""

    def __init__(
        self,
        thread_num: int,
        batch_num: int,
        model: str,
        base_url: str,
        api_key: str,
        target_language: str,
        custom_prompt: str = "",
        disable_thinking: bool = True,
        llm_extra_body: Optional[dict[str, Any]] = None,
        timeout: float = DEFAULT_TIMEOUT,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        prompt_version: str = "v1",
        context_lines: int = 0,
        program_context: str = "",
        slot_pool: Any = None,
        checkpoint_path: Optional[Path] = None,
    ) -> None:
        self.thread_num = thread_num
        self.batch_num = batch_num
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.slot_pool = slot_pool
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.llm_config = LLMConfig(
            model=model,
            base_url=base_url,
            api_key=api_key,
            disable_thinking=disable_thinking,
            llm_extra_body=llm_extra_body,
            timeout=timeout,
        )
        self.target_language = target_language
        self.custom_prompt = custom_prompt
        self.disable_thinking = disable_thinking
        self.llm_extra_body = llm_extra_body
        self.timeout = timeout
        self.progress_callback = progress_callback
        if prompt_version not in TRANSLATE_PROMPTS:
            raise ValueError(f"unknown translate prompt version: {prompt_version}")
        self.prompt_version = prompt_version
        self.context_lines = max(0, int(context_lines))
        self.program_context = program_context or ""
        self._chunk_context: Dict[int, Tuple[List[str], List[str]]] = {}

        self.is_running = True
        self.prewarm_cache = False
        self.resumed_chunks = 0
        self.executor: Optional[ThreadPoolExecutor] = None

        self._cooldown_until: float = 0.0
        self._cooldown_lock = threading.Lock()
        self._checkpoint_lock = threading.Lock()
        self._checkpoint_state: Dict[str, Any] = {}

        self._init_thread_pool()

    def _init_thread_pool(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=self.thread_num)

    def _set_global_cooldown(self, seconds: float) -> None:
        with self._cooldown_lock:
            deadline = time.monotonic() + seconds
            if deadline > self._cooldown_until:
                self._cooldown_until = deadline
                logger.info("全局冷却已设置：%.1f 秒后恢复请求", seconds)

    def _wait_for_cooldown(self) -> None:
        while self.is_running:
            with self._cooldown_lock:
                remaining = self._cooldown_until - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 1.0))

    def translate(self, asr_data: ASRData) -> ASRData:
        if not asr_data.segments:
            return asr_data

        chunks = self._split_chunks(asr_data.segments)
        self._chunk_context = self._context_for_chunks(chunks)

        success_count = self._parallel_translate(chunks, len(asr_data.segments))
        if success_count == 0:
            raise RuntimeError(f"翻译失败：全部 {len(chunks)} 个批次均失败")

        logger.info("翻译完成：%d/%d 批次成功（断点恢复 %d 批）", success_count, len(chunks), self.resumed_chunks)
        return asr_data

    def _split_chunks(self, segments: List[ASRDataSeg]) -> List[List[ASRDataSeg]]:
        return [
            segments[i : i + self.batch_num]
            for i in range(0, len(segments), self.batch_num)
        ]

    def _context_for_chunks(
        self,
        chunks: List[List[ASRDataSeg]],
    ) -> Dict[int, Tuple[List[str], List[str]]]:
        if self.context_lines <= 0:
            return {}
        flat = [seg for chunk in chunks for seg in chunk]
        context: Dict[int, Tuple[List[str], List[str]]] = {}

        def _ctx_line(seg: ASRDataSeg) -> str:
            speaker = str(getattr(seg, "speaker", "") or "").strip()
            return f"[{speaker}] {seg.text}" if speaker else seg.text

        start = 0
        for chunk in chunks:
            end = start + len(chunk)
            before = [_ctx_line(seg) for seg in flat[max(0, start - self.context_lines) : start]]
            after = [_ctx_line(seg) for seg in flat[end : end + self.context_lines]]
            context[id(chunk)] = (before, after)
            start = end
        return context

    def _batch_context_sig(self) -> str:
        payload = {
            "model": self.model,
            "prompt_version": self.prompt_version,
            "target_language": self.target_language,
            "system_prompt": self._system_prompt(),
            "context_lines": self.context_lines,
            "llm_extra_body": self.llm_extra_body or {},
        }
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

    def _chunk_key(self, idx: int, chunk: List[ASRDataSeg]) -> str:
        before, after = self._chunk_context.get(id(chunk), ([], []))
        payload = {
            "idx": idx,
            "items": [
                {
                    "text": seg.text,
                    "speaker": str(getattr(seg, "speaker", "") or ""),
                    "start": int(seg.start_time),
                    "end": int(seg.end_time),
                    **(
                        {"asr_alt": str(getattr(seg, "asr_alt_text", ""))}
                        if getattr(seg, "asr_alt_text", "")
                        else {}
                    ),
                }
                for seg in chunk
            ],
            "before": before,
            "after": after,
        }
        return f"{idx}:" + hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def _load_batch_checkpoint(self, sig: str) -> Dict[str, Dict[str, Any]]:
        self._checkpoint_state = {"schema": 1, "signature": sig, "chunks": {}}
        if self.checkpoint_path is None or not self.checkpoint_path.is_file():
            return {}
        try:
            loaded = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if isinstance(loaded, dict) and loaded.get("schema") == 1 and loaded.get("signature") == sig:
            chunks = loaded.get("chunks")
            if isinstance(chunks, dict):
                self._checkpoint_state = {"schema": 1, "signature": sig, "chunks": dict(chunks)}
                return dict(chunks)
        return {}

    def _save_chunk_checkpoint(self, chunk_key: str, result_dict: Dict[str, Any]) -> None:
        if self.checkpoint_path is None:
            return
        with self._checkpoint_lock:
            self._checkpoint_state.setdefault("chunks", {})[chunk_key] = result_dict
            write_json_atomic(self.checkpoint_path, self._checkpoint_state)

    @staticmethod
    def _apply_chunk_result(chunk: List[ASRDataSeg], result_dict: Dict[str, Any]) -> None:
        for i, seg in enumerate(chunk, 1):
            translated, suspect_meta = _normalize_translation_payload(result_dict.get(str(i)))
            if translated is not None:
                seg.translated_text = translated
            suspect_meta = _augment_translation_suspects(seg, translated or "", suspect_meta)
            for key, value in suspect_meta.items():
                setattr(seg, key, value)

    def _build_chunk_response_schema(self, subtitle_dict: Dict[str, str]) -> Optional[Dict[str, Any]]:
        if not subtitle_dict:
            return None
        keys = list(subtitle_dict.keys())
        if self.prompt_version != "v1" and len(keys) > 8:
            return None
        if self.prompt_version == "v1":
            item_schema: Dict[str, Any] = {"type": "STRING"}
        else:
            item_schema = {
                "type": "OBJECT",
                "properties": {
                    "translation": {"type": "STRING"},
                    "confidence": {"type": "NUMBER"},
                    "asr_suspect": {"type": "BOOLEAN"},
                    "needs_audio_review": {"type": "BOOLEAN"},
                    "suspect_types": {
                        "type": "ARRAY",
                        "items": {"type": "STRING", "enum": list(ALLOWED_LLM_SUSPECT_TYPES)},
                        "maxItems": MAX_LLM_SUSPECT_TYPES,
                    },
                    "reason": {"type": "STRING"},
                },
                "required": ["translation", "confidence"],
            }
        return {
            "type": "OBJECT",
            "properties": {key: item_schema for key in keys},
            "required": keys,
        }

    def _parallel_translate(
        self,
        chunks: List[List[ASRDataSeg]],
        total_segments: int,
    ) -> int:
        if not self.executor:
            raise ValueError("线程池未初始化")

        sig = self._batch_context_sig()
        saved_chunks = self._load_batch_checkpoint(sig)
        self.resumed_chunks = 0
        success_count = 0
        processed_segments = 0

        pending: List[Tuple[str, List[ASRDataSeg]]] = []
        for idx, chunk in enumerate(chunks):
            ckey = self._chunk_key(idx, chunk)
            saved = saved_chunks.get(ckey)
            if isinstance(saved, dict) and self._is_structurally_complete({str(i): seg.text for i, seg in enumerate(chunk, 1)}, saved):
                self._apply_chunk_result(chunk, saved)
                self.resumed_chunks += 1
                success_count += 1
                processed_segments += len(chunk)
                current = f"{chunk[0].start_time}-{chunk[-1].end_time}"
                self._emit_progress(processed_segments, total_segments, f"resumed {current}")
            else:
                pending.append((ckey, chunk))

        if not pending:
            return success_count

        pacer = SmoothPacer(0.15) if len(pending) > 1 else None
        future_to_chunk = {}
        if self.prewarm_cache and len(pending) > 1 and self.is_running:
            self._prewarm_prompt_cache()
        for ckey, chunk in pending:
            if not self.is_running:
                break
            future = self.executor.submit(self._translate_chunk, chunk, ckey, pacer)
            future_to_chunk[future] = chunk

        for future in as_completed(future_to_chunk):
            chunk = future_to_chunk[future]
            current = f"{chunk[0].start_time}-{chunk[-1].end_time}"
            try:
                future.result()
                success_count += 1
                processed_segments += len(chunk)
                self._emit_progress(processed_segments, total_segments, current)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                processed_segments += len(chunk)
                self._emit_progress(processed_segments, total_segments, f"failed {current}")
                logger.error(
                    "翻译批次失败（segments %d-%d）：%s",
                    chunk[0].start_time,
                    chunk[-1].end_time,
                    exc,
                )

        return success_count

    def _system_prompt(self) -> str:
        prompt = get_prompt(
            TRANSLATE_PROMPTS[self.prompt_version],
            target_language=self.target_language,
            custom_prompt=self.custom_prompt,
        )
        block = program_context_block(self.program_context)
        if block:
            prompt = prompt.replace("<terminology>", block + "\n<terminology>", 1)
        return prompt

    def _prewarm_prompt_cache(self) -> None:
        try:
            call_llm(
                messages=[
                    {"role": "system", "content": self._system_prompt()},
                    {"role": "user", "content": "<input_subtitle>{}</input_subtitle>"},
                ],
                model=self.llm_config.model,
                temperature=0.3,
                base_url=self.llm_config.base_url,
                api_key=self.llm_config.api_key,
                disable_thinking=self.llm_config.disable_thinking,
                require_json=True,
                llm_extra_body=self.llm_config.llm_extra_body,
                timeout=min(self.llm_config.timeout, 60),
                max_tokens=PREWARM_MAX_TOKENS,
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.debug("翻译缓存预热请求未返回有效内容（可忽略）：%s", exc)

    def _emit_progress(self, done: int, total: int, current: str) -> None:
        if self.progress_callback is None:
            return
        try:
            self.progress_callback(done, total, current)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("翻译进度回调失败: %s", exc)

    def _translate_chunk(
        self,
        chunk: List[ASRDataSeg],
        chunk_key: Optional[str] = None,
        pacer: Optional[SmoothPacer] = None,
    ) -> None:
        subtitle_dict: Dict[str, str] = {str(i): seg.text for i, seg in enumerate(chunk, 1)}

        time_start = chunk[0].start_time / 1000
        time_end = chunk[-1].end_time / 1000
        logger.info("[+]正在翻译字幕：%d 条 (%.1fs - %.1fs)", len(chunk), time_start, time_end)

        system_prompt = self._system_prompt()
        speakers = {
            str(i): str(getattr(seg, "speaker", "") or "")
            for i, seg in enumerate(chunk, 1)
            if getattr(seg, "speaker", "")
        }
        asr_alt = {
            str(i): str(getattr(seg, "asr_alt_text", "")).strip()
            for i, seg in enumerate(chunk, 1)
            if str(getattr(seg, "asr_alt_text", "") or "").strip()
        }
        before, after = self._chunk_context.get(id(chunk), ([], []))
        extra: Dict[str, Any] = {}
        if before or after:
            extra["context"] = (before, after)
        if asr_alt:
            extra["asr_alt"] = asr_alt
        if pacer is not None:
            pacer.wait_turn()
        if speakers:
            result_dict = self._agent_loop(system_prompt, subtitle_dict, speakers=speakers, **extra)
        else:
            result_dict = self._agent_loop(system_prompt, subtitle_dict, **extra)

        if result_dict is None:
            raise RuntimeError("翻译失败：agent loop 未返回有效结果")

        self._apply_chunk_result(chunk, result_dict)
        if chunk_key is not None and self._is_structurally_complete(subtitle_dict, result_dict):
            self._save_chunk_checkpoint(chunk_key, result_dict)

    def _agent_loop(
        self,
        system_prompt: str,
        subtitle_dict: Dict[str, str],
        speakers: Optional[Dict[str, str]] = None,
        asr_alt: Optional[Dict[str, str]] = None,
        context: Optional[Tuple[List[str], List[str]]] = None,
    ) -> Optional[Dict[str, Any]]:
        user_content = (
            "<input_subtitle>"
            f"{json.dumps(subtitle_dict, ensure_ascii=False)}"
            "</input_subtitle>"
        )
        if speakers:
            user_content += f"<speakers>{json.dumps(speakers, ensure_ascii=False)}</speakers>"
        if asr_alt:
            user_content += f"<asr_alt>{json.dumps(asr_alt, ensure_ascii=False)}</asr_alt>"
        if context:
            before, after = context
            if before:
                user_content += f"<context_before>{json.dumps(before, ensure_ascii=False)}</context_before>"
            if after:
                user_content += f"<context_after>{json.dumps(after, ensure_ascii=False)}</context_after>"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        last_result: Optional[Dict[str, Any]] = None
        rate_limit_delay = RATE_LIMIT_BASE_DELAY
        connection_delay = CONNECTION_BASE_DELAY

        for step in range(MAX_STEPS):
            if not self.is_running:
                break
            self._wait_for_cooldown()
            if not self.is_running:
                break

            try:
                active_base, active_key = (
                    self.slot_pool.acquire_slot()
                    if self.slot_pool is not None
                    else (self.llm_config.base_url, self.llm_config.api_key)
                )
                response_schema = self._build_chunk_response_schema(subtitle_dict)
                response = call_llm(
                    messages=messages,
                    model=self.llm_config.model,
                    temperature=0.3,
                    base_url=active_base,
                    api_key=active_key,
                    disable_thinking=self.llm_config.disable_thinking,
                    require_json=True,
                    llm_extra_body=self.llm_config.llm_extra_body,
                    timeout=self.llm_config.timeout,
                    response_schema=response_schema,
                )
            except LLMRateLimitError as exc:
                logger.warning(
                    "LLM 调用被限速 (第 %d 次尝试): %s — 等待 %.1f 秒后重试",
                    step + 1,
                    exc,
                    rate_limit_delay,
                )
                self._set_global_cooldown(rate_limit_delay)
                self._sleep_interruptible(rate_limit_delay)
                rate_limit_delay = min(rate_limit_delay * BACKOFF_FACTOR, MAX_DELAY)
                continue
            except LLMConnectionError as exc:
                logger.warning(
                    "LLM 连接/上游错误 (第 %d 次尝试): %s — 等待 %.1f 秒后重试",
                    step + 1,
                    exc,
                    connection_delay,
                )
                self._sleep_interruptible(connection_delay)
                connection_delay = min(connection_delay * BACKOFF_FACTOR, MAX_DELAY)
                continue
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("LLM 调用失败 (第 %d 次尝试): %s", step + 1, exc)
                continue

            result_text = response.choices[0].message.content
            if not result_text:
                logger.warning("LLM 返回空结果 (第 %d 次尝试)", step + 1)
                continue

            parsed = json_repair.loads(result_text.strip())
            if not isinstance(parsed, dict):
                logger.warning("LLM 返回非 dict (第 %d 次尝试): %s", step + 1, type(parsed).__name__)
                messages.append({"role": "assistant", "content": result_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Output must be a JSON dictionary, got {type(parsed).__name__}. "
                            'Use format: {"1": "translated text", "2": "..."}'
                        ),
                    }
                )
                continue

            result_dict: Dict[str, Any] = {str(k): v for k, v in parsed.items()}
            last_result = result_dict
            rate_limit_delay = RATE_LIMIT_BASE_DELAY
            connection_delay = CONNECTION_BASE_DELAY

            is_valid, error_message = self._validate_translation_result(
                subtitle_dict,
                result_dict,
                target_language=self.target_language,
            )
            if is_valid:
                return result_dict

            logger.warning("翻译验证失败 (第 %d 次尝试): %s", step + 1, error_message)
            messages.append({"role": "assistant", "content": json.dumps(result_dict, ensure_ascii=False)})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Error: {error_message}\n\n"
                        "Fix the errors above and output ONLY a "
                        f"valid JSON dictionary with ALL {len(subtitle_dict)} keys."
                    ),
                }
            )

        if last_result:
            is_valid, error_message = self._validate_translation_result(
                subtitle_dict,
                last_result,
                target_language=self.target_language,
            )
            if not is_valid:
                if self._is_structurally_complete(subtitle_dict, last_result):
                    logger.warning(
                        "达到最大尝试次数，保留结构完整的结果并将残留假名条目标为疑点: %s",
                        error_message,
                    )
                    return last_result
                logger.error("Reached maximum translation attempts with an invalid result: %s", error_message)
                return None
            logger.warning("达到最大尝试次数 (%d)，返回最后结果", MAX_STEPS)
        return last_result

    def _sleep_interruptible(self, seconds: float) -> None:
        end_time = time.monotonic() + seconds
        while self.is_running:
            remaining = end_time - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 1.0))

    @staticmethod
    def _is_structurally_complete(original_dict: Dict[str, str], translated_dict: Dict[str, Any]) -> bool:
        if set(original_dict) != set(translated_dict):
            return False
        for key in original_dict:
            translated, _ = _normalize_translation_payload(translated_dict.get(key))
            if translated is None or not translated.strip():
                return False
        return True

    @staticmethod
    def _validate_translation_result(
        original_dict: Dict[str, str],
        translated_dict: Dict[str, Any],
        *,
        target_language: str = "",
    ) -> tuple[bool, str]:
        expected_keys = set(original_dict.keys())
        actual_keys = set(translated_dict.keys())

        error_parts: list[str] = []
        if expected_keys != actual_keys:
            missing = expected_keys - actual_keys
            extra = actual_keys - expected_keys
            if missing:
                error_parts.append(f"Missing keys {sorted(missing)} — you must translate these items")
            if extra:
                error_parts.append(f"Extra keys {sorted(extra)} — these keys are not in input, remove them")

        for key in expected_keys & actual_keys:
            translated, _ = _normalize_translation_payload(translated_dict.get(key))
            if translated is None or not translated.strip():
                error_parts.append(f"{key} is missing translation")
            elif _is_simplified_chinese_target(target_language) and _HIRAGANA_KATAKANA_RE.search(translated):
                error_parts.append(
                    f"{key} translation contains Japanese kana; translate it into "
                    "Simplified Chinese or use Latin transliteration"
                )

        return (not error_parts), "; ".join(error_parts)

    def stop(self) -> None:
        if not self.is_running:
            return
        self.is_running = False
        if self.executor:
            try:
                self.executor.shutdown(wait=True, cancel_futures=True)
            except Exception:  # pylint: disable=broad-exception-caught
                pass
            finally:
                self.executor = None


_INSTRUCTION_ECHO_PREFIX_RE = re.compile(r"^\s*(?:翻译为|译文|翻译结果|翻译)\s*[:：]\s*")


def _strip_instruction_echo(text: str) -> str:
    stripped = _INSTRUCTION_ECHO_PREFIX_RE.sub("", text, count=1)
    return stripped if stripped.strip() else text


def _sanitize_llm_suspect_types(value: Any) -> list[str]:
    """Filter model-returned suspect_types to the allowed enum set and cap count."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in _coerce_string_list(value):
        if item in _ALLOWED_LLM_SUSPECT_TYPE_SET and item not in seen:
            seen.add(item)
            cleaned.append(item)
            if len(cleaned) >= MAX_LLM_SUSPECT_TYPES:
                break
    return cleaned


def _normalize_translation_payload(value: Any) -> tuple[str | None, dict[str, Any]]:
    if isinstance(value, dict):
        translated = value.get("translation")
        if translated is None:
            translated = value.get("translated_text")
        if translated is None:
            translated = value.get("translated_subtitle")
        reason = str(value.get("reason", "")).strip()
        if len(reason) > MAX_SUSPECT_REASON_CHARS:
            reason = reason[:MAX_SUSPECT_REASON_CHARS]
        meta = {
            "asr_suspect": _coerce_bool(value.get("asr_suspect")),
            "needs_audio_review": _coerce_bool(value.get("needs_audio_review")),
            "suspect_types": _sanitize_llm_suspect_types(value.get("suspect_types")),
            "suspect_reason": reason,
            "suspect_confidence": _coerce_confidence(value.get("confidence")),
        }
        return (_strip_instruction_echo(str(translated).strip()) if translated is not None else None), meta
    if value is None:
        return None, {}
    return _strip_instruction_echo(str(value).strip()), {}


def _augment_translation_suspects(
    segment: ASRDataSeg,
    translated: str,
    suspect_meta: dict[str, Any],
) -> dict[str, Any]:
    meta = dict(suspect_meta)
    existing_types = _coerce_string_list(meta.get("suspect_types"))
    rule_hits = _detect_translation_suspect_types(segment, translated)
    merged_types = list(dict.fromkeys(existing_types + [hit[0] for hit in rule_hits]))
    if merged_types:
        meta["asr_suspect"] = _coerce_bool(meta.get("asr_suspect")) or bool(rule_hits)
        meta["needs_audio_review"] = _coerce_bool(meta.get("needs_audio_review")) or bool(rule_hits)
        meta["suspect_types"] = merged_types
        reasons = [str(meta.get("suspect_reason", "")).strip()]
        reasons.extend(hit[1] for hit in rule_hits)
        meta["suspect_reason"] = "; ".join(dict.fromkeys(reason for reason in reasons if reason))
        confidence = _coerce_confidence(meta.get("suspect_confidence", 1.0))
        if rule_hits:
            confidence = min(confidence, min(hit[2] for hit in rule_hits))
        meta["suspect_confidence"] = confidence
    else:
        meta["asr_suspect"] = _coerce_bool(meta.get("asr_suspect"))
        meta["needs_audio_review"] = _coerce_bool(meta.get("needs_audio_review"))
        meta["suspect_types"] = []
        meta["suspect_reason"] = str(meta.get("suspect_reason", "")).strip()
        meta["suspect_confidence"] = _coerce_confidence(meta.get("suspect_confidence", 1.0))
    return meta


def _detect_translation_suspect_types(
    segment: ASRDataSeg,
    translated: str,
) -> list[tuple[str, str, float]]:
    source = str(segment.text or "").strip()
    target = str(translated or "").strip()
    source_norm = _normalize_signal_text(source)
    target_norm = _normalize_signal_text(target)
    hits: list[tuple[str, str, float]] = []

    if not source_norm:
        return hits

    if source_norm in _SHORT_RESPONSE_NORMALIZED:
        hits.append(("short_response", "short response needs audio confirmation", 0.72))

    if source_norm in _FRAGMENT_NORMALIZED or source.endswith(("\u2026", "...")):
        hits.append(("fragment", "source looks fragmentary", 0.68))

    if target_norm and (source_norm == target_norm or _HIRAGANA_KATAKANA_RE.search(target)):
        hits.append(("untranslated", "translation appears to contain source-language text", 0.55))

    if _QUESTION_SOURCE_RE.search(source) and target and not _QUESTION_TARGET_RE.search(target):
        hits.append(("question", "source looks interrogative but translation is not marked as a question", 0.70))

    if _NEGATION_SOURCE_RE.search(source) and target and not _NEGATION_TARGET_RE.search(target):
        hits.append(("negation", "source contains negation that is not obvious in translation", 0.68))

    source_digits = _DIGIT_RE.findall(source)
    target_digits = _DIGIT_RE.findall(target)
    if source_digits and source_digits != target_digits:
        hits.append(("quantity", "numeric content differs between source and translation", 0.66))

    if _NAME_SUFFIX_RE.search(source):
        hits.append(("name", "source contains a name-like expression", 0.74))
    elif _KATAKANA_ENTITY_RE.search(source) or _LATIN_ENTITY_RE.search(source):
        hits.append(("entity", "source contains an entity-like expression", 0.76))

    if target and _content_looks_dropped(source, target):
        hits.append(("content_conservation", "translation may have dropped source content", 0.58))

    duration_ms = int(getattr(segment, "end_time", 0) or 0) - int(getattr(segment, "start_time", 0) or 0)
    if 0 < duration_ms <= 350 and len(source_norm) >= 5:
        hits.append(("time", "source is dense for a very short timing span", 0.62))

    if source_norm.startswith(("\u3067\u3082", "\u3060\u304b\u3089", "\u3058\u3083\u3042", "\u305d\u308c\u3067")):
        hits.append(("context_linkage", "source depends on adjacent context", 0.72))

    return list(dict.fromkeys(hits))


def _normalize_signal_text(value: str) -> str:
    return re.sub(r"[\s\u3000、。，,.!?！？\"'`~\-\u2014\u2026]+", "", value)


def _content_looks_dropped(source: str, target: str) -> bool:
    source_units = _signal_unit_count(source)
    target_units = _signal_unit_count(target)
    return source_units >= 8 and target_units <= max(1, source_units // 5)


def _signal_unit_count(value: str) -> int:
    cjk_count = len(_CJK_RE.findall(value))
    kana_count = len(_HIRAGANA_KATAKANA_RE.findall(value))
    latin_count = sum(len(match.group(0)) for match in _LATIN_ENTITY_RE.finditer(value))
    digit_count = sum(len(match.group(0)) for match in _DIGIT_RE.finditer(value))
    return cjk_count + kana_count + latin_count + digit_count


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def _coerce_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _coerce_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 1.0
    return max(0.0, min(1.0, confidence))
