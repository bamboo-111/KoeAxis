"""Build zero-redundancy handoff ZIP bundles for external Codex second-pass review."""
from __future__ import annotations

import difflib
import io
import json
import re
import unicodedata
import wave
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from modules.official.common.config_helpers import PROJECT_ROOT
from modules.official.common.text_utils import to_kana_reading

VALID_AUDIO_MODES = frozenset({"clips", "none"})
DEFAULT_GLOSSARY_PATH = PROJECT_ROOT / "modules/official/resources_llm/default_glossary.csv"
DEFAULT_PROMPT_DOC = PROJECT_ROOT / "docs/codex-review-prompt.md"

_HONORIFIC_TERM_RE = re.compile(r"([ァ-ヴー]{2,12}|[ぁ-ん]{2,8})(?=さん|ちゃん|くん)")
_LATIN_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9'\-]{2,20}\b")
_QUOTED_TERM_RE = re.compile(r"[『「《]([^』」》\n]{2,24})[』」》]")
_UNISON_HINT_RE = re.compile(r"(?:フレー|頑張れ|ありがと|こんばん|こんトゲ|おつトゲ|よろしく|トゲラジ)")
_MIXED_INTERJECTION_RE = re.compile(r"(?:あ\s*そう|あ、そう|おおー|いえーい|イェーイ)")

_FALLBACK_PROMPT_MD = r"""# KoeAxis 外部 Codex 二次校对执行规范（`review_bundle.zip` 专用）

> **推荐推理强度**：默认推荐使用 `model_reasoning_effort = "high"`（实测在双声部混叠、疑难说话人归属与通篇术语一致性上最稳健）；预算紧张或纯单人清晰口播时可降级用 `"medium"`；**不建议用 `"low"`**（实测 `"low"` 虽省 token，但在部分交叠句如 `今回は 終わります` 上容易过度删词或漏掉末尾标点/语境补全）。

你正在对 KoeAxis 导出的终版字幕校对包（已解压目录）执行最终二次精校。请**严格按以下固定四步顺序执行**，避免无效工具调用与冗余搜索，以高信噪比完成高质量校对：

---

## 第一步：输入限定（零多余探索）

1. 当前目录结构为完全正交、无重复的精简输入：
   - `subtitles.ass`：已过完规范化（normalize）与声纹定轨的唯一最终版双语字幕（上方中文 + `\N` + 下方日文；Layer 0 主轨、Layer 1 重叠副轨）。
   - `evidence.json`：仅含与 `subtitles.ass` 正交的工程辅助证据（高疑点候选队列 `suspect_queue` 及其时间窗 `±0.5s` 词级时间戳 `word_timings`、`alignment_anomalies` 对齐异常段、低置信度边界声纹分 `borderline_scores`、主/副 ASR 分歧点 `dual_asr_diffs`、同名多译名实体清单 `entity_consistency`、节目记忆预警 `program_memory_flags`）。
   - `glossary.csv`：本期专名与译名术语对照表。
   - `clips/cue_*.wav`：针对 `suspect_queue` 预切好的短原声切片（如存在；若用户另附完整音频，仅对确认需要追溯的时间窗切听，禁止从头到尾全量遍历）。
2. **禁止行为**：不要在外部仓库运行 `git`/`rg`/`glob`，不要重新生成多语种拆分稿，也不要假设任何未被本包提供的工程状态。

---

## 第二步：定点原声仲裁（按 `evidence.json.suspect_queue` 顺序）

按 `evidence.json.suspect_queue` 逐条批处理（如音频工具支持批读取，建议分 2–3 批集中听完 `clips/cue_*.wav`），每条重点裁决 4 类问题：

1. **专名 / 音近错听与混合插话**：
   - 对照音频与 `qwen3_alt`，修正主 ASR 错听的片假名曲名/团名/人名汉字（优先以 `glossary.csv` 与真实发音为准）。
   - 若听到两人同时发声但主 ASR 把旁人短插话（如「そう」「おお」「うん」）混进主句、破坏原句语义并导致说话人翻转，拆出或还原主说话人的真实日文原话；需微调拆句边界时参考 `word_timings` 给出的 `[词, 起秒, 止秒]` 坐标。
   - 遇到口癖后缀/收尾音连读时，核查原声是否完整说出（禁止凭空补出原声未读出的数字或完整官方副标题；若原声确实只说了部分词，保持对原声的忠实转写）。
2. **模糊说话人与齐声/独白归属**：
   - 结合 `borderline_scores`、`subtitles.ass` 上下文对话逻辑与真实音色，判断 `说话人待确认` 句的真实归属；去除确认无误句的 `说话人待确认` 标记（改为 `Name` 留空；`重叠` 副轨保持 `Name=重叠`）。
   - 区分“多人真齐声（台呼/口号/同时致谢）”与“单人高置信度报幕/领喊”，以及“主层 L0 与副层 L1 同时叠出不同台词”的说话人归属。
3. **半截断句 / 漏词复核**：
   - 核对句首或句尾是否被吞词；如能听清被吞掉的词（例如口播末尾补音或承接副词），结合 `word_timings` 与时间窗补齐原音和对应中文，并在必要时按词级边界微调起止时间；对 `alignment_anomalies` 列出的异常段重点核查是否漏字或轴偏。
4. **严谨原则**：听不清或双人混音难以定夺时，**宁可保守保留工程原句与 `说话人待确认`，绝不脑补原声未说出的内容**。

---

## 第三步：零音频全片一致性扫校

不消耗音频调用，仅对照 `evidence.json.dual_asr_diffs`、`entity_consistency`、`program_memory_flags`、`glossary.csv` 与 `subtitles.ass` 全文做一遍快速扫校：

1. **实体译名全文统一**：针对 `entity_consistency` 列出的同一日文实体（例如同一听众昵称在同一期先出现拉丁转写又出现中文音译/意译，或同团成员同音汉字未统一），在不改动日文原文正常转写的前提下，全篇统一其**中文译文**写法；同时对照 `glossary.csv` 核查专名与固定栏目名（如 `トゲウラナイの館 -> トゲ占いの館`、曲名、成员名、听众昵称）时须**全篇检索所有出现位置统一修正**，避免只修单处而遗漏其余条目。
2. **格式与卫生检查**：
   - 清除残留的悬空半边引号/书名号（如孤立 `『` / `《` / `』`）、残留邮件拼读碎片。
   - 检查是否存在 `<0.50s` 连续无意义重复碎句可安全合并或明显翻译腔错误。
3. **禁止无故改轴**：`subtitles.ass` 时间轴已做过静音收紧与防重叠重排，除依据 `word_timings` / `alignment_anomalies` 对被截断音节或混入换人处做毫秒级边界微调外，不得整体平移或批量重构时间轴，也不得随意删减真实口语重复。

---

## 第四步：固定输出格式

请在当前工作目录下写出以下 **2 个交付文件**，结束后简要总结关键改动数量即可：

1. `subtitles.reviewed.ass`
   - 保留原 `subtitles.ass` 的全部 `[Script Info]`、`[V4+ Styles]`、`Format:` 头信息与 `Style`/`Layer` 结构；
   - 保持每条字幕为 `中文\N日文` 双语顺序（若某条原本仅单行则保持单行）；
   - 使用 UTF-8（含 BOM）与 `\r\n` 换行输出，确保 Aegisub 与主流播放器直接兼容。
2. `review_changelog.md`
   - 简明 Markdown 变更清单，按列表/表格记录所有被修改的条目：
     - `cue_id`、时间段、变更类型（`听原声纠错` / `说话人与齐声修正` / `术语与译名统一` / `标点与格式清洗`）、改前 -> 改后、简短依据。
"""


def _ts_to_ms(ts: str) -> int:
    h, m, s = ts.strip().split(":")
    return round((int(h) * 3600 + int(m) * 60 + float(s)) * 1000)


def _fmt_ms(ms: int) -> str:
    s_tot = max(0, ms) / 1000.0
    m = int(s_tot // 60)
    s = s_tot - m * 60
    return f"{m:02d}:{s:05.2f}"


def _parse_ass_cues(ass_path: Path) -> tuple[list[str], list[dict[str, Any]], str]:
    raw_lines = ass_path.read_text(encoding="utf-8-sig").splitlines()
    styles: list[str] = []
    cues: list[dict[str, Any]] = []
    title = ""
    in_events = False
    for line in raw_lines:
        if line.startswith("Title:"):
            title = line.split(":", 1)[1].strip()
        elif line.startswith("Style:"):
            styles.append(line.split(":", 1)[1].split(",", 1)[0].strip())
        if not in_events:
            if line.strip() == "[Events]":
                in_events = True
            continue
        if not line.startswith("Dialogue:"):
            continue
        payload = line.split(":", 1)[1].strip()
        fields = payload.split(",", 9)
        if len(fields) != 10:
            continue
        layer = int(fields[0].strip())
        s_ms = _ts_to_ms(fields[1])
        e_ms = _ts_to_ms(fields[2])
        style = fields[3].strip()
        name = fields[4].strip()
        raw_text = fields[9].strip()
        zh, ja = raw_text.split(r"\N", 1) if r"\N" in raw_text else (raw_text, "")
        cues.append(
            {
                "id": len(cues) + 1,
                "layer": layer,
                "s_ms": s_ms,
                "e_ms": e_ms,
                "style": style,
                "name": name,
                "zh": zh.strip(),
                "ja": ja.strip(),
            }
        )
    return styles, cues, title


def _speaker_label(cue: dict[str, Any]) -> str:
    if cue["name"] == "齐声":
        return "齐声"
    st = cue["style"]
    for cand in ("理名", "夕莉", "朱李", "美怜", "凪都", "其他"):
        if cand in st:
            return f"{cand}(待确认)" if "待确认" in cue["name"] else cand
    return st or cue["name"] or "未知"


def _load_secondary_words(run_dir: Path) -> list[dict[str, Any]]:
    sec_path = run_dir / "work/asr_secondary_words.json"
    if not sec_path.is_file():
        return []
    raw = json.loads(sec_path.read_text(encoding="utf-8"))
    words = raw.get("words", raw) if isinstance(raw, dict) else raw
    out: list[dict[str, Any]] = []
    if not isinstance(words, list):
        return out
    for w in words:
        if not isinstance(w, dict):
            continue
        txt = str(w.get("text") or "").strip()
        st = int(w.get("start_time", w.get("start_ms", 0)) or 0)
        en = int(w.get("end_time", w.get("end_ms", 0)) or 0)
        if txt and en > st:
            out.append({"text": txt, "s_ms": st, "e_ms": en})
    return out


def _sec_span(words: list[dict[str, Any]], lo_ms: int, hi_ms: int) -> str:
    return "".join(w["text"] for w in words if w["e_ms"] >= lo_ms and w["s_ms"] <= hi_ms).strip()


def _item_span_ms(item: dict[str, Any]) -> tuple[int, int]:
    if "start_ms" in item or "end_ms" in item:
        return int(item.get("start_ms") or 0), int(item.get("end_ms") or 0)
    return (
        round(float(item.get("start_time") or 0.0) * 1000.0),
        round(float(item.get("end_time") or 0.0) * 1000.0),
    )


def _load_aligned_data(run_dir: Path) -> tuple[list[tuple[int, int, str]], list[dict[str, Any]]]:
    aligned_path = run_dir / "work/aligned_segments.json"
    if not aligned_path.is_file():
        return [], []
    try:
        raw = json.loads(aligned_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], []
    segments = raw.get("segments", raw) if isinstance(raw, dict) else raw
    if not isinstance(segments, list):
        return [], []

    all_tokens: list[tuple[int, int, str]] = []
    anomalies: list[dict[str, Any]] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        seg_tokens: list[tuple[int, int, str]] = []
        raw_tokens = seg.get("tokens") if isinstance(seg.get("tokens"), list) else seg.get("words")
        if isinstance(raw_tokens, list):
            for tok in raw_tokens:
                if not isinstance(tok, dict):
                    continue
                txt = str(tok.get("text") or "").strip()
                ts, te = _item_span_ms(tok)
                if txt and te > ts:
                    entry = (ts, te, txt)
                    seg_tokens.append(entry)
                    all_tokens.append(entry)

        state = str(seg.get("alignment_state") or "").strip()
        unk = int(seg.get("alignment_unknown_count") or 0)
        cov_raw = seg.get("alignment_coverage")
        cov = float(cov_raw) if cov_raw is not None else None
        is_bad_state = bool(state) and state not in {"completed_exact", "ok", "aligned"}
        is_bad_cov = cov is not None and cov < 0.95
        if is_bad_state or unk > 0 or is_bad_cov:
            if "global_start_time" in seg or "global_end_time" in seg:
                s_ms = round(float(seg.get("global_start_time") or 0.0) * 1000.0)
                e_ms = round(float(seg.get("global_end_time") or 0.0) * 1000.0)
            else:
                s_ms = seg_tokens[0][0] if seg_tokens else 0
                e_ms = seg_tokens[-1][1] if seg_tokens else 0
            rec: dict[str, Any] = {
                "segment_id": str(seg.get("segment_id") or ""),
                "time": f"{_fmt_ms(s_ms)}-{_fmt_ms(e_ms)}",
                "s_ms": s_ms,
                "e_ms": e_ms,
                "state": state,
                "unknown_count": unk,
                "coverage": cov,
                "reason": str(seg.get("alignment_failure_reason") or "")[:120],
            }
            if seg_tokens:
                rec["word_timings"] = [[t, round(ts / 1000.0, 2), round(te / 1000.0, 2)] for ts, te, t in seg_tokens[:40]]
            anomalies.append(rec)

    all_tokens.sort(key=lambda x: (x[0], x[1]))
    return all_tokens, anomalies[:20]


def _word_timings_span(
    aligned_tokens: list[tuple[int, int, str]],
    s_ms: int,
    e_ms: int,
    pad_ms: int = 500,
    limit: int = 40,
) -> list[list[Any]]:
    lo = max(0, s_ms - pad_ms)
    hi = e_ms + pad_ms
    out: list[list[Any]] = []
    for ts, te, txt in aligned_tokens:
        if ts > hi:
            break
        if te >= lo:
            out.append([txt, round(ts / 1000.0, 2), round(te / 1000.0, 2)])
            if len(out) >= limit:
                break
    return out


def _kana_containment_ratio(sub: str, sup: str) -> float:
    ka = to_kana_reading(re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", sub)))
    kb = to_kana_reading(re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", sup)))
    if not ka or not kb:
        return 1.0
    matched = sum(b.size for b in difflib.SequenceMatcher(None, ka, kb, autojunk=False).get_matching_blocks())
    return matched / len(ka)


def _load_speaker_scores(
    run_dir: Path, cues: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[int, dict[str, float]], float]:
    for cand in (run_dir / "work/speaker_scores.npz", run_dir / "work/alignment/speaker_scores.npz"):
        if cand.is_file():
            npz_path = cand
            break
    else:
        duration_s = round(max((c["e_ms"] for c in cues), default=0) / 1000.0, 2)
        return {}, {}, duration_s

    z = np.load(npz_path, allow_pickle=True)
    scores = z["scores"].astype(np.float32)
    members = [str(m) for m in z["members"].tolist()]
    step = float(z["step"])
    meta_info: dict[str, Any] = {}
    if "meta" in z:
        try:
            meta_raw = json.loads(str(z["meta"].tolist()))
            meta_info = dict(meta_raw.get("info") or {})
        except Exception:
            meta_info = {}
    per_cue: dict[int, dict[str, float]] = {}
    for cue in cues:
        i0 = max(0, int(round(cue["s_ms"] / 1000.0 / step)))
        i1 = min(len(scores), max(i0 + 1, int(round(cue["e_ms"] / 1000.0 / step))))
        if i0 >= len(scores):
            continue
        mean = scores[i0:i1].mean(axis=0)
        per_cue[cue["id"]] = {m: round(float(mean[k]), 3) for k, m in enumerate(members)}
    duration_s = round(len(scores) * step, 2)
    return meta_info, per_cue, duration_s


def _load_stage2_evidence(run_dir: Path) -> tuple[dict[str, Any], dict[int, str]]:
    notes: dict[int, str] = {}
    rep: dict[str, Any] = {}
    for base in (
        run_dir / "stages/audio-openai/experiments/mimo-proofread",
        run_dir / "work/experiments/mimo-proofread",
    ):
        rep_path = base / "mimo_proofread_report.json"
        if rep_path.is_file():
            try:
                raw_rep = json.loads(rep_path.read_text(encoding="utf-8"))
                rep = {
                    k: raw_rep.get(k)
                    for k in (
                        "stage1_suspect_count",
                        "audio_review_applied_count",
                        "audio_review_rejected_count",
                        "filtered_low_signal_count",
                    )
                    if k in raw_rep
                }
            except Exception:
                pass
        s2_path = base / "mimo_stage2_nearby_audio_report.json"
        if s2_path.is_file():
            try:
                items = json.loads(s2_path.read_text(encoding="utf-8"))
                if isinstance(items, list):
                    for it in items:
                        if not isinstance(it, dict) or not it.get("applied_count"):
                            continue
                        ev = it.get("applied_evidence") or {}
                        for cid_s, detail in ev.items():
                            if str(cid_s).isdigit() and isinstance(detail, dict):
                                reason = str(detail.get("reason") or "").strip()
                                if reason:
                                    notes[int(cid_s)] = reason[:120]
            except Exception:
                pass
        if rep or notes:
            break
    return rep, notes


def _extract_entity_consistency(cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    term_hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cue in cues:
        ja, zh = cue["ja"], cue["zh"]
        if not ja or not zh:
            continue
        found: set[str] = set()
        for m in _HONORIFIC_TERM_RE.finditer(ja):
            found.add(m.group(1))
        for m in _QUOTED_TERM_RE.finditer(ja):
            t = m.group(1).strip()
            if 2 <= len(t) <= 20:
                found.add(t)
        for term in found:
            kana = to_kana_reading(term)
            if len(kana) < 2 or term in {"理名", "朱李", "夕莉", "美怜", "凪都", "トゲラジ", "トゲナシトゲアリ"}:
                continue
            term_hits[kana].append(
                {
                    "id": cue["id"],
                    "term": term,
                    "ja": ja,
                    "zh": zh,
                    "latin_in_zh": _LATIN_TOKEN_RE.findall(zh),
                    "quoted_in_zh": _QUOTED_TERM_RE.findall(zh),
                }
            )
    out: list[dict[str, Any]] = []
    for kana, items in sorted(term_hits.items(), key=lambda kv: -len(kv[1])):
        if len(items) < 2:
            continue
        lat = Counter(t for it in items for t in it["latin_in_zh"])
        quo = Counter(t for it in items for t in it["quoted_in_zh"])
        has_lat = bool(lat)
        has_non_lat = any(not it["latin_in_zh"] for it in items)
        if not (has_lat and has_non_lat) and len(quo) <= 1 and len(lat) <= 1:
            continue
        out.append(
            {
                "kana": kana,
                "ja_forms": sorted({it["term"] for it in items}),
                "occurrences": [{"id": it["id"], "ja": it["ja"], "zh": it["zh"]} for it in items[:15]],
            }
        )
    return out[:20]


def _resolve_ass_path(run_dir: Path, ass_path: Path | None) -> Path:
    if ass_path is not None:
        if not ass_path.is_file():
            raise FileNotFoundError(str(ass_path))
        return ass_path
    for cand in (run_dir / "work/export/subtitles.ass", run_dir / "work/subtitles.ass"):
        if cand.is_file():
            return cand
    raise FileNotFoundError("work/export/subtitles.ass")


def _resolve_glossary_path(run_dir: Path, glossary_path: Path | None) -> Path:
    if glossary_path is not None and glossary_path.is_file():
        return glossary_path
    for cand in (
        run_dir / "work/glossary.csv",
        run_dir / "glossary.csv",
        run_dir / "library/glossary.csv",
        DEFAULT_GLOSSARY_PATH,
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("glossary.csv")


def _load_program_memory_flags(run_dir: Path) -> list[dict[str, Any]]:
    for cand in (run_dir / "work/program_memory_flags.json", run_dir / "work/normalized_flags.json"):
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    return raw[:30]
            except Exception:
                pass
    return []


def _slice_wav_bytes(wf: wave.Wave_read, s_ms: int, e_ms: int, pad_ms: int = 800) -> bytes:
    sr = wf.getframerate()
    nch = wf.getnchannels()
    sw = wf.getsampwidth()
    total = wf.getnframes()
    p0 = max(0, int((s_ms - pad_ms) * sr / 1000))
    p1 = min(total, int((e_ms + pad_ms) * sr / 1000))
    wf.setpos(p0)
    pcm = wf.readframes(max(0, p1 - p0))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as ow:
        ow.setnchannels(nch)
        ow.setsampwidth(sw)
        ow.setframerate(sr)
        ow.writeframes(pcm)
    return buf.getvalue()


def build_review_bundle_zip(
    run_dir: Path,
    *,
    output_zip: Path | None = None,
    ass_path: Path | None = None,
    glossary_path: Path | None = None,
    audio_mode: str = "clips",
    max_clips: int = 24,
) -> bytes:
    """Build a zero-redundancy ZIP handoff package for external Codex proofreading."""
    norm_audio = str(audio_mode or "clips").strip().lower()
    if norm_audio not in VALID_AUDIO_MODES:
        raise ValueError(f"Unsupported review_bundle audio_mode: {audio_mode!r}")

    resolved_ass = _resolve_ass_path(run_dir, ass_path)
    resolved_glossary = _resolve_glossary_path(run_dir, glossary_path)
    styles, cues, title = _parse_ass_cues(resolved_ass)
    words = _load_secondary_words(run_dir)
    aligned_tokens, alignment_anomalies = _load_aligned_data(run_dir)
    spk_meta, spk_scores, duration_s = _load_speaker_scores(run_dir, cues)
    stage2_summary, stage2_notes = _load_stage2_evidence(run_dir)

    l1_cues = [c for c in cues if c["layer"] == 1]
    scored_candidates: list[tuple[float, dict[str, Any], list[str], str]] = []
    dual_asr_diffs: list[dict[str, Any]] = []
    borderline_scores: dict[str, dict[str, float]] = {}

    for cue in cues:
        cid = cue["id"]
        sc = spk_scores.get(cid, {})
        vals = sorted(sc.values(), reverse=True)
        gap = (vals[0] - vals[1]) if len(vals) >= 2 else 1.0
        if sc and ("待确认" in cue["name"] or cue["name"] == "齐声" or cue["layer"] == 1 or gap < 0.12):
            borderline_scores[str(cid)] = sc

        ja = cue["ja"] or cue["zh"]
        if not ja or "@" in ja or to_kana_reading(ja) in {"", "うん", "うんうん", "はい", "そう"}:
            continue
        dur = max(0, cue["e_ms"] - cue["s_ms"])
        alt_strict = _sec_span(words, cue["s_ms"], cue["e_ms"])
        alt = _sec_span(words, max(0, cue["s_ms"] - 200), cue["e_ms"] + 200)
        ja_no_ascii = re.sub(r"[A-Za-z0-9._+\-']+", "", ja)
        ja_kana_len = len(to_kana_reading(ja_no_ascii))
        sim = _kana_containment_ratio(ja_no_ascii, alt or alt_strict) if ja_kana_len >= 4 else 1.0

        if alt and dur >= 700 and sim < 0.72 and ja_kana_len >= 5:
            dual_asr_diffs.append(
                {
                    "id": cid,
                    "time": f"{_fmt_ms(cue['s_ms'])}-{_fmt_ms(cue['e_ms'])}",
                    "qwen3_alt": alt,
                }
            )

        reasons: list[str] = []
        pri = 0.0
        if alt and dur >= 700 and sim < 0.72 and ja_kana_len >= 5:
            pri += (1.0 - sim) * 5.0
            reasons.append(f"dual_asr_div({sim:.2f})")
        if re.search(r"[ァ-ヴー]{4,}", ja) and alt and sim < 0.78:
            pri += 2.4
            reasons.append("katakana_term_check")
        if "待确认" in cue["name"] and dur >= 1100:
            pri += 2.0 + max(0.0, 0.15 - gap) * 10.0
            reasons.append(f"pending_spk(gap={gap:.3f})")
        if _UNISON_HINT_RE.search(ja) and (cue["name"] == "齐声" or "待确认" in cue["name"]) and dur >= 800:
            pri += 1.8
            reasons.append("unison_boundary_check")
        if _MIXED_INTERJECTION_RE.search(ja) and dur >= 1800:
            pri += 4.5
            reasons.append("possible_overlap_mix")
        if cue["layer"] == 0 and any(min(cue["e_ms"], o["e_ms"]) - max(cue["s_ms"], o["s_ms"]) >= 300 for o in l1_cues):
            pri += 1.6
            reasons.append("near_l1_overlap")
        if re.search(r"[『「《][^』」》]*$|^[^『「《]*[』」》]", ja):
            pri += 2.5
            reasons.append("quote_balance_check")

        if pri >= 1.8:
            scored_candidates.append((pri, cue, reasons, alt))

    scored_candidates.sort(key=lambda row: (-row[0], row[1]["s_ms"]))
    chosen_queue: list[dict[str, Any]] = []
    used_spans: list[tuple[int, int]] = []
    audio_wav = run_dir / "work/audio.wav"
    has_audio = norm_audio == "clips" and audio_wav.is_file()

    for pri, cue, reasons, alt in scored_candidates:
        if len(chosen_queue) >= max(0, int(max_clips)):
            break
        if any(min(cue["e_ms"], ue) - max(cue["s_ms"], us) > 600 for us, ue in used_spans):
            continue
        cid = cue["id"]
        entry: dict[str, Any] = {
            "id": cid,
            "layer": cue["layer"],
            "time": f"{_fmt_ms(cue['s_ms'])}-{_fmt_ms(cue['e_ms'])}",
            "s_ms": cue["s_ms"],
            "e_ms": cue["e_ms"],
            "speaker": _speaker_label(cue),
            "reasons": reasons,
            "priority": round(pri, 2),
        }
        if has_audio:
            entry["clip"] = f"clips/cue_{cid:04d}.wav"
        sc = spk_scores.get(cid)
        if sc:
            entry["scores"] = sc
        if alt:
            entry["qwen3_alt"] = alt
        wt = _word_timings_span(aligned_tokens, cue["s_ms"], cue["e_ms"], pad_ms=500)
        if wt:
            entry["word_timings"] = wt
        if cid in stage2_notes:
            entry["stage2_note"] = stage2_notes[cid]
        chosen_queue.append(entry)
        used_spans.append((cue["s_ms"], cue["e_ms"]))

    chosen_queue.sort(key=lambda item: item["s_ms"])

    proj_meta = {}
    proj_path = run_dir / "work/project.json"
    if proj_path.is_file():
        try:
            proj_meta = json.loads(proj_path.read_text(encoding="utf-8"))
        except Exception:
            proj_meta = {}

    members = [s for s in styles if any(m in s for m in ("理名", "夕莉", "朱李", "美怜", "凪都"))]
    evidence = {
        "schema": "koeaxis-review-evidence/v1",
        "meta": {
            "source_name": proj_meta.get("source_name") or title or run_dir.name,
            "duration_s": duration_s,
            "detected_speakers": spk_meta.get("detected", spk_meta.get("members", [])),
            "local_speakers": spk_meta.get("local", {}),
            "valid_speakers": members + ["齐声"],
            "audio_mode": "clips" if has_audio else "none",
            "counts": {
                "total": len(cues),
                "l0": sum(c["layer"] == 0 for c in cues),
                "l1": len(l1_cues),
                "pending_speaker": sum("待确认" in c["name"] for c in cues),
                "unison": sum(c["name"] == "齐声" for c in cues),
                "lt_500ms": sum((c["e_ms"] - c["s_ms"]) < 500 for c in cues),
            },
            "stage2_summary": stage2_summary,
        },
        "suspect_queue": chosen_queue,
        "alignment_anomalies": alignment_anomalies,
        "borderline_scores": borderline_scores,
        "dual_asr_diffs": dual_asr_diffs,
        "entity_consistency": _extract_entity_consistency(cues),
        "program_memory_flags": _load_program_memory_flags(run_dir),
    }

    prompt_text = (
        DEFAULT_PROMPT_DOC.read_text(encoding="utf-8")
        if DEFAULT_PROMPT_DOC.is_file()
        else _FALLBACK_PROMPT_MD
    )

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("subtitles.ass", resolved_ass.read_bytes())
        zf.writestr(
            "evidence.json",
            (json.dumps(evidence, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        zf.writestr("glossary.csv", resolved_glossary.read_bytes())
        zf.writestr("PROMPT.md", prompt_text.encode("utf-8"))
        if has_audio and chosen_queue:
            with wave.open(str(audio_wav), "rb") as wf:
                for entry in chosen_queue:
                    clip_bytes = _slice_wav_bytes(wf, entry["s_ms"], entry["e_ms"], pad_ms=800)
                    zf.writestr(entry["clip"], clip_bytes)

    raw_zip = zip_buf.getvalue()
    if output_zip is not None:
        output_zip.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_zip.with_suffix(".zip.tmp")
        tmp.write_bytes(raw_zip)
        tmp.replace(output_zip)
    return raw_zip
