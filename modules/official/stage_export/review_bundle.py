"""Build zero-redundancy handoff ZIP bundles for external Codex second-pass review."""
from __future__ import annotations

import csv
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

from modules.official.common.program_rules import GENERIC, ProgramRules, program_rules
from modules.official.stage_export.reference_diagnostic import speaker as style_speaker
from modules.official.common.text_utils import to_kana_reading

VALID_AUDIO_MODES = frozenset({"clips", "none"})

_HONORIFIC_TERM_RE = re.compile(r"([ァ-ヴー]{2,12}|[ぁ-ん]{2,8})(?=さん|ちゃん|くん)")
_LATIN_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9'\-]{2,20}\b")
_QUOTED_TERM_RE = re.compile(r"[『「《]([^』」》\n]{2,24})[』」》]")
_UNISON_HINT_RE = re.compile(r"(?:フレー|頑張れ|ありがと|こんばん|よろしく)")
_MIXED_INTERJECTION_RE = re.compile(r"(?:あ\s*そう|あ、そう|おおー|いえーい|イェーイ)")
_ASR_REPETITION_LOOP_RE = re.compile(r"([ァ-ヴーぁ-ん]{1,3})[\s、。]*(?:\1[\s、。]*){5,}")

_REVIEW_PROMPT_MD = r"""# KoeAxis 字幕自主精校指南（`review_bundle.zip` 专用）

> **推荐推理强度**：默认使用 `model_reasoning_effort = "high"`；如使用支持原生听音的客户端或听音工具，请按需切片听原声并如实记录已听区间，**禁止未听音却声称已听音**。

请以拥有最终编辑权的字幕校对身份，把 `subtitles.ass` 这份工程初稿打磨成可直接发布的成片。目标是忠实于原声、人物和上下文，让观众看得清、跟得上；充分利用已完成的对齐、声纹和翻译成果，不必从零制轴。

---

## 一、可用材料与编辑权限

- `subtitles.ass`：已过完规范化与声纹定轨的唯一双语初稿（上方中文 `\N` 下方日文；`Layer 0` 主轨、`Layer 1` 重叠副轨，`MarginV` 已分离防撞）。
- `evidence.json`：与 `subtitles.ass` 正交的工程线索（**只是线索，不是强制清单或修改上限**）：
  - `overlap_hotspots`：按多人声纹交错、双 ASR 额外读音与已有副轨聚合的 10–20 秒重叠热点长窗；优先用于发现漏掉的插话/复述及纠正错误副轨。
  - `suspect_queue`：高疑点单句（含 `±0.5s` `word_timings` 与 `clips/cue_*.wav` 预切短片）。
  - `speaker_anchors`：每位已出场成员的高置信度单人独白锚点时间，可直接用于建立音色参照，避免全片盲扫声谱。
  - `borderline_scores` 与 `cue_speaker_review`：低置信度声纹分及本地三窗逐句声纹复核记录。
  - `dual_asr_diffs`、`alignment_anomalies`、`entity_consistency`、`program_memory_flags`。
- `glossary.csv`：本期专名与译名对照表。
- 完整原声（如用户另附）：按需针对热点窗或疑点段切片复听，不必无差别遍历全片。

**你拥有完整编辑自主权**：可以改正错听、专名和译文，调整说话人、齐声、断句、起止时间和主副轨，也可以补漏、删重、合并碎句或精简无意义的口语填充；注意不要把有意义的短回应、复述、情绪或同时发言一并删掉。你可以自行编写检查或渲染脚本并返工，没有修改配额，不为改而改。

---

## 二、高效精校建议（省时且避免误改）

1. **先读线索再听音**：优先根据 `overlap_hotspots` 和 `suspect_queue` 合并规划听音区间，避免对同一时间段重复切片听音；听不清或双人混音无法定夺时如实说明，不脑补原声未说出的台词。
2. **慎改高置信说话人**：未出现在 `borderline_scores` 且不带 `说话人待确认` 的主轨字幕已通过高分差声纹判定；仅当原声或明确语境反证时才改判，避免无据误改。改判确认后移除 `说话人待确认`（`Name` 留空；齐声保持 `齐声`；副轨保持 `重叠`）。
3. **全片一致与可读性**：通览 `entity_consistency`、`glossary.csv` 与 `dual_asr_diffs`，确保同一人名/听众昵称/曲名/活动名全片统一，清除残留悬空引号或碎片；优先延续原 `PlayResX/PlayResY` 与角色样式，除非实际渲染确有出界或主副轨相撞，否则不必批量重写字号。

---

## 三、交付要求

请保留原 `subtitles.ass` 不覆盖，在当前目录交付以下 **2 个文件**：

1. `subtitles.reviewed.ass`：完整可播放的 ASS 成片，延续原节目角色样式与双语顺序（`中文\N日文`），保持 `Layer 0`/`Layer 1` 垂直分离不重叠、无主轨时间冲突与 `<0.50s` 闪现句，使用 **UTF-8（含 BOM）与 CRLF** 换行。
2. `review_changelog.md`：简述重要修改及依据（附时间或原行号方便定位，不必逐条抄录机械微调）、仍不确定的疑点、实际听取的音频区间及执行的校验方式。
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
    label = style_speaker(cue["style"])
    if not label or label.casefold() == "default":
        return cue["name"] or "未知"
    return f"{label}(待确认)" if "待确认" in cue["name"] else label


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
) -> tuple[dict[str, Any], dict[int, dict[str, float]], dict[int, float], float]:
    for cand in (run_dir / "work/speaker_scores.npz", run_dir / "work/alignment/speaker_scores.npz"):
        if cand.is_file():
            npz_path = cand
            break
    else:
        duration_s = round(max((c["e_ms"] for c in cues), default=0) / 1000.0, 2)
        return {}, {}, {}, duration_s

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
    purity_by_cue: dict[int, float] = {}
    for cue in cues:
        i0 = max(0, int(round(cue["s_ms"] / 1000.0 / step)))
        i1 = min(len(scores), max(i0 + 1, int(round(cue["e_ms"] / 1000.0 / step))))
        if i0 >= len(scores):
            continue
        window = scores[i0:i1]
        mean = window.mean(axis=0)
        per_cue[cue["id"]] = {m: round(float(mean[k]), 3) for k, m in enumerate(members)}
        if len(members) >= 2 and len(window) > 0:
            winners = np.argmax(window, axis=1)
            counts = np.bincount(winners, minlength=len(members))
            purity_by_cue[cue["id"]] = round(float(counts.max()) / float(len(window)), 3)
    duration_s = round(len(scores) * step, 2)
    return meta_info, per_cue, purity_by_cue, duration_s


def _load_cue_speaker_review(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "work/reports/cue_speaker_review.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    raw_items = raw.get("candidates") if isinstance(raw.get("candidates"), list) else raw.get("changes")
    changes = []
    for item in raw_items or []:
        if not isinstance(item, dict):
            continue
        margins = item.get("margins")
        min_margin = min(margins) if isinstance(margins, list) and margins else item.get("min_margin")
        changes.append(
            {
                "id": item.get("main_index") or item.get("cue_id") or item.get("index"),
                "time": f"{_fmt_ms(int(item.get('start_ms') or 0))}-{_fmt_ms(int(item.get('end_ms') or 0))}",
                "from": str(item.get("current") or item.get("before") or item.get("original_speaker") or ""),
                "to": str(item.get("alternative") or item.get("after") or item.get("new_speaker") or ""),
                "orig_margin": round(float(item["original_margin"]), 4) if item.get("original_margin") is not None else None,
                "min_margin": round(float(min_margin), 4) if min_margin is not None else None,
            }
        )
    out: dict[str, Any] = {
        "status": str(raw.get("status") or "completed"),
        "checked": int(raw.get("checked") or 0),
        "applied": int(raw.get("applied") if raw.get("applied") is not None else raw.get("changed", len(changes))),
    }
    if changes:
        out["changes"] = changes[:30]
    return out


def _load_overlap_rescan_spans(run_dir: Path) -> list[tuple[int, int, str]]:
    for cand in (
        run_dir / "work/reports/overlap_rescan_report.json",
        run_dir / "stages/audio-openai/experiments/mimo-proofread/overlap_rescan_report.json",
        run_dir / "work/experiments/mimo-proofread/overlap_rescan_report.json",
    ):
        if not cand.is_file():
            continue
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = raw.get("windows") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        out: list[tuple[int, int, str]] = []
        for it in items or []:
            if not isinstance(it, dict):
                continue
            s_ms = int(it.get("start_ms", round(float(it.get("start_s", 0.0) or 0.0) * 1000)) or 0)
            e_ms = int(it.get("end_ms", round(float(it.get("end_s", 0.0) or 0.0) * 1000)) or 0)
            if e_ms > s_ms:
                out.append((s_ms, e_ms, "rescan_planned"))
        if out:
            return out
    return []


def _extract_speaker_anchors(
    cues: list[dict[str, Any]],
    spk_scores: dict[int, dict[str, float]],
    purity_by_cue: dict[int, float],
    l1_cues: list[dict[str, Any]],
    per_speaker: int = 4,
) -> dict[str, list[dict[str, Any]]]:
    by_spk: dict[str, list[tuple[float, dict[str, Any]]]] = defaultdict(list)
    for cue in cues:
        if cue["layer"] != 0 or cue["name"] in {"齐声", "说话人待确认"} or "待确认" in cue["name"]:
            continue
        dur = cue["e_ms"] - cue["s_ms"]
        if dur < 1800:
            continue
        if any(min(cue["e_ms"], o["e_ms"]) - max(cue["s_ms"], o["s_ms"]) > 0 for o in l1_cues):
            continue
        sc = spk_scores.get(cue["id"])
        if not sc:
            continue
        ranked = sorted(sc.items(), key=lambda kv: -kv[1])
        top_spk, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) >= 2 else 0.0
        margin = round(top_score - second_score, 3)
        lbl = style_speaker(cue["style"])
        if lbl and lbl != top_spk:
            continue
        purity = purity_by_cue.get(cue["id"], 1.0)
        if margin < 0.12 or purity < 0.90:
            continue
        rank_key = margin * 2.0 + top_score + min(dur, 6000) / 10000.0
        by_spk[top_spk].append(
            (
                rank_key,
                {
                    "id": cue["id"],
                    "time": f"{_fmt_ms(cue['s_ms'])}-{_fmt_ms(cue['e_ms'])}",
                    "s_ms": cue["s_ms"],
                    "e_ms": cue["e_ms"],
                    "margin": margin,
                    "score": top_score,
                },
            )
        )
    anchors: dict[str, list[dict[str, Any]]] = {}
    for spk in sorted(by_spk):
        chosen: list[dict[str, Any]] = []
        for _, item in sorted(by_spk[spk], key=lambda row: -row[0]):
            if any(abs(item["s_ms"] - prev["s_ms"]) < 15000 for prev in chosen):
                continue
            chosen.append(item)
            if len(chosen) >= per_speaker:
                break
        if chosen:
            chosen.sort(key=lambda item: item["s_ms"])
            anchors[spk] = chosen
    return anchors


def _build_overlap_hotspots(
    cues: list[dict[str, Any]],
    l1_cues: list[dict[str, Any]],
    spk_scores: dict[int, dict[str, float]],
    purity_by_cue: dict[int, float],
    rescan_spans: list[tuple[int, int, str]],
    dual_diff_ids: set[int],
    duration_s: float,
    max_hotspots: int = 12,
) -> list[dict[str, Any]]:
    """Cluster multi-speaker switches, dual-ASR divergences, rescan spans and L1 cues into 10-20s listening windows."""
    seeds: list[tuple[int, int, float, int | None, str]] = []
    for s_ms, e_ms, reason in rescan_spans:
        seeds.append((s_ms, e_ms, 5.0, None, reason))
    for cue in cues:
        cid = cue["id"]
        s_ms, e_ms = cue["s_ms"], cue["e_ms"]
        dur = max(0, e_ms - s_ms)
        if cue["layer"] == 1:
            seeds.append((s_ms, e_ms, 3.0, cid, "l1_overlay"))
            continue
        sc = spk_scores.get(cid)
        vals = sorted(sc.values(), reverse=True) if sc else []
        gap = (vals[0] - vals[1]) if len(vals) >= 2 else 1.0
        purity = purity_by_cue.get(cid, 1.0)
        if purity <= 0.72 and dur >= 900:
            w = 3.2 if cid in dual_diff_ids else 2.2
            seeds.append((s_ms, e_ms, w, cid, f"spk_switch(purity={purity:.2f})"))
        elif gap < 0.06 and cid in dual_diff_ids and dur >= 800:
            seeds.append((s_ms, e_ms, 2.8, cid, f"low_margin_dual_diff(gap={gap:.3f})"))
        elif _MIXED_INTERJECTION_RE.search(cue["ja"] or "") and dur >= 1800:
            seeds.append((s_ms, e_ms, 3.0, cid, "possible_overlap_mix"))
    if not seeds:
        return []
    seeds.sort(key=lambda row: (row[0], row[1]))
    clusters: list[dict[str, Any]] = []
    max_ms = int(round(max(duration_s, max((c["e_ms"] for c in cues), default=0) / 1000.0) * 1000))
    for s_ms, e_ms, weight, cid, reason in seeds:
        if clusters and s_ms - clusters[-1]["e_ms"] <= 4500 and (e_ms - clusters[-1]["s_ms"]) <= 18000:
            cur = clusters[-1]
            cur["e_ms"] = max(cur["e_ms"], e_ms)
            cur["score"] += weight
            if cid is not None and cid not in cur["cue_ids"]:
                cur["cue_ids"].append(cid)
            if reason not in cur["reasons"]:
                cur["reasons"].append(reason)
        else:
            clusters.append(
                {
                    "s_ms": s_ms,
                    "e_ms": e_ms,
                    "score": weight,
                    "cue_ids": [cid] if cid is not None else [],
                    "reasons": [reason],
                }
            )
    clusters.sort(key=lambda c: (-c["score"], c["s_ms"]))
    selected: list[dict[str, Any]] = []
    for cl in clusters:
        if len(selected) >= max_hotspots:
            break
        s_ms = max(0, cl["s_ms"] - 2500)
        e_ms = min(max_ms, cl["e_ms"] + 2500) if max_ms > 0 else cl["e_ms"] + 2500
        if e_ms - s_ms < 10000:
            pad = (10000 - (e_ms - s_ms)) // 2
            s_ms = max(0, s_ms - pad)
            e_ms = min(max_ms, e_ms + pad) if max_ms > 0 else e_ms + pad
        if e_ms - s_ms > 22000:
            e_ms = s_ms + 22000
        if any(min(e_ms, prev["e_ms"]) - max(s_ms, prev["s_ms"]) > 3000 for prev in selected):
            continue
        selected.append(
            {
                "time": f"{_fmt_ms(s_ms)}-{_fmt_ms(e_ms)}",
                "s_ms": s_ms,
                "e_ms": e_ms,
                "duration_s": round((e_ms - s_ms) / 1000.0, 2),
                "score": round(cl["score"], 2),
                "cue_ids": cl["cue_ids"][:12],
                "reasons": cl["reasons"][:6],
            }
        )
    selected.sort(key=lambda item: item["s_ms"])
    return selected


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


def _extract_entity_consistency(cues: list[dict[str, Any]], program: ProgramRules = GENERIC) -> list[dict[str, Any]]:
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
            if len(kana) < 2 or term in program.aliases or term in program.entity_exclusions:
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


def snapshot_glossary(work: Path, override: str | None, program: ProgramRules) -> None:
    """Freeze the selected CSV for both the initial ZIP and later clip-free downloads."""
    value = str(override or "").strip()
    source = Path(value) if value else program.glossary
    target = work / "export/review_glossary.csv"
    if value.lower() == "none" or not source or not source.is_file():
        target.write_bytes(b"group,source,target,note\n")
    elif source.suffix.lower() == ".csv":
        target.write_bytes(source.read_bytes())
    else:
        from modules.official.resources_llm.glossary import read_glossary

        entries = read_glossary(source)
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("group", "source", "target", "note"))
            writer.writerows((e.group, e.source, e.target, e.note) for e in entries)


def _resolve_glossary_path(run_dir: Path, glossary_path: Path | None, program: ProgramRules) -> Path | None:
    if glossary_path is not None and glossary_path.is_file():
        return glossary_path
    for cand in (
        run_dir / "work/export/review_glossary.csv",
        run_dir / "work/glossary.csv",
        run_dir / "glossary.csv",
        run_dir / "library/glossary.csv",
    ):
        if cand.is_file():
            return cand
    return program.glossary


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
    try:
        proj_meta = json.loads((run_dir / "work/project.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        proj_meta = {}
    program = program_rules(proj_meta.get("content_context"))
    resolved_glossary = _resolve_glossary_path(run_dir, glossary_path, program)
    styles, cues, title = _parse_ass_cues(resolved_ass)
    words = _load_secondary_words(run_dir)
    aligned_tokens, alignment_anomalies = _load_aligned_data(run_dir)
    spk_meta, spk_scores, purity_by_cue, duration_s = _load_speaker_scores(run_dir, cues)
    stage2_summary, stage2_notes = _load_stage2_evidence(run_dir)
    cue_speaker_review = _load_cue_speaker_review(run_dir)
    rescan_spans = _load_overlap_rescan_spans(run_dir)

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
        unison_hint = _UNISON_HINT_RE.search(ja) or any(word in ja for word in program.unison_hints)
        if unison_hint and (cue["name"] == "齐声" or "待确认" in cue["name"]) and dur >= 800:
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
        if _ASR_REPETITION_LOOP_RE.search(ja):
            pri += 4.2
            reasons.append("asr_repetition_loop")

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

    dual_diff_ids = {int(item["id"]) for item in dual_asr_diffs}
    speaker_anchors = _extract_speaker_anchors(cues, spk_scores, purity_by_cue, l1_cues)
    overlap_hotspots = _build_overlap_hotspots(
        cues, l1_cues, spk_scores, purity_by_cue, rescan_spans, dual_diff_ids, duration_s
    )

    members = [s for s in styles if style_speaker(s).casefold() not in {"", "default", "其他", "齐声"}]
    evidence = {
        "schema": "koeaxis-review-evidence/v2",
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
        "overlap_hotspots": overlap_hotspots,
        "speaker_anchors": speaker_anchors,
        "cue_speaker_review": cue_speaker_review,
        "suspect_queue": chosen_queue,
        "alignment_anomalies": alignment_anomalies,
        "borderline_scores": borderline_scores,
        "dual_asr_diffs": dual_asr_diffs,
        "entity_consistency": _extract_entity_consistency(cues, program),
        "program_memory_flags": _load_program_memory_flags(run_dir),
    }

    prompt_text = _REVIEW_PROMPT_MD

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("subtitles.ass", resolved_ass.read_bytes())
        zf.writestr(
            "evidence.json",
            (json.dumps(evidence, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        zf.writestr("glossary.csv", resolved_glossary.read_bytes() if resolved_glossary else b"group,source,target,note\n")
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
