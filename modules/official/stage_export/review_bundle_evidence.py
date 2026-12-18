"""Evidence extraction, speaker anchor selection, music detection, and overlap hotspot builders."""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from modules.official.common.program_rules import GENERIC, ProgramRules
from modules.official.common.text_utils import _ASR_REPETITION_LOOP_RE, to_kana_reading
from modules.official.stage_export.reference_diagnostic import speaker as style_speaker

_HONORIFIC_TERM_RE = re.compile(r"([ァ-ヴー]{2,12}|[ぁ-ん]{2,8}|[一-龥]{2,6})(?=さん|ちゃん|くん)")
_ROLE_NAME_RE = re.compile(r"([一-龥ァ-ヴー]{3,12}の)([一-龥ァ-ヴー]{2,6})(?=さん|ちゃん|くん)")
_LATIN_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9'\-]{2,20}\b")
_QUOTED_TERM_RE = re.compile(r"[『「《]([^』」》\n]{2,24})[』」》]")
_UNISON_HINT_RE = re.compile(r"(?:フレー|頑張れ|ありがと|こんばん|よろしく)")
_MIXED_INTERJECTION_RE = re.compile(r"(?:あ\s*そう|あ、そう|おおー|いえーい|イェーイ)")
_SONG_INTRO_RE = re.compile(
    r"(?:お聴きください|聴いてみましょう|聴いてもらいましょう|聴いていただきた|お送りします|お届けします|流してみましょう)"
)
_SONG_OUTRO_RE = re.compile(
    r"(?:お聴きいただい|聴いていただいているのは|お送りしました|お送りしたのは|お届けしました|お届けしたのは)"
)
_OWN_BAND_SONG_RE = re.compile(r"(?:私たちの曲|自分たちの曲|自分の曲|トゲナシトゲアリ)")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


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
        has_bilingual = r"\N" in raw_text
        zh, ja = raw_text.split(r"\N", 1) if has_bilingual else (raw_text, "")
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
                "has_bilingual": has_bilingual,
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


def _cue_english_ratio(text: str) -> float:
    cleaned = re.sub(r"\{[^}]*\}", "", str(text or "")).strip()
    if not cleaned:
        return 0.0
    letters = len(_ASCII_LETTER_RE.findall(cleaned))
    visible = len(re.sub(r"\s+", "", cleaned))
    return letters / max(1, visible)


def detect_music_segments(
    cues: list[dict[str, Any]],
    alignment_anomalies: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect sustained music/singing playback intervals from broadcast brackets & coarse alignment clusters."""
    l0_cues = sorted((c for c in cues if int(c.get("layer", 0)) == 0), key=lambda c: (c["s_ms"], c["e_ms"]))
    anomalies = sorted(
        (a for a in (alignment_anomalies or []) if isinstance(a, dict) and int(a.get("e_ms", 0)) > int(a.get("s_ms", 0))),
        key=lambda a: (int(a["s_ms"]), int(a["e_ms"])),
    )
    raw_spans: list[dict[str, Any]] = []

    def _clean_ja(cue: dict[str, Any]) -> str:
        return re.sub(r"\{[^}]*\}", "", str(cue.get("ja") or cue.get("text") or "")).strip()

    # Signal A: Broadcast song intro -> outro bracket (pair each outro with its nearest preceding intro)
    intro_indices = [i for i, c in enumerate(l0_cues) if _SONG_INTRO_RE.search(_clean_ja(c))]
    outro_indices = [i for i, c in enumerate(l0_cues) if _SONG_OUTRO_RE.search(_clean_ja(c))]
    for o_idx in outro_indices:
        outro_cue = l0_cues[o_idx]
        e_ms = int(outro_cue["s_ms"])
        matched_intro = None
        for i_idx in reversed(intro_indices):
            if i_idx >= o_idx:
                continue
            intro_cue = l0_cues[i_idx]
            span_ms = e_ms - int(intro_cue["e_ms"])
            if span_ms < 10000:
                continue
            if span_ms > 270000:
                break
            matched_intro = (i_idx, intro_cue)
            break
        if matched_intro is None:
            continue
        i_idx, intro_cue = matched_intro
        s_ms = int(intro_cue["e_ms"])
        if e_ms <= s_ms + 8000:
            continue
        inner = l0_cues[i_idx + 1 : o_idx]
        span_s = (e_ms - s_ms) / 1000.0
        cue_density = len(inner) / max(1.0, span_s)
        max_gap_ms = 0
        prev_t = s_ms
        for c in inner:
            max_gap_ms = max(max_gap_ms, int(c["s_ms"]) - prev_t)
            prev_t = max(prev_t, int(c["e_ms"]))
        max_gap_ms = max(max_gap_ms, e_ms - prev_t)
        inner_anomalies = [a for a in anomalies if int(a["e_ms"]) > s_ms and int(a["s_ms"]) < e_ms]
        en_cues = sum(1 for c in inner if _cue_english_ratio(_clean_ja(c)) >= 0.45)
        if inner_anomalies or cue_density < 0.35 or max_gap_ms >= 6000 or en_cues >= 2:
            intro_txt = _clean_ja(intro_cue)[:60]
            outro_txt = _clean_ja(outro_cue)[:60]
            if o_idx + 1 < len(l0_cues) and int(l0_cues[o_idx + 1]["s_ms"]) - int(outro_cue["e_ms"]) <= 1500:
                outro_txt = (outro_txt + " " + _clean_ja(l0_cues[o_idx + 1])[:40]).strip()[:80]
            reasons = ["broadcast_song_bracket"]
            if inner_anomalies:
                reasons.append(f"coarse_anomalies({len(inner_anomalies)})")
            if max_gap_ms >= 6000:
                reasons.append(f"instrumental_gap({max_gap_ms / 1000.0:.1f}s)")
            if en_cues >= 2:
                reasons.append(f"lyric_english({en_cues})")
            raw_spans.append(
                {
                    "s_ms": s_ms,
                    "e_ms": e_ms,
                    "reasons": reasons,
                    "intro_hint": intro_txt,
                    "outro_hint": outro_txt,
                    "own_band_hint": bool(_OWN_BAND_SONG_RE.search(intro_txt + " " + outro_txt)),
                }
            )

    # Signal B: Dense completed_coarse alignment anomaly clusters
    if anomalies:
        anom_clusters: list[list[dict[str, Any]]] = [[anomalies[0]]]
        for a in anomalies[1:]:
            if int(a["s_ms"]) - int(anom_clusters[-1][-1]["e_ms"]) <= 45000:
                anom_clusters[-1].append(a)
            else:
                anom_clusters.append([a])
        for cluster in anom_clusters:
            c_s = int(cluster[0]["s_ms"])
            c_e = int(cluster[-1]["e_ms"])
            if len(cluster) >= 2 or (c_e - c_s >= 10000 and any(
                _cue_english_ratio(_clean_ja(c)) >= 0.45 for c in l0_cues if int(c["e_ms"]) > c_s and int(c["s_ms"]) < c_e
            )):
                raw_spans.append(
                    {
                        "s_ms": c_s,
                        "e_ms": c_e,
                        "reasons": [f"coarse_alignment_cluster({len(cluster)})"],
                        "intro_hint": "",
                        "outro_hint": "",
                        "own_band_hint": False,
                    }
                )

    if not raw_spans:
        return []

    raw_spans.sort(key=lambda sp: (sp["s_ms"], sp["e_ms"]))
    merged: list[dict[str, Any]] = []
    for sp in raw_spans:
        if merged and sp["s_ms"] <= merged[-1]["e_ms"] + 12000:
            cur = merged[-1]
            cur["s_ms"] = min(cur["s_ms"], sp["s_ms"])
            cur["e_ms"] = max(cur["e_ms"], sp["e_ms"])
            for r in sp["reasons"]:
                if r not in cur["reasons"]:
                    cur["reasons"].append(r)
            if not cur["intro_hint"] and sp["intro_hint"]:
                cur["intro_hint"] = sp["intro_hint"]
            if not cur["outro_hint"] and sp["outro_hint"]:
                cur["outro_hint"] = sp["outro_hint"]
            cur["own_band_hint"] = bool(cur["own_band_hint"] or sp["own_band_hint"])
        else:
            merged.append(dict(sp))

    out: list[dict[str, Any]] = []
    for sp in merged:
        s_ms, e_ms = int(sp["s_ms"]), int(sp["e_ms"])
        if e_ms - s_ms < 10000:
            continue
        item: dict[str, Any] = {
            "time": f"{_fmt_ms(s_ms)}-{_fmt_ms(e_ms)}",
            "s_ms": s_ms,
            "e_ms": e_ms,
            "duration_s": round((e_ms - s_ms) / 1000.0, 2),
            "reasons": sp["reasons"][:6],
            "own_band_hint": bool(sp["own_band_hint"]),
        }
        if sp.get("intro_hint"):
            item["intro_hint"] = sp["intro_hint"]
        if sp.get("outro_hint"):
            item["outro_hint"] = sp["outro_hint"]
        out.append(item)
    return out


def _in_music_segments(s_ms: int, e_ms: int, music_segments: list[dict[str, Any]]) -> bool:
    mid = (s_ms + e_ms) // 2
    return any(int(ms["s_ms"]) <= mid <= int(ms["e_ms"]) for ms in music_segments)


def _build_overlap_hotspots(
    cues: list[dict[str, Any]],
    l1_cues: list[dict[str, Any]],
    spk_scores: dict[int, dict[str, float]],
    purity_by_cue: dict[int, float],
    rescan_spans: list[tuple[int, int, str]],
    dual_diff_ids: set[int],
    duration_s: float,
    max_hotspots: int = 12,
    *,
    alignment_anomalies: list[dict[str, Any]] | None = None,
    music_segments: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Cluster multi-speaker switches, dual-ASR divergences, rescan spans, L1 cues, and open-set talk bursts."""
    music_list = list(music_segments or [])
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

    # Open-set / single-speaker fallback signals when multi-speaker seeds are sparse
    if len(seeds) < 6:
        l0_cues = sorted((c for c in cues if c["layer"] == 0), key=lambda c: (c["s_ms"], c["e_ms"]))
        diff_cues = [c for c in l0_cues if c["id"] in dual_diff_ids and not _in_music_segments(c["s_ms"], c["e_ms"], music_list)]
        for idx, cur in enumerate(diff_cues):
            if idx + 1 < len(diff_cues) and diff_cues[idx + 1]["s_ms"] - cur["e_ms"] <= 10000:
                nxt = diff_cues[idx + 1]
                seeds.append((cur["s_ms"], nxt["e_ms"], 2.5, cur["id"], "dual_asr_diff_cluster"))
        # Rapid short-turn banter bursts (3+ consecutive <1.4s cues tightly packed outside music)
        run: list[dict[str, Any]] = []
        for cur in l0_cues:
            dur = cur["e_ms"] - cur["s_ms"]
            if dur < 1400 and not _in_music_segments(cur["s_ms"], cur["e_ms"], music_list):
                if not run or (cur["s_ms"] - run[-1]["e_ms"] <= 250 and cur["e_ms"] - run[0]["s_ms"] <= 6000):
                    run.append(cur)
                else:
                    if len(run) >= 3:
                        seeds.append((run[0]["s_ms"], run[-1]["e_ms"], 2.1, run[0]["id"], f"rapid_turn_burst({len(run)})"))
                    run = [cur]
            else:
                if len(run) >= 3:
                    seeds.append((run[0]["s_ms"], run[-1]["e_ms"], 2.1, run[0]["id"], f"rapid_turn_burst({len(run)})"))
                run = []
        if len(run) >= 3:
            seeds.append((run[0]["s_ms"], run[-1]["e_ms"], 2.1, run[0]["id"], f"rapid_turn_burst({len(run)})"))
        # Pending-speaker clusters outside music segments
        pending_cues = [
            c for c in l0_cues
            if "待确认" in str(c.get("name") or "") and not _in_music_segments(c["s_ms"], c["e_ms"], music_list)
        ]
        for idx, cur in enumerate(pending_cues):
            if idx + 1 < len(pending_cues) and pending_cues[idx + 1]["s_ms"] - cur["e_ms"] <= 10000:
                nxt = pending_cues[idx + 1]
                seeds.append((cur["s_ms"], nxt["e_ms"], 1.9, cur["id"], "pending_spk_cluster"))
        # Non-music alignment anomalies
        for anom in alignment_anomalies or []:
            a_s, a_e = int(anom.get("s_ms", 0)), int(anom.get("e_ms", 0))
            if a_e > a_s and not _in_music_segments(a_s, a_e, music_list):
                seeds.append((a_s, a_e, 2.2, None, "alignment_anomaly"))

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
    role_prefix_hits: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for cue in cues:
        ja, zh = cue["ja"], cue["zh"]
        if not ja or not zh:
            continue
        for m in _ROLE_NAME_RE.finditer(ja):
            prefix, person = m.group(1), m.group(2)
            role_prefix_hits[(prefix, person[0])].append(
                {"id": cue["id"], "term": person, "ja": ja, "zh": zh}
            )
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
    for (prefix, first_ch), items in sorted(role_prefix_hits.items(), key=lambda kv: -len(kv[1])):
        forms = sorted({it["term"] for it in items})
        if len(forms) >= 2:
            out.append(
                {
                    "kana": f"{prefix}{first_ch}*",
                    "ja_forms": forms,
                    "occurrences": [{"id": it["id"], "ja": it["ja"], "zh": it["zh"]} for it in items[:15]],
                }
            )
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

