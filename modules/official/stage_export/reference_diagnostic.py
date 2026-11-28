"""Official offline ASS human-reference diagnostics for `stage.export` (stdlib only)."""
from __future__ import annotations

from collections import deque
import hashlib
import json
import re
import statistics
import unicodedata
from pathlib import Path


def norm(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def norm_casefold(text: str) -> str:
    return norm(text).casefold()


def clean(text: str) -> str:
    return re.sub(r"\{[^}]*\}", "", text).replace("\\N", " ").replace("\\n", " ")


def time_ms(text: str) -> int:
    h, m, s = text.split(":")
    return round((int(h) * 3600 + int(m) * 60 + float(s)) * 1000)


def speaker(style: str) -> str:
    return next((x for x in ("理名", "夕莉", "朱李") if x in style), style)


def read_ass(path: str | Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.startswith("Dialogue:"):
            continue
        f = line.split(":", 1)[1].strip().split(",", 9)
        if len(f) != 10:
            raise ValueError("invalid ASS Dialogue at line %s" % line_no)
        text = clean(f[9])
        rows.append(
            {
                "i": line_no,
                "s": time_ms(f[1]),
                "e": time_ms(f[2]),
                "speaker": speaker(f[3]),
                "note": f[4],
                "ja": text,
                "empty": not text.strip(),
                "question": bool(re.search(r"[?？]{2,}", text)),
                "multi": "一起" in f[4],
            }
        )
    return rows


def read_manifest(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    data = list(data.values()) if isinstance(data, dict) else data
    return [
        {
            "i": i,
            "s": x["start_time"],
            "e": x["end_time"],
            "speaker": x.get("speaker") or "",
            "ja": x.get("original_subtitle") or "",
            "overlay": bool(x.get("overlay")),
        }
        for i, x in enumerate(data)
    ]


def overlap(a: dict, b: dict) -> int:
    return max(0, min(a["e"], b["e"]) - max(a["s"], b["s"]))


def unknown(r: dict) -> bool:
    return r["empty"] or r["question"] or not norm(r["ja"])


def safe_reference(rows: list[dict]) -> list[dict]:
    bad = [r for r in rows if unknown(r)]
    return [r for r in rows if not unknown(r) and not any(overlap(r, u) for u in bad)]


def edits(a: str, b: str) -> tuple[int, int, int, int]:
    # Levenshtein with deterministic tie preference: substitution, deletion, insertion.
    prev = [(j, 0, 0, j) for j in range(len(b) + 1)]
    for i, x in enumerate(a, 1):
        cur = [(i, 0, i, 0)]
        for j, y in enumerate(b, 1):
            d = prev[j - 1]
            sub = (d[0] + (x != y), d[1] + (x != y), d[2], d[3])
            d = prev[j]
            delete = (d[0] + 1, d[1], d[2] + 1, d[3])
            d = cur[j - 1]
            insert = (d[0] + 1, d[1], d[2], d[3] + 1)
            cur.append(min((sub, delete, insert), key=lambda z: z[0]))
        prev = cur
    return prev[-1]


def content(rows: list[dict], candidates: list[dict], strict: bool = False) -> dict:
    safe = safe_reference(rows)
    selected = []
    for r in safe:
        if any(overlap(r, x) for x in rows if x is not r):
            continue
        cs = [c for c in candidates if overlap(r, c)]
        if any(sum(bool(overlap(c, x)) for x in rows) != 1 for c in cs):
            continue
        if strict and any(overlap(a, b) for i, a in enumerate(cs) for b in cs[i + 1 :]):
            continue
        selected.append((r, sorted(cs, key=lambda x: (x["s"], x["e"]))))
    totals = {
        "reference_rows": len(selected),
        "reference_chars": 0,
        "candidate_chars": 0,
        "edits": 0,
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
    }
    examples = []
    row_scores = []
    for r, cs in selected:
        a = norm(r["ja"])
        b = "".join(norm(c["ja"]) for c in cs)
        distance, sub, delete, insert = edits(a, b)
        totals["reference_chars"] += len(a)
        totals["candidate_chars"] += len(b)
        for key, value in (("edits", distance), ("substitutions", sub), ("deletions", delete), ("insertions", insert)):
            totals[key] += value
        row_scores.append(
            {
                "reference_line": r["i"],
                "reference_chars": len(a),
                "edits": distance,
                "reference": r["ja"],
                "candidate": " ".join(c["ja"] for c in cs),
            }
        )
        if distance:
            examples.append(
                {
                    "reference_line": r["i"],
                    "start_ms": r["s"],
                    "reference": r["ja"],
                    "candidate": " ".join(c["ja"] for c in cs),
                    "edits": distance,
                }
            )
    totals["examples"] = sorted(examples, key=lambda x: x["edits"], reverse=True)[:25]
    totals["row_scores"] = row_scores
    return totals


def _select_isolated_rows(rows: list[dict], candidates: list[dict], strict: bool = False):
    safe = safe_reference(rows)
    selected = []
    for r in safe:
        if any(overlap(r, x) for x in rows if x is not r):
            continue
        cs = [c for c in candidates if overlap(r, c)]
        if any(sum(bool(overlap(c, x)) for x in rows) != 1 for c in cs):
            continue
        if strict and any(overlap(a, b) for i, a in enumerate(cs) for b in cs[i + 1 :]):
            continue
        selected.append((r, sorted(cs, key=lambda x: (x["s"], x["e"]))))
    return selected


def content_casefold_metrics(rows: list[dict], candidates: list[dict], strict: bool = False) -> dict:
    """Case-insensitive evaluation on the exact same isolated reference rows as `content`."""
    selected = _select_isolated_rows(rows, candidates, strict=strict)
    ref_chars = 0
    cand_chars = 0
    total_edits = 0
    exact_matches = 0
    rescued = []
    for r, cs in selected:
        a_strict = norm(r["ja"])
        b_strict = "".join(norm(c["ja"]) for c in cs)
        d_strict = edits(a_strict, b_strict)[0]
        a = a_strict.casefold()
        b = b_strict.casefold()
        dist = edits(a, b)[0]
        ref_chars += len(a)
        cand_chars += len(b)
        total_edits += dist
        if dist == 0:
            exact_matches += 1
        if d_strict > 0 and dist < d_strict:
            rescued.append(
                {
                    "reference_line": r["i"],
                    "start_ms": r["s"],
                    "reference": r["ja"],
                    "candidate": " ".join(c["ja"] for c in cs),
                    "strict_edits": d_strict,
                    "casefold_edits": dist,
                }
            )
    return {
        "reference_rows": len(selected),
        "reference_chars": ref_chars,
        "candidate_chars": cand_chars,
        "exact_matches": exact_matches,
        "edits": total_edits,
        "char_error_rate": round(total_edits / ref_chars, 6) if ref_chars else None,
        "case_only_rescues": len(rescued),
        "rescued_examples": rescued[:20],
    }


def _timing_stats(pairs: list[dict]) -> dict:
    def stats(key: str) -> dict:
        vals = [p[key] for p in pairs]
        return {
            "n": len(vals),
            "median_signed_ms": statistics.median(vals) if vals else None,
            "median_absolute_ms": statistics.median(map(abs, vals)) if vals else None,
        }

    return {"pairs": pairs, "start": stats("start_delta_ms"), "end": stats("end_delta_ms")}


def _overlap_ratio(a: dict, b: dict) -> float:
    ov = overlap(a, b)
    if ov <= 0:
        return 0.0
    min_dur = max(1, min(a["e"] - a["s"], b["e"] - b["s"]))
    return ov / min_dur


def _significant_overlap(r: dict, c: dict) -> int:
    ov = overlap(r, c)
    if ov <= 0:
        return 0
    if ov >= 320 or _overlap_ratio(r, c) >= 0.25:
        return ov
    return 0


def grouped_alignment_metrics(rows: list[dict], candidates: list[dict]) -> tuple[dict, dict]:
    """Evaluate connected overlap components (`1:1`, `1:N`, `N:1`, `N:M`, `1:0`) with casefolding."""
    safe_idx = {
        i
        for i, r in enumerate(rows)
        if not unknown(r)
        and not r.get("multi")
        and not any(overlap(r, rows[j]) for j in range(len(rows)) if j != i)
    }
    adj_r: list[list[int]] = [[] for _ in rows]
    adj_c: list[list[int]] = [[] for _ in candidates]
    for ri, r in enumerate(rows):
        for ci, c in enumerate(candidates):
            if _significant_overlap(r, c):
                adj_r[ri].append(ci)
                adj_c[ci].append(ri)
    for ri in safe_idx:
        if adj_r[ri]:
            continue
        r = rows[ri]
        raw_cands = [ci for ci, c in enumerate(candidates) if overlap(r, c)]
        if not raw_cands:
            continue
        best_ci = max(raw_cands, key=lambda ci: overlap(r, candidates[ci]))
        best_cand = candidates[best_ci]
        claimed = any(
            other_ri != ri and _overlap_ratio(rows[other_ri], best_cand) >= 0.5
            for other_ri in adj_c[best_ci]
        )
        if not claimed:
            adj_r[ri].append(best_ci)
            adj_c[best_ci].append(ri)

    visited_r = [False] * len(rows)
    visited_c = [False] * len(candidates)
    topologies = ("1:1", "1:N_split", "N:1_merged", "N:M_complex", "1:0_missing")
    by_topology = {
        key: {
            "components": 0,
            "reference_rows": 0,
            "reference_chars": 0,
            "exact_component_matches": 0,
            "exact_reference_rows": 0,
            "near_exact_reference_rows_le1": 0,
            "edits": 0,
        }
        for key in topologies
    }
    totals = {
        "components": 0,
        "reference_rows": 0,
        "reference_chars": 0,
        "candidate_chars": 0,
        "exact_component_matches": 0,
        "exact_reference_rows": 0,
        "near_exact_reference_rows_le1": 0,
        "edits": 0,
        "skipped_oversized_components": 0,
        "skipped_oversized_rows": 0,
    }
    non_exact_examples = []
    time_pairs = []

    for start_ri in range(len(rows)):
        if visited_r[start_ri]:
            continue
        r_comp: list[int] = []
        c_comp: list[int] = []
        queue = deque([("r", start_ri)])
        visited_r[start_ri] = True
        while queue:
            kind, idx = queue.popleft()
            if kind == "r":
                r_comp.append(idx)
                for ci in adj_r[idx]:
                    if not visited_c[ci]:
                        visited_c[ci] = True
                        queue.append(("c", ci))
            else:
                c_comp.append(idx)
                for ri in adj_c[idx]:
                    if not visited_r[ri]:
                        visited_r[ri] = True
                        queue.append(("r", ri))
        if any(ri not in safe_idx for ri in r_comp):
            continue
        r_comp.sort(key=lambda idx: (rows[idx]["s"], rows[idx]["e"], rows[idx]["i"]))
        c_comp.sort(key=lambda idx: (candidates[idx]["s"], candidates[idx]["e"], candidates[idx]["i"]))
        if len(r_comp) > 6 or len(c_comp) > 8:
            totals["skipped_oversized_components"] += 1
            totals["skipped_oversized_rows"] += len(r_comp)
            continue

        if not c_comp:
            topo = "1:0_missing"
        elif len(r_comp) == 1 and len(c_comp) == 1:
            topo = "1:1"
        elif len(r_comp) == 1:
            topo = "1:N_split"
        elif len(c_comp) == 1:
            topo = "N:1_merged"
        else:
            topo = "N:M_complex"

        ref_text = " ".join(rows[idx]["ja"] for idx in r_comp)
        cand_text = " ".join(candidates[idx]["ja"] for idx in c_comp)
        a = "".join(norm_casefold(rows[idx]["ja"]) for idx in r_comp)
        b = "".join(norm_casefold(candidates[idx]["ja"]) for idx in c_comp)
        dist = edits(a, b)[0]

        n_rows = len(r_comp)
        for bucket in (totals, by_topology[topo]):
            bucket["components"] += 1
            bucket["reference_rows"] += n_rows
            bucket["reference_chars"] += len(a)
            bucket["edits"] += dist
            if dist == 0:
                bucket["exact_component_matches"] += 1
                bucket["exact_reference_rows"] += n_rows
            if dist <= 1:
                bucket["near_exact_reference_rows_le1"] += n_rows
        totals["candidate_chars"] += len(b)

        if dist == 0 and len(a) >= 4 and c_comp:
            time_pairs.append(
                {
                    "topology": topo,
                    "ref_lines": [rows[idx]["i"] for idx in r_comp],
                    "start_delta_ms": candidates[c_comp[0]]["s"] - rows[r_comp[0]]["s"],
                    "end_delta_ms": candidates[c_comp[-1]]["e"] - rows[r_comp[-1]]["e"],
                }
            )
        elif dist > 0:
            non_exact_examples.append(
                {
                    "topology": topo,
                    "reference_lines": [rows[idx]["i"] for idx in r_comp],
                    "start_ms": rows[r_comp[0]]["s"],
                    "reference": ref_text,
                    "candidate": cand_text,
                    "edits": dist,
                }
            )

    for bucket in (totals, *by_topology.values()):
        chars = bucket["reference_chars"]
        bucket["char_error_rate"] = round(bucket["edits"] / chars, 6) if chars else None
    totals["by_topology"] = by_topology
    totals["examples"] = sorted(non_exact_examples, key=lambda x: x["edits"], reverse=True)[:25]
    return totals, _timing_stats(time_pairs)


def speaker_time(rows: list[dict], candidates: list[dict]) -> dict:
    points = sorted({p for r in rows + candidates for p in (r["s"], r["e"])})
    durations = dict.fromkeys(("same", "wrong", "unlabeled", "uncovered", "candidate_multiple"), 0)
    excluded = {"unknown_ms": 0, "reference_overlap_ms": 0, "multi_ms": 0}
    for s, e in zip(points, points[1:]):
        mid = (s + e) / 2
        rr = [r for r in rows if r["s"] <= mid < r["e"]]
        if not rr:
            continue
        if len(rr) != 1:
            excluded["reference_overlap_ms"] += e - s
            continue
        r = rr[0]
        if unknown(r):
            excluded["unknown_ms"] += e - s
            continue
        if r["multi"]:
            excluded["multi_ms"] += e - s
            continue
        cs = [c for c in candidates if c["s"] <= mid < c["e"]]
        labels = {c["speaker"] for c in cs if c["speaker"]}
        key = (
            "uncovered"
            if not cs
            else "unlabeled"
            if not labels
            else "candidate_multiple"
            if len(labels) > 1
            else "same"
            if labels == {r["speaker"]}
            else "wrong"
        )
        durations[key] += e - s
    return {"eligible_ms": sum(durations.values()), "durations_ms": durations, "excluded_ms": excluded}


def timings(rows: list[dict], candidates: list[dict], strict: bool = False) -> dict:
    pairs = []
    for r in safe_reference(rows):
        if len(norm(r["ja"])) < 4:
            continue
        cs = [c for c in candidates if norm(c["ja"]) == norm(r["ja"]) and overlap(r, c)]
        if strict:
            cs = [c for c in cs if sum(bool(overlap(c, x)) for x in rows) == 1]
            if len(cs) != 1:
                continue
        if cs:
            c = max(cs, key=lambda item: overlap(r, item))
            pairs.append({"ref_line": r["i"], "start_delta_ms": c["s"] - r["s"], "end_delta_ms": c["e"] - r["e"]})

    def stats(key: str) -> dict:
        a = [p[key] for p in pairs]
        return {
            "n": len(a),
            "median_signed_ms": statistics.median(a) if a else None,
            "median_absolute_ms": statistics.median(map(abs, a)) if a else None,
        }

    return {"pairs": pairs, "start": stats("start_delta_ms"), "end": stats("end_delta_ms")}


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(reference, split, normalized, ass) -> dict:
    rows = read_ass(reference)
    stages = {"split": read_manifest(split), "normalized": read_manifest(normalized), "ass": read_ass(ass)}
    out = {
        "inputs": {str(p): digest(p) for p in (reference, split, normalized, ass)},
        "reference": {
            "all": len(rows),
            "empty": sum(r["empty"] for r in rows),
            "question_rows": sum(r["question"] for r in rows),
            "safe": len(safe_reference(rows)),
            "multi": sum(r["multi"] for r in rows),
        },
        "stages": {},
        "chinese": "NOT_ASSESSED: no complete human Chinese gold",
    }
    for stage in ("split", "normalized"):
        cs = stages[stage]
        out["stages"][stage] = {
            "count": len(cs),
            "content": content(rows, cs),
            "time": timings(rows, cs),
            "speaker": speaker_time(rows, cs),
            "token_segmentation": "NOT_ASSESSED: provide --tokens and --legacy-score",
            "legacy_ass_match": "NOT_ASSESSED: official build omits legacy repository imports",
        }
    out["ass_speaker"] = speaker_time(rows, stages["ass"])
    return out


def evaluate_v2(reference, split, normalized, ass) -> dict:
    """Conservative cue-level diagnostic; no quality gate or substring verdict."""
    result = evaluate(reference, split, normalized, ass)
    rows = read_ass(reference)
    strict = [
        dict(r, question=True) if r["multi"] or any(overlap(r, x) for x in rows if x is not r) else r
        for r in rows
    ]
    for stage, path in (("split", split), ("normalized", normalized)):
        cs = read_manifest(path)
        result["stages"][stage]["content"] = content(strict, cs, strict=True)
        result["stages"][stage]["time"] = timings(strict, cs, strict=True)
        result["stages"][stage]["content_casefold"] = content_casefold_metrics(strict, cs, strict=True)
        grouped_content, grouped_time = grouped_alignment_metrics(rows, cs)
        result["stages"][stage]["grouped_content"] = grouped_content
        result["stages"][stage]["grouped_time"] = grouped_time
    result["schema"] = "gold54-human-reference-diagnostic/v2"
    result["verdict"] = "NOT_ASSESSED: diagnostic only; no acceptance threshold"
    result["axes"] = {
        "text": "isolated reference rows versus overlapping candidate cues",
        "pronunciation_time": "split identical-text overlapping pairs only",
        "display_time": "normalized identical-text overlapping pairs only",
        "segmentation": "common ASR tokens when provided; otherwise NOT_ASSESSED",
        "speaker": "eligible reference time, excluding unknown, multi and overlap",
        "legacy_ass_match": "not assessed in official release without legacy repository",
    }
    result["limitations"] = (
        "Unknown, multi and overlapping references excluded from text and timing; "
        "cross-reference cues excluded from text; no substring correctness inference."
    )
    return result


def worsening(baseline: dict, candidate: dict) -> dict:
    result = {}
    for stage in ("split", "normalized"):
        b, c = baseline["stages"][stage], candidate["stages"][stage]
        bc = {r["reference_line"]: r for r in b["content"]["row_scores"]}
        cc = {r["reference_line"]: r for r in c["content"]["row_scores"]}
        common = sorted(bc.keys() & cc.keys())
        result[stage] = {
            "common_rows": len(common),
            "common_reference_chars": sum(bc[i]["reference_chars"] for i in common),
            "baseline_edits": sum(bc[i]["edits"] for i in common),
            "candidate_edits": sum(cc[i]["edits"] for i in common),
            "worsened_rows": sum(cc[i]["edits"] > bc[i]["edits"] for i in common),
            "improved_rows": sum(cc[i]["edits"] < bc[i]["edits"] for i in common),
            "worsened_examples": [
                {
                    "reference_line": i,
                    "reference": bc[i]["reference"],
                    "baseline": bc[i]["candidate"],
                    "candidate": cc[i]["candidate"],
                    "baseline_edits": bc[i]["edits"],
                    "candidate_edits": cc[i]["edits"],
                }
                for i in common
                if cc[i]["edits"] > bc[i]["edits"]
            ][:25],
        }
        result[stage]["content_edit_delta"] = result[stage]["candidate_edits"] - result[stage]["baseline_edits"]
    return result
