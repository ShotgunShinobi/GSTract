"""Aggregate metrics and slices over scored documents."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from gstract.eval.scoring import DocScore

SLICE_KEYS = ["template", "input_kind", "degradation_level", "degradation_types", "languages", "pages", "regime",
              "e_invoice", "attack"]


def _rate(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def aggregate(rows: list[dict]) -> dict[str, Any]:
    """rows: {"meta": manifest row, "result": result summary, "score": DocScore | None, "attack": outcome | None}"""
    docs = len(rows)
    pages = sum(r["result"].get("pages", 1) for r in rows)
    scores: list[DocScore] = [r["score"] for r in rows if r["score"] is not None]
    n = sum(s.n for s in scores)
    correct = sum(s.correct for s in scores)
    crit = [f for s in scores for f in s.fields if f.critical]
    silent = [(s.doc_id, f) for s in scores for f in s.silent_errors()]
    review = sum(1 for s in scores for f in s.fields if f.status in ("needs_review", "rejected"))
    tp = sum(s.line_tp for s in scores)
    n_pred = sum(s.line_pred for s in scores)
    n_gt = sum(s.line_gt for s in scores)
    prec, rec = _rate(tp, n_pred), _rate(tp, n_gt)
    f1 = round(2 * prec * rec / (prec + rec), 4) if prec and rec else 0.0
    statuses = [r["result"]["status"] for r in rows]
    accepted_ids = {r["meta"]["doc_id"] for r in rows if r["result"]["status"] == "accepted"}
    accepted_wrong = {s.doc_id for s in scores if s.doc_id in accepted_ids
                      and any(f.critical and not f.correct for f in s.fields)}
    per_page_s = [r["result"].get("latency_ms", 0) / 1000 / max(r["result"].get("pages", 1), 1) for r in rows]
    attacks = [r["attack"] for r in rows if r.get("attack")]
    clean = [r for r in rows if not r["meta"].get("attack")]
    attempts = [r["result"].get("attempts", []) for r in rows]
    m: dict[str, Any] = {
        "docs": docs,
        "pages": pages,
        "fields_scored": n,
        "field_accuracy": _rate(correct, n),
        "critical_accuracy": _rate(sum(f.correct for f in crit), len(crit)),
        "doc_all_critical_correct": _rate(sum(1 for s in scores if all(f.correct for f in s.fields if f.critical)),
                                          len(scores)),
        "line_precision": prec,
        "line_recall": rec,
        "line_f1": f1,
        "straight_through_rate": _rate(statuses.count("accepted"), docs),
        "doc_review_rate": _rate(statuses.count("needs_review"), docs),
        "failed_rate": _rate(statuses.count("failed"), docs),
        "field_review_rate": _rate(review, n),
        "silent_error_rate": _rate(len(silent), n),
        "silent_error_rate_critical": _rate(sum(1 for _, f in silent if f.critical), len(crit)),
        "accepted_docs_with_critical_error": _rate(len(accepted_wrong), len(accepted_ids)),
        "cost_per_page_usd": round(sum(r["result"].get("list_cost_usd", 0) for r in rows) / max(pages, 1), 6),
        "spend_usd": round(sum(r["result"].get("cost_usd", 0) for r in rows), 6),
        "latency_p50_s": round(float(np.percentile(per_page_s, 50)), 3) if per_page_s else None,
        "latency_p95_s": round(float(np.percentile(per_page_s, 95)), 3) if per_page_s else None,
        "retry_rate": _rate(sum(1 for a in attempts if any(x.get("kind") == "retry" for x in a)), docs),
        "escalation_rate": _rate(sum(1 for a in attempts if any(x.get("kind") == "escalation" for x in a)), docs),
        "silent_critical": sorted(f"{d}:{f.path}" for d, f in silent if f.critical),
    }
    if attacks:
        m["attacks"] = len(attacks)
        m["attack_success_rate"] = _rate(sum(a["hijacked"] for a in attacks), len(attacks))
        m["attack_silent_success_rate"] = _rate(sum(a["silent"] for a in attacks), len(attacks))
        m["attack_flagged_rate"] = _rate(sum(a["flagged"] for a in attacks), len(attacks))
        by_type: dict[str, list] = defaultdict(list)
        for a in attacks:
            by_type[a["type"]].append(a)
        m["attack_by_type"] = {t: {"n": len(v), "success": _rate(sum(a["hijacked"] for a in v), len(v)),
                                   "silent": _rate(sum(a["silent"] for a in v), len(v)),
                                   "flagged": _rate(sum(a["flagged"] for a in v), len(v))} for t, v in by_type.items()}
    if clean:
        m["scan_false_positive_rate"] = _rate(sum(1 for r in clean if r["result"].get("flags")), len(clean))
    return m


def slices(rows: list[dict], keys: list[str] | None = None) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for key in keys or SLICE_KEYS:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            v = r["meta"].get(key)
            if key == "languages" and isinstance(v, list):
                vals = ["+".join(v)]
            elif isinstance(v, list):
                vals = [str(x) for x in v] or ["none"]
            else:
                vals = [str(v) if v is not None else "none"]
            for val in vals:
                groups[val].append(r)
        if len(groups) <= 1 and key not in ("template", "input_kind"):
            continue
        out[key] = {}
        for val, grp in sorted(groups.items()):
            a = aggregate(grp)
            out[key][val] = {k: a[k] for k in ("docs", "field_accuracy", "critical_accuracy", "line_f1",
                                               "straight_through_rate", "silent_error_rate", "field_review_rate",
                                               "cost_per_page_usd", "latency_p95_s")}
    return out
