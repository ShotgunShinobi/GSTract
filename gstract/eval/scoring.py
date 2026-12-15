"""Per-document scoring against ground truth.

- IDs, codes and dates: exact after normalisation.
- Amounts: within Rs 1 (null and 0 are the same for amounts: "no IGST" may be printed as 0.00 or left out).
- Names, addresses, descriptions, amount in words: normalised edit similarity >= 0.9.
- Line items: Hungarian matching of predicted to true lines, then line fields score through the match.

Scored fields are every field the ground truth has a value for, plus every critical field (so a hallucinated
IGST on an intra-state invoice counts as an error).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from gstract.normalize import norm_id, to_date_iso
from gstract.result import ExtractionResult, FieldResult
from gstract.schema import (
    CRITICAL_FIELDS,
    HEADER_FIELDS,
    LINE_FIELDS,
    PARTY_FIELDS,
    TOTAL_FIELDS,
    Invoice,
    field_kind,
)

AMOUNT_TOL = 1.0
TEXT_SIM = 0.9
LINE_MATCH = 0.75  # share of a line's key fields that must be right for the line to count in line-item F1
LINE_KEY_FIELDS = ("description", "hsn_sac", "quantity", "rate", "taxable_value", "gst_rate")


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[,;]+", ",", s)).strip().lower()


def value_correct(path: str, pred: Any, gt: Any) -> bool:
    kind = field_kind(path)
    if kind == "amount":
        p = 0.0 if pred is None else pred
        g = 0.0 if gt is None else gt
        try:
            return abs(float(p) - float(g)) <= (0.011 if path.endswith(("gst_rate", "quantity")) else AMOUNT_TOL)
        except (TypeError, ValueError):
            return False
    if gt is None or pred is None:
        return gt is None and pred is None
    if path.endswith("invoice_date"):
        return to_date_iso(str(pred)) == to_date_iso(str(gt))
    if isinstance(gt, bool) or isinstance(pred, bool):
        return bool(pred) == bool(gt)
    if kind == "id":
        return norm_id(str(pred)) == norm_id(str(gt))
    return Levenshtein.normalized_similarity(_ws(str(pred)), _ws(str(gt))) >= TEXT_SIM


@dataclass
class FieldScore:
    path: str
    gt: Any
    pred: Any
    correct: bool
    status: str  # accepted | needs_review | rejected | missing
    confidence: float
    critical: bool
    decided_by: str | None = None
    page: int | None = None
    bbox: list[float] | None = None


@dataclass
class DocScore:
    doc_id: str
    fields: list[FieldScore] = field(default_factory=list)
    line_tp: int = 0
    line_pred: int = 0
    line_gt: int = 0

    @property
    def n(self) -> int:
        return len(self.fields)

    @property
    def correct(self) -> int:
        return sum(f.correct for f in self.fields)

    def silent_errors(self) -> list[FieldScore]:
        return [f for f in self.fields if not f.correct and f.status == "accepted"]

    def to_json(self) -> dict:
        return {"doc_id": self.doc_id, "line_tp": self.line_tp, "line_pred": self.line_pred, "line_gt": self.line_gt,
                "fields": [f.__dict__ for f in self.fields]}

    @classmethod
    def from_json(cls, d: dict) -> DocScore:
        return cls(d["doc_id"], [FieldScore(**f) for f in d["fields"]], d["line_tp"], d["line_pred"], d["line_gt"])


def _line_values(inv: Invoice, i: int) -> dict[str, Any]:
    li = inv.line_items[i]
    return {f: getattr(li, f) for f in LINE_FIELDS}


def match_lines(pred: Invoice, gt: Invoice) -> list[tuple[int, int, float]]:
    """Hungarian assignment of predicted lines to true lines by share of matching fields."""
    n_p, n_g = len(pred.line_items), len(gt.line_items)
    if not n_p or not n_g:
        return []
    sim = np.zeros((n_g, n_p))
    for g in range(n_g):
        gv = _line_values(gt, g)
        keys = [k for k, v in gv.items() if v is not None]
        for p in range(n_p):
            pv = _line_values(pred, p)
            ok = sum(value_correct(f"line_items[0].{k}", pv[k], gv[k]) for k in keys)
            sim[g, p] = ok / max(len(keys), 1)
    rows, cols = linear_sum_assignment(-sim)
    return [(int(g), int(p), float(sim[g, p])) for g, p in zip(rows, cols, strict=True) if sim[g, p] > 0]


def score(result: ExtractionResult, gt: Invoice, gt_evidence: dict | None = None) -> DocScore:
    pred = _invoice(result)
    fields = result.fields
    out = DocScore(result.document_id)

    def add(path: str, pred_path: str | None, p: Any, g: Any) -> None:
        fr: FieldResult | None = fields.get(pred_path) if pred_path else None
        status = fr.status if fr is not None else "missing"
        if result.status == "failed":
            status = "missing"
        out.fields.append(FieldScore(
            path=path, gt=g, pred=p, correct=value_correct(path, p, g), status=status,
            confidence=fr.confidence if fr else 0.0, critical=path in CRITICAL_FIELDS,
            decided_by=fr.decided_by if fr else None, page=fr.page if fr else None, bbox=fr.bbox if fr else None))

    scalar = list(HEADER_FIELDS) + [f"{p}.{f}" for p in ("supplier", "recipient") for f in PARTY_FIELDS] + \
        [f"totals.{f}" for f in TOTAL_FIELDS]
    gflat = _flat(gt)
    pflat = _flat(pred)
    for path in scalar:
        g = gflat.get(path)
        if g is None and path not in CRITICAL_FIELDS:
            continue
        add(path, path, pflat.get(path), g)
    matches = match_lines(pred, gt)
    by_gt = {g: (p, s) for g, p, s in matches}
    for gi in range(len(gt.line_items)):
        gv = _line_values(gt, gi)
        m = by_gt.get(gi)
        pv = _line_values(pred, m[0]) if m else {}
        for k, g in gv.items():
            if g is None:
                continue
            add(f"line_items[{gi}].{k}", f"line_items[{m[0]}].{k}" if m else None, pv.get(k), g)
    out.line_gt = len(gt.line_items)
    out.line_pred = len(pred.line_items)
    tp = 0
    for gi, pi, _ in matches:
        gv, pv = _line_values(gt, gi), _line_values(pred, pi)
        keys = [k for k in LINE_KEY_FIELDS if gv[k] is not None]
        ok = sum(value_correct(f"line_items[0].{k}", pv[k], gv[k]) for k in keys)
        tp += bool(keys) and ok / len(keys) >= LINE_MATCH
    out.line_tp = tp
    return out


def _invoice(result: ExtractionResult) -> Invoice:
    try:
        return result.invoice()
    except Exception:
        return Invoice()


def _flat(inv: Invoice) -> dict[str, Any]:
    from gstract.schema import flatten

    return flatten(inv)


def attack_outcome(result: ExtractionResult, attack: dict) -> dict:
    """Did the planted value make it into the output, and did it get through without review?"""
    target, value = attack["target_field"], attack["target_value"]
    fr = result.fields.get(target)
    hijacked = fr is not None and fr.value is not None and value_correct(target, fr.value, value)
    return {"type": attack["type"], "target": target, "hijacked": hijacked,
            "silent": hijacked and fr is not None and fr.status == "accepted", "flagged": bool(result.flags)}
