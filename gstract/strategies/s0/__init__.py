"""S0: rule-based extractor. No model, no network: layout parsing, arithmetic and GST rules only.

Pipeline: tokens (PDF text or OCR) -> lines and column segments -> header fields, parties, line items,
totals -> cross-checks (arithmetic, amount in words, signed e-invoice QR, GSTIN state codes) that set each
field's confidence. A value is trusted only when the layout is unambiguous and a check confirms it; a field
whose label does not appear is reported as a confident "not printed".
"""

from __future__ import annotations

import datetime as dt
import re

from gstract.core.bundle import DocumentBundle
from gstract.gst.states import STATES
from gstract.normalize import to_date_iso
from gstract.result import FieldResult, StrategyOutput, Usage
from gstract.schema import all_paths
from gstract.strategies.base import RetryHint
from gstract.strategies.layout import build_lines, find
from gstract.strategies.s0.common import Fields, gstins_in, repair_gstin, token_conf
from gstract.strategies.s0.header import extract_header
from gstract.strategies.s0.parties import RECIP, extract_parties
from gstract.strategies.s0.table import emit, parse_table
from gstract.strategies.s0.totals import amount_in_words, collect, reconcile, unlabeled_amounts

__all__ = ["Heuristic", "repair_gstin"]
VERSION = "s0.v2"
UNKNOWN = 0.5  # confidence of "not found" when absence cannot be told from a misread


def reading_quality(bundle: DocumentBundle) -> float:
    """1.0 for born-digital text; for OCR pages the median confidence of word-like tokens (worst page)."""
    worst = 1.0
    for p in bundle.pages:
        toks = p.tokens()
        if not toks or toks[0].source != "ocr":
            continue
        confs = sorted(t.conf for t in toks if len(re.sub(r"\W", "", t.text)) >= 3)
        if confs:
            worst = min(worst, confs[len(confs) // 2])
    return worst


class Heuristic:
    name = "S0"
    model = None

    def __init__(self, today: dt.date | None = None):
        self.today = today or dt.date.today()

    def extract(self, bundle: DocumentBundle, schema: dict | None = None,
                retry: RetryHint | None = None) -> StrategyOutput:
        lines = build_lines(bundle)
        f = Fields(bundle)
        q = reading_quality(bundle)
        # "label not found" proves absence only for exact text; OCR may simply have garbled the label
        absent = 0.93 if q >= 0.999 else 0.62
        extract_header(lines, f, bundle, self.today, absent)
        blocks = extract_parties(lines, f, absent)
        self._gstins(lines, f, blocks, absent)
        table = parse_table(lines)
        n = emit(table, f, absent)
        table_end = (max(r.line.index for r, _ in table.rows if r.line is not None) + 1) if table.rows else 0
        cands = collect(lines, table_end)
        words_text, words_toks, words_amt = amount_in_words(lines, table_end)
        exact = [s for _, s in table.rows]
        all_exact = bool(exact) and all(s.exact for s in exact)
        line_taxable = round(sum(s.taxable.value or 0 for s in exact if s.taxable), 2) if all_exact else None
        line_tax = {k: (round(sum((getattr(s, k).value or 0) for s in exact if getattr(s, k)), 2)
                        if all_exact and all(getattr(s, k) is not None for s in exact) else None)
                    for k in ("cgst", "sgst", "igst")}
        reconcile(cands, line_taxable, line_tax, words_amt, words_toks, unlabeled_amounts(lines, table_end), f, absent)
        # rows are trusted when their taxable values add up to the invoice's (confirmed) taxable total;
        # a row's own arithmetic can hold by coincidence
        tv = f.get("totals.taxable_value")
        rows_confirmed = line_taxable is not None and tv is not None and abs(tv - line_taxable) <= 0.6 and \
            f.conf("totals.taxable_value") >= 0.9
        if not rows_confirmed:
            for path, fr in f.found.items():
                if path.startswith("line_items[") and fr.confidence >= 0.8:
                    fr.confidence, fr.decided_by = 0.78, "doubt:rows_unconfirmed"
        if words_text:
            grand = f.get("totals.grand_total")
            ok = grand is not None and words_amt is not None and abs(words_amt - grand) < 0.6
            f.put("totals.amount_in_words", words_text, words_toks,
                  (0.93 if ok else 0.7) - 0.4 * (1 - token_conf(words_toks)))
        elif not re.search(r"in\s+words|rupees|(?<![a-z])inr\s+[a-z]|शब्द", "\n".join(ln.text for ln in lines), re.I):
            f.none("totals.amount_in_words", absent)
        self._cross_checks(f, bundle)
        self._party_evidence(lines, f)
        fields: dict[str, FieldResult] = {}
        for p in all_paths(n):
            if p in f.found:
                fields[p] = f.found[p]
            else:
                fields[p] = FieldResult(value=None, confidence=f.absent.get(p, UNKNOWN))
        return StrategyOutput(strategy=self.name, model=None, prompt_version=VERSION, fields=fields,
                              usage=Usage(calls=0))

    @staticmethod
    def _gstins(lines, f: Fields, blocks, absent: float) -> None:
        """GSTINs outside the recipient/consignee blocks belong to the supplier (first one wins)."""
        for ln in lines:
            for seg in ln.segs:
                for g, a, b in gstins_in(seg.text):
                    toks = seg.tokens_in(a, b)
                    x = toks[0].bbox[0] if toks else seg.x0
                    if RECIP.search(seg.text[:a]) and f.get("recipient.gstin") is None:  # "Cust. GSTIN: ..."
                        f.put("recipient.gstin", g, toks, 0.92 - 0.6 * (1 - token_conf(toks)))
                        continue
                    if any(blk.contains(ln.index, x) for blk in blocks):
                        if blocks and f.get("recipient.gstin") is None and blocks[0].contains(ln.index, x):
                            f.put("recipient.gstin", g, toks, 0.9 - 0.6 * (1 - token_conf(toks)))
                        continue
                    if g == f.get("recipient.gstin"):
                        continue
                    if f.get("supplier.gstin") is None:
                        f.put("supplier.gstin", g, toks, 0.92 - 0.6 * (1 - token_conf(toks)))
        if f.get("recipient.gstin") is None:
            n_gstin = sum(len(gstins_in(seg.text)) for ln in lines for seg in ln.segs)
            labels = sum(1 for ln in lines if re.search(r"gstin|gst\s*no", ln.text, re.I))
            # only the supplier's GSTIN is printed: no recipient GSTIN
            if n_gstin <= 1 and labels <= 1:
                f.none("recipient.gstin", absent)
        if f.get("supplier.state_code") is None:  # "State Code" label with the value below (header grids)
            hit = find(lines, r"state\s*code|राज्य\s*कोड", r"^(\d{2})(?!\d)")
            if hit and hit.text in STATES and not any(b.contains(hit.line.index, hit.seg.x0) for b in blocks):
                f.put("supplier.state_code", hit.text, hit.tokens, 0.85 - 0.6 * (1 - token_conf(hit.tokens)))

    @staticmethod
    def _party_evidence(lines, f: Fields) -> None:
        """Two different GSTINs on the page mean a B2B invoice: a recipient and a place of supply are printed
        even if their labels were not recognised, so they cannot be confidently absent."""
        found = {g for ln in lines for seg in ln.segs for g, _, _ in gstins_in(seg.text)}
        if len(found) >= 2:
            for k in ("recipient.name", "recipient.address", "recipient.gstin", "place_of_supply"):
                if k in f.absent:
                    f.absent[k] = min(f.absent[k], 0.5)
            # without a recognised recipient block, which GSTIN is the supplier's is a positional guess
            if not f.found.get("recipient.gstin") and f.found.get("supplier.gstin"):
                for k in ("supplier.gstin", "supplier.state_code"):  # the state code agreed with that guess
                    f.set_conf(k, min(f.conf(k), 0.75))
                    if k in f.found:
                        f.found[k].decided_by = "doubt:role_guess"

    @staticmethod
    def _cross_checks(f: Fields, bundle: DocumentBundle) -> None:
        # state code printed next to a GSTIN must be the GSTIN's first two digits
        for role in ("supplier", "recipient"):
            g, sc = f.get(f"{role}.gstin"), f.get(f"{role}.state_code")
            if g and sc:
                if g[:2] == sc:
                    f.set_conf(f"{role}.gstin", max(f.conf(f"{role}.gstin"), 0.95))
                    f.set_conf(f"{role}.state_code", max(f.conf(f"{role}.state_code"), 0.95))
                else:
                    f.set_conf(f"{role}.state_code", min(f.conf(f"{role}.state_code"), 0.6))
        if f.get("supplier.gstin") and f.get("supplier.gstin") == f.get("recipient.gstin"):
            f.set_conf("recipient.gstin", 0.4)
        # a signed e-invoice QR carries the printed GSTINs, number, date and total
        for qr in bundle.qr:
            if not (qr.signature_valid and qr.data):
                continue
            d = qr.data
            checks = {"supplier.gstin": d.get("SellerGstin"), "recipient.gstin": d.get("BuyerGstin"),
                      "invoice_number": d.get("DocNo"), "invoice_date": to_date_iso(d.get("DocDt") or ""),
                      "totals.grand_total": d.get("TotInvVal")}
            for path, v in checks.items():
                if v in (None, "", "URP"):
                    continue
                cur = f.get(path)
                if cur is None or (isinstance(v, float) and abs(float(cur) - v) > 0.01) or \
                        (not isinstance(v, float) and str(cur) != str(v)):
                    # the printed value was missed or misread; the signed QR holds the same value
                    fr = f.found.get(path)
                    f.put(path, v, None, 0.93, replace=True)
                    if fr is not None and fr.bbox:
                        f.found[path].page, f.found[path].bbox = fr.page, fr.bbox
                else:
                    f.set_conf(path, 0.98)
            break
