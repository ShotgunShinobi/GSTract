"""Invoice totals: labelled candidates, then the combination that makes the invoice add up.

Every labelled amount below the table is a candidate. The chosen set must satisfy as many of these as
possible: taxable = sum of line taxable values; CGST = SGST; taxable + taxes + cess + round-off = grand
total; grand total = amount in words. Values that take part in a satisfied check are trusted; the rest are
left for review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product

from gstract.core.bundle import Token
from gstract.gst.words import words_to_amount
from gstract.strategies.layout import Line, find
from gstract.strategies.s0.common import Fields, money, token_conf

LAST_AMOUNT = r"(\(?-?\s*(?:₹|rs\.?|inr)?\s*-?\d[\d,]*(?:\.\d{1,2})?\)?)(?!\s*%)(?!.*\d)"
LABELS = {
    "taxable_value": r"taxable\s*(?:value|amount|amt)?|tax'?ble\s*amt|sub\s*-?\s*total|total\s+before\s+tax|"
                     r"कर\s*योग्य|வரிக்குட்பட்ட",
    "cgst": r"(?<![a-z])cgst",
    "sgst": r"(?<![a-z])(?:sgst|utgst)",
    "igst": r"(?<![a-z])igst|एकीकृत\s*कर|एककृत\s*कर",
    "cess": r"(?<![a-z])cess",
    "round_off": r"round(?:ed|ing)?\s*-?\s*off|(?<![a-z])r\s*/\s*off|पूर्णांकन|पूणाकन",
    "grand_total": r"grand\s+total|(?<![a-z])g\.?\s*total|(?:total\s+)?invoice\s+(?:total|value|amount)|"
                   r"total\s+inv\.?\s*(?:amt|amount|value)|total\s+amount|net\s+(?:amount|payable|total)|"
                   r"amount\s+payable|total\s+payable|(?<![a-z])कुल|மொத்தம்",
    "total": r"^\W*total(?![a-z])",
}
LABEL_RE = {k: re.compile(v, re.I) for k, v in LABELS.items()}
WORDS_LABEL = re.compile(r"(?:total\s+invoice\s+value\s*)?\(?(?:amount|amt)?\s*(?:rupees\s+)?in\s+words\)?\s*[:\-]?|"
                         r"शब्द\S*\s*म\S*\s*/?", re.I)  # "शब्दों में /" (and its broken-ligature PDF form)
TAX_KEYS = ("cgst", "sgst", "igst", "cess")


@dataclass
class Cand:
    value: float
    tokens: list[Token]
    where: str
    label: str


def collect(lines: list[Line], start: int) -> dict[str, list[Cand]]:
    """Labelled amounts below the table."""
    out: dict[str, list[Cand]] = {k: [] for k in LABELS}
    for i in range(start, len(lines)):
        for key, lab in LABEL_RE.items():
            hit = find(lines, lab, LAST_AMOUNT, start=i, stop=i + 1, below_lines=2)
            if hit is None:
                continue
            seg_text = hit.seg.text if hit.where != "below" else ""
            # "Total Taxable Value" is taxable, not a total; "Total Invoice Value" is the grand total
            if key == "total" and (LABEL_RE["taxable_value"].search(seg_text) or LABEL_RE["grand_total"].search(seg_text)):
                continue
            if key in TAX_KEYS + ("taxable_value",) and LABEL_RE["grand_total"].search(seg_text[:30]):
                continue
            v = money(hit.text)
            if v is None:
                continue
            # OCR that drops a decimal point ("1977.48" -> "197748") or reads a stray digit must not pass
            if any(t.source == "ocr" for t in hit.tokens) and not re.search(r"\.\d{2}\)?$", hit.text.strip()):
                continue
            if any(c.value == v and c.tokens == hit.tokens for c in out[key]):
                continue
            out[key].append(Cand(v, hit.tokens, hit.where, key))
    return out


def amount_in_words(lines: list[Line], start: int) -> tuple[str | None, list[Token], float | None]:
    for i in range(start, len(lines)):
        ln = lines[i]
        for si, seg in enumerate(ln.segs):
            m = WORDS_LABEL.search(seg.text)
            starts_words = re.match(r"\s*(rupees|inr)\s+[a-z]", seg.text, re.I) and re.search(
                r"\b(hundred|thousand|lakh|crore|only)\b", seg.text, re.I)
            if not m and not starts_words:
                continue
            a = m.end() if m else 0
            while (m2 := WORDS_LABEL.match(seg.text, a)) and m2.end() > a:  # bilingual: "शब्द में / In words:"
                a = m2.end()
            a += len(seg.text[a:]) - len(seg.text[a:].lstrip(" :-/"))
            text = seg.text[a:].strip(" :-")
            toks = seg.tokens_in(a, len(seg.text))
            if not text and si + 1 < len(ln.segs):
                text, toks = ln.segs[si + 1].text, ln.segs[si + 1].tokens
            # wrapped onto the next line ("... Sixty | One Only")
            if text and not re.search(r"only\s*\W*$", text, re.I) and i + 1 < len(lines):
                nxt = lines[i + 1]
                cont = next((s for s in nxt.segs if abs(s.x0 - seg.x0) < 0.12 and
                             re.fullmatch(r"[A-Za-z ,.\-]+", s.text.strip())), None)
                if cont is not None and nxt.y0 - ln.y1 < 2.5 * ln.height:
                    w = re.match(r"([A-Za-z ,\-]*?\bonly\b\.?)", cont.text, re.I)
                    if w:
                        text = f"{text} {w.group(1)}".strip()
                        toks = toks + cont.tokens_in(0, w.end(1))
            amt = words_to_amount(text)
            if text and amt is not None:
                return text.strip(" .,"), toks, amt
    return None, [], None


def unlabeled_amounts(lines: list[Line], start: int) -> list[Cand]:
    """Amounts below the table whose label OCR destroyed ("Feat / Total ₹ 49,166.00"): grand-total candidates."""
    out = []
    for ln in lines[start:]:
        for seg in ln.segs:
            m = re.search(LAST_AMOUNT, seg.text)
            if not m or not re.search(r"\.\d{2}\)?$", m.group(1).strip()):
                continue
            if any(r.search(seg.text) for r in LABEL_RE.values()) or re.search(r"a/c|ifsc|account|phone|mob", ln.text, re.I):
                continue
            v = money(m.group(1))
            if v is not None and v >= 1:
                out.append(Cand(v, seg.tokens_in(m.start(1), m.end(1)), "same", "unlabeled"))
    return out[-4:]


def _near(a: float | None, b: float | None, tol: float = 0.06) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol


def reconcile(c: dict[str, list[Cand]], line_taxable: float | None, line_tax: dict[str, float | None],
              words: float | None, words_toks: list[Token], unlabeled: list[Cand], f: Fields,
              absent_conf: float) -> None:
    """Pick one value per total so that the invoice adds up.

    Candidates are the labelled amounts, plus values implied by other printed numbers: the amount in words
    for the grand total, CGST for SGST (and back), the line-item sums for the taxable value and taxes, and
    unlabelled amounts for the grand total. An implied value is used only when checks confirm it.
    """
    def derived(v: float | None, toks: list[Token], why: str) -> list[Cand]:
        return [Cand(v, toks, "derived", why)] if v is not None else []

    tax_opts = [None, *c["taxable_value"][:3], *c["total"][:2], *derived(line_taxable, [], "lines")]
    grand_opts = [None, *c["grand_total"][:3], *c["total"][:2], *unlabeled, *derived(words, words_toks, "words")]
    cg = [*c["cgst"][:3], *derived(line_tax.get("cgst"), [], "lines")]
    sg = [*c["sgst"][:3], *derived(line_tax.get("sgst"), [], "lines")]
    cg += [Cand(x.value, x.tokens, "derived", "copy") for x in sg if x.where != "derived"]
    sg += [Cand(x.value, x.tokens, "derived", "copy") for x in c["cgst"][:3]]
    ig = [*c["igst"][:3], *derived(line_tax.get("igst"), [], "lines")]
    tax_sets: list[dict] = [{}]
    tax_sets += [{"cgst": a, "sgst": b} for a in cg for b in sg if not (a.where == b.where == "derived")]
    tax_sets += [{"cgst": a} for a in cg if a.where != "derived"] + [{"sgst": b} for b in sg if b.where != "derived"]
    tax_sets += [{"igst": x} for x in ig]
    ce_opts = [None, *c["cess"][:2]]
    ro_opts = [None, *c["round_off"][:2]]
    best: tuple | None = None
    for t, g, ts, ce, ro in product(tax_opts, grand_opts, tax_sets, ce_opts, ro_opts):
        if t is not None and g is not None and t is g:
            continue
        vals = {"taxable_value": t, "grand_total": g, "cgst": ts.get("cgst"), "sgst": ts.get("sgst"),
                "igst": ts.get("igst"), "cess": ce, "round_off": ro}
        v = {k: (x.value if x is not None else None) for k, x in vals.items()}
        checks: dict[str, list[str]] = {}
        if v["taxable_value"] is not None and line_taxable is not None and _near(v["taxable_value"], line_taxable, 0.6) \
                and (t is None or t.label != "lines"):
            checks["lines"] = ["taxable_value"]
        if v["cgst"] is not None and v["sgst"] is not None and _near(v["cgst"], v["sgst"], 0.02):
            checks["halves"] = ["cgst", "sgst"]
        for k in ("cgst", "sgst", "igst"):
            x = vals[k]
            if x is not None and x.label != "lines" and line_tax.get(k) is not None and _near(v[k], line_tax[k], 0.6):
                checks[f"lines_{k}"] = [k]
        # "total = taxable, so no tax" needs two labelled amounts: equal amounts without a label are more often
        # CGST and SGST, or one printed number taken twice
        no_tax = t is not None and g is not None and g.label != "unlabeled" and \
            not (t.tokens and g.tokens and t.tokens[0] is g.tokens[0]) and abs(g.value - t.value) < 1
        if v["grand_total"] is not None and v["taxable_value"] is not None and \
                (v["cgst"] is not None or v["igst"] is not None or no_tax):
            s_ = v["taxable_value"] + sum(v[k] or 0 for k in TAX_KEYS) + (v["round_off"] or 0)
            exact = _near(s_, v["grand_total"], 0.05)
            rounded = v["round_off"] is None and abs(s_ - v["grand_total"]) < 0.995 and float(v["grand_total"]).is_integer()
            if exact or rounded:
                checks["sum"] = [k for k, x in v.items() if x is not None]
        if v["grand_total"] is not None and words is not None and _near(v["grand_total"], words, 0.6) and \
                (g is None or g.label != "words"):
            checks["words"] = ["grand_total"]
        confirmed = {k for ks in checks.values() for k in ks}
        chosen = {k: x for k, x in vals.items() if x is not None}
        # an implied value or an unlabelled amount must be confirmed by a check
        if any(x.where == "derived" or x.label == "unlabeled" for k, x in chosen.items() if k not in confirmed):
            continue
        toks = [id(x.tokens[0]) for x in chosen.values() if x.tokens and x.where != "derived"]
        dup = len(toks) - len(set(toks))
        n_derived = sum(1 for x in chosen.values() if x.where == "derived" or x.label == "unlabeled")
        score = (sum(len(x) for x in checks.values()) - 3 * dup - n_derived, len(chosen) - n_derived)
        if best is None or score > best[0]:
            best = (score, vals, checks)
    if best is None:
        return
    _, vals, checks = best
    # equal halves alone prove little (both can be misread alike); a value is confirmed when it agrees with
    # other printed numbers: the sum, the amount in words, or the line items
    confirmed = {k for name, ks in checks.items() if name != "halves" for k in ks}
    strong = len([n for n in checks if n != "halves"]) >= 2  # two independent checks agree
    for k, x in vals.items():
        if x is None:
            continue
        reading = token_conf(x.tokens) if x.tokens else 1.0
        if x.where == "derived":  # implied by another printed value and confirmed by an independent check
            conf = 0.92 if k in confirmed else 0.75
        elif x.label == "unlabeled":  # a bare amount needs two checks
            conf = 0.92 if (strong and k in confirmed) else 0.75
        elif k in confirmed:
            conf = 0.96 if (strong or x.where != "below") else 0.9
        else:
            conf = 0.72 - 0.5 * (1 - reading) - (0.05 if x.where == "below" else 0)
        f.put(f"totals.{k}", x.value, x.tokens, conf)
    # labels that never occur: not printed (trusted only when the amounts that are there add up)
    for k in ("cgst", "sgst", "igst", "cess", "round_off"):
        if vals.get(k) is None and not c[k]:
            f.none(f"totals.{k}", 0.92 if "sum" in checks else absent_conf - 0.25)
