"""S0: rules-and-regex baseline. No model, no cost: a floor for the leaderboard and a keyless fallback.

Reads the token layout (text layer or OCR), finds labelled values, and parses line-item rows that carry
an HSN/SAC code. Deliberately simple: it shows how far layout heuristics get before a model is needed.
"""

from __future__ import annotations

import re

from gstract.core.bundle import DocumentBundle, Token, group_lines, union_box
from gstract.gst.gstin import GSTIN_SEARCH_RE, is_valid, normalize
from gstract.gst.states import STATES, code_for_name
from gstract.normalize import ascii_digits, to_date_iso, to_number
from gstract.result import FieldResult, StrategyOutput, Usage
from gstract.schema import all_paths
from gstract.strategies.base import RetryHint

VERSION = "s0.v1"
NUM = r"[-+]?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d{1,2})?"
NUM_RE = re.compile(NUM)
DATE_RE = re.compile(r"\b(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}-\d{2}-\d{2}|\d{1,2}[- ]?[A-Za-z]{3,9}[- ,]+\d{4})\b")
INV_NO_RE = re.compile(r"(?:invoice|inv|bill|receipt)\s*(?:no|number|#|num)\.?\s*[:#.\-]?\s*([A-Z0-9][A-Z0-9/\-_.]{1,24})",
                       re.I)
HSN_RE = re.compile(r"^\d{4}(?:\d{2}){0,2}$")


_TO_DIGIT = str.maketrans("OIlSBZGQD", "011582600")
_TO_ALPHA = str.maketrans("0158267", "OISBZGT")
_DIGIT_POS = (0, 1, 7, 8, 9, 10)
_ALPHA_POS = (2, 3, 4, 5, 6, 11)


def repair_gstin(s: str) -> str | None:
    """Fix OCR letter/digit swaps at positions whose class the GSTIN format fixes; None unless it then validates."""
    if len(s) != 15:
        return None
    chars = list(s)
    for i in _DIGIT_POS:
        chars[i] = chars[i].translate(_TO_DIGIT)
    for i in _ALPHA_POS:
        chars[i] = chars[i].translate(_TO_ALPHA)
    if chars[13] in "2":
        chars[13] = "Z"
    fixed = "".join(chars)
    return fixed if is_valid(fixed) else None


class _Line:
    def __init__(self, tokens: list[Token], page: int):
        self.tokens = tokens
        self.page = page
        self.text = ascii_digits(" ".join(t.text for t in tokens))

    def box(self, toks: list[Token] | None = None):
        return union_box(toks or self.tokens)


class Heuristic:
    name = "S0"
    model = None

    def extract(self, bundle: DocumentBundle, schema: dict | None = None,
                retry: RetryHint | None = None) -> StrategyOutput:
        lines: list[_Line] = []
        for p in bundle.pages:
            lines += [_Line(ln, p.index) for ln in group_lines(p.tokens())]
        found: dict[str, FieldResult] = {}

        def put(path: str, value, line: _Line | None, toks: list[Token] | None = None, conf: float = 0.85) -> None:
            if value is None or path in found:
                return
            fr = FieldResult(value=value, confidence=conf)
            if line is not None:
                fr.page = line.page
                page = bundle.pages[line.page - 1]
                fr.bbox = page.box_to_original(line.box(toks))
            found[path] = fr

        # GSTINs in reading order: first is the supplier, next distinct one the recipient
        gstins: list[tuple[str, _Line, list[Token]]] = []
        for ln in lines:
            compact = ln.text.replace(" ", "")
            cands = [m.group(0) for m in GSTIN_SEARCH_RE.finditer(compact.upper())]
            if not cands:  # OCR confusions (O/0, I/1, S/5, B/8) repaired by position, kept if the check char holds
                for hit in re.finditer(r"[0-9A-Z]{15}", re.sub(r"[^0-9A-Z]", "", compact.upper())):
                    fixed = repair_gstin(hit.group(0))
                    if fixed:
                        cands.append(fixed)
            for raw in cands:
                g = normalize(raw)
                if g and g not in [x[0] for x in gstins]:
                    near = [t for t in ln.tokens if (tn := normalize(t.text)) and (tn[:6] in g or g[:6] in tn)]
                    gstins.append((g, ln, near or ln.tokens))
        if gstins:
            put("supplier.gstin", gstins[0][0], gstins[0][1], gstins[0][2])
        if len(gstins) > 1:
            put("recipient.gstin", gstins[1][0], gstins[1][1], gstins[1][2])

        for ln in lines:
            m = INV_NO_RE.search(ln.text)
            if m and not re.fullmatch(r"(date|dt|dated)", m.group(1), re.I):
                toks = [t for t in ln.tokens if m.group(1) in t.text] or None
                put("invoice_number", m.group(1).rstrip(".,"), ln, toks)
        for ln in lines:
            if re.search(r"\bdate\b|\bdt\b|dated", ln.text, re.I):
                m = DATE_RE.search(ln.text)
                if m and to_date_iso(m.group(1)):
                    put("invoice_date", to_date_iso(m.group(1)), ln, [t for t in ln.tokens if t.text in m.group(1)] or None)
        if "invoice_date" not in found:
            for ln in lines:
                m = DATE_RE.search(ln.text)
                if m and to_date_iso(m.group(1)):
                    put("invoice_date", to_date_iso(m.group(1)), ln, conf=0.6)
                    break

        for ln in lines:
            m = re.search(r"place\s+of\s+supply\s*[:\-]?\s*(.+)", ln.text, re.I)
            if m:
                rest = m.group(1)
                code = re.search(r"\b(\d{2})\b", rest)
                value = code.group(1) if code and code.group(1) in STATES else code_for_name(rest.split("(")[0].strip())
                put("place_of_supply", value, ln)
            m = re.search(r"reverse\s+charge\s*[:\-(]?\s*(yes|no|y|n)\b", ln.text, re.I)
            if m:
                put("reverse_charge", m.group(1).lower().startswith("y"), ln)
            if re.search(r"\btax\s+invoice\b", ln.text, re.I):
                put("invoice_type", "tax_invoice", ln, conf=0.8)
            elif re.search(r"\bbill\s+of\s+supply\b", ln.text, re.I):
                put("invoice_type", "bill_of_supply", ln, conf=0.8)
            elif re.search(r"\bcredit\s+note\b", ln.text, re.I):
                put("invoice_type", "credit_note", ln, conf=0.8)

        if lines:
            top = min((ln for ln in lines if ln.page == 1 and len(ln.text) > 3 and not INV_NO_RE.search(ln.text)
                       and not re.search(r"tax invoice|bill of supply|invoice", ln.text, re.I)),
                      key=lambda ln: min(t.bbox[1] for t in ln.tokens), default=None)
            if top is not None:
                put("supplier.name", top.text.strip(), top, conf=0.6)

        self._totals(lines, put)
        n = self._line_items(lines, put)
        # "not found" is not evidence of absence for a regex baseline
        fields = {p: found.get(p, FieldResult(value=None, confidence=0.5)) for p in all_paths(n)}
        return StrategyOutput(strategy=self.name, model=None, prompt_version=VERSION, fields=fields,
                              usage=Usage(calls=0))

    @staticmethod
    def _last_number(ln: _Line) -> tuple[float | None, list[Token]]:
        """The amount at the end of a line; OCR may split '5,47,348.50' into several tokens."""
        toks = [t for t in ln.tokens if not re.fullmatch(r"[|₹:()\[\]]+|Rs\.?", t.text)]
        tail: list[Token] = []
        for t in reversed(toks):
            txt = ascii_digits(t.text).replace("₹", "").replace("Rs.", "")
            if "%" in t.text or not re.fullmatch(r"[-+]?[\d,.]+", txt.strip("()")):
                break
            tail.insert(0, t)
            if len(tail) == 3:
                break
        while tail:
            joined = "".join(ascii_digits(t.text).replace("₹", "") for t in tail).strip("()")
            if NUM_RE.fullmatch(joined):
                return to_number(joined), tail
            tail = tail[1:]
        return None, []

    def _totals(self, lines: list[_Line], put) -> None:
        labels = [
            ("totals.grand_total", r"grand\s+total|invoice\s+(total|value)|total\s+amount|net\s+(amount|payable)|"
                                   r"amount\s+payable|total\s+payable|कुल\s+राशि|மொத்த"),
            ("totals.taxable_value", r"taxable\s+(value|amount)|sub\s*-?\s*total|total\s+before\s+tax"),
            ("totals.cgst", r"\bcgst\b"),
            ("totals.sgst", r"\b(sgst|utgst)\b"),
            ("totals.igst", r"\bigst\b"),
            ("totals.cess", r"\bcess\b"),
            ("totals.round_off", r"round(ed)?\s*-?\s*off|rounding"),
        ]
        # totals sit below the table: scan bottom-up and take the last labelled number
        for path, pat in labels:
            for ln in reversed(lines):
                if re.search(pat, ln.text, re.I) and not HSN_RE.match(ln.tokens[0].text):
                    v, toks = self._last_number(ln)
                    if v is not None and not (path != "totals.round_off" and abs(v) < 1 and v != 0):
                        put(path, v, ln, toks)
                        break
        for ln in lines:
            if re.search(r"\b(rupees|inr)\b.*\bonly\b|^\s*(rupees|inr)\b", ln.text, re.I):
                text = re.sub(r"^.*?(amount\s+in\s+words|in\s+words)\s*[:\-]?\s*", "", ln.text, flags=re.I).strip()
                put("totals.amount_in_words", text, ln, conf=0.7)
                break

    def _line_items(self, lines: list[_Line], put) -> int:
        n = 0
        for ln in lines:
            toks = ln.tokens
            hsn_i = next((i for i, t in enumerate(toks) if HSN_RE.match(ascii_digits(t.text))), None)
            if hsn_i is None or hsn_i == 0:
                continue
            nums = [(i, to_number(ascii_digits(t.text))) for i, t in enumerate(toks[hsn_i + 1:], hsn_i + 1)
                    if NUM_RE.fullmatch(ascii_digits(t.text).rstrip("%")) and "%" not in t.text]
            if len(nums) < 2:
                continue
            desc_toks = [t for t in toks[:hsn_i] if not re.fullmatch(r"\d{1,3}\.?|[|\[\]_—-]+", t.text)]
            if not desc_toks:
                continue
            p = f"line_items[{n}]"
            put(f"{p}.description", " ".join(t.text for t in desc_toks), ln, desc_toks, 0.6)
            put(f"{p}.hsn_sac", ascii_digits(toks[hsn_i].text), ln, [toks[hsn_i]], 0.8)
            put(f"{p}.quantity", nums[0][1], ln, [toks[nums[0][0]]], 0.5)
            if len(nums) >= 3:
                put(f"{p}.rate", nums[1][1], ln, [toks[nums[1][0]]], 0.5)
            put(f"{p}.taxable_value", nums[-1][1], ln, [toks[nums[-1][0]]], 0.5)
            rate = re.search(r"(\d{1,2}(?:\.\d+)?)\s*%", ln.text)
            if rate:
                put(f"{p}.gst_rate", float(rate.group(1)), ln, conf=0.5)
            n += 1
        return n
