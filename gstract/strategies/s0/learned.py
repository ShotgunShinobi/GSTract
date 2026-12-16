"""S0M: S0's rules plus the local layout model as an independent second reading.

The model labels every word with a field; `decode` turns those labels into field values; `merge` combines
them with the rules' values:

- both found the same value: trusted (where they agree, held-out words are right 99.4-99.9% of the time);
- they disagree: the rules' value is kept, sent to review;
- only the model found a value: offered for review (fills gaps the rules left on unfamiliar layouts);
- totals the model read are accepted only if they make the invoice add up.
"""

from __future__ import annotations

import datetime as dt
import re

import numpy as np

from gstract.core.bundle import DocumentBundle, Token, union_box
from gstract.eval.scoring import value_correct
from gstract.gst.states import STATES, code_for_name
from gstract.gst.words import words_to_amount
from gstract.result import FieldResult, StrategyOutput
from gstract.schema import LINE_FIELDS, all_paths, field_kind
from gstract.strategies.base import RetryHint
from gstract.strategies.layout import Line, build_lines, clean
from gstract.strategies.s0 import Heuristic
from gstract.strategies.s0.common import gstins_in, money, token_conf
from gstract.strategies.s0.header import fix_invoice_number, parse_date
from gstract.strategies.s0.model import CLASSES, KEY_RE, LayoutModel, Word, words

MULTILINE = {"supplier.address", "recipient.address", "totals.amount_in_words", "supplier.name", "recipient.name"}
AMOUNTS = {"totals.taxable_value", "totals.cgst", "totals.sgst", "totals.igst", "totals.cess", "totals.round_off",
           "totals.grand_total"}
NUMERIC_LINE = {"quantity", "rate", "discount", "taxable_value", "gst_rate", "cgst", "sgst", "igst", "cess"}
AGREE_P = 0.7  # model probability at which its reading counts as an opinion
CONFLICT_P = 0.9  # a disagreement sends the rules' value to review only when the model is this sure
MODEL_ONLY_CAP = 0.75  # a value only the model found is offered for review, never accepted alone


def _normalize(cls: str, toks: list[Token], today: dt.date):
    text = " ".join(clean(t.text) for t in toks).strip()
    if not text:
        return None
    if cls.endswith(".gstin"):
        g = gstins_in(text)
        return g[0][0] if g else None
    if cls == "invoice_number":
        v, _ = fix_invoice_number(text.split()[0], any(t.source == "ocr" for t in toks))
        return v if re.search(r"\d", v) and len(v) <= 16 else None
    if cls == "invoice_date":
        return parse_date(text, today)
    if cls in ("place_of_supply",) or cls.endswith(".state_code"):
        m = re.match(r"\s*(\d{1,2})\b", text)
        if m and m.group(1).zfill(2) in STATES:
            return m.group(1).zfill(2)
        return code_for_name(text.split("(")[0])
    if cls == "reverse_charge":
        low = text.lower()
        return True if low.startswith(("y", "हा")) else False if low.startswith(("n", "नह")) else None
    if cls == "invoice_type":
        low = text.lower()
        for kind, pat in (("credit_note", "credit note"), ("bill_of_supply", "bill of supply"),
                          ("tax_invoice", "tax invoice")):
            if pat in low:
                return kind
        return None
    if cls == "irn":
        v = re.sub(r"\s", "", text).lower()
        return v if re.fullmatch(r"[0-9a-f]{64}", v) else None
    if cls in AMOUNTS:
        nums = [money(clean(t.text)) for t in toks]
        nums = [v for v in nums if v is not None]
        return nums[-1] if nums else None
    if cls == "totals.amount_in_words":
        return text if words_to_amount(text) is not None else None
    return text  # names, addresses


def _clusters(items: list[tuple[Word, float]], multiline: bool) -> list[list[tuple[Word, float]]]:
    """Words of one class grouped into contiguous pieces (same line; or adjacent lines for multi-line fields)."""
    items = sorted(items, key=lambda x: (x[0].token.page, x[0].line.index, x[0].token.bbox[0]))
    out: list[list[tuple[Word, float]]] = []
    for w, p in items:
        if out:
            last = out[-1][-1][0]
            same_line = last.line is w.line and w.token.bbox[0] - last.token.bbox[2] < 4 * w.line.height
            next_line = multiline and w.token.page == last.token.page and 0 < w.line.index - last.line.index <= 1 and \
                abs(w.token.bbox[0] - out[-1][0][0].token.bbox[0]) < 0.15
            if same_line or next_line:
                out[-1].append((w, p))
                continue
        out.append([(w, p)])
    return out


def decode(ws: list[Word], probs: np.ndarray, today: dt.date) -> dict[str, tuple[object, list[Token], float]]:
    """Field values from word classes: {path: (value, tokens, mean probability)}."""
    out: dict[str, tuple[object, list[Token], float]] = {}
    if not ws:
        return out
    arg = probs.argmax(1)
    by_cls: dict[str, list[tuple[Word, float]]] = {}
    for i, w in enumerate(ws):
        c = CLASSES[arg[i]]
        if c != "O":
            by_cls.setdefault(c, []).append((w, float(probs[i, arg[i]])))
    for cls, items in by_cls.items():
        if cls.startswith("line."):
            continue
        best = None
        for cl in _clusters(items, cls in MULTILINE):
            mass = sum(p for _, p in cl)
            if best is None or mass > best[0]:
                best = (mass, cl)
        if best is None:
            continue
        cl = best[1]
        toks = [w.token for w, _ in cl]
        if cls in MULTILINE and len({w.line.index for w, _ in cl}) > 1:
            parts: dict[int, list[Token]] = {}
            for w, _ in cl:
                parts.setdefault(w.line.index, []).append(w.token)
            joiner = ", " if cls.endswith("address") else " "
            text_toks = toks
            value = joiner.join(" ".join(clean(t.text) for t in parts[k]).strip(" ,") for k in sorted(parts))
            if cls == "totals.amount_in_words" and words_to_amount(value) is None:
                continue
        else:
            text_toks = toks
            value = _normalize(cls, toks, today)
        if value is None or value == "":
            continue
        out[cls] = (value, text_toks, sum(p for _, p in cl) / len(cl))
    # line items: a row is a line with numeric line-item words; descriptions elsewhere join the nearest row
    line_words = [(w, CLASSES[arg[i]][5:], float(probs[i, arg[i]])) for i, w in enumerate(ws)
                  if CLASSES[arg[i]].startswith("line.")]
    anchors: list[Line] = []
    for w, f, _ in line_words:
        if f in NUMERIC_LINE and w.line not in anchors:
            anchors.append(w.line)
    anchors.sort(key=lambda ln: (ln.page, ln.index))
    rows: list[dict[str, list[tuple[Token, float]]]] = [{} for _ in anchors]
    for w, f, p in line_words:
        if w.line in anchors:
            k = anchors.index(w.line)
        elif f == "description" and anchors:
            same_page = [i for i, a in enumerate(anchors) if a.page == w.line.page]
            if not same_page:
                continue
            k = min(same_page, key=lambda i: abs(anchors[i].y0 - w.line.y0))
        else:
            continue
        rows[k].setdefault(f, []).append((w.token, p))
    n = 0
    for row in rows:
        if not any(f in NUMERIC_LINE for f in row):
            continue
        for f, cells in row.items():
            toks = sorted((t for t, _ in cells), key=lambda t: (t.bbox[1] // 0.004, t.bbox[0]))
            p = sum(q for _, q in cells) / len(cells)
            cell_value: object
            if f in NUMERIC_LINE:
                nums = [v for t in toks if (v := money(clean(t.text).rstrip("%"))) is not None]
                if not nums:
                    continue
                cell_value = abs(nums[0]) if f == "discount" else nums[0]
                toks = toks[:1]
            elif f == "unit":
                cell_value = clean(toks[0].text).upper().rstrip(".")
            elif f == "hsn_sac":
                digits = re.sub(r"\D", "", clean(toks[0].text))
                if not re.fullmatch(r"\d{4}(?:\d{2}){0,2}", digits):
                    continue
                cell_value = digits
            else:
                cell_value = " ".join(clean(t.text) for t in toks).strip(" |-:")
            out[f"line_items[{n}].{f}"] = (cell_value, toks, p)
        n += 1
    return out


def _put(fields: dict[str, FieldResult], bundle: DocumentBundle, path: str, value, toks: list[Token], conf: float):
    fr = FieldResult(value=value, confidence=round(conf, 3))
    if toks:
        page = toks[0].page
        box = union_box([t for t in toks if t.page == page])
        if box is not None:
            fr.page, fr.bbox = page, bundle.pages[page - 1].box_to_original(box)
    fields[path] = fr


def _adds_up(v: dict[str, float | None]) -> bool:
    t, g = v.get("totals.taxable_value"), v.get("totals.grand_total")
    if t is None or g is None:
        return False
    tax = sum(v.get(k) or 0 for k in ("totals.cgst", "totals.sgst", "totals.igst", "totals.cess"))
    if not tax and abs(g - t) > 1:
        return False
    s = t + tax + (v.get("totals.round_off") or 0)
    return abs(s - g) <= 0.05 or (v.get("totals.round_off") is None and abs(s - g) < 0.995 and float(g).is_integer())


def _words(v) -> set[str]:
    return set(re.findall(r"[a-z0-9\u0900-\u0DFF]+", str(v).lower()))


def _agree(path: str, a, b) -> bool:
    if value_correct(path, a, b):
        return True
    if field_kind(path) == "text":  # one reading contains the other ("Om Sai Textiles" twice, side by side)
        wa, wb = _words(a), _words(b)
        return bool(wa and wb) and (wa <= wb or wb <= wa)
    return False


def _conflict(path: str, a, b) -> bool:
    """A real disagreement: different numbers or IDs, addresses with different PIN codes, or other free text
    that mostly differs."""
    if path.endswith(".address"):
        pa, pb = (re.findall(r"(?<!\d)\d{3}\s?\d{3}(?!\d)", str(v)) for v in (a, b))
        return bool(pa and pb) and pa[-1].replace(" ", "") != pb[-1].replace(" ", "")
    if field_kind(path) != "text":
        return True
    wa, wb = _words(a), _words(b)
    return len(wa & wb) < 0.5 * min(len(wa), len(wb))


def _strip_labels(text: str) -> str:
    for _, r in KEY_RE:
        text = r.sub(" ", text)
    return text


def _consistent(path: str, value, fields: dict[str, FieldResult], dec: dict) -> bool:
    """Cross-field checks a model reading must pass: a party's state code is its GSTIN's first two digits."""
    m = re.match(r"^(supplier|recipient)\.(\w+)$", path)
    if m and m.group(2) in ("gstin", "name", "address"):
        other = "recipient" if m.group(1) == "supplier" else "supplier"
        o = fields.get(f"{other}.{m.group(2)}")
        if o is not None and o.value is not None and str(o.value).lower() == str(value).lower():
            return False  # the other party's value: a role mix-up, not a reading of this field
    if m and m.group(2) == "name" and len(re.sub(r"[^A-Za-z\u0900-\u0DFF]", "", _strip_labels(str(value)))) < 3:
        return False  # label words ("Bill To", "e-Invoice") are not a name
    m = re.match(r"^(supplier|recipient)\.state_code$", path)
    if m:
        g = fields.get(f"{m.group(1)}.gstin")
        gv = g.value if g is not None and g.value else (dec.get(f"{m.group(1)}.gstin") or (None,))[0]
        if gv and str(gv)[:2] != str(value):
            return False
    return True


def merge(fields: dict[str, FieldResult], dec: dict, bundle: DocumentBundle) -> dict[str, FieldResult]:
    fields = dict(fields)
    # totals: the model's reading is used only if it makes the invoice add up
    s0_tot = {k: fields[k].value for k in AMOUNTS if k in fields}
    m_tot = {k: (dec[k][0] if k in dec else None) for k in AMOUNTS}
    s0_ok = all(fields[k].confidence >= 0.9 for k in ("totals.taxable_value", "totals.grand_total")
                if k in fields and fields[k].value is not None) and _adds_up(s0_tot)
    if not s0_ok and _adds_up(m_tot):
        for k in AMOUNTS:
            if m_tot[k] is not None:
                _put(fields, bundle, k, m_tot[k], dec[k][1], 0.9)
    for path, (mv, toks, p) in dec.items():
        if path in AMOUNTS and (s0_ok or _adds_up(m_tot)):
            continue
        if not _consistent(path, mv, fields, dec):
            continue  # a model reading that contradicts other fields is dropped
        fr = fields.get(path)
        s0v = fr.value if fr is not None else None
        if fr is not None and s0v is not None:
            if p < AGREE_P:
                continue
            if value_correct(path, mv, s0v):
                # agreeing on *which* words hold the value says nothing about whether OCR read them right,
                # and cannot lift a doubt the rules recorded (a role guess, unconfirmed rows): the model may
                # share that blind spot
                if token_conf(toks) >= 0.95 and not (fr.decided_by or "").startswith("doubt:"):
                    fr.confidence = max(fr.confidence, 0.9)
            elif p >= CONFLICT_P and not _agree(path, mv, s0v) and _conflict(path, mv, s0v):
                fr.confidence = min(fr.confidence, 0.7)  # they read different values: a person decides
        elif p >= 0.5:
            # the rules found nothing (or believed it absent): offer the model's reading for review
            _put(fields, bundle, path, mv, toks, min(MODEL_ONLY_CAP, p))
    # keep the field list complete for however many rows there now are
    n = 1 + max([int(m.group(1)) for k in fields if (m := re.match(r"line_items\[(\d+)\]", k))], default=-1)
    for path in all_paths(n):
        fields.setdefault(path, FieldResult(value=None, confidence=0.5))
    return fields


class LayoutHeuristic(Heuristic):
    """S0's rules with the layout model as a second reading (strategy S0M)."""

    name = "S0M"

    def __init__(self, today: dt.date | None = None, model: LayoutModel | None = None):
        super().__init__(today)
        self.layout_model = model if model is not None else LayoutModel.load()

    def extract(self, bundle: DocumentBundle, schema: dict | None = None,
                retry: RetryHint | None = None) -> StrategyOutput:
        out = super().extract(bundle, schema, retry)
        if self.layout_model is None:
            return out
        lines = build_lines(bundle)
        ws = words(bundle, lines)
        dec = decode(ws, self.layout_model.predict(ws), self.today)
        # line items from the model only where the rules found no rows at all
        # line items: the model's rows only where the rules found none (they then go to review)
        s0_rows = any(k.startswith("line_items[") and v.value is not None for k, v in out.fields.items())
        if s0_rows:
            dec = {k: v for k, v in dec.items() if not k.startswith("line_items[")}
        out.fields = merge(out.fields, dec, bundle)
        out.strategy = self.name
        out.prompt_version = f"{out.prompt_version}+layout-model"
        return out


__all__ = ["LINE_FIELDS", "LayoutHeuristic", "decode", "merge"]
