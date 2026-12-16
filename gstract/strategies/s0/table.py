"""Line items.

Rows are found under a table header (or, when OCR garbled the header, as lines that end in a run of numbers).
Each row splits into a description and a numeric tail; roles in the tail are assigned by arithmetic
(quantity × rate − discount = taxable value; tax = taxable × GST rate), which also tells us how much to
trust them. Header words decide which columns exist, so an absent column becomes a confident null.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations

from gstract.core.bundle import Token
from gstract.strategies.layout import Line, clean
from gstract.strategies.s0.common import GST_RATES, HSN_RE, UNITS, Fields, money, token_conf

COLS = {
    "desc": r"descr|particulars|(?<![a-z])items?(?![a-z])|goods|product|services|विवरण|िववरण|பொருள்|விவரம்",
    "hsn": r"hsn|(?<![a-z])sac(?![a-z])",
    "qty": r"(?<![a-z])qty|quantity|मात्रा|माा|அளவு",
    "unit": r"(?<![a-z])(?:unit|uom)(?!\s*(?:price|rate))(?![a-z])|इकाई",
    "rate": r"(?<![a-z])rate(?!\s*%)|price|(?<![a-z])mrp|(?<![a-z])दर|விலை",
    "disc": r"disc",
    "taxable": r"taxable|tax'?ble|(?<![a-z])value|कर\s*योग्य",
    "gst_rate": r"gst\s*%|gst\s*rate|tax\s*rate|(?<![a-z])gst(?=\d)",
    "cgst": r"cgst",
    "sgst": r"sgst|utgst",
    "igst": r"igst",
    "cess": r"cess",
    "amount": r"amount|(?<![a-z])amt|(?<![a-z])total",
}
COL_RE = {k: re.compile(v, re.I) for k, v in COLS.items()}
END = re.compile(r"^\W*(?:sub\s*-?\s*total|total|grand|net\s+amount|amount\s+(?:in|chargeable)|in\s+words|"
                 r"rupees|taxable\s+(?:value|amount)|tax'?ble|items\s*:|add\s*:|less\s*:|round|cgst|sgst|igst|"
                 r"कुल|कर\s*योग्य|शब्द|मொத்த)", re.I)
FUSED = re.compile(r"^(\d+(?:\.\d+)?)([A-Za-z]{2,5})$")
PCT = re.compile(r"^(?:gst|igst|cgst|sgst)?@?(\d{1,2}(?:\.\d{1,2})?)%[.,]?$", re.I)


@dataclass
class Cell:
    value: float | None
    token: Token
    kind: str  # num | pct | unit | hsn | x | plus
    text: str


@dataclass
class Row:
    desc: list[Token] = field(default_factory=list)
    tail: list[Cell] = field(default_factory=list)
    line: Line | None = None
    serial: Token | None = None


def header_kinds(text: str) -> set[str]:
    return {k for k, r in COL_RE.items() if r.search(text)}


def find_headers(lines: list[Line]) -> list[int]:
    out = []
    for i, ln in enumerate(lines):
        kinds = header_kinds(ln.text)
        nums = sum(1 for t in ln.tokens if money(clean(t.text)) is not None)
        if len(kinds) >= 3 and nums <= 2 and ("desc" in kinds or "qty" in kinds or "hsn" in kinds):
            out.append(i)
    return out


def _cells(tokens: list[Token]) -> list[Cell]:
    out = []
    for t in tokens:
        tx = clean(t.text).strip("|[]")
        if not tx:
            continue
        if re.fullmatch(r"[-–—]+|nil|n/?a", tx, re.I):
            out.append(Cell(None, t, "dash", tx))  # an empty cell
            continue
        hp = re.fullmatch(r"(?:hsn|sac|hsn/sac)\s*[:\-]?\s*(\d{4,8})", tx, re.I)
        if hp and HSN_RE.match(hp.group(1)):
            out.append(Cell(float(hp.group(1)), t, "hsn", hp.group(1)))
            continue
        up = tx.upper().rstrip(".")
        m = PCT.match(tx)
        fm = FUSED.match(tx)
        if m:
            out.append(Cell(float(m.group(1)), t, "pct", tx))
        elif tx.lower() in ("x", "×", "*"):
            out.append(Cell(None, t, "x", tx))
        elif tx == "+":
            out.append(Cell(None, t, "plus", tx))
        elif up in UNITS:
            out.append(Cell(None, t, "unit", up))
        elif fm and fm.group(2).upper() in UNITS:
            out.append(Cell(float(fm.group(1)), t, "num", fm.group(1)))
            out.append(Cell(None, t, "unit", fm.group(2).upper()))
        elif HSN_RE.match(tx) and "," not in tx and "." not in tx:
            out.append(Cell(float(tx), t, "hsn", tx))
        else:
            v = money(tx)
            if v is None:
                out.append(Cell(None, t, "text", tx))
            else:
                out.append(Cell(v, t, "num", tx))
    return out


def _is_serial(c: Cell) -> bool:
    """A row number: a small integer, possibly with OCR'd punctuation ("2:", "3.")."""
    if c.kind == "text":
        return bool(re.fullmatch(r"\d{1,3}[:.)+*,]", c.text))
    return c.kind in ("num", "hsn") and c.value is not None and c.value <= 999 and float(c.value).is_integer()


def split_row(tokens: list[Token]) -> Row | None:
    cells = _cells(tokens)
    if not cells:
        return None
    # numeric tail: from the right, everything numeric-ish; stop at text
    k = len(cells)
    while k > 0 and cells[k - 1].kind != "text":
        k -= 1
    tail = cells[k:]
    # an HSN code ends the description; anything numeric before it belongs to the description
    hsn_at = next((i for i, c in enumerate(tail) if c.kind == "hsn"), None)
    if hsn_at is not None and hsn_at > 0 and any(c.kind == "text" for c in cells[:k]):
        k += hsn_at
        tail = cells[k:]
    head = cells[:k]
    row = Row()
    if len(head) > 1 and _is_serial(head[0]):
        row.serial = head[0].token
        head = head[1:]
    row.desc = [c.token for c in head]
    row.tail = tail
    return row


def _near(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.6, 0.0015 * abs(b))


@dataclass
class Solved:
    qty: Cell | None = None
    rate: Cell | None = None
    disc: Cell | None = None
    taxable: Cell | None = None
    gst: Cell | None = None
    gst_value: float | None = None
    cgst: Cell | None = None
    sgst: Cell | None = None
    igst: Cell | None = None
    unit: Cell | None = None
    hsn: Cell | None = None
    exact: bool = False  # quantity × rate (− discount) = taxable held
    leftover: int = 0  # non-zero numbers the solution does not explain


def solve(row: Row, cols: set[str], table_decimals: bool = False) -> Solved:
    s = Solved()
    nums = [c for c in row.tail if c.kind in ("num", "pct")]
    s.unit = next((c for c in row.tail if c.kind == "unit"), None)
    s.hsn = next((c for c in row.tail if c.kind == "hsn"), None)
    vals = [c for c in nums if c.kind == "num"]
    # amounts print with two decimals; OCR that drops a decimal point ("81.00" -> "8100") must not pass
    # the table prints amounts with two decimals (judged over all rows, or this row alone)
    decimals = table_decimals or sum(1 for c in vals if re.search(r"\.\d{2}$", c.text)) >= 2

    def fmt_ok(c: Cell) -> bool:
        return not decimals or bool(re.search(r"\.\d{2}$", c.text))

    best: tuple | None = None
    for i, j, k in combinations(range(len(vals)), 3):
        q, r, t = vals[i].value, vals[j].value, vals[k].value
        if q is None or r is None or t is None or q <= 0 or r <= 0 or t <= 0:
            continue
        cand: tuple | None = None
        if not (fmt_ok(vals[j]) and fmt_ok(vals[k])):
            continue
        if _near(q * r, t):
            cand = ((j - i - 1) + (k - j - 1), 0, i, j, None, k)
        else:
            for d in range(j + 1, k):
                dv = abs(vals[d].value or 0)  # discounts print as "136.50" or "-136.50"
                if dv > 0 and _near(q * r - dv, t):
                    cand = ((j - i - 1) + (k - j - 2), 1, i, j, d, k)
                    break
        # cells next to each other win: a stray 1 × 1,166.02 = 1,166.02 from tax columns must not
        if cand and (best is None or cand[:2] < best[:2]):
            best = cand
    if best is not None:
        _, _, i, j, d, k = best
        s.qty, s.rate, s.taxable = vals[i], vals[j], vals[k]
        s.disc = vals[d] if d is not None else None
        if s.disc is None:  # a printed zero discount between rate and amount
            zeros = [vals[x] for x in range(j + 1, k) if vals[x].value == 0 and "." in vals[x].text]
            s.disc = zeros[0] if zeros else None
        s.exact = True
    used = {id(c) for c in (s.qty, s.rate, s.taxable, s.disc) if c is not None}
    if s.taxable is not None and s.taxable.value:
        t = s.taxable.value
        # tax columns come after the rate; numbers before the quantity are part of the description
        after = row.tail.index(s.rate) if s.rate is not None else -1
        rest = [c for c in nums if id(c) not in used and row.tail.index(c) > after]
        # a printed rate is a GST slab, or half of one (CGST and SGST columns each show half)
        rate_cells = [c for c in rest if c.value is not None and (c.value in GST_RATES or c.value * 2 in GST_RATES)]
        # "CGST 9 | amt | SGST 9 | amt": two equal half-rates, each with its own amount
        for a, b in combinations(rate_cells, 2):
            hv = a.value or 0.0
            if hv > 0 and a.value == b.value and hv * 2 in GST_RATES:
                amts = [c for c in rest if c.kind == "num" and c not in (a, b) and c.value and _near(c.value, t * hv / 100)]
                if len(amts) >= 2:
                    s.gst, s.gst_value, s.cgst, s.sgst = a, hv * 2, amts[0], amts[1]
                    return _unit(s, row)
        # tax amounts matching taxable × rate (IGST/total tax) or half of it (CGST, SGST)
        for rc in sorted(rate_cells, key=lambda c: c.kind != "pct"):
            rv = rc.value or 0.0
            full = [c for c in rest if c.kind == "num" and c is not rc and c.value and _near(c.value, t * rv / 100)]
            half = [c for c in rest if c.kind == "num" and c is not rc and c.value and _near(c.value, t * rv / 200)]
            if rv > 0 and len(half) >= 2 and not full:
                # "CGST 9% | amt | SGST 9% | amt": rv is the half rate
                s.gst, s.gst_value, s.cgst, s.sgst = rc, rv * 2 if rv * 2 in GST_RATES else rv, half[0], half[1]
                break
            if rv > 0 and full:
                halves = [c for c in rest if c.kind == "num" and c.value and _near(c.value, t * rv / 200)]
                s.gst, s.gst_value = rc, rv
                if len(halves) >= 2:
                    s.cgst, s.sgst = halves[0], halves[1]
                elif "cgst" in cols and "igst" not in cols:
                    pass
                else:
                    s.igst = full[0]
                break
            if rv > 0:
                half_rate = [c for c in rest if c.kind == "num" and c.value and _near(c.value, t * rv / 100 / 2)]
                if len(half_rate) >= 2:
                    s.gst, s.gst_value, s.cgst, s.sgst = rc, rv, half_rate[0], half_rate[1]
                    break
        if s.gst is None:  # zero-rated: a 0 rate with 0.00 tax amounts
            zero_rate = [c for c in rate_cells if c.value == 0 and "." not in c.text]
            zero_amt = [c for c in rest if c.kind == "num" and c.value == 0 and "." in c.text and c not in zero_rate]
            if zero_rate and zero_amt:
                s.gst, s.gst_value = zero_rate[0], 0.0
                if len(zero_amt) >= 2 and "cgst" in cols:
                    s.cgst, s.sgst = zero_amt[0], zero_amt[1]
                elif "igst" in cols and "cgst" not in cols:
                    s.igst = zero_amt[0]
        if s.gst is None:  # no tax amounts: a rate marked "%" or the one number in a GST% column
            pcts = [c for c in rate_cells if c.kind == "pct"]
            if len(pcts) == 1:
                s.gst, s.gst_value = pcts[0], pcts[0].value
            elif "gst_rate" in cols:
                plain = [c for c in rate_cells if c.kind == "num" and float(c.value or 0).is_integer() or c.value in (0.25, 1.5, 7.5)]
                if len(plain) == 1:
                    s.gst, s.gst_value = plain[0], plain[0].value
        if s.gst is None:  # "CGST 9 | SGST 9" with no amounts matched (OCR misread one): equal half-rates
            pairs = [c for c in rate_cells if c.value]
            if len(pairs) >= 2 and pairs[0].value == pairs[1].value and (pairs[0].value or 0) * 2 in GST_RATES:
                s.gst, s.gst_value = pairs[0], (pairs[0].value or 0) * 2
    explained = {id(c) for c in (s.qty, s.rate, s.disc, s.taxable, s.gst, s.cgst, s.sgst, s.igst) if c is not None}
    s.leftover = sum(1 for c in nums if id(c) not in explained and c.value and
                     not (c.value in GST_RATES and c.kind in ("pct", "num") and c.value < 41))
    return _unit(s, row)


def _unit(s: Solved, row: Row) -> Solved:
    """The unit is the one printed next to the quantity ("50 kg" earlier in the line is description)."""
    units = [c for c in row.tail if c.kind == "unit"]
    if s.qty is not None and units:
        qi = row.tail.index(s.qty)
        after = [c for c in units if row.tail.index(c) > qi]
        s.unit = min(after, key=lambda c: row.tail.index(c)) if after else None
        # cells before the quantity (other than the HSN) are part of the description
        lead = [c for c in row.tail[:qi] if c.kind != "hsn" and c is not s.hsn]
        if lead and (s.hsn is None or row.tail.index(s.hsn) < qi):
            hi = row.tail.index(s.hsn) if s.hsn is not None else -1
            lead = [c for c in row.tail[hi + 1:qi]]
        if s.hsn is None or row.tail.index(s.hsn) > qi:
            lead = [c for c in row.tail[:qi]]
        if lead and all(c.kind in ("num", "unit", "text") for c in lead):
            row.desc = row.desc + [c.token for c in lead if c.token not in row.desc]
    return s


@dataclass
class Table:
    rows: list[tuple[Row, Solved]]
    cols: set[str]
    header_found: bool


def parse_table(lines: list[Line]) -> Table:
    headers = find_headers(lines)
    cols: set[str] = set()
    for h in headers:
        cols |= header_kinds(lines[h].text)
        if h + 1 < len(lines) and not any(money(clean(t.text)) is not None for t in lines[h + 1].tokens):
            cols |= header_kinds(lines[h + 1].text)
    # where rows can be: after each header (repeated on continuation pages) up to the totals block
    spans: list[tuple[int, int]] = []
    starts = headers or []
    if not starts:  # header unreadable: rows are lines with a numeric tail between the parties and the totals
        starts = [0]
    for n, h in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        stop = end
        for i in range(h + 1, end):
            if END.search(lines[i].segs[0].text) or (lines[i].segs and END.search(lines[i].text) and
                                                     len(lines[i].tokens) <= 6 and not _looks_like_row(lines[i])):
                stop = i
                break
        spans.append((h + 1 if headers else h, stop))
    rows: list[tuple[Row, Solved | None]] = []
    for a, b in spans:
        pending: list[Token] = []
        pend_y: float | None = None
        for i in range(a, b):
            ln = lines[i]
            if headers and i > a and ln.y0 - lines[i - 1].y1 > 6 * ln.height and rows:
                break
            if not _looks_like_row(ln):
                txt = [t for t in ln.tokens if clean(t.text).strip("|[]")]
                if not txt or (not rows and header_kinds(ln.text)) or re.match(r"^\W*\d{1,2}\.\s+[A-Za-z]", ln.text):
                    pending, pend_y = [], None  # header continuation or a numbered section heading
                    continue
                if pending and pend_y is not None and ln.y0 - pend_y > 1.6 * ln.height:
                    pending = []
                pending.extend(txt)
                pend_y = ln.y1
                continue
            row = split_row(ln.tokens)
            if row is None:
                continue
            row.line = ln
            if pending and pend_y is not None and ln.y0 - pend_y > 1.6 * ln.height:
                pending = []
            if pending:
                if not row.desc or len(row.desc) <= 1 and not re.search(r"[A-Za-zऀ-෿]{3}",
                                                                          " ".join(t.text for t in row.desc)):
                    row.desc = pending + row.desc  # description printed above its numbers (receipts)
                elif rows and rows[-1][0].desc:
                    rows[-1][0].desc.extend(pending)  # wrapped description of the previous row
                pending = []
            if len([c for c in row.tail if c.kind in ("num", "pct")]) < 2:
                continue
            rows.append((row, None))
        if pending and rows and rows[-1][0].desc and headers and rows[-1][0].line is not None and \
                pend_y is not None and pend_y - rows[-1][0].line.y1 < 2.2 * rows[-1][0].line.height:
            rows[-1][0].desc.extend(pending)
    cells = [c for r, _ in rows for c in r.tail if c.kind == "num" and c.value and c.value >= 10]
    table_decimals = len(cells) >= 4 and sum(bool(re.search(r"\.\d{2}$", c.text)) for c in cells) >= 0.6 * len(cells)
    solved = [(r, solve(r, cols, table_decimals)) for r, _ in rows]
    return Table(solved, cols, bool(headers))


def _looks_like_row(ln: Line) -> bool:
    cells = _cells(ln.tokens)
    nums = [c for c in cells if c.kind in ("num", "pct") and c.value is not None]
    money_like = [c for c in nums if c.kind == "num" and ("." in c.text or "," in c.text)]
    return len(nums) >= 2 and len(money_like) >= 1


def emit(table: Table, f: Fields, absent_conf: float) -> int:
    n = 0
    for row, s in table.rows:
        p = f"line_items[{n}]"
        rc = 0.94 if s.exact else 0.62
        desc = " ".join(clean(t.text) for t in row.desc).strip(" |-:")
        desc = re.sub(r"\s+([,.)])", r"\1", desc)
        if re.search(r"[A-Za-zऀ-෿]", desc):
            # free text has no check: trust it only when it is one piece of the row, not text gathered from
            # other columns (a bank account, an IFSC code) or long digit runs
            segs = {id(sg) for t in row.desc if row.line is not None for sg in row.line.segs if t in sg.tokens}
            clean_desc = len(segs) <= 1 and not re.search(r"\d{7,}|[A-Z]{4}0[A-Z0-9]{6}", desc)
            f.put(f"{p}.description", desc, row.desc,
                  (0.88 if clean_desc and s.exact else 0.7) - 0.7 * (1 - token_conf(row.desc)))
        for name, cell in (("quantity", s.qty), ("rate", s.rate), ("discount", s.disc), ("taxable_value", s.taxable),
                           ("cgst", s.cgst), ("sgst", s.sgst), ("igst", s.igst)):
            if cell is not None and cell.value is not None:
                ocr = 0.3 * (1 - token_conf([cell.token])) if not s.exact else 0.0
                value = abs(cell.value) if name == "discount" else cell.value
                f.put(f"{p}.{name}", value, [cell.token], rc - ocr)
        if s.gst is not None and s.gst_value is not None:
            f.put(f"{p}.gst_rate", s.gst_value, [s.gst.token], (0.93 if s.exact else 0.6) - 0.3 * (1 - token_conf([s.gst.token])))
        if s.unit is not None:
            f.put(f"{p}.unit", s.unit.text, [s.unit.token], 0.92 - 0.6 * (1 - token_conf([s.unit.token])))
        if s.hsn is not None:
            f.put(f"{p}.hsn_sac", s.hsn.text, [s.hsn.token], 0.92 - 1.4 * (1 - token_conf([s.hsn.token])))
        # columns the header does not have are not printed
        if table.header_found:
            absent = {"hsn_sac": "hsn", "discount": "disc", "unit": "unit", "cgst": "cgst", "sgst": "sgst",
                      "igst": "igst", "cess": "cess"}
            for name, col in absent.items():
                if col not in table.cols:
                    f.none(f"{p}.{name}", absent_conf)
        # the row's arithmetic accounts for every number: what is not there is not printed
        if s.exact and s.disc is None and s.leftover == 0:
            f.none(f"{p}.discount", 0.9)
        if s.exact and (s.cgst or s.igst) and s.leftover == 0:
            for name in ("cgst", "sgst", "igst"):
                if getattr(s, name) is None:
                    f.none(f"{p}.{name}", 0.9)
        if s.exact and s.leftover == 0:
            f.none(f"{p}.cess", 0.9)
            if s.gst is not None and not (s.cgst or s.sgst or s.igst):
                for name in ("cgst", "sgst", "igst"):  # a rate but no tax amounts: none are printed
                    f.none(f"{p}.{name}", 0.88)
        n += 1
    return n
