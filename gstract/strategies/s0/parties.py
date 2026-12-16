"""Supplier and recipient: name, GSTIN, address, state code.

The recipient is the block under a "Billed to / Buyer / Customer" label, bounded to its own column so a
"Shipped to" block beside it stays out. The supplier is an explicit "Supplier / Seller" block when there is
one, else the letterhead: the tallest text at the top of page 1 and the lines under it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from gstract.core.bundle import Token
from gstract.gst.states import STATES
from gstract.strategies.layout import Line, Seg
from gstract.strategies.s0.common import Fields, gstins_in, token_conf

RECIP = re.compile(r"bill(?:ed)?\s*to|buyer|recipient|receiver|customer|(?<![a-z])cust(?![a-z])|sold\s*to|"
                   r"party\s*name|(?<![a-z])m/s\b\.?|प्राप्तकर्ता|प्राप्तकता|ग्राहक|खरीदार|"
                   r"வாங்குபவர்|வாடிக்கையாளர்", re.I)
SHIP = re.compile(r"ship(?:ped)?\s*to|consignee|delivery\s+(?:to|address)", re.I)
SUPP = re.compile(r"(?<![a-z])(?:supplier|seller|sold\s+by|from)(?![a-z])\s*(?:details)?\s*[:\-]?", re.I)
FIELD_LINE = re.compile(r"gstin|gst\s*(?:no|#)|uin|state|(?<![a-z])code|phone|(?<![a-z])ph\b|mob|e-?mail|"
                        r"(?<![a-z])pan(?![a-z])|(?<![a-z])cin(?![a-z])|contact|(?<![a-z])tel(?![a-z])|fssai|"
                        r"website|www\.|@", re.I)
STOP_LINE = re.compile(r"place\s+of\s+supply|invoice|reverse\s+charge|(?<![a-z])date(?![a-z])|description|"
                       r"particulars|(?<![a-z])hsn|(?<![a-z])s\.?\s*no|(?<![a-z])sr\b|(?<![a-z])item|bank|"
                       r"details\s+of|terms|declaration", re.I)
LABEL_PREFIX = re.compile(r"^[\W\d]*(?:details\s+of\s+|name\s+of\s+(?:the\s+)?)?$", re.I)
HEAD_JUNK = re.compile(r"^(?:[\s/:\-–()|.]|details|of|bill(?:ed)?\s*to|buyer|recipient|receiver|customer|cust|"
                       r"party|consignee|ship(?:ped)?\s*to|supplier|seller|name|प्राप्तकर्ता|प्राप्तकता|ग्राहक)*", re.I)
TITLE = re.compile(r"tax\s+invoice|bill\s+of\s+supply|credit\s+note|cash\s+(?:bill|memo)|invoice|receipt|"
                   r"original|duplicate|बीजक|e-invoice|estimate|quotation", re.I)
STATE_CODE = re.compile(r"(?:state\s*)?code\s*[:\-]?\s*(\d{2})(?!\d)", re.I)


@dataclass
class Block:
    lines: list[tuple[Line, list[Token]]]  # the line and its tokens inside the block's column
    label_line: int
    x0: float
    x1: float
    head: list[Token] = field(default_factory=list)  # tokens after the label on the label line

    def contains(self, line_index: int, x: float) -> bool:
        return (any(ln.index == line_index for ln, _ in self.lines) or line_index == self.label_line) and \
            self.x0 <= x < self.x1


def _column(ln: Line, seg: Seg) -> tuple[float, float]:
    i = ln.segs.index(seg)
    x0 = seg.x0 - 0.02
    x1 = ln.segs[i + 1].x0 - 0.005 if i + 1 < len(ln.segs) else 1.01
    return x0, x1


def _toks_in(ln: Line, x0: float, x1: float) -> list[Token]:
    return [t for t in ln.tokens if x0 <= (t.bbox[0] + t.bbox[2]) / 2 < x1]


def block_under(lines: list[Line], li: int, seg: Seg, m: re.Match, max_lines: int = 7) -> Block:
    ln = lines[li]
    x0, x1 = _column(ln, seg)
    rest = seg.text[m.end():]
    junk = HEAD_JUNK.match(rest)
    cut = m.end() + (junk.end() if junk else 0)
    head = seg.tokens_in(cut, len(seg.text)) if cut < len(seg.text) else []
    blk = Block([], li, x0, x1, head)
    prev_y = ln.y1
    for nl in lines[li + 1:]:
        if nl.page != ln.page or len(blk.lines) >= max_lines:
            break
        toks = _toks_in(nl, x0, x1)
        if not toks:
            if nl.y0 - prev_y > 3 * ln.height:
                break
            continue
        text = " ".join(t.text for t in toks)
        if nl.y0 - prev_y > 2.6 * max(ln.height, nl.height):
            break
        if (STOP_LINE.search(text) and not FIELD_LINE.search(text)) or RECIP.search(text) or SHIP.search(text) or \
                SUPP.match(text):
            break
        blk.lines.append((nl, toks))
        prev_y = nl.y1
    return blk


def _check_address(f: Fields, path: str) -> None:
    """An Indian address ends in a 6-digit PIN code; without one the lines picked are probably not it."""
    v = f.get(path)
    if v is not None and not re.search(r"(?<!\d)\d{3}\s?\d{3}(?!\d)", str(v)):
        f.doubt(path, "address_without_pin", 0.7)


def _text(toks: list[Token]) -> str:
    return " ".join(t.text for t in toks).strip()


def _join_address(parts: list[str]) -> str:
    out = ""
    for p in parts:
        p = p.strip().strip(",")
        if not p:
            continue
        out = f"{out}, {p}" if out else p
    return out


def read_block(blk: Block, f: Fields, role: str, conf_base: float) -> None:
    rows: list[list[Token]] = []
    if blk.head:
        rows.append(blk.head)
    rows += [toks for _, toks in blk.lines]
    name_done = False
    addr: list[list[Token]] = []
    for toks in rows:
        text = _text(toks)
        if not text:
            continue
        is_field = bool(FIELD_LINE.search(text))
        sg = Seg(toks, toks[0].page)
        g = gstins_in(sg.text)
        if g:
            gt = sg.tokens_in(g[0][1], g[0][2]) or toks
            f.put(f"{role}.gstin", g[0][0], gt, conf_base + 0.05 - 0.6 * (1 - token_conf(gt)))
        m = STATE_CODE.search(text)
        if m and m.group(1) in STATES:
            f.put(f"{role}.state_code", m.group(1), [t for t in toks if m.group(1) in t.text][:1] or toks,
                  conf_base - 0.6 * (1 - token_conf(toks)))
        if is_field:
            if name_done and addr:
                name_done = True  # address ended
                break
            continue
        if not name_done:
            name = re.sub(r"^(m/s\.?|name\s*[:\-])\s*", "", text, flags=re.I).strip(" :,-")
            if len(re.sub(r"[^A-Za-zऀ-෿]", "", name)) >= 3:
                f.put(f"{role}.name", name, toks, conf_base - 0.03 - 0.6 * (1 - token_conf(toks)))
                if len(name.split()) < 2:
                    f.doubt(f"{role}.name", "one_word_name", 0.7)
                name_done = True
            continue
        addr.append(toks)
    if addr:
        toks = [t for row in addr for t in row]
        text = _join_address([_text(r) for r in addr])
        f.put(f"{role}.address", text, toks, conf_base - 0.08 - 0.6 * (1 - token_conf(toks)))
        _check_address(f, f"{role}.address")
    # any later field lines still carry GSTIN / state code
    for toks in rows:
        text = _text(toks)
        m = STATE_CODE.search(text)
        if m and m.group(1) in STATES:
            f.put(f"{role}.state_code", m.group(1), toks[:1], conf_base - 0.6 * (1 - token_conf(toks)))


def find_blocks(lines: list[Line], pattern: re.Pattern, skip: re.Pattern | None = None) -> list[Block]:
    out = []
    for li, ln in enumerate(lines):
        for seg in ln.segs:
            m = pattern.search(seg.text)
            # a party label opens its segment ("Details of Receiver", "3. Buyer:", "प्राप्तकता / Bill To")
            if not m or not LABEL_PREFIX.match(seg.text[:m.start()]):
                continue
            if skip is not None and skip.search(seg.text):
                continue
            blk = block_under(lines, li, seg, m)
            if blk.lines or blk.head:
                out.append(blk)
    return out


def _same_band_prefix(lines: list[Line], seg: Seg) -> list[Token]:
    """Words of the same heading that OCR line grouping put on a neighbouring line ("Sri" | "Enterprises")."""
    h = max(t.bbox[3] - t.bbox[1] for t in seg.tokens)
    cy = (seg.y0 + seg.y1) / 2
    out: list[Token] = []
    x = seg.x0
    cands = [t for ln in lines if ln is not seg.line and ln.page == seg.page for t in ln.tokens
             if abs((t.bbox[1] + t.bbox[3]) / 2 - cy) < 0.35 * h and (t.bbox[3] - t.bbox[1]) > 0.7 * h]
    for t in sorted(cands, key=lambda t: -t.bbox[2]):
        if t.bbox[2] <= x and x - t.bbox[2] < 1.2 * h:
            out.insert(0, t)
            x = t.bbox[0]
    return out


def letterhead(lines: list[Line], stop: int) -> tuple[Seg | None, int]:
    """The supplier's name segment at the top of page 1: the tallest plain text above `stop`."""
    best, best_h, best_i = None, 0.0, -1
    for i, ln in enumerate(lines[:stop]):
        if ln.page != 1:
            break
        for seg in ln.segs:
            text = seg.text
            if TITLE.search(text) and len(TITLE.sub("", text).strip(" /|()-")) < 4:
                continue
            if FIELD_LINE.search(text) or len(re.sub(r"[^A-Za-zऀ-෿]", "", text)) < 4:
                continue
            h = sorted(t.bbox[3] - t.bbox[1] for t in seg.tokens)[len(seg.tokens) // 2]
            if h > best_h * 1.08:
                best, best_h, best_i = seg, h, i
    return best, best_i


def extract_parties(lines: list[Line], f: Fields, absent_conf: float) -> list[Block]:
    """Fills supplier.* and recipient.*; returns the recipient/consignee blocks (to keep their GSTINs out)."""
    recips = find_blocks(lines, RECIP)
    ships = find_blocks(lines, SHIP, skip=RECIP)
    supps = find_blocks(lines, SUPP)
    if recips:
        read_block(recips[0], f, "recipient", 0.92)
        # what the block does not contain is not printed for the recipient
        blk_text = " ".join(t.text for t in recips[0].head) + " " + \
            " ".join(t.text for _, toks in recips[0].lines for t in toks)
        if f.get("recipient.address") is None and len(recips[0].lines) <= (0 if recips[0].head else 1):
            f.none("recipient.address", absent_conf)
        if f.get("recipient.state_code") is None and not re.search(r"code|state", blk_text, re.I):
            f.none("recipient.state_code", absent_conf)
        if f.get("recipient.gstin") is None and not re.search(r"gst|uin", blk_text, re.I):
            f.none("recipient.gstin", absent_conf)
    else:
        # receipts may print the customer with no label, at the right of a header line
        # ("Cashier: Counter 2      Veda Anand", "Cashier: Priya      Walk-in Customer")
        header = lines[:max(1, len(lines) // 2)]
        unlabeled = [seg for ln in header for seg in ln.segs[1:]
                     if re.fullmatch(r"[A-Za-z][A-Za-z .'\-]{1,40}", seg.text.strip()) and not TITLE.search(seg.text)
                     and not FIELD_LINE.search(seg.text) and not STOP_LINE.search(seg.text)]
        named = [seg for seg in unlabeled if re.fullmatch(r"(?:[A-Z][a-z]+\s+){1,3}[A-Z][a-z]+", seg.text.strip())
                 or (seg.line is not None and re.search(r"cashier|counter|served\s+by", seg.line.segs[0].text, re.I))]
        if named:  # a layout guess: offered for review, never accepted on its own
            f.put("recipient.name", named[0].text.strip(), named[0].tokens, 0.72)
        for k in ("name", "address", "state_code"):
            f.none(f"recipient.{k}", 0.6 if unlabeled else absent_conf)
    other = recips[:1] + ships

    if supps:
        read_block(supps[0], f, "supplier", 0.92)
    # letterhead: above the first party/table/invoice-number line
    stop = len(lines)
    for i, ln in enumerate(lines):
        if RECIP.search(ln.text) or SHIP.search(ln.text) or SUPP.match(ln.text) or \
                re.search(r"invoice\s*(?:no|#|number)|description|particulars", ln.text, re.I):
            stop = i
            break
    seg, si = letterhead(lines, max(stop, 1))
    if seg is not None:
        name_toks = _same_band_prefix(lines, seg) + seg.tokens
        name = " ".join(t.text for t in name_toks)
        name = TITLE.sub("", name).strip(" /|-") if TITLE.search(name) else name
        ocr = any(t.source == "ocr" for t in name_toks)
        label_like = bool(re.search(r"[#:]\s*$|(?<![a-z])(?:no|number)\.?\s*[/#:]", name, re.I))
        # names have no check; on OCR'd pages a reading is trusted only when it is clean
        f.put("supplier.name", name.strip(), name_toks, (0.82 if ocr else 0.86) - 0.8 * (1 - token_conf(name_toks)))
        if label_like:
            f.doubt("supplier.name", "label_like_name", 0.5)
        addr: list[list[Token]] = []
        x0, x1 = seg.x0 - 0.03, max(seg.x1 + 0.03, seg.x0 + 0.3)
        centre = (seg.x0 + seg.x1) / 2
        centred = abs(centre - 0.5) < 0.06
        for ln in lines[si + 1: stop if stop > si + 1 else si + 6]:
            if centred and abs((ln.x0 + ln.x1) / 2 - centre) < 0.06:
                toks = list(ln.tokens)  # centred letterhead: the whole centred line
            else:
                toks = [t for t in ln.tokens if x0 <= t.bbox[0] <= x1 or x0 <= (t.bbox[0] + t.bbox[2]) / 2 <= x1]
            text = _text(toks)
            if not toks or TITLE.search(text) and len(TITLE.sub("", text).strip()) < 4:
                if addr:
                    break
                continue
            if FIELD_LINE.search(text) or STOP_LINE.search(text):
                if addr:
                    break
                continue
            addr.append(toks)
            if len(addr) >= 4:
                break
        if addr:
            toks = [t for r in addr for t in r]
            text = _join_address([_text(r) for r in addr])
            f.put("supplier.address", text, toks, 0.84 - 0.6 * (1 - token_conf(toks)))
            _check_address(f, "supplier.address")
        # supplier state code in the letterhead region ("State: Rajasthan Code: 08")
        for ln in lines[:stop]:
            if any(b.contains(ln.index, ln.x0) for b in other):
                continue
            m = STATE_CODE.search(ln.text)
            if m and m.group(1) in STATES:
                f.put("supplier.state_code", m.group(1), ln.tokens_in(m.start(1), m.end(1)),
                      0.9 - 0.6 * (1 - token_conf(ln.tokens)))
                break
    if f.get("supplier.state_code") is None and not any(STATE_CODE.search(ln.text) or
                                                        re.search(r"state\s*code|राज्य\s*कोड", ln.text, re.I)
                                                        for ln in lines):
        f.none("supplier.state_code", absent_conf)
    return other
