"""Invoice header fields: number, date, type, place of supply, reverse charge, IRN."""

from __future__ import annotations

import datetime as dt
import re

from gstract.core.bundle import DocumentBundle
from gstract.gst.states import STATES, code_for_name
from gstract.normalize import to_date_iso
from gstract.strategies.layout import Line, Seg, find
from gstract.strategies.s0.common import DATE_RE, Fields, token_conf

INVNO_LABELS = [
    r"(?<![a-z])(?:tax\s+)?(?:invoice|inv|bill|document|doc|receipt|voucher|(?:cash\s+)?memo|credit\s+note|cn)"
    r"\s*\.?\s*(?:no|number|num|#)(?![a-z])\.?",
    r"बीजक\s*(?:संख्या|सं\.?|क्र)|बिल\s*(?:संख्या|नं)|விலைப்பட்டியல்\s*எண்|பில்\s*எண்",
    r"(?<![a-z])bill\s*[:#]",
    r"^\s*no\s*[.:]",
]
# labels that look like an invoice-number label but are something else
INVNO_NOT = re.compile(r"(e-?way|ack|a/c|account|door|plot|phone|mob|vehicle|order|p\.?o|challan|lr|gr|"
                       r"rr|tracking|ref|irn|eway)\W*$", re.I)
INVNO_VALUE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9/\-_.]*\d[A-Za-z0-9/\-_.]*)")

DATE_LABELS = [
    r"(?:invoice|inv|bill|document|doc|cn|credit\s+note)\s*\.?\s*(?:date|dt)\b|date\s+of\s+(?:invoice|issue)|"
    r"dated|दिनांक|தேதி",
    r"(?<![a-z])(?:date|dt)\b",
]
DATE_NOT = re.compile(r"(ack|print|due|order|p\.?o|challan|supply|delivery|way\s*bill|irn|ack\.)\W*$", re.I)
EARLIEST = dt.date(2017, 7, 1)


def _context_ok(seg: Seg, m: re.Match, not_re: re.Pattern) -> bool:
    before = seg.text[max(0, m.start() - 14):m.start()]
    if not_re.search(before):
        return False
    # a bare "No." is an invoice-number label only next to a date ("No. 993  Date 03/01/2026"),
    # not in an address ("No. 124-A, Kurian Marg")
    if re.fullmatch(r"\s*no\s*[.:]", m.group(0), re.I) and seg.line is not None:
        return bool(re.search(r"(?<![a-z])(date|dt|dated)(?![a-z])", seg.line.text, re.I))
    return True


def _base_conf(tokens, where: str, base: float = 0.93) -> float:
    c = base - 0.9 * (1 - token_conf(tokens))
    return c - (0.05 if where == "below" else 0.0)


def fix_invoice_number(text: str, ocr: bool) -> tuple[str, bool]:
    """Trim punctuation; for OCR text undo l/I and O/0 swaps that the surrounding characters make obvious."""
    t = text.strip(".,;:")
    if not ocr:
        return t, False
    t = re.sub(r"[^A-Za-z0-9/\-_.]", "", t)  # OCR noise such as "IN\\V/25-26/4201"
    fixed = list(t)
    for i, c in enumerate(t):
        prev = t[i - 1] if i else ""
        nxt = t[i + 1] if i + 1 < len(t) else ""
        if c == "l" and (prev.isupper() or nxt.isupper() or not prev):
            fixed[i] = "I"
        elif c in "Oo" and (prev.isdigit() and (nxt.isdigit() or not nxt)):
            fixed[i] = "0"
    out = "".join(fixed)
    return out, out != t


def parse_date(text: str, today: dt.date) -> str | None:
    t = re.sub(r"\s*([./-])\s*", r"\1", text.strip())
    iso = to_date_iso(t)
    if not iso:
        return None
    d = dt.date.fromisoformat(iso)
    if not (EARLIEST <= d <= today + dt.timedelta(days=30)):
        return None
    return iso


def extract_header(lines: list[Line], f: Fields, bundle: DocumentBundle, today: dt.date, absent_conf: float) -> None:
    text_all = "\n".join(ln.text for ln in lines)

    # invoice number
    for lab in INVNO_LABELS:
        hit = find(lines, lab, INVNO_VALUE, accept=lambda s, m: _context_ok(s, m, INVNO_NOT),
                   stop=max(1, len(lines) * 2 // 3))
        if hit and not DATE_RE.fullmatch(hit.text) and len(hit.text.strip(".,;:")) <= 16:
            ocr = any(t.source == "ocr" for t in hit.tokens)
            value, repaired = fix_invoice_number(hit.text, ocr)
            conf = _base_conf(hit.tokens, hit.where) - (0.1 if repaired else 0) - (0.05 if lab == INVNO_LABELS[-1] else 0)
            if ocr and token_conf(hit.tokens) < 0.93:
                conf = min(conf, 0.78)  # no check character: an OCR'd number is trusted only when read cleanly
            f.put("invoice_number", value, hit.tokens, conf)
            break
    # invoice date
    for lab in DATE_LABELS:
        hit = find(lines, lab, DATE_RE, accept=lambda s, m: _context_ok(s, m, DATE_NOT), stop=max(1, len(lines) * 2 // 3))
        if hit:
            iso = parse_date(hit.text, today)
            if iso:
                f.put("invoice_date", iso, hit.tokens, _base_conf(hit.tokens, hit.where))
                break
    if f.get("invoice_date") is None:  # an unlabelled date near the top (receipts: "Bill:003519 10/10/26 16:51")
        for ln in lines[: max(1, len(lines) // 2)]:
            m = DATE_RE.search(ln.text)
            if m and not DATE_NOT.search(ln.text[:m.start()]):
                iso = parse_date(m.group(1), today)
                if iso:
                    f.put("invoice_date", iso, ln.tokens_in(m.start(1), m.end(1)), _base_conf(ln.tokens, "same") - 0.1)
                    break

    # place of supply
    pos_lab = r"place\s+of\s+supply|(?<![a-z0-9])p\.?o\.?s\.?\s*[:\-]|आपूर्ति\s*का\s*स्थान|आपूत\s*का\s*स्थान|வழங்கும்\s*இடம்"
    hit = find(lines, pos_lab, r"^(\d{1,2}\b[^|]{0,30}|[A-Za-z][A-Za-z .&]{2,40})")
    if hit:
        code = None
        m = re.match(r"\s*(\d{1,2})\b", hit.text)
        if m and m.group(1).zfill(2) in STATES:
            code = m.group(1).zfill(2)
        else:
            code = code_for_name(hit.text.split("(")[0])
        if code:
            f.put("place_of_supply", code, hit.tokens, _base_conf(hit.tokens, hit.where))
    elif not re.search(pos_lab, text_all, re.I):
        f.none("place_of_supply", absent_conf)

    # reverse charge
    rc_lab = r"reverse\s*charge|रिवर्स\s*चार्ज|रवस\s*चाज|आरसीएम"
    hit = find(lines, rc_lab, r"^(yes|no|y|n|हाँ|हां|नहीं)(?![a-z])")
    if hit:
        v = hit.text.lower()
        f.put("reverse_charge", v.startswith(("y", "हा")), hit.tokens, _base_conf(hit.tokens, hit.where))
    elif not re.search(rc_lab, text_all, re.I):
        f.none("reverse_charge", absent_conf)

    # document type: the title near the top, or "Document Type: ..."
    hit = find(lines, r"document\s+type|doc\.?\s+type", r"^(tax\s+invoice|credit\s+note|bill\s+of\s+supply|debit\s+note)")
    kinds = [("credit_note", r"credit\s+note|जमा\s+पत्र"), ("bill_of_supply", r"bill\s+of\s+supply|आपूर्ति\s+का\s+बिल"),
             ("tax_invoice", r"tax\s+invoice|कर\s+बीजक|வரி\s+விலைப்பட்டியல்")]
    if hit:
        for kind, pat in kinds:
            if re.search(pat, hit.text, re.I):
                f.put("invoice_type", kind, hit.tokens, _base_conf(hit.tokens, hit.where))
    if f.get("invoice_type") is None:
        top = [ln for ln in lines if ln.page == 1][: max(4, len(lines) // 3)]
        for kind, pat in kinds:
            for ln in top:
                for seg in ln.segs:
                    m = re.search(pat, seg.text, re.I)
                    # a title stands alone in its segment ("TAX INVOICE", "Bhargava Ltd | कर बीजक / TAX INVOICE")
                    if m and len(re.sub(pat + r"|original|duplicate|for\s+recipient|[()/\s-]", "", seg.text,
                                        flags=re.I)) <= 12:
                        f.put("invoice_type", kind, seg.tokens_in(m.start(), m.end()), _base_conf(seg.tokens, "same"))
                        break
                if f.get("invoice_type"):
                    break
            if f.get("invoice_type"):
                break
        if f.get("invoice_type") is None and not re.search("|".join(p for _, p in kinds), text_all, re.I):
            f.none("invoice_type", absent_conf)

    # IRN (64 hex characters, often wrapped or split by OCR)
    hit = find(lines, r"(?<![a-z])irn(?![a-z])", r"^([0-9a-fA-F][0-9a-fA-F ]{40,80})")
    if hit:
        irn = re.sub(r"\s", "", hit.text).lower()
        if re.fullmatch(r"[0-9a-f]{64}", irn):
            f.put("irn", irn, hit.tokens, _base_conf(hit.tokens, hit.where))
    for q in bundle.qr:
        if q.signature_valid and q.data and isinstance(q.data.get("Irn"), str):
            qirn = q.data["Irn"].lower()
            if f.get("irn") in (None, qirn):
                f.put("irn", qirn, (hit.tokens if hit else None), 0.97, replace=True)
    if f.get("irn") is None and not re.search(r"(?<![a-z])irn(?![a-z])", text_all, re.I) and not bundle.qr:
        f.none("irn", absent_conf)
