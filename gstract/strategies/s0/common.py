"""Shared pieces of the rule-based extractor: patterns, number parsing, and the field collector."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from gstract.core.bundle import DocumentBundle, Token, union_box
from gstract.gst.gstin import is_valid
from gstract.gst.states import STATES
from gstract.normalize import to_number
from gstract.result import FieldResult

GST_RATES = (0.0, 0.1, 0.25, 1.0, 1.5, 3.0, 5.0, 6.0, 7.5, 9.0, 12.0, 14.0, 18.0, 20.0, 28.0, 40.0)
# Unit quantity codes (GST UQC list) plus common short forms printed on bills
UNITS = {
    "BAG", "BAL", "BDL", "BKL", "BOU", "BOX", "BTL", "BUN", "CAN", "CBM", "CCM", "CMS", "CTN", "DOZ", "DRM",
    "GGK", "GMS", "GRS", "GYD", "KGS", "KLR", "KME", "LTR", "MLT", "MTR", "MTS", "NOS", "PAC", "PCS", "PRS",
    "QTL", "ROL", "SET", "SQF", "SQM", "SQY", "TBS", "TGM", "THD", "TON", "TUB", "UGS", "UNT", "YDS", "OTH",
    "KG", "PKT", "JAR", "TRP", "HRS", "HR", "NO", "PC", "LTRS", "MT", "SQFT", "EA", "EACH", "UNIT", "UNITS",
}
MONEY = r"\(?-?\s*(?:₹|rs\.?|inr)?\s*-?\d[\d,]*(?:\.\d{1,2})?\)?"
NUM_RE = re.compile(r"^[-+]?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d{1,3})?$")
DATE_RE = re.compile(r"(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{2,4}|\d{4}-\d{2}-\d{2}|"
                     r"\d{1,2}[- ]?[A-Za-z]{3,9}[-, ]+\d{2,4})")
GSTIN_LOOSE = re.compile(r"[0-9OIlSB]{2}[A-Z0-9]{5}[0-9OIlSBZG]{4}[A-Z0-9][A-Z0-9][Z2][A-Z0-9]")
HSN_RE = re.compile(r"^\d{4}(?:\d{2}){0,2}$")

_TO_DIGIT = str.maketrans("OIlSBZGQDJ", "0115826001")
_TO_ALPHA = str.maketrans("01582674", "OISBZGTA")
_SYMBOLS = str.maketrans({")": "J", "]": "J", "}": "J", "|": "I", "!": "I", "$": "S", "₹": "B", "@": "0",
                          "(": "C", "[": "C", "{": "C", "€": "E", "£": "E", "§": "S"})
_DIGIT_POS = (0, 1, 7, 8, 9, 10)
_ALPHA_POS = (2, 3, 4, 5, 6, 11)


def repair_gstin(s: str) -> str | None:
    """Undo OCR confusions where the GSTIN format fixes a character's class (O/0, I/1, S/5, B/8, J/1...).

    Returns the GSTIN only if it then has a valid state code and check character. The check character is
    never recomputed: it is what makes a repair trustworthy.
    """
    s = re.sub(r"[^0-9A-Za-z]", "", s.translate(_SYMBOLS)).upper()
    if len(s) != 15:
        return None
    if is_valid(s) and s[:2] in STATES:
        return s
    chars = list(s)
    for i in _DIGIT_POS:
        chars[i] = chars[i].translate(_TO_DIGIT)
    for i in _ALPHA_POS:
        chars[i] = chars[i].translate(_TO_ALPHA)
    if chars[13] == "2":
        chars[13] = "Z"
    fixed = "".join(chars)
    return fixed if is_valid(fixed) and fixed[:2] in STATES else None


def gstins_in(text: str) -> list[tuple[str, int, int]]:
    """Valid GSTINs in a text, with OCR repair, as (gstin, start, end) spans of the original text.

    Scans 15-character runs; a 16-character run with one character OCR added is tried with each single
    deletion.
    """
    chars, idx = [], []
    for i, c in enumerate(text.translate(_SYMBOLS)):
        if c.isalnum():
            chars.append(c)
            idx.append(i)
    s = "".join(chars)
    out: list[tuple[str, int, int]] = []
    i = 0
    while i + 15 <= len(s):
        g = repair_gstin(s[i:i + 15])
        if g:
            out.append((g, idx[i], idx[i + 14] + 1))
            i += 15
            continue
        if i + 16 <= len(s) and re.match(r"[0-9OIlSB]{2}[A-Za-z]", s[i:i + 3]):
            w = s[i:i + 16]
            hits = {r for k in range(2, 16) if (r := repair_gstin(w[:k] + w[k + 1:]))}
            if len(hits) == 1:  # exactly one deletion gives a valid GSTIN
                out.append((hits.pop(), idx[i], idx[i + 15] + 1))
                i += 16
                continue
        i += 1
    return out


def money(text: str) -> float | None:
    """'₹ 1,23,456.00' -> 123456.0; '(12.5)' -> -12.5; None if not a plain amount."""
    t = text.strip().replace("₹", "").replace(" ", "").rstrip("._|'")
    t = re.sub(r"^(rs\.?|inr)", "", t, flags=re.I)
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()")
    if not re.fullmatch(r"[-+]?\d[\d,]*(?:\.\d{1,3})?", t):
        return None
    v = to_number(t)
    return -v if (neg and v is not None) else v


@dataclass
class Fields:
    """Collects field values with confidence and evidence boxes (in original-page fractions)."""

    bundle: DocumentBundle
    found: dict[str, FieldResult] = field(default_factory=dict)
    absent: dict[str, float] = field(default_factory=dict)  # path -> confidence that it is not printed

    def put(self, path: str, value, tokens: list[Token] | None, conf: float, replace: bool = False) -> None:
        if value is None or (path in self.found and not replace):
            return
        fr = FieldResult(value=value, confidence=round(min(max(conf, 0.0), 0.99), 3))
        toks = [t for t in tokens or [] if t is not None]
        if toks:
            page = toks[0].page
            same = [t for t in toks if t.page == page]
            box = union_box(same)
            if box is not None:
                fr.page = page
                fr.bbox = self.bundle.pages[page - 1].box_to_original(box)
        self.found[path] = fr

    def get(self, path: str):
        fr = self.found.get(path)
        return fr.value if fr else None

    def conf(self, path: str) -> float:
        fr = self.found.get(path)
        return fr.confidence if fr else 0.0

    def doubt(self, path: str, reason: str, cap: float) -> None:
        """Cap a field for a structural reason. A second reading that agrees cannot lift it: both may share
        the same blind spot (the merge with the layout model checks this mark)."""
        if path in self.found:
            fr = self.found[path]
            fr.confidence = round(min(fr.confidence, cap), 3)
            fr.decided_by = f"doubt:{reason}"

    def set_conf(self, path: str, conf: float) -> None:
        if path in self.found:
            self.found[path].confidence = round(min(max(conf, 0.0), 0.99), 3)

    def none(self, path: str, conf: float) -> None:
        """Record that a field is (probably) not printed."""
        if path not in self.found:
            self.absent[path] = max(self.absent.get(path, 0.0), conf)


def token_conf(tokens: list[Token]) -> float:
    """Reading confidence of a value: the weakest token (PDF text is 1.0 unless marked unreliable)."""
    if not tokens:
        return 0.5
    return min(t.conf for t in tokens)
