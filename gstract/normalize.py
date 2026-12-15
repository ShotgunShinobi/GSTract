"""Value normalisation shared by strategies, rules and scorers."""

from __future__ import annotations

import datetime as dt
import re
import unicodedata

_MONTHS = {m.lower(): i for i, m in enumerate(
    ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]) if m}
_MONTHS.update({"sept": 9, "june": 6, "july": 7, "march": 3, "april": 4, "august": 8, "january": 1,
                "february": 2, "october": 10, "november": 11, "december": 12, "september": 9})

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_TAMIL_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")


def ascii_digits(s: str) -> str:
    return s.translate(_DEVANAGARI_DIGITS).translate(_TAMIL_DIGITS)


def to_number(v) -> float | None:
    """'₹ 1,23,456.50' -> 123456.5; '(12.00)' -> -12.0; '-0.40' -> -0.4; None on failure."""
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = ascii_digits(str(v)).strip()
    if not s:
        return None
    neg = s.startswith("(") and s.endswith(")") or s.startswith("-") or s.endswith("-")
    s = re.sub(r"(?i)(rs\.?|inr|₹|%|/-)", "", s)
    s = s.replace(",", "").replace(" ", "")
    m = re.search(r"\d+(?:\.\d+)?", s)
    if not m:
        return None
    val = float(m.group(0))
    return -val if neg else val


def to_bool(v) -> bool | None:
    if v is None or isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"yes", "y", "true", "1", "applicable", "हाँ", "ஆம்"}:
        return True
    if s in {"no", "n", "false", "0", "not applicable", "na", "n/a", "नहीं", "இல்லை"}:
        return False
    return None


def to_date(v) -> dt.date | None:
    if v is None:
        return None
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    s = ascii_digits(str(v)).strip()
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s, flags=re.I)
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        return _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})", s)
    if m:  # Indian invoices print day first
        y = int(m.group(3))
        y = y + 2000 if y < 100 else y
        return _safe_date(y, int(m.group(2)), int(m.group(1)))
    m = re.fullmatch(r"(\d{1,2})[\s\-/.]*([A-Za-z]{3,9})[\s\-/.,]*(\d{2,4})", s)
    if m and m.group(2).lower() in _MONTHS:
        y = int(m.group(3))
        y = y + 2000 if y < 100 else y
        return _safe_date(y, _MONTHS[m.group(2).lower()], int(m.group(1)))
    m = re.fullmatch(r"([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})", s)
    if m and m.group(1).lower() in _MONTHS:
        return _safe_date(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
    return None


def _safe_date(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def to_date_iso(v) -> str | None:
    d = to_date(v)
    return d.isoformat() if d else None


def norm_id(v) -> str | None:
    """IDs and codes: uppercase, drop whitespace; keep separators that are part of the ID."""
    if v is None:
        return None
    s = ascii_digits(str(v)).strip().upper()
    s = re.sub(r"\s+", "", s)
    return s or None


def norm_text(v) -> str | None:
    if v is None:
        return None
    s = unicodedata.normalize("NFKC", str(v)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = " ".join(s.split())
    return s or None


def round2(x: float | None) -> float | None:
    return None if x is None else round(x + 0.0, 2)


def fmt_indian(amount: float, decimals: int = 2) -> str:
    """1234567.5 -> '12,34,567.50' (Indian digit grouping)."""
    neg = amount < 0
    amount = abs(amount)
    whole, frac = f"{amount:.{decimals}f}".split(".") if decimals else (f"{amount:.0f}", "")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups: list[str] = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    s = whole + (f".{frac}" if decimals else "")
    return f"-{s}" if neg else s


def fmt_western(amount: float, decimals: int = 2) -> str:
    return f"{amount:,.{decimals}f}"
