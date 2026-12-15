"""Amounts in words using the Indian system (lakh, crore), both directions (R7)."""

from __future__ import annotations

import re

ONES = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
        "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def _below_hundred(n: int) -> str:
    if n < 20:
        return ONES[n]
    return (TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")).strip()


def _below_thousand(n: int) -> str:
    parts = []
    if n >= 100:
        parts.append(ONES[n // 100] + " Hundred")
        n %= 100
    if n:
        parts.append(_below_hundred(n))
    return " ".join(parts)


def int_to_words(n: int) -> str:
    if n == 0:
        return "Zero"
    parts = []
    crore, n = divmod(n, 10_000_000)
    lakh, n = divmod(n, 100_000)
    thousand, n = divmod(n, 1000)
    if crore:
        parts.append(int_to_words(crore) + " Crore")
    if lakh:
        parts.append(_below_hundred(lakh) + " Lakh")
    if thousand:
        parts.append(_below_hundred(thousand) + " Thousand")
    if n:
        parts.append(_below_thousand(n))
    return " ".join(parts)


def amount_to_words(amount: float, style: str = "rupees_only") -> str:
    """Render an amount the way Indian invoices print it.

    Styles: rupees_only -> "Rupees One Lakh Twenty Thousand and Fifty Paise Only"
            inr         -> "INR One Lakh Twenty Thousand Fifty Paise Only"
            plain       -> "One Lakh Twenty Thousand Rupees and Fifty Paise Only"
    """
    total_paise = round(amount * 100)
    rupees, paise = divmod(total_paise, 100)
    words = int_to_words(rupees)
    paise_part = f" and {_below_hundred(paise)} Paise" if paise else ""
    if style == "inr":
        return f"INR {words}{paise_part.replace(' and', '')} Only"
    if style == "plain":
        return f"{words} Rupees{paise_part} Only"
    return f"Rupees {words}{paise_part} Only"


_WORD_VALUES = {w.lower(): i for i, w in enumerate(ONES) if w}
_WORD_VALUES.update({w.lower(): i * 10 for i, w in enumerate(TENS) if w})
_WORD_VALUES.update({"zero": 0, "fourty": 40, "ninty": 90})
_SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
           "lacs": 100_000, "crore": 10_000_000, "crores": 10_000_000, "million": 1_000_000}
_IGNORED = {"rupees", "rupee", "rs", "inr", "only", "and", "of", "amount", "total", "in", "words", "the"}


def _parse_int_words(tokens: list[str]) -> int | None:
    total = 0
    current = 0
    seen = False
    for tok in tokens:
        if tok in _WORD_VALUES:
            current += _WORD_VALUES[tok]
            seen = True
        elif tok == "hundred":
            current = max(current, 1) * 100
            seen = True
        elif tok in _SCALES:
            total += max(current, 1) * _SCALES[tok]
            current = 0
            seen = True
        elif tok in _IGNORED:
            continue
        else:
            return None
    return total + current if seen else None


def words_to_amount(text: str | None) -> float | None:
    """Parse 'Rupees One Lakh Two Thousand and Fifty Paise Only' -> 102000.50. None if unparseable."""
    if not text:
        return None
    low = text.lower().replace("-", " ")
    low = re.sub(r"[^a-z ]", " ", low)
    tokens = low.split()
    if not tokens:
        return None
    if "paise" in tokens or "paisa" in tokens:
        idx = tokens.index("paise") if "paise" in tokens else tokens.index("paisa")
        before = tokens[:idx]
        # The paise number is below 100: at most "<tens> <ones>" right before "paise".
        j = len(before)
        if j and before[j - 1] in _WORD_VALUES:
            j -= 1
            last = _WORD_VALUES[before[j]]
            if 1 <= last <= 9 and j and before[j - 1] in _WORD_VALUES and _WORD_VALUES[before[j - 1]] in range(20, 100, 10):
                j -= 1
        rupee_tokens, paise_tokens = before[:j], before[j:]
        if all(t in _IGNORED for t in rupee_tokens):
            rupees: int | None = 0
        else:
            rupees = _parse_int_words(rupee_tokens)
        paise = _parse_int_words(paise_tokens) if paise_tokens else 0
        if rupees is None or paise is None:
            return None
        return round(rupees + paise / 100, 2)
    rupees = _parse_int_words(tokens)
    return float(rupees) if rupees is not None else None
