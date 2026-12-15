"""GSTIN structure and check character (design doc, Appendix A, R1/R2).

A GSTIN is 15 characters: 2-digit state code, 10-character PAN, an entity
character (1-9 or A-Z), the default character "Z", and a check character
computed with a Luhn mod 36 over the first 14 characters.
"""

from __future__ import annotations

import random
import re

from gstract.gst.states import is_valid_state_code

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# PAN 4th character: holder type (C company, P person, H HUF, F firm, A AOP, T trust,
# B BOI, L local authority, J artificial juridical person, G government).
PAN_HOLDER_TYPES = "CPHFATBLJG"

GSTIN_RE = re.compile(r"^(\d{2})([A-Z]{5}\d{4}[A-Z])([1-9A-Z])Z([0-9A-Z])$")
GSTIN_SEARCH_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")


def normalize(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"[\s\-./]", "", str(value)).upper()
    return cleaned or None


def check_char(first14: str) -> str:
    """Luhn mod 36 check character over the first 14 characters."""
    total = 0
    for i, ch in enumerate(first14.upper()):
        v = ALPHABET.index(ch) * (1 if i % 2 == 0 else 2)
        total += v // 36 + v % 36
    return ALPHABET[(36 - total % 36) % 36]


def format_problems(gstin: str | None) -> list[str]:
    """R1: structural problems, empty when the format is valid."""
    g = normalize(gstin)
    if not g:
        return ["missing"]
    if len(g) != 15:
        return [f"length {len(g)}, expected 15"]
    problems = []
    if not g[:2].isdigit():
        problems.append("state code is not 2 digits")
    elif not is_valid_state_code(g[:2]):
        problems.append(f"unknown state code {g[:2]}")
    pan = g[2:12]
    if not re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", pan):
        problems.append("PAN part is not 5 letters, 4 digits, 1 letter")
    elif pan[3] not in PAN_HOLDER_TYPES:
        problems.append(f"PAN holder type {pan[3]!r} is not valid")
    if g[12] not in ALPHABET[1:]:
        problems.append("entity character must be 1-9 or A-Z")
    if g[13] != "Z":
        problems.append("14th character must be Z")
    if g[14] not in ALPHABET:
        problems.append("check character is not alphanumeric")
    return problems


def has_valid_check_char(gstin: str | None) -> bool:
    """R2: the 15th character matches the mod 36 calculation."""
    g = normalize(gstin)
    if not g or len(g) != 15 or any(c not in ALPHABET for c in g):
        return False
    return check_char(g[:14]) == g[14]


def is_valid(gstin: str | None) -> bool:
    return not format_problems(gstin) and has_valid_check_char(gstin)


def random_pan(rng: random.Random, holder_type: str | None = None, name_initial: str | None = None) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    first3 = "".join(rng.choice(letters) for _ in range(3))
    holder = holder_type or rng.choice("CCCCPPFFH")
    fifth = (name_initial or rng.choice(letters)).upper()
    if fifth not in letters:
        fifth = rng.choice(letters)
    digits = f"{rng.randint(1, 9999):04d}"
    return f"{first3}{holder}{fifth}{digits}{rng.choice(letters)}"


def random_gstin(rng: random.Random, state_code: str, holder_type: str | None = None,
                 name_initial: str | None = None) -> str:
    entity = rng.choice("1111111112223A")
    first14 = f"{state_code}{random_pan(rng, holder_type, name_initial)}{entity}Z"
    return first14 + check_char(first14)
