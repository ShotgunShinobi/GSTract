"""R2: GSTIN check character matches the Luhn mod 36 calculation over the first 14 characters."""

from __future__ import annotations

from gstract.gst.gstin import check_char, format_problems, has_valid_check_char, normalize
from gstract.rules.base import RuleContext, fail, ok, skip
from gstract.schema import Invoice

ID = "R2"


def check(inv: Invoice, ctx: RuleContext):
    out = []
    for party in ("supplier", "recipient"):
        g = normalize(getattr(inv, party).gstin)
        path = f"{party}.gstin"
        if g is None or len(g) != 15 or format_problems(g):
            out.append(skip(ID, f"{path} not checked: missing or malformed (see R1)"))
            continue
        if has_valid_check_char(g):
            out.append(ok(ID, path))
        else:
            out.append(fail(ID, [path], f"{path} {g}: check character should be {check_char(g[:14])}, not {g[14]}"))
    return out
