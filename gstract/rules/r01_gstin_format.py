"""R1: GSTIN format: 2-digit state code, 10-character PAN, entity character, "Z", check character."""

from __future__ import annotations

from gstract.gst.gstin import format_problems
from gstract.rules.base import RuleContext, fail, ok, skip
from gstract.schema import Invoice

ID = "R1"


def check(inv: Invoice, ctx: RuleContext):
    out = []
    for party in ("supplier", "recipient"):
        g = getattr(inv, party).gstin
        path = f"{party}.gstin"
        if g is None:
            if party == "supplier":
                out.append(fail(ID, [path], "supplier GSTIN is missing"))
            else:
                out.append(skip(ID, "recipient has no GSTIN (unregistered buyer)"))
            continue
        problems = format_problems(g)
        out.append(fail(ID, [path], f"{path} {g!r}: " + "; ".join(problems)) if problems else ok(ID, path))
    return out
