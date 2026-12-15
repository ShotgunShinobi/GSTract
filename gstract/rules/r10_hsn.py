"""R10: HSN/SAC codes are 4, 6 or 8 digits."""

from __future__ import annotations

import re

from gstract.rules.base import RuleContext, fail, ok, skip
from gstract.schema import Invoice

ID = "R10"


def check(inv: Invoice, ctx: RuleContext):
    out = []
    seen = False
    for i, li in enumerate(inv.line_items):
        if li.hsn_sac is None:
            continue
        seen = True
        code = str(li.hsn_sac).strip()
        if not re.fullmatch(r"\d{4}|\d{6}|\d{8}", code):
            out.append(fail(ID, [f"line_items[{i}].hsn_sac"], f"HSN/SAC {code!r} is not 4, 6 or 8 digits"))
    if not seen:
        return [skip(ID, "no HSN/SAC codes printed")]
    return out or [ok(ID)]
