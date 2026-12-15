"""R8: invoice date is real and not in the future; GSTIN state codes are valid state or UT codes."""

from __future__ import annotations

import datetime as dt

from gstract.gst.gstin import normalize
from gstract.gst.states import is_valid_state_code
from gstract.normalize import to_date
from gstract.rules.base import RuleContext, fail, ok
from gstract.schema import Invoice

ID = "R8"
GST_START = dt.date(2017, 7, 1)


def check(inv: Invoice, ctx: RuleContext):
    out = []
    if inv.invoice_date is None:
        out.append(fail(ID, ["invoice_date"], "invoice date missing"))
    else:
        d = to_date(inv.invoice_date)
        if d is None:
            out.append(fail(ID, ["invoice_date"], f"{inv.invoice_date!r} is not a real date"))
        elif d > ctx.today:
            out.append(fail(ID, ["invoice_date"], f"invoice date {d} is in the future"))
        elif d < GST_START:
            out.append(fail(ID, ["invoice_date"], f"invoice date {d} is before GST began (1 Jul 2017)"))
    for party in ("supplier", "recipient"):
        g = normalize(getattr(inv, party).gstin)
        if g and len(g) >= 2 and not is_valid_state_code(g[:2]):
            out.append(fail(ID, [f"{party}.gstin"], f"{party} GSTIN state code {g[:2]} is not a state or UT"))
        sc = getattr(inv, party).state_code
        if sc and not is_valid_state_code(str(sc).zfill(2)):
            out.append(fail(ID, [f"{party}.state_code"], f"{party} state code {sc} is not a state or UT"))
    pos = inv.place_of_supply
    if pos and not is_valid_state_code(str(pos).zfill(2)):
        out.append(fail(ID, ["place_of_supply"], f"place of supply {pos} is not a state or UT code"))
    return out or [ok(ID)]
