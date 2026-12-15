"""R6: grand total = taxable total + taxes + cess +/- round-off, with round-off under ₹1."""

from __future__ import annotations

from gstract.rules.base import RuleContext, fail, ok
from gstract.schema import Invoice

ID = "R6"


def check(inv: Invoice, ctx: RuleContext):
    t = inv.totals
    if t.grand_total is None or t.taxable_value is None:
        missing = [f"totals.{k}" for k in ("grand_total", "taxable_value") if getattr(t, k) is None]
        return [fail(ID, missing, "grand total or taxable total missing")]
    out = []
    ro = t.round_off or 0.0
    if abs(ro) >= 1.0:
        out.append(fail(ID, ["totals.round_off"], f"round-off {ro} is not under ₹1"))
    expected = t.taxable_value + (t.cgst or 0) + (t.sgst or 0) + (t.igst or 0) + (t.cess or 0) + ro
    diff = t.grand_total - expected
    # Amounts compare within ₹1, which also covers an unprinted round-off to the nearest rupee.
    if abs(diff) > ctx.tolerance + 1e-9:
        fields = ["totals.grand_total", "totals.taxable_value"] + [
            f"totals.{k}" for k in ("cgst", "sgst", "igst", "cess", "round_off") if getattr(t, k)]
        out.append(fail(ID, fields, f"taxable + taxes + cess + round-off = {round(expected, 2)}, "
                                    f"grand total reads {t.grand_total}"))
    return out or [ok(ID)]
