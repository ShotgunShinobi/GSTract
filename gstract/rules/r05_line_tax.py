"""R5: each line's tax = rate x taxable value, at a rate valid on the invoice date."""

from __future__ import annotations

from gstract.normalize import to_date
from gstract.rules.base import RuleContext, close, fail, ok, skip
from gstract.schema import Invoice

ID = "R5"


def check(inv: Invoice, ctx: RuleContext):
    day = to_date(inv.invoice_date)
    regime = ctx.rates.regime_for(day) if day else None
    out = []
    sums = {"cgst": 0.0, "sgst": 0.0, "igst": 0.0, "cess": 0.0}
    have_line_tax = {k: False for k in sums}
    expected_tax_total = 0.0
    computable = True
    for i, li in enumerate(inv.line_items):
        p = f"line_items[{i}]"
        if li.gst_rate is None or li.taxable_value is None:
            computable = False
            continue
        if regime is not None and li.gst_rate not in regime.slabs:
            out.append(fail(ID, [f"{p}.gst_rate"], f"{p}: {li.gst_rate}% is not a GST slab on {day}"))
        elif day is not None:
            valid = ctx.rates.valid_rates(li.hsn_sac, day)
            if valid is not None and li.gst_rate not in valid:
                out.append(fail(ID, [f"{p}.gst_rate", f"{p}.hsn_sac"],
                                f"{p}: HSN {li.hsn_sac} is taxed at {valid}% on {day}, not {li.gst_rate}%"))
        expected = round(li.taxable_value * li.gst_rate / 100, 2)
        expected_tax_total += expected
        parts = [li.cgst, li.sgst, li.igst]
        if any(x is not None for x in parts):
            got = sum(x or 0 for x in parts)
            if not close(got, expected, ctx.tolerance):
                fields = [f"{p}.{k}" for k in ("cgst", "sgst", "igst") if getattr(li, k) is not None]
                out.append(fail(ID, fields + [f"{p}.gst_rate"],
                                f"{p}: tax {got} != {li.gst_rate}% of {li.taxable_value} = {expected}"))
        for k in sums:
            v = getattr(li, k)
            if v is not None:
                sums[k] += v
                have_line_tax[k] = True
    t = inv.totals
    for k in ("cgst", "sgst", "igst", "cess"):
        total = getattr(t, k)
        if have_line_tax[k] and total is not None and not close(round(sums[k], 2), total, ctx.tolerance):
            out.append(fail(ID, [f"totals.{k}"], f"line {k.upper()} sums to {round(sums[k], 2)}, total reads {total}"))
    if computable and inv.line_items and not any(have_line_tax[k] for k in ("cgst", "sgst", "igst")):
        total_tax = (t.cgst or 0) + (t.sgst or 0) + (t.igst or 0)
        tol = max(ctx.tolerance, 0.01 * len(inv.line_items))
        if not close(total_tax, round(expected_tax_total, 2), tol):
            fields = [f"totals.{k}" for k in ("cgst", "sgst", "igst") if getattr(t, k)]
            out.append(fail(ID, fields or ["totals.cgst", "totals.sgst", "totals.igst"],
                            f"total tax {round(total_tax, 2)} != sum of rate x taxable value "
                            f"{round(expected_tax_total, 2)}"))
    if not inv.line_items:
        return [skip(ID, "no line items")]
    return out or [ok(ID)]
