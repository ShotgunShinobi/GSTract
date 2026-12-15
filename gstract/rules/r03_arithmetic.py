"""R3: quantity x rate - discount = line taxable value; line values sum to the taxable total."""

from __future__ import annotations

from gstract.rules.base import RuleContext, close, fail, ok, skip
from gstract.schema import Invoice

ID = "R3"


def check(inv: Invoice, ctx: RuleContext):
    out = []
    line_values: list[float | None] = []
    for i, li in enumerate(inv.line_items):
        p = f"line_items[{i}]"
        if li.quantity is not None and li.rate is not None:
            expected = round(li.quantity * li.rate - (li.discount or 0.0), 2)
            if li.taxable_value is None:
                line_values.append(expected)
            elif close(expected, li.taxable_value, ctx.tolerance):
                out.append(ok(ID, f"{p} arithmetic"))
                line_values.append(li.taxable_value)
            else:
                fields = [f"{p}.quantity", f"{p}.rate", f"{p}.taxable_value"]
                if li.discount:
                    fields.append(f"{p}.discount")
                out.append(fail(ID, fields, f"{p}: {li.quantity} x {li.rate} - {li.discount or 0} = {expected}, "
                                            f"but taxable value reads {li.taxable_value}"))
                line_values.append(li.taxable_value)
        elif li.taxable_value is not None:
            line_values.append(li.taxable_value)
        else:
            line_values.append(None)
    total = inv.totals.taxable_value
    if not inv.line_items:
        out.append(skip(ID, "no line items"))
    elif total is None:
        out.append(fail(ID, ["totals.taxable_value"], "taxable total is missing"))
    elif any(v is None for v in line_values):
        out.append(skip(ID, "a line has no taxable value; sum not checked"))
    else:
        s = round(sum(v for v in line_values if v is not None), 2)
        if close(s, total, ctx.tolerance):
            out.append(ok(ID, "line sum"))
        else:
            fields = ["totals.taxable_value"] + [f"line_items[{i}].taxable_value" for i in range(len(inv.line_items))]
            out.append(fail(ID, fields, f"line taxable values sum to {s}, taxable total reads {total}"))
    return out
