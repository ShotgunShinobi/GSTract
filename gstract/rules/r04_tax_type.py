"""R4: supplier state equals place of supply -> CGST and SGST in equal halves; otherwise IGST."""

from __future__ import annotations

from gstract.gst.gstin import normalize
from gstract.gst.states import is_valid_state_code
from gstract.rules.base import RuleContext, close, fail, ok, skip, zero
from gstract.schema import Invoice

ID = "R4"


def _state_of(gstin: str | None, state_code: str | None) -> str | None:
    g = normalize(gstin)
    if g and len(g) >= 2 and is_valid_state_code(g[:2]):
        return g[:2]
    if state_code and is_valid_state_code(str(state_code).zfill(2)):
        return str(state_code).zfill(2)
    return None


def check(inv: Invoice, ctx: RuleContext):
    supplier = _state_of(inv.supplier.gstin, inv.supplier.state_code)
    pos = inv.place_of_supply
    pos = str(pos).zfill(2) if pos and str(pos).isdigit() else None
    if pos is None:
        pos = _state_of(inv.recipient.gstin, inv.recipient.state_code) or supplier
    if supplier is None or pos is None:
        return [skip(ID, "supplier state or place of supply unknown")]
    t = inv.totals
    total_tax = (t.cgst or 0) + (t.sgst or 0) + (t.igst or 0)
    out = []
    if supplier == pos:
        if not zero(t.igst):
            out.append(fail(ID, ["totals.igst"], f"Supplier and place of supply are both in state {pos}, "
                                                 "so CGST + SGST is expected"))
        elif total_tax > 0 and not close(t.cgst or 0, t.sgst or 0, ctx.tolerance):
            out.append(fail(ID, ["totals.cgst", "totals.sgst"], f"intra-state: CGST {t.cgst} and SGST {t.sgst} "
                                                                "should be equal halves"))
        bad_lines = [f"line_items[{i}].igst" for i, li in enumerate(inv.line_items) if not zero(li.igst)]
        if bad_lines:
            out.append(fail(ID, bad_lines, "intra-state lines carry IGST"))
    else:
        if not zero(t.cgst) or not zero(t.sgst):
            out.append(fail(ID, ["totals.cgst", "totals.sgst"], f"Supplier is in state {supplier} and place of "
                                                                f"supply is {pos}, so IGST is expected"))
        bad_lines = [f"line_items[{i}].{k}" for i, li in enumerate(inv.line_items) for k in ("cgst", "sgst")
                     if not zero(getattr(li, k))]
        if bad_lines:
            out.append(fail(ID, bad_lines, "inter-state lines carry CGST/SGST"))
    return out or [ok(ID, "intra-state" if supplier == pos else "inter-state")]
