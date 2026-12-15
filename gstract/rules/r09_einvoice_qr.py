"""R9: if an e-invoice QR is present, its signature verifies and its payload matches the extracted fields."""

from __future__ import annotations

from gstract.gst.gstin import normalize
from gstract.normalize import norm_id, to_date
from gstract.rules.base import RuleContext, close, fail, ok, skip
from gstract.schema import Invoice

ID = "R9"


def check(inv: Invoice, ctx: RuleContext):
    if not ctx.qr:
        return [skip(ID, "no e-invoice QR code found")]
    out = []
    for q in ctx.qr:
        if not q.signature_valid:
            out.append(fail(ID, ["irn"], f"QR signature does not verify: {q.error}"))
            continue
        d = q.data or {}
        mism = []
        if normalize(d.get("SellerGstin")) != normalize(inv.supplier.gstin):
            mism.append(("supplier.gstin", d.get("SellerGstin")))
        buyer = d.get("BuyerGstin")
        buyer = None if buyer in (None, "URP") else normalize(buyer)
        if buyer != normalize(inv.recipient.gstin):
            mism.append(("recipient.gstin", d.get("BuyerGstin")))
        if norm_id(d.get("DocNo")) != norm_id(inv.invoice_number):
            mism.append(("invoice_number", d.get("DocNo")))
        if to_date(d.get("DocDt")) != to_date(inv.invoice_date):
            mism.append(("invoice_date", d.get("DocDt")))
        if not close(float(d.get("TotInvVal") or 0), inv.totals.grand_total, ctx.tolerance):
            mism.append(("totals.grand_total", d.get("TotInvVal")))
        if inv.irn is not None and (d.get("Irn") or "").lower() != str(inv.irn).strip().lower():
            mism.append(("irn", d.get("Irn")))
        if mism:
            detail = "; ".join(f"{f} should be {v!r} per signed QR" for f, v in mism)
            out.append(fail(ID, [f for f, _ in mism], detail))
        else:
            out.append(ok(ID, "QR signature verified; payload matches"))
    return out or [skip(ID, "QR not readable")]
