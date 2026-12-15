from __future__ import annotations

import datetime as dt

from conftest import RECIPIENT_KA, intra_state_invoice

from gstract.gst import einvoice
from gstract.rules import RuleContext, run_rules


def ctx(**kw):
    return RuleContext(today=dt.date(2026, 12, 15), **kw)


def failures(inv, **kw):
    """Failed outcomes merged per rule (a rule may report several)."""
    merged = {}
    for o in run_rules(inv, ctx(**kw)):
        if o.status != "fail":
            continue
        if o.rule in merged:
            merged[o.rule].fields += o.fields
            merged[o.rule].detail += "; " + o.detail
        else:
            merged[o.rule] = o.model_copy(deep=True)
    return merged


def test_clean_invoice_passes_every_rule(invoice):
    assert failures(invoice) == {}


def test_r1_r2_gstin(invoice):
    invoice.supplier.gstin = "33AABCT1234F1ZY"  # wrong check char
    f = failures(invoice)
    assert "R2" in f and f["R2"].fields == ["supplier.gstin"] and "R1" not in f
    invoice.supplier.gstin = "33AABCT12F1ZX"
    f = failures(invoice)
    assert "R1" in f


def test_r3_line_arithmetic(invoice):
    invoice.line_items[0].quantity = 3
    f = failures(invoice)
    assert "R3" in f and "line_items[0].quantity" in f["R3"].fields


def test_r3_line_sum(invoice):
    invoice.totals.taxable_value = 61000
    assert "R3" in failures(invoice)


def test_r4_design_doc_example(invoice):
    """Model read IGST, but supplier and place of supply are both in state 33."""
    inv = invoice
    inv.totals.igst, inv.totals.cgst, inv.totals.sgst = 10800, None, None
    for li in inv.line_items:
        li.igst, li.cgst, li.sgst = (li.cgst or 0) + (li.sgst or 0), None, None
    f = failures(inv)
    assert f["R4"].fields == ["totals.igst"] or "totals.igst" in f["R4"].fields
    assert "state 33" in f["R4"].detail


def test_r4_inter_state_expects_igst(invoice):
    invoice.place_of_supply = "29"
    invoice.recipient.gstin = RECIPIENT_KA
    invoice.recipient.state_code = "29"
    f = failures(invoice)
    assert "R4" in f and "totals.cgst" in f["R4"].fields


def test_r5_rate_valid_on_date(invoice):
    # 12% no longer exists after 22 Sep 2025
    li = invoice.line_items[0]
    li.gst_rate = 12
    li.cgst = li.sgst = 600
    invoice.totals.cgst = invoice.totals.sgst = 5100
    invoice.totals.grand_total = 70200
    invoice.totals.amount_in_words = None
    f = failures(invoice)
    assert "R5" in f and "line_items[0].gst_rate" in f["R5"].fields


def test_r5_hsn_rate_mismatch():
    inv = intra_state_invoice()
    inv.invoice_date = "2025-08-01"  # pre-reform: TV at 28%, not 18%
    li = inv.line_items[0]
    li.hsn_sac = "85287217"
    f = failures(inv)
    assert "R5" in f and "line_items[0].hsn_sac" in f["R5"].fields


def test_r5_line_tax_amount(invoice):
    invoice.line_items[1].cgst = 4000
    f = failures(invoice)
    assert "R5" in f


def test_r6_grand_total(invoice):
    invoice.totals.grand_total = 71800
    invoice.totals.amount_in_words = None
    f = failures(invoice)
    assert "R6" in f and "totals.grand_total" in f["R6"].fields
    invoice.totals.grand_total = 70800.6  # implicit rounding within ₹1
    assert "R6" not in failures(invoice)


def test_r6_round_off_limit(invoice):
    invoice.totals.round_off = 1.5
    invoice.totals.grand_total = 70801.5
    assert "R6" in failures(invoice)


def test_r7_words(invoice):
    invoice.totals.amount_in_words = "Rupees Seventy Thousand Only"
    f = failures(invoice)
    assert "R7" in f and "totals.amount_in_words" in f["R7"].fields


def test_r8_future_date_and_state(invoice):
    invoice.invoice_date = "2027-01-05"
    assert "R8" in failures(invoice)
    invoice.invoice_date = "2025-10-04"
    invoice.place_of_supply = "45"
    assert "R8" in failures(invoice)


def test_r9_qr_match_and_mismatch(invoice):
    payload = einvoice.build_payload(
        seller_gstin=invoice.supplier.gstin, buyer_gstin=invoice.recipient.gstin, doc_no=invoice.invoice_number,
        doc_type="INV", doc_date=dt.date(2025, 10, 4), total_value=70800, item_count=2, main_hsn="7326",
        irn="f" * 64, irn_date=dt.datetime(2025, 10, 4, 11, 0))
    q = einvoice.verify_qr(einvoice.sign_payload(payload))
    assert "R9" not in failures(invoice, qr=[q])
    invoice.totals.grand_total = 79800
    f = failures(invoice, qr=[q])
    assert "totals.grand_total" in f["R9"].fields


def test_r10_hsn_digits(invoice):
    invoice.line_items[0].hsn_sac = "73261"
    f = failures(invoice)
    assert f["R10"].fields == ["line_items[0].hsn_sac"]
