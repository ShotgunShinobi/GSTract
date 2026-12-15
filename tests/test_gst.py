from __future__ import annotations

import datetime as dt
import random

import pytest
from stdnum.in_ import gstin as stdnum_gstin

from gstract.gst import einvoice, gstin
from gstract.gst.rates import load_rate_table
from gstract.gst.words import amount_to_words, int_to_words, words_to_amount
from gstract.normalize import fmt_indian, to_date_iso, to_number


@pytest.mark.parametrize("g", ["06AAGCH6000C1Z9", "33AABCT1234F1ZX"])
def test_design_doc_gstin_vectors(g):
    assert gstin.check_char(g[:14]) == g[14]
    assert gstin.is_valid(g)
    assert stdnum_gstin.is_valid(g)


def test_check_char_matches_stdnum_on_random_gstins():
    rng = random.Random(7)
    for _ in range(500):
        g = gstin.random_gstin(rng, rng.choice(["07", "27", "33", "29", "09"]))
        assert stdnum_gstin.is_valid(g), g
        assert gstin.is_valid(g)


def test_gstin_detects_single_character_errors():
    g = "33AABCT1234F1ZX"
    bad = g[:5] + ("C" if g[5] != "C" else "D") + g[6:]
    assert not gstin.has_valid_check_char(bad)
    assert gstin.format_problems("33AABCT1234F1YX")  # 14th char must be Z
    assert gstin.format_problems("99AAB")  # length
    assert "unknown state code 40" in gstin.format_problems("40AABCT1234F1ZX")[0]


@pytest.mark.parametrize("amount,words", [
    (70800, "Rupees Seventy Thousand Eight Hundred Only"),
    (123456.78, "Rupees One Lakh Twenty Three Thousand Four Hundred Fifty Six and Seventy Eight Paise Only"),
    (25000000, "Rupees Two Crore Fifty Lakh Only"),
    (1, "Rupees One Only"),
])
def test_amount_to_words(amount, words):
    assert amount_to_words(amount) == words


@pytest.mark.parametrize("amount", [0.5, 99, 100, 101, 999.99, 1000, 100000, 1234567.89, 98765432.1, 120000000])
def test_words_round_trip(amount):
    for style in ("rupees_only", "inr", "plain"):
        assert words_to_amount(amount_to_words(amount, style)) == pytest.approx(amount), style


def test_words_parser_variants():
    assert words_to_amount("INR Two Lakhs Fifty Thousand only") == 250000
    assert words_to_amount("Rupees One Crore Five Lacs Only") == 10500000
    assert words_to_amount("total twelve hundred rupees") == 1200
    assert words_to_amount("Rupees Blue Thousand") is None
    assert int_to_words(0) == "Zero"


def test_normalisers():
    assert to_number("₹ 1,23,456.50") == 123456.5
    assert to_number("(12.00)") == -12.0
    assert to_number("-0.40") == -0.4
    assert to_number("१,२००.००") == 1200.0
    assert to_date_iso("04/10/2025") == "2025-10-04"
    assert to_date_iso("04-Oct-2025") == "2025-10-04"
    assert to_date_iso("4th October 2025") == "2025-10-04"
    assert to_date_iso("2025-10-04") == "2025-10-04"
    assert to_date_iso("31/02/2025") is None
    assert fmt_indian(1234567.5) == "12,34,567.50"
    assert fmt_indian(999) == "999.00"


def test_rate_table_regimes():
    rt = load_rate_table()
    before, after = dt.date(2025, 9, 21), dt.date(2025, 9, 22)
    assert rt.regime_for(before).id == "pre_2025_09_22"
    assert rt.regime_for(after).id == "from_2025_09_22"
    assert 12 in rt.regime_for(before).slabs and 12 not in rt.regime_for(after).slabs
    assert 40 in rt.regime_for(after).slabs
    assert rt.valid_rates("8528", before) == [28.0]  # TV
    assert rt.valid_rates("85287217", after) == [18.0]
    assert rt.valid_rates("2202", after) == [40.0]  # aerated drinks
    assert rt.cess_rate("22021010", before) == 12.0
    assert rt.valid_rates("9999", after) is None


def test_einvoice_qr_sign_and_verify():
    payload = einvoice.build_payload(
        seller_gstin="33AABCT1234F1ZX", buyer_gstin="06AAGCH6000C1Z9", doc_no="INV/1", doc_type="INV",
        doc_date=dt.date(2025, 10, 4), total_value=70800, item_count=2, main_hsn="7326",
        irn="a" * 64, irn_date=dt.datetime(2025, 10, 4, 10, 0, 0))
    token = einvoice.sign_payload(payload)
    v = einvoice.verify_qr(token)
    assert v.signature_valid and v.data["DocNo"] == "INV/1" and v.data["TotInvVal"] == 70800
    head, body, sig = token.split(".")
    tampered = einvoice.verify_qr(f"{head}.{body}.{sig[:-4]}AAAA")
    assert not tampered.signature_valid
