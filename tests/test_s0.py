"""Rule-based extractor (S0): layout, OCR repair, row arithmetic and totals reconciliation, on hand-made tokens."""

from __future__ import annotations

import pytest

from gstract.core.bundle import DocumentBundle, Page, Token
from gstract.core.preprocess import merge_ocr
from gstract.strategies.layout import find, lines_from_tokens
from gstract.strategies.s0.common import Fields, gstins_in, repair_gstin
from gstract.strategies.s0.table import Row, _cells, solve, split_row
from gstract.strategies.s0.totals import Cand, amount_in_words, reconcile

H = 0.012  # text height as a page fraction


def tok(text: str, x: float, y: float, w: float | None = None, conf: float = 1.0, source: str = "pdf") -> Token:
    w = w if w is not None else 0.009 * max(1, len(text))
    return Token(text, 1, (x, y, x + w, y + H), conf, source)


def words(text: str, x: float, y: float, source: str = "pdf", conf: float = 1.0) -> list[Token]:
    """Tokens for space-separated words starting at x, with normal word spacing."""
    out = []
    for w in text.split():
        t = tok(w, x, y, conf=conf, source=source)
        out.append(t)
        x = t.bbox[2] + 0.004
    return out


@pytest.mark.parametrize("raw,want", [
    ("10EHJCG7738)1ZY", "10EHJCG7738J1ZY"),  # J read as )
    ("30AQ)FS7263M3ZV", "30AQJFS7263M3ZV"),
    ("O8DHZPV483812Z4", "08DHZPV4838I2Z4"),  # O/0 and 1/I by position
])
def test_repair_gstin(raw, want):
    assert repair_gstin(raw) == want


def test_gstins_in_handles_an_inserted_character_and_ignores_other_numbers():
    assert [g for g, _, _ in gstins_in("GSTIN: 24EXKPV4253A1Z2G")] == ["24EXKPV4253A1ZG"]
    assert gstins_in("Ph 9876543210 A/c 123456789012345 IFSC SBIN0001234") == []


def test_merge_ocr_keeps_the_more_confident_reading():
    a = [Token("1612400)", 1, (0.5, 0.3, 0.58, 0.31), 0.2, "ocr"), Token("Road", 1, (0.1, 0.3, 0.14, 0.31), 0.9, "ocr")]
    b = [Token("16,124.00", 1, (0.5, 0.3, 0.58, 0.31), 0.96, "ocr")]
    texts = {t.text for t in merge_ocr(a, b)}
    assert texts == {"16,124.00", "Road"}


def test_per_character_text_is_rejoined_and_columns_split():
    letters = []
    x = 0.1
    for ch in "Stainless":
        letters.append(Token(ch, 1, (x, 0.2, x + 0.006, 0.2 + H), 1.0, "pdf"))
        x += 0.006  # touching glyphs (handwriting fonts)
    far = tok("2618.00", 0.8, 0.2)
    lines = lines_from_tokens(letters + [far])
    assert lines[0].tokens[0].text == "Stainless"
    assert [s.text for s in lines[0].segs] == ["Stainless", "2618.00"]


def test_split_ocr_amount_is_rejoined():
    toks = [tok("Total", 0.1, 0.5, source="ocr", conf=0.9), tok("404", 0.8, 0.5, 0.025, source="ocr", conf=0.9),
            tok("60", 0.83, 0.5, 0.015, source="ocr", conf=0.9)]
    assert lines_from_tokens(toks)[0].segs[-1].text == "404.60"


def test_label_value_right_and_below():
    toks = words("Invoice No.:", 0.06, 0.1) + words("GST/24-25/429", 0.3, 0.1)
    toks += words("GSTIN", 0.06, 0.2) + words("Invoice No.", 0.3, 0.2)  # a label row ...
    toks += words("09XHJCB9340N3ZZ", 0.06, 0.215) + words("INV-77", 0.3, 0.215)  # ... values underneath
    lines = lines_from_tokens(toks)
    hit = find(lines, r"invoice\s*no\.?", r"^([A-Z0-9/\-]+\d)")
    assert hit is not None and hit.text == "GST/24-25/429" and hit.where == "right"
    hit2 = find(lines, r"invoice\s*no\.?", r"^([A-Z0-9/\-]+\d)", start=1)
    assert hit2 is not None and hit2.text == "INV-77" and hit2.where == "below"


def _row(text: str) -> Row:
    toks, x = [], 0.05
    for w in text.split(" | "):
        t = tok(w, x, 0.4)
        toks.append(t)
        x = t.bbox[2] + 0.04
    row = split_row(toks)
    assert row is not None
    return row


def test_row_arithmetic_assigns_roles_with_discount_and_half_rates():
    row = _row("1 | Wooden office table | 9403 | 1 | NOS | 14,395.33 | 1,439.53 | 12,955.80 | 9 | 1,166.02 | 9 | 1,166.02")
    s = solve(row, {"cgst", "sgst"})
    assert s.exact and (s.qty.value, s.rate.value, s.disc.value, s.taxable.value) == (1, 14395.33, 1439.53, 12955.80)
    assert s.gst_value == 18 and s.cgst.value == s.sgst.value == 1166.02
    assert s.unit.text == "NOS" and s.hsn.text == "9403"
    assert " ".join(t.text for t in row.desc) == "Wooden office table"


def test_receipt_row_and_description_units():
    s = solve(_row("2 | x | 5,350.00 | GST18% | 10,700.00"), set())
    assert s.exact and s.qty.value == 2 and s.rate.value == 5350 and s.gst_value == 18
    row = _row("2 | OPC 53 grade cement 50 kg | 2 | BAG | 389.00 | 18 | 778.00")
    s = solve(row, {"gst_rate"})
    assert s.unit.text == "BAG" and s.qty.value == 2 and s.gst_value == 18
    assert " ".join(t.text for t in row.desc).endswith("50 kg")


def test_dropped_decimal_point_is_not_trusted():
    # "81.00" read as "8100" and "50" as "0.50" happen to multiply out; the formatting gives them away
    s = solve(_row("3 | Drinking water jar | 0.50 | JAR | 8100 | 4,050.00 | 18 | 729.00"), set())
    assert not s.exact


def _fields() -> Fields:
    import numpy as np
    page = Page(index=1, image=np.zeros((10, 10, 3), np.uint8), kind="born_digital", original_size=(10, 10))
    return Fields(DocumentBundle(document_id="t", sha256="x", input_kind="born_digital", pages=[page]))


def _c(v: float, label: str) -> Cand:
    return Cand(v, [tok(f"{v:.2f}", 0.8, 0.5)], "right", label)


def test_reconcile_takes_the_grand_total_from_the_words_when_the_label_is_garbled():
    c = {k: [] for k in ("taxable_value", "cgst", "sgst", "igst", "cess", "round_off", "grand_total", "total")}
    c["taxable_value"] = [_c(43784.00, "taxable_value")]
    c["cgst"], c["sgst"] = [_c(2690.88, "cgst")], [_c(2690.88, "sgst")]
    c["round_off"] = [_c(0.24, "round_off")]
    f = _fields()
    reconcile(c, None, {}, 49166.0, [], [], f, 0.9)
    assert f.get("totals.grand_total") == 49166.0 and f.conf("totals.grand_total") >= 0.9
    assert f.conf("totals.cgst") >= 0.9 and f.conf("totals.taxable_value") >= 0.9


def test_reconcile_does_not_trust_equal_halves_alone():
    c = {k: [] for k in ("taxable_value", "cgst", "sgst", "igst", "cess", "round_off", "grand_total", "total")}
    c["cgst"], c["sgst"] = [_c(8.0, "cgst")], [_c(8.0, "sgst")]
    f = _fields()
    reconcile(c, None, {}, None, [], [], f, 0.9)
    assert f.conf("totals.cgst") < 0.8 and f.conf("totals.sgst") < 0.8


@pytest.mark.parametrize("same_print", [True, False])
def test_reconcile_does_not_read_two_tax_halves_as_a_bill_without_tax(same_print):
    # garbled labels: CGST's amount was taken for the taxable value, and it or SGST's for the grand total
    c = {k: [] for k in ("taxable_value", "cgst", "sgst", "igst", "cess", "round_off", "grand_total", "total")}
    taxable = _c(146.22, "taxable_value")
    bare = Cand(146.22, taxable.tokens, "same", "unlabeled") if same_print else _c(146.22, "unlabeled")
    c["taxable_value"] = [taxable]
    f = _fields()
    reconcile(c, None, {}, None, [], [bare], f, 0.9)
    assert f.conf("totals.taxable_value") < 0.8 and f.conf("totals.grand_total") < 0.8
    assert f.absent.get("totals.cgst", 0) < 0.8 and f.absent.get("totals.sgst", 0) < 0.8


def test_reconcile_accepts_a_bill_without_tax_when_both_amounts_are_labelled():
    c = {k: [] for k in ("taxable_value", "cgst", "sgst", "igst", "cess", "round_off", "grand_total", "total")}
    c["taxable_value"], c["grand_total"] = [_c(500.0, "taxable_value")], [_c(500.0, "grand_total")]
    f = _fields()
    reconcile(c, None, {}, None, [], [], f, 0.9)
    assert f.conf("totals.taxable_value") >= 0.9 and f.conf("totals.grand_total") >= 0.9


def test_amount_in_words_strips_bilingual_label_and_follows_the_wrap():
    toks = words("शब्द में / In words: Rupees Forty Two Thousand Five Hundred Fifty", 0.06, 0.5)
    toks += words("One Only", 0.06, 0.5 + 1.3 * H)
    text, _, amount = amount_in_words(lines_from_tokens(toks), 0)
    assert text == "Rupees Forty Two Thousand Five Hundred Fifty One Only" and amount == 42551


def test_cells_read_inline_hsn_and_fused_quantities():
    kinds = [(c.kind, c.text) for c in _cells([tok("HSN:996331", 0.1, 0.1), tok("50PCS", 0.3, 0.1), tok("-", 0.5, 0.1)])]
    assert kinds == [("hsn", "996331"), ("num", "50"), ("unit", "PCS"), ("dash", "-")]
