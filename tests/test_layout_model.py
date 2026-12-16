"""S0M: the layout model as a second reading, and how its readings are merged with the rules'."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from gstract.core.bundle import DocumentBundle, Page, Token
from gstract.result import FieldResult
from gstract.strategies.s0.learned import merge
from gstract.strategies.s0.model import CLASSES, MODEL_PATH, feature_names, words

TODAY = dt.date(2026, 12, 15)


def _bundle() -> DocumentBundle:
    page = Page(index=1, image=np.zeros((10, 10, 3), np.uint8), kind="born_digital", original_size=(10, 10))
    return DocumentBundle(document_id="t", sha256="x", input_kind="born_digital", pages=[page])


def _tok(text: str, conf: float = 1.0) -> Token:
    return Token(text, 1, (0.1, 0.1, 0.2, 0.12), conf, "pdf" if conf == 1.0 else "ocr")


def _f(value, conf: float) -> FieldResult:
    return FieldResult(value=value, confidence=conf)


def test_agreement_on_exact_text_is_trusted_but_not_on_an_unsure_ocr_reading():
    b = _bundle()
    fields = {"invoice_number": _f("INV-9", 0.7), "supplier.name": _f("Kaveri Traders", 0.7)}
    out = merge(fields, {"invoice_number": ("INV-9", [_tok("INV-9")], 0.95),
                         "supplier.name": ("Kaveri Traders", [_tok("Kaveri", 0.8)], 0.95)}, b)
    assert out["invoice_number"].confidence >= 0.9
    assert out["supplier.name"].confidence == 0.7  # same misread word, read twice, is not evidence


def test_a_confident_disagreement_sends_the_rules_value_to_review():
    b = _bundle()
    out = merge({"invoice_number": _f("INV-9", 0.93)}, {"invoice_number": ("INV-8", [_tok("INV-8")], 0.95)}, b)
    assert out["invoice_number"].value == "INV-9" and out["invoice_number"].confidence < 0.8
    unsure = merge({"invoice_number": _f("INV-9", 0.93)}, {"invoice_number": ("INV-8", [_tok("INV-8")], 0.75)}, b)
    assert unsure["invoice_number"].confidence == 0.93


def test_model_only_values_are_offered_for_review_never_accepted():
    out = merge({"place_of_supply": _f(None, 0.93)}, {"place_of_supply": ("29", [_tok("29")], 0.99)}, _bundle())
    assert out["place_of_supply"].value == "29" and out["place_of_supply"].confidence < 0.8


def test_role_mixups_label_names_and_state_codes_against_the_gstin_are_dropped():
    b = _bundle()
    fields = {"supplier.gstin": _f("33AABCT1234F1ZX", 0.95), "recipient.gstin": _f(None, 0.5),
              "recipient.name": _f(None, 0.5), "supplier.state_code": _f(None, 0.5)}
    dec = {"recipient.gstin": ("33AABCT1234F1ZX", [_tok("x")], 0.99),  # the supplier's own GSTIN
           "recipient.name": ("Bill To", [_tok("Bill")], 0.99),
           "supplier.state_code": ("29", [_tok("29")], 0.99)}  # GSTIN says 33
    out = merge(fields, dec, b)
    assert out["recipient.gstin"].value is None and out["recipient.name"].value is None
    assert out["supplier.state_code"].value is None


def test_free_text_containment_and_same_pin_addresses_are_not_conflicts():
    b = _bundle()
    fields = {"recipient.name": _f("Om Sai Textiles", 0.9),
              "recipient.address": _f("Door 5, MG Road, Pune - 411001", 0.9)}
    dec = {"recipient.name": ("Om Sai Textiles Om Sai Textiles", [_tok("Om")], 0.95),
           "recipient.address": ("MG Road, Pune 411001, Maharashtra", [_tok("MG")], 0.95)}
    out = merge(fields, dec, b)
    assert out["recipient.name"].confidence == 0.9 and out["recipient.address"].confidence == 0.9


def test_model_totals_are_used_only_when_they_add_up():
    b = _bundle()
    fields = {"totals.taxable_value": _f(None, 0.5), "totals.grand_total": _f(None, 0.5)}
    good = {"totals.taxable_value": (1000.0, [_tok("1,000.00")], 0.9), "totals.igst": (180.0, [_tok("180.00")], 0.9),
            "totals.grand_total": (1180.0, [_tok("1,180.00")], 0.9)}
    out = merge(fields, good, b)
    assert out["totals.grand_total"].value == 1180.0 and out["totals.grand_total"].confidence >= 0.9
    bad = dict(good, **{"totals.grand_total": (1190.0, [_tok("1,190.00")], 0.9)})
    out = merge(fields, bad, b)
    assert out["totals.grand_total"].confidence < 0.8


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="no trained layout model")
def test_shipped_model_reads_a_clean_invoice(renderer):
    pytest.importorskip("lightgbm")
    from gstract.core.preprocess import IngestOptions, load_bytes
    from gstract.generator.data import build_invoice
    from gstract.strategies.s0.learned import decode
    from gstract.strategies.s0.model import LayoutModel

    spec = build_invoice(777, "A", "t-A-777")
    out = renderer.render(spec)
    b = load_bytes(out.pdf, "a.pdf", IngestOptions(dpi=150, ocr_langs="eng"))
    ws = words(b)
    assert len(ws[0].feats) == len(feature_names())
    model = LayoutModel.load()
    probs = model.predict(ws)
    assert probs.shape == (len(ws), len(CLASSES))
    dec = decode(ws, probs, TODAY)
    assert dec["supplier.gstin"][0] == spec.invoice.supplier.gstin
    assert dec["totals.grand_total"][0] == pytest.approx(spec.invoice.totals.grand_total)


def test_agreement_cannot_lift_a_recorded_doubt():
    fr = _f("33AABCT1234F1ZX", 0.75)
    fr.decided_by = "doubt:role_guess"  # the rules guessed which party this GSTIN belongs to
    out = merge({"supplier.gstin": fr}, {"supplier.gstin": ("33AABCT1234F1ZX", [_tok("x")], 0.99)}, _bundle())
    assert out["supplier.gstin"].confidence == 0.75
