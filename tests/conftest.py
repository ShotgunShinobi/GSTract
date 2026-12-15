from __future__ import annotations

import datetime as dt

import pytest

from gstract.gst.gstin import check_char
from gstract.gst.words import amount_to_words
from gstract.schema import Invoice, LineItem, Party, Totals


def make_gstin(first14: str) -> str:
    return first14 + check_char(first14)


SUPPLIER_TN = "33AABCT1234F1ZX"  # design doc test vector, Tamil Nadu
RECIPIENT_TN = make_gstin("33AAACR5055K1Z")
RECIPIENT_KA = make_gstin("29AAGCB7383J1Z")


def intra_state_invoice() -> Invoice:
    """A consistent intra-state (Tamil Nadu) tax invoice that passes every rule."""
    lines = [
        LineItem(description="Steel rack", hsn_sac="7326", quantity=2, unit="NOS", rate=5000, discount=0,
                 taxable_value=10000, gst_rate=18, cgst=900, sgst=900, igst=None, cess=None),
        LineItem(description="Laptop 14 inch", hsn_sac="84713010", quantity=1, unit="NOS", rate=50000, discount=0,
                 taxable_value=50000, gst_rate=18, cgst=4500, sgst=4500, igst=None, cess=None),
    ]
    totals = Totals(taxable_value=60000, cgst=5400, sgst=5400, igst=None, cess=None, round_off=0,
                    grand_total=70800, amount_in_words=amount_to_words(70800))
    return Invoice(
        invoice_number="INV/25-26/0193", invoice_date="2025-10-04", invoice_type="tax_invoice",
        place_of_supply="33", reverse_charge=False, irn=None,
        supplier=Party(name="Tirupur Steel Works Pvt Ltd", gstin=SUPPLIER_TN, address="12 Avinashi Road, Tiruppur",
                       state_code="33"),
        recipient=Party(name="Ramesh Traders", gstin=RECIPIENT_TN, address="4 Anna Salai, Chennai", state_code="33"),
        line_items=lines, totals=totals,
    )


@pytest.fixture
def invoice() -> Invoice:
    return intra_state_invoice()


@pytest.fixture
def today() -> dt.date:
    return dt.date(2026, 12, 15)


@pytest.fixture(autouse=True)
def isolated_var(tmp_path_factory, monkeypatch):
    """Caches, ledger and DB of each test live in a temp dir; registered fake clients are cleared."""
    from gstract.core import models
    from gstract.settings import reset_settings

    var = tmp_path_factory.mktemp("var")
    monkeypatch.setenv("GSTRACT_VAR_DIR", str(var))
    monkeypatch.setenv("GSTRACT_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "shared-cache"))
    reset_settings()
    yield var
    from gstract.worker.jobs import wait_for_threads

    wait_for_threads(60)  # in-process API jobs must finish before this test's DB goes away
    models.clear_clients()
    reset_settings()


@pytest.fixture(scope="session")
def renderer():
    try:
        from gstract.generator.render import Renderer

        r = Renderer(dpi=150)
    except Exception as e:  # no browser in this environment
        pytest.skip(f"Chromium not available: {e}")
    yield r
    r.close()
