"""Scoring, metrics and the CI gate."""

from __future__ import annotations

import json

from gstract.eval.gate import check_gate, write_baseline
from gstract.eval.metrics import aggregate
from gstract.eval.scoring import DocScore, score, value_correct
from gstract.result import ExtractionResult, fields_from_invoice
from gstract.schema import Invoice


def test_value_rules():
    assert value_correct("totals.grand_total", 70800.6, 70800)  # within Rs 1
    assert not value_correct("totals.grand_total", 70802, 70800)
    assert value_correct("totals.igst", None, 0.0) and value_correct("totals.igst", 0, None)
    assert value_correct("supplier.gstin", "33aabct1234f1zx", "33AABCT1234F1ZX")
    assert not value_correct("invoice_number", "INV-01", "INV-1")
    assert value_correct("invoice_date", "04/10/2025", "2025-10-04")
    assert value_correct("supplier.address", "12 Avinashi Road,Tiruppur", "12 Avinashi Road, Tiruppur")
    assert not value_correct("supplier.name", "Ramesh Traders", "Suresh Stores")
    assert value_correct("line_items[0].gst_rate", 18, 18.0) and not value_correct("line_items[0].gst_rate", 18.5, 18)


def _result(inv: Invoice, status="accepted", **over) -> ExtractionResult:
    fields = fields_from_invoice(inv, 0.95)
    for k, v in over.items():
        fields[k.replace("__", ".")].value = v
    return ExtractionResult(document_id="d1", strategy="S0M", model="m", prompt_version="p", status=status,
                            fields=fields, list_cost_usd=0.004, latency_ms=3000, pages=1)


def test_perfect_and_wrong_scores(invoice):
    perfect = score(_result(invoice), invoice)
    assert perfect.correct == perfect.n and perfect.line_tp == 2
    wrong = score(_result(invoice, totals__grand_total=99999.0), invoice)
    bad = [f for f in wrong.fields if not f.correct]
    assert [f.path for f in bad] == ["totals.grand_total"] and bad[0].critical
    assert wrong.silent_errors()[0].path == "totals.grand_total"


def test_lines_match_regardless_of_order(invoice):
    swapped = invoice.model_copy(deep=True)
    swapped.line_items.reverse()
    s = score(_result(swapped), invoice)
    assert s.correct == s.n and s.line_tp == 2


def test_hallucinated_critical_field_counts(invoice):
    s = score(_result(invoice, totals__igst=10800.0), invoice)
    assert any(f.path == "totals.igst" and not f.correct for f in s.fields)


def test_aggregate_and_gate(invoice, tmp_path, monkeypatch):
    rows = []
    for i, over in enumerate([{}, {"totals__grand_total": 1.0}]):
        r = _result(invoice, **over)
        rows.append({"meta": {"doc_id": f"d{i}", "template": "A", "input_kind": "scan"},
                     "result": {**r.model_dump(mode="json"), "attempts": []},
                     "score": DocScore.from_json(json.loads(json.dumps(score(r, invoice).to_json()))),
                     "attack": None})
        rows[-1]["score"].doc_id = f"d{i}"
    m = aggregate(rows)
    assert m["straight_through_rate"] == 1.0
    assert m["silent_critical"] == ["d1:totals.grand_total"]
    assert m["cost_per_page_usd"] == 0.004 and m["latency_p50_s"] == 3.0

    # gate: same run passes against itself; a new silent critical error fails it
    monkeypatch.setenv("GSTRACT_RUNS_DIR", str(tmp_path / "runs"))
    from gstract.settings import reset_settings

    reset_settings()

    def write_run(run_id, metrics):
        d = tmp_path / "runs" / run_id
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({
            "run_id": run_id, "provenance": {"git": {"sha": "abc1234"}, "datasets": {"smoke": {"version": "v1"}}},
            "jobs": [{"dataset": "smoke", "policy": "offline-ml", "metrics": metrics}]}), encoding="utf-8")

    write_run("base", {"field_accuracy": 0.95, "silent_critical": ["d1:totals.grand_total"]})
    baseline = tmp_path / "baseline.json"
    write_baseline("base", str(baseline))
    write_run("same", {"field_accuracy": 0.94, "silent_critical": ["d1:totals.grand_total"]})
    assert check_gate("same", str(baseline))[0]
    write_run("drop", {"field_accuracy": 0.92, "silent_critical": ["d1:totals.grand_total"]})
    assert not check_gate("drop", str(baseline))[0]
    write_run("silent", {"field_accuracy": 0.96, "silent_critical": ["d1:totals.grand_total", "d7:supplier.gstin"]})
    ok, lines = check_gate("silent", str(baseline))
    assert not ok and any("d7:supplier.gstin" in ln for ln in lines)
    # a run without smoke results for the baseline's policies compares nothing and must fail
    d = tmp_path / "runs" / "other"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"run_id": "other", "provenance": {}, "jobs": [
        {"dataset": "adversarial", "policy": "offline-ml", "metrics": {"field_accuracy": 0.99, "silent_critical": []}}]}), encoding="utf-8")
    ok, lines = check_gate("other", str(baseline))
    assert not ok and any("no smoke results" in ln for ln in lines)
