"""Gold-set tooling: Label Studio config, value normalisation and the export -> ground truth round trip."""

from __future__ import annotations

import json
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from conftest import intra_state_invoice
from PIL import Image

from gstract import gold
from gstract.eval.runner import dataset_rows
from gstract.schema import flatten
from gstract.settings import REPO_ROOT, reset_settings


def test_label_config_is_checked_in_and_covers_the_schema():
    xml = gold.label_config()
    assert (REPO_ROOT / "datasets" / "gold" / "label_studio.xml").read_text(encoding="utf-8") == xml, \
        "regenerate with: gstract gold config > datasets/gold/label_studio.xml"
    root = ET.fromstring(xml)
    names = {e.get("value") for e in root.iter("Label")}
    assert {"supplier.gstin", "line.hsn_sac", "totals.grand_total", "invoice_date"} <= names
    assert len(names) == len(gold.labels())


@pytest.mark.parametrize("path,text,want", [
    ("invoice_date", "04/10/2025", "2025-10-04"),
    ("invoice_date", "4-Oct-2025", "2025-10-04"),
    ("totals.grand_total", "₹ 70,800.00", 70800.0),
    ("line_items[0].gst_rate", "18%", 18.0),
    ("place_of_supply", "33-Tamil Nadu", "33"),
    ("recipient.state_code", "Karnataka", "29"),
    ("invoice_type", "TAX INVOICE", "tax_invoice"),
    ("reverse_charge", "No", False),
    ("supplier.gstin", "33aabct 1234f1zx", "33AABCT1234F1ZX"),
    ("supplier.address", "12 Avinashi Road,\n Tiruppur", "12 Avinashi Road, Tiruppur"),
])
def test_normalize_value(path, text, want):
    assert gold.normalize_value(path, text) == want


def test_normalize_value_rejects_unreadable():
    with pytest.raises(ValueError):
        gold.normalize_value("totals.grand_total", "see overleaf")
    with pytest.raises(ValueError):
        gold.normalize_value("invoice_date", "   ")


def test_rotated_box_becomes_its_bounding_box():
    box = gold._rect_to_fraction({"x": 50, "y": 50, "width": 10, "height": 0, "rotation": 90})
    assert box == pytest.approx([0.5, 0.5, 0.5, 0.6], abs=1e-4)


def _export_from(tasks: list[dict], values: dict, page_count: int = 1) -> list[dict]:
    """A Label Studio JSON export with one box per non-null value, as a labeller would produce."""
    out = []
    for t in tasks:
        result, y = [], 2.0
        for path, v in values.items():
            if v is None:
                continue
            if path.startswith("line_items["):
                row = int(path[len("line_items["):path.index("]")]) + 1
                label = "line." + path.split(".", 1)[1]
            else:
                row, label = None, path
            text = {True: "Yes", False: "No"}.get(v, str(v)) if isinstance(v, bool) else str(v)
            if path == "invoice_type":
                text = "Tax Invoice"
            elif path == "invoice_date":
                text = "04/10/2025"
            rid = uuid.uuid4().hex[:10]
            rect = {"x": 5.0, "y": y, "width": 30.0, "height": 1.5, "rotation": 0}
            result.append({"id": rid, "type": "rectanglelabels", "from_name": "field", "to_name": "page",
                           "item_index": 0, "value": {**rect, "rectanglelabels": [label]}})
            result.append({"id": rid, "type": "textarea", "from_name": "value", "to_name": "page",
                           "item_index": 0, "value": {**rect, "text": [text]}})
            if row:
                result.append({"id": rid, "type": "number", "from_name": "row", "to_name": "page",
                               "item_index": 0, "value": {**rect, "number": row}})
            y += 1.8
        result += [
            {"type": "choices", "from_name": "languages", "to_name": "page", "value": {"choices": ["English"]}},
            {"type": "choices", "from_name": "condition", "to_name": "page", "value": {"choices": ["scan"]}},
            {"type": "choices", "from_name": "quality", "to_name": "page", "value": {"choices": ["light"]}},
        ]
        out.append({"id": 1, "data": t["data"], "annotations": [
            {"id": 1, "was_cancelled": True, "result": []},  # a cancelled attempt must be ignored
            {"id": 2, "was_cancelled": False, "ground_truth": True, "result": result},
        ]})
    return out


@pytest.fixture()
def gold_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("GSTRACT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GSTRACT_DATASETS_DIR", str(tmp_path / "datasets"))
    reset_settings()
    src = tmp_path / "incoming"
    src.mkdir()
    Image.new("RGB", (850, 1100), "white").save(src / "Sample Invoice 01.png")
    (src / "sources.csv").write_text("file,source_url,license\nSample Invoice 01.png,https://example.org/s.png,CC-BY-4.0\n", encoding="utf-8")
    yield tmp_path, src
    reset_settings()


def test_prepare_then_import_round_trip(gold_dirs):
    tmp, src = gold_dirs
    prep = gold.prepare(str(src))
    assert prep["documents"] == 1 and prep["missing_source_url"] == []
    tasks = json.loads(Path(prep["tasks"]).read_text(encoding="utf-8"))
    assert tasks[0]["data"]["doc_id"] == "gold-sample-invoice-01"
    assert tasks[0]["data"]["pages"] == ["/data/local-files/?d=gold/pages/gold-sample-invoice-01-p1.png"]

    inv = intra_state_invoice()
    values = flatten(inv)
    export = tmp / "export.json"
    export.write_text(json.dumps(_export_from(tasks, values)), encoding="utf-8")
    out = gold.import_export(str(export))
    assert out["imported"] == 1, out["problems"]
    assert not [p for ps in out["problems"].values() for p in ps], out["problems"]

    gt = json.loads((tmp / "data" / "gold" / "gt" / "gold-sample-invoice-01.json").read_text(encoding="utf-8"))
    got = flatten(type(inv).model_validate(gt["invoice"]))
    assert got == values
    assert gt["evidence"]["supplier.gstin"]["page"] == 1
    x0, y0, x1, y1 = gt["evidence"]["supplier.gstin"]["bbox"]
    assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
    assert gt["source_url"] == "https://example.org/s.png"

    rows = dataset_rows("gold")
    assert rows[0]["template"] == "real" and rows[0]["input_kind"] == "scan" and rows[0]["n_lines"] == 2
    assert Path(rows[0]["_doc_path"]).exists() and Path(rows[0]["_gt_path"]).exists()


def test_import_blocks_line_boxes_without_row_and_conflicting_values(gold_dirs):
    tmp, src = gold_dirs
    tasks = json.loads(Path(gold.prepare(str(src))["tasks"]).read_text(encoding="utf-8"))
    export = _export_from(tasks, {"invoice_number": "A-1", "line_items[0].hsn_sac": "7326"})
    res = export[0]["annotations"][1]["result"]
    export[0]["annotations"][1]["result"] = [r for r in res if r["type"] != "number"]  # drop the row number
    dup = [dict(r) for r in res if r["type"] in ("rectanglelabels", "textarea") and
           (r["value"].get("rectanglelabels") == ["invoice_number"] or r["value"].get("text") == ["A-1"])]
    for r in dup:
        r["id"] = "dup"
        if r["type"] == "textarea":
            r["value"] = {**r["value"], "text": ["A-2"]}
    export[0]["annotations"][1]["result"] += dup
    p = tmp / "export.json"
    p.write_text(json.dumps(export), encoding="utf-8")
    out = gold.import_export(str(p))
    problems = out["problems"]["gold-sample-invoice-01"]
    assert out["imported"] == 0
    assert any("no row number" in x for x in problems)
    assert any("labelled twice" in x for x in problems)
