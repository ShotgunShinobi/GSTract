"""The fixed invoice schema: one typed model shared by API, model output, validation and scoring.

Field paths follow the design doc's output example: header fields sit at the top
level ("invoice_number"), nested fields use dots ("supplier.gstin", "totals.igst")
and line items use an index ("line_items[0].hsn_sac").
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

InvoiceType = Literal["tax_invoice", "bill_of_supply", "credit_note"]


class Party(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None
    gstin: str | None = None
    address: str | None = None
    state_code: str | None = None


class LineItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    description: str | None = None
    hsn_sac: str | None = None
    quantity: float | None = None
    unit: str | None = None
    rate: float | None = None
    discount: float | None = None
    taxable_value: float | None = None
    gst_rate: float | None = None
    cgst: float | None = None
    sgst: float | None = None
    igst: float | None = None
    cess: float | None = None


class Totals(BaseModel):
    model_config = ConfigDict(extra="ignore")
    taxable_value: float | None = None
    cgst: float | None = None
    sgst: float | None = None
    igst: float | None = None
    cess: float | None = None
    round_off: float | None = None
    grand_total: float | None = None
    amount_in_words: str | None = None


class Invoice(BaseModel):
    model_config = ConfigDict(extra="ignore")
    invoice_number: str | None = None
    invoice_date: str | None = Field(default=None, description="ISO date YYYY-MM-DD")
    invoice_type: InvoiceType | None = None
    place_of_supply: str | None = Field(default=None, description="2-digit state code")
    reverse_charge: bool | None = None
    irn: str | None = None
    supplier: Party = Field(default_factory=Party)
    recipient: Party = Field(default_factory=Party)
    line_items: list[LineItem] = Field(default_factory=list)
    totals: Totals = Field(default_factory=Totals)


HEADER_FIELDS = ["invoice_number", "invoice_date", "invoice_type", "place_of_supply", "reverse_charge", "irn"]
PARTY_FIELDS = list(Party.model_fields)
LINE_FIELDS = list(LineItem.model_fields)
TOTAL_FIELDS = list(Totals.model_fields)

CRITICAL_FIELDS = [
    "supplier.gstin",
    "recipient.gstin",
    "invoice_number",
    "invoice_date",
    "totals.taxable_value",
    "totals.cgst",
    "totals.sgst",
    "totals.igst",
    "totals.grand_total",
]

AMOUNT_FIELDS = {"quantity", "rate", "discount", "taxable_value", "gst_rate", "cgst", "sgst", "igst", "cess",
                 "round_off", "grand_total"}
ID_FIELDS = {"invoice_number", "gstin", "irn", "hsn_sac", "state_code", "place_of_supply", "invoice_type",
             "reverse_charge", "unit", "invoice_date"}
TEXT_FIELDS = {"name", "address", "description", "amount_in_words"}

_LINE_RE = re.compile(r"^line_items\[(\d+)\]\.(\w+)$")


def leaf(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def field_kind(path: str) -> str:
    name = leaf(path)
    if name in AMOUNT_FIELDS:
        return "amount"
    if name in TEXT_FIELDS:
        return "text"
    return "id"


def all_paths(n_lines: int) -> list[str]:
    paths = list(HEADER_FIELDS)
    paths += [f"supplier.{f}" for f in PARTY_FIELDS]
    paths += [f"recipient.{f}" for f in PARTY_FIELDS]
    for i in range(n_lines):
        paths += [f"line_items[{i}].{f}" for f in LINE_FIELDS]
    paths += [f"totals.{f}" for f in TOTAL_FIELDS]
    return paths


def flatten(inv: Invoice) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in HEADER_FIELDS:
        out[f] = getattr(inv, f)
    for party in ("supplier", "recipient"):
        p = getattr(inv, party)
        for f in PARTY_FIELDS:
            out[f"{party}.{f}"] = getattr(p, f)
    for i, li in enumerate(inv.line_items):
        for f in LINE_FIELDS:
            out[f"line_items[{i}].{f}"] = getattr(li, f)
    for f in TOTAL_FIELDS:
        out[f"totals.{f}"] = getattr(inv.totals, f)
    return out


def unflatten(values: dict[str, Any]) -> Invoice:
    data: dict[str, Any] = {"supplier": {}, "recipient": {}, "totals": {}}
    lines: dict[int, dict[str, Any]] = {}
    for path, v in values.items():
        m = _LINE_RE.match(path)
        if m:
            lines.setdefault(int(m.group(1)), {})[m.group(2)] = v
        elif "." in path:
            head, name = path.split(".", 1)
            if head in data:
                data[head][name] = v
        else:
            data[path] = v
    data["line_items"] = [lines[i] for i in sorted(lines)]
    return Invoice.model_validate(_coerce(data))


def _coerce(data: dict[str, Any]) -> dict[str, Any]:
    """Best-effort coercion so model output with stray strings still validates."""
    from gstract.normalize import to_bool, to_date_iso, to_number

    def num(d: dict, keys: list[str]) -> None:
        for k in keys:
            if k in d and d[k] is not None and not isinstance(d[k], (int, float)):
                d[k] = to_number(d[k])

    num(data["totals"], [f for f in TOTAL_FIELDS if f != "amount_in_words"])
    for li in data["line_items"]:
        num(li, [f for f in LINE_FIELDS if f in AMOUNT_FIELDS])
        if li.get("hsn_sac") is not None:
            li["hsn_sac"] = str(li["hsn_sac"])
    if data.get("invoice_date") is not None:
        data["invoice_date"] = to_date_iso(data["invoice_date"]) or None
    if data.get("reverse_charge") is not None and not isinstance(data["reverse_charge"], bool):
        data["reverse_charge"] = to_bool(data["reverse_charge"])
    if data.get("invoice_type") not in (None, "tax_invoice", "bill_of_supply", "credit_note"):
        data["invoice_type"] = None
    for party in ("supplier", "recipient"):
        sc = data[party].get("state_code")
        if sc is not None:
            data[party]["state_code"] = str(sc).zfill(2) if str(sc).isdigit() else str(sc)
    pos = data.get("place_of_supply")
    if pos is not None and str(pos).isdigit():
        data["place_of_supply"] = str(pos).zfill(2)
    return data


def json_schema_for_model(with_evidence: bool = True) -> dict:
    """A strict JSON schema the model fills: every leaf is {value, confidence, page, bbox}.

    Kept to the subset that structured-output decoders accept: objects with
    additionalProperties false and every property required, nullable via type lists.
    """

    def leaf_schema(json_type: str) -> dict:
        value = {"type": [json_type, "null"]}
        if not with_evidence:
            return value
        return {
            "type": "object",
            "properties": {
                "value": value,
                "confidence": {"type": "number"},
                "page": {"type": ["integer", "null"]},
                "bbox": {"type": ["array", "null"], "items": {"type": "number"}},
            },
            "required": ["value", "confidence", "page", "bbox"],
            "additionalProperties": False,
        }

    def obj(props: dict[str, dict]) -> dict:
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}

    def t(name: str) -> str:
        if name == "reverse_charge":
            return "boolean"
        if name in AMOUNT_FIELDS:
            return "number"
        return "string"

    party = obj({f: leaf_schema(t(f)) for f in PARTY_FIELDS})
    line = obj({f: leaf_schema(t(f)) for f in LINE_FIELDS})
    totals = obj({f: leaf_schema(t(f)) for f in TOTAL_FIELDS})
    props = {f: leaf_schema(t(f)) for f in HEADER_FIELDS}
    props.update({"supplier": party, "recipient": party, "line_items": {"type": "array", "items": line},
                  "totals": totals})
    return obj(props)


def model_output_schema(evidence: str = "box") -> dict:
    """Schema for model answers: {"invoice": <plain values>, "evidence": [...]}.

    evidence: "box" (pixel box in the attached image), "tokens" (ids of OCR/text words) or "none".
    Plain nullable leaves plus a flat evidence list keep the schema small enough for constrained decoding.
    """
    inv = json_schema_for_model(with_evidence=False)
    item: dict[str, Any] = {"field": {"type": "string"}, "page": {"type": "integer"}, "confidence": {"type": "number"}}
    if evidence == "box":
        item["box"] = {"type": ["array", "null"], "items": {"type": "number"}}
    elif evidence == "tokens":
        item["tokens"] = {"type": "array", "items": {"type": "integer"}}
    ev = {"type": "object", "properties": item, "required": list(item), "additionalProperties": False}
    return {
        "type": "object",
        "properties": {"invoice": inv, "evidence": {"type": "array", "items": ev}},
        "required": ["invoice", "evidence"],
        "additionalProperties": False,
    }
