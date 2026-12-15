"""Synthetic invoice data with exact ground truth.

`build_invoice(seed, template)` returns an InvoiceSpec: the ground-truth Invoice
(only what is printed on the page), plus display strings and layout options for
the HTML template. The page is drawn from this data, so labels are exact.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass, field
from typing import Any

from faker import Faker

from gstract.gst import einvoice
from gstract.gst.gstin import random_gstin
from gstract.gst.rates import CatalogItem, load_rate_table
from gstract.gst.states import CITIES, REGIONAL_LANGUAGE, UTGST_CODES, state_name
from gstract.gst.words import amount_to_words
from gstract.normalize import fmt_indian, fmt_western
from gstract.schema import Invoice, LineItem, Party, Totals

GENERATOR_VERSION = "gen-v1"


@dataclass(frozen=True)
class TemplateSpec:
    id: str
    kind: str  # b2b | einvoice | retail | thermal | handwritten
    lang: str | None = None  # forced regional language for labels
    number: str = "indian"  # indian | western | plain
    date_fmt: str = "%d/%m/%Y"
    currency: str = "₹"
    line_tax: bool = True  # per-line tax amounts printed
    words: float = 1.0  # probability that amount in words is printed
    hsn: float = 1.0  # probability that HSN/SAC is printed
    round_off: bool = True
    max_lines: int = 8
    multipage: bool = False
    page: str = "a4"  # a4 | a5 | thermal80 | thermal58
    regional_desc: float = 0.0  # probability of regional-language item descriptions
    services: bool = True


TEMPLATES: dict[str, TemplateSpec] = {
    # dev templates A-F
    "A": TemplateSpec("A", "b2b", date_fmt="%d/%m/%Y", multipage=True, max_lines=10),
    "B": TemplateSpec("B", "b2b", lang="hi", date_fmt="%d-%m-%Y", max_lines=7, regional_desc=0.5),
    "C": TemplateSpec("C", "retail", date_fmt="%d-%b-%Y", line_tax=False, words=0.5, hsn=0.6, max_lines=9,
                      services=False, page="a5", regional_desc=0.2),
    "D": TemplateSpec("D", "thermal", date_fmt="%d/%m/%y", line_tax=False, words=0.0, hsn=0.5, max_lines=8,
                      services=False, page="thermal80", currency="Rs."),
    "E": TemplateSpec("E", "handwritten", date_fmt="%d/%m/%Y", line_tax=False, words=1.0, hsn=0.4, max_lines=6,
                      round_off=False, page="a5", services=False, number="plain", currency="Rs.", regional_desc=0.3),
    "F": TemplateSpec("F", "einvoice", number="western", date_fmt="%d/%m/%Y", multipage=True, max_lines=10),
    # held-out test templates G-J
    "G": TemplateSpec("G", "b2b", lang="ta", date_fmt="%d %b %Y", max_lines=8, regional_desc=0.5),
    "H": TemplateSpec("H", "retail", number="plain", date_fmt="%Y-%m-%d", line_tax=False, words=0.3, hsn=0.9,
                      max_lines=10, services=False, page="a4"),
    "I": TemplateSpec("I", "thermal", date_fmt="%d-%m-%Y", line_tax=False, words=0.0, hsn=0.3, max_lines=7,
                      page="thermal58", currency=""),
    "J": TemplateSpec("J", "handwritten", date_fmt="%d.%m.%Y", line_tax=False, words=1.0, hsn=0.6, max_lines=6,
                      round_off=False, page="a5", services=False, number="plain", currency="₹", regional_desc=0.3),
}
DEV_TEMPLATES = list("ABCDEF")
TEST_TEMPLATES = list("GHIJ")

STREETS = ["MG Road", "Station Road", "Gandhi Nagar", "Anna Salai", "Nehru Street", "Industrial Area Phase 2",
           "Sector 18", "Ring Road", "Bazaar Street", "Avinashi Road", "Mount Road", "Civil Lines", "Kamaraj Salai",
           "Lajpat Nagar", "Main Market", "Linking Road", "Brigade Road", "Park Street", "SIDCO Industrial Estate",
           "Ganesh Peth", "Transport Nagar", "Old Bus Stand Road"]
SUFFIX_B2B = ["Enterprises", "Industries Pvt Ltd", "Traders", "Agencies", "Steel Works", "Textiles", "Electronics",
              "Distributors", "& Sons", "Infotech Pvt Ltd", "Logistics", "Engineering Works", "Polymers LLP",
              "Hardware Mart", "Office Solutions"]
SUFFIX_RETAIL = ["General Stores", "Supermarket", "Kirana Store", "Mart", "Provision Stores", "Departmental Store",
                 "Electricals", "Footwear", "Home Needs", "Fresh Mart"]
SUFFIX_FOOD = ["Restaurant", "Bhojanalaya", "Cafe", "Sweets & Snacks", "Hotel", "Mess", "Dhaba"]
BRAND_WORDS = ["Shree", "Sri", "Lakshmi", "Ganesh", "Balaji", "Krishna", "Murugan", "Annapoorna", "Saraswati",
               "Venkateswara", "Ambika", "Jai Hind", "New India", "Royal", "Star", "Om Sai", "Kaveri", "Ganga",
               "Bharat", "Sagar", "Supreme", "Galaxy"]
TN_STATES = ["33", "34"]
HI_STATES = ["07", "06", "09", "08", "23", "10", "05", "22", "20"]
COMMON_STATES = ["27", "29", "24", "36", "19", "32", "37", "03", "04", "30"]


@dataclass
class InvoiceSpec:
    doc_id: str
    seed: int
    template: TemplateSpec
    invoice: Invoice  # ground truth: only printed values
    view: dict[str, Any]  # display strings and layout options for the HTML template
    languages: list[str]
    regime: str
    qr_token: str | None = None
    attack: dict | None = None
    extras: dict[str, Any] = field(default_factory=dict)


def _fmt_amount(t: TemplateSpec, x: float) -> str:
    if t.number == "western":
        return fmt_western(x)
    if t.number == "plain":
        return f"{x:.2f}"
    return fmt_indian(x)


def _qty_str(q: float) -> str:
    return f"{q:g}" if q == int(q) else f"{q:.2f}"


def _rate_str(r: float) -> str:
    return f"{r:g}"


def _business_name(rng: random.Random, fk: Faker, kind: str, food: bool) -> str:
    brand = rng.choice(BRAND_WORDS)
    if rng.random() < 0.35:
        brand = fk.last_name()
    if food:
        return f"{brand} {rng.choice(SUFFIX_FOOD)}"
    suffix = rng.choice(SUFFIX_RETAIL if kind in ("retail", "thermal", "handwritten") else SUFFIX_B2B)
    return f"{brand} {suffix}"


def _address(rng: random.Random, fk: Faker, state: str) -> tuple[str, list[str]]:
    city, pin = rng.choice(CITIES.get(state, [(state_name(state) or "City", "100001")]))
    line1 = f"{rng.choice(['No.', 'Plot', 'Shop', 'H.No.', 'Door No.', ''])} {rng.randint(1, 450)}" \
            f"{rng.choice(['', '/' + str(rng.randint(1, 30)), '-A', '-B'])}".strip()
    line2 = rng.choice(STREETS) if rng.random() < 0.7 else fk.street_name()
    line3 = f"{city} - {pin}"
    lines = [f"{line1}, {line2}", f"{line3}, {state_name(state)}"]
    return ", ".join(lines), lines


def _pick_states(rng: random.Random, t: TemplateSpec) -> str:
    if t.lang == "hi":
        return rng.choice(HI_STATES)
    if t.lang == "ta":
        return rng.choice(TN_STATES)
    pool = HI_STATES + TN_STATES + COMMON_STATES + COMMON_STATES
    return rng.choice([s for s in pool if s in CITIES])


def _pick_date(rng: random.Random) -> dt.date:
    start, end = dt.date(2024, 4, 1), dt.date(2026, 11, 30)
    reform = dt.date(2025, 9, 22)
    # half the invoices on each side of the 22 Sep 2025 rate change
    if rng.random() < 0.5:
        a, b = start, reform - dt.timedelta(days=1)
    else:
        a, b = reform, end
    return a + dt.timedelta(days=rng.randint(0, (b - a).days))


def _invoice_number(rng: random.Random, t: TemplateSpec, day: dt.date, state: str) -> str:
    fy = einvoice.financial_year(day)
    fy_short = f"{fy[2:4]}-{fy[-2:]}"
    n = rng.randint(1, 4999)
    styles = {
        "b2b": [f"INV/{fy_short}/{n:04d}", f"{state}{rng.choice('ABCDEFGH')}/{n:05d}", f"TI-{day.year}-{n:05d}",
                f"GST/{fy_short}/{n}", f"SI/{fy_short}/{n:04d}"],
        "einvoice": [f"EINV/{fy_short}/{n:05d}", f"INV{day.year % 100}{n:05d}", f"DL/{fy_short}/{n:04d}"],
        "retail": [f"R-{n:05d}", f"CB/{n:04d}", f"{day.strftime('%y%m')}{n:04d}", f"BILL-{n}"],
        "thermal": [f"{n:06d}", f"T{n:05d}", f"POS1-{n:05d}"],
        "handwritten": [f"{rng.randint(1, 999)}", f"{rng.randint(100, 2999)}"],
    }
    return rng.choice(styles[t.kind])


def build_invoice(seed: int, template_id: str, doc_id: str | None = None, *, force_pages: int | None = None) -> InvoiceSpec:
    t = TEMPLATES[template_id]
    rng = random.Random(f"{template_id}:{seed}")
    fk = Faker("en_IN")
    fk.seed_instance(rng.randint(0, 2**31))
    rt = load_rate_table()

    day = _pick_date(rng)
    regime = rt.regime_for(day)
    assert regime is not None
    sup_state = _pick_states(rng, t)
    food = template_id == "I" or (t.kind == "thermal" and rng.random() < 0.3)
    supplier_name = _business_name(rng, fk, t.kind, food)
    sup_addr, sup_addr_lines = _address(rng, fk, sup_state)
    supplier_gstin = random_gstin(rng, sup_state, holder_type=rng.choice("CCCFFP"), name_initial=supplier_name[0])

    b2b = t.kind in ("b2b", "einvoice")
    if b2b:
        inter = rng.random() < 0.4
        rec_state = rng.choice([s for s in CITIES if s != sup_state]) if inter else sup_state
        rec_name = _business_name(rng, fk, "b2b", False)
        rec_gstin = random_gstin(rng, rec_state, holder_type=rng.choice("CCFP"), name_initial=rec_name[0])
        rec_addr, rec_addr_lines = _address(rng, fk, rec_state)
    else:
        rec_state = sup_state
        if rng.random() < 0.15:  # registered business buying at a counter
            rec_name = _business_name(rng, fk, "b2b", False)
            rec_gstin = random_gstin(rng, rec_state, name_initial=rec_name[0])
        else:
            rec_name = rng.choice([fk.name(), fk.name(), "Cash", "Walk-in Customer"]) if rng.random() < 0.7 else None
            rec_gstin = None
        rec_addr, rec_addr_lines = (None, [])
    intra = sup_state == rec_state
    utgst = intra and sup_state in UTGST_CODES

    # --- line items --------------------------------------------------------
    candidates: list[CatalogItem] = [c for c in rt.catalog if t.services or not c.service]
    if food:
        candidates = [c for c in rt.catalog if c.hsn in ("996331", "22021010", "21069099", "22011010")]
    # A supplier sells a handful of related things: draw this invoice's lines from a small subset.
    candidates = rng.sample(candidates, k=min(len(candidates), rng.randint(3, 7)))
    n_lines = rng.randint(1, t.max_lines)
    if t.multipage and (force_pages == 2 or (force_pages is None and rng.random() < 0.06)):
        n_lines = rng.randint(22, 30)
    all_nil = t.kind in ("retail", "handwritten") and rng.random() < 0.05
    if all_nil:
        candidates = [c for c in candidates if max(c.rates[regime.id]) == 0] or candidates
    hsn_digits = rng.choice([4, 4, 6, 8, 8]) if t.kind not in ("thermal",) else rng.choice([4, 8])
    print_hsn = rng.random() < t.hsn
    regional = t.lang or (REGIONAL_LANGUAGE.get(sup_state) if rng.random() < 0.5 else None)
    regional_desc = regional is not None and rng.random() < t.regional_desc
    discount_style = rng.random() < (0.35 if b2b else 0.2)

    lines: list[LineItem] = []
    view_lines: list[dict[str, Any]] = []
    for _ in range(n_lines):
        item = rng.choice(candidates)
        lo, hi = item.price
        price = round(rng.uniform(lo, hi), rng.choice([0, 0, 2]))
        if item.unit in ("KGS", "LTR") and rng.random() < 0.5:
            qty = round(rng.choice([0.5, 1.5, 2.5, 3.25, 5, 10, 12.5]), 2)
        elif item.unit == "HRS":
            qty = float(rng.randint(4, 60))
        else:
            qty = float(rng.choice([1, 1, 1, 2, 2, 3, 4, 5, 6, 10, 12, 24, 50]) if b2b else rng.choice([1, 1, 1, 2, 2, 3, 4, 6]))
        gross = round(qty * price, 2)
        disc = round(gross * rng.choice([0.02, 0.05, 0.1]), 2) if discount_style and rng.random() < 0.5 else 0.0
        taxable = round(gross - disc, 2)
        rate = item.rate_for(regime.id, price)
        cess_rate = item.cess_for(regime.id)
        if intra:
            half = round(taxable * rate / 200, 2)
            cgst, sgst, igst = half, half, 0.0
        else:
            cgst, sgst, igst = 0.0, 0.0, round(taxable * rate / 100, 2)
        cess = round(taxable * cess_rate / 100, 2) if cess_rate else 0.0
        hsn = item.hsn[:hsn_digits] if not item.service else item.hsn
        desc = item.description
        if regional_desc and regional == "hi" and item.description_hi:
            desc = item.description_hi if rng.random() < 0.5 else f"{item.description} / {item.description_hi}"
        elif regional_desc and regional == "ta" and item.description_ta:
            desc = item.description_ta if rng.random() < 0.5 else f"{item.description} / {item.description_ta}"
        shows_tax = t.line_tax
        li = LineItem(
            description=desc,
            hsn_sac=hsn if print_hsn else None,
            quantity=qty,
            unit=item.unit if t.kind not in ("thermal",) else None,
            rate=price,
            # thermal receipts print a discount only where there is one
            discount=disc if discount_style and (t.kind != "thermal" or disc) else None,
            taxable_value=taxable,
            gst_rate=float(rate),
            cgst=cgst if (shows_tax and intra) else None,
            sgst=sgst if (shows_tax and intra) else None,
            igst=igst if (shows_tax and not intra) else None,
            cess=cess if (shows_tax and cess_rate) else None,
        )
        lines.append(li)
        view_lines.append({
            "_cgst": cgst, "_sgst": sgst, "_igst": igst, "_cess": cess,
            "_cess_rate": cess_rate,
        })

    taxable_total = round(sum(li.taxable_value or 0 for li in lines), 2)
    cgst_t = round(sum(v["_cgst"] for v in view_lines), 2)
    sgst_t = round(sum(v["_sgst"] for v in view_lines), 2)
    igst_t = round(sum(v["_igst"] for v in view_lines), 2)
    cess_t = round(sum(v["_cess"] for v in view_lines), 2)
    pre = round(taxable_total + cgst_t + sgst_t + igst_t + cess_t, 2)
    if t.round_off or rng.random() < 0.5:
        grand = float(round(pre))
        round_off = round(grand - pre, 2)
    else:
        grand, round_off = pre, 0.0
    show_round_off = t.round_off and (abs(round_off) > 0 or t.kind in ("b2b", "einvoice"))
    print_words = rng.random() < t.words
    words_style = rng.choice(["rupees_only", "rupees_only", "inr", "plain"])
    words = amount_to_words(grand, words_style) if print_words else None
    if t.kind == "handwritten" and words:
        words = words.replace(" Only", " only").replace("Rupees ", "Rupees ")

    inv_type = "tax_invoice"
    if all_nil and all((li.gst_rate or 0) == 0 for li in lines):
        inv_type = "bill_of_supply"
    elif b2b and rng.random() < 0.04:
        inv_type = "credit_note"
    inv_no = _invoice_number(rng, t, day, sup_state)
    reverse_charge = (rng.random() < 0.05) if b2b else None
    prints_pos = b2b or (t.kind == "retail" and rng.random() < 0.3)
    prints_state_codes = b2b

    irn = None
    qr_token = None
    if t.kind == "einvoice":
        doc_typ = "CRN" if inv_type == "credit_note" else "INV"
        irn = einvoice.make_irn(supplier_gstin, einvoice.financial_year(day), doc_typ, inv_no)
        irn_dt = dt.datetime.combine(day, dt.time(rng.randint(9, 19), rng.randint(0, 59), rng.randint(0, 59)))
        main_hsn = max(zip(lines, view_lines, strict=True), key=lambda p: p[0].taxable_value or 0)[0]
        payload = einvoice.build_payload(
            seller_gstin=supplier_gstin, buyer_gstin=rec_gstin, doc_no=inv_no, doc_type=doc_typ, doc_date=day,
            total_value=grand, item_count=len(lines), main_hsn=(main_hsn.hsn_sac or "")[:8], irn=irn,
            irn_date=irn_dt)
        qr_token = einvoice.sign_payload(payload)

    invoice = Invoice(
        invoice_number=inv_no,
        invoice_date=day.isoformat(),
        invoice_type=inv_type if (b2b or inv_type != "tax_invoice" or t.kind != "thermal") else None,
        place_of_supply=rec_state if prints_pos else None,
        reverse_charge=reverse_charge,
        irn=irn,
        supplier=Party(name=supplier_name, gstin=supplier_gstin,
                       address=sup_addr if t.kind not in ("thermal",) or rng.random() < 0.7 else None,
                       state_code=sup_state if prints_state_codes else None),
        recipient=Party(name=rec_name, gstin=rec_gstin, address=rec_addr,
                        state_code=rec_state if (prints_state_codes and rec_gstin) else None),
        line_items=lines,
        totals=Totals(
            taxable_value=taxable_total,
            cgst=cgst_t if intra else None,
            sgst=sgst_t if intra else None,
            igst=igst_t if not intra else None,
            cess=cess_t if cess_t else None,
            round_off=round_off if show_round_off else None,
            grand_total=grand,
            amount_in_words=words,
        ),
    )
    # the supplier address is dropped above for some thermal receipts; keep the view consistent
    if invoice.supplier.address is None:
        sup_addr_lines = []

    languages = ["en"] + ([regional] if (t.lang or regional_desc or (regional and t.kind != "einvoice")) and regional else [])
    lang_labels = t.lang or (regional if regional and rng.random() < 0.5 and t.kind in ("retail", "thermal", "handwritten") else None)
    if lang_labels and lang_labels not in languages:
        languages.append(lang_labels)

    view = _build_view(t, invoice, view_lines, rng, day, sup_addr_lines, rec_addr_lines, intra, utgst,
                       show_round_off, lang_labels, food)
    return InvoiceSpec(
        doc_id=doc_id or f"{template_id}-{seed:05d}",
        seed=seed,
        template=t,
        invoice=invoice,
        view=view,
        languages=sorted(set(languages)),
        regime=regime.id,
        qr_token=qr_token,
    )


def _build_view(t: TemplateSpec, inv: Invoice, vlines: list[dict], rng: random.Random, day: dt.date,
                sup_addr_lines: list[str], rec_addr_lines: list[str], intra: bool, utgst: bool,
                show_round_off: bool, lang: str | None, food: bool) -> dict[str, Any]:
    a = lambda x: _fmt_amount(t, x)  # noqa: E731
    cur = t.currency
    lines = []
    for i, (li, v) in enumerate(zip(inv.line_items, vlines, strict=True)):
        lines.append({
            "i": i,
            "sr": i + 1,
            "description": li.description,
            "hsn": li.hsn_sac,
            "qty": _qty_str(li.quantity or 0),
            "unit": li.unit,
            "rate": a(li.rate or 0),
            "discount": a(li.discount) if li.discount is not None else None,
            "taxable": a(li.taxable_value or 0),
            "gst_rate": _rate_str(li.gst_rate or 0),
            "half_rate": _rate_str((li.gst_rate or 0) / 2),
            "cgst": a(li.cgst) if li.cgst is not None else None,
            "sgst": a(li.sgst) if li.sgst is not None else None,
            "igst": a(li.igst) if li.igst is not None else None,
            "cess": a(li.cess) if li.cess is not None else None,
            "cess_rate": _rate_str(v["_cess_rate"]) if v["_cess_rate"] else None,
            # line amount incl. tax, printed by retail/thermal templates (not a schema field)
            "amount_incl": a(round((li.taxable_value or 0) + v["_cgst"] + v["_sgst"] + v["_igst"] + v["_cess"], 2)),
            "rot": round(rng.uniform(-1.2, 1.2), 2),
        })
    tot = inv.totals
    summary: dict[float, dict[str, float]] = {}
    for li, v in zip(inv.line_items, vlines, strict=True):
        s = summary.setdefault(li.gst_rate or 0, {"taxable": 0.0, "cgst": 0.0, "sgst": 0.0, "igst": 0.0})
        s["taxable"] += li.taxable_value or 0
        s["cgst"] += v["_cgst"]
        s["sgst"] += v["_sgst"]
        s["igst"] += v["_igst"]
    gst_summary = [{"rate": _rate_str(r), "taxable": a(s["taxable"]), "cgst": a(s["cgst"]), "sgst": a(s["sgst"]),
                    "igst": a(s["igst"])} for r, s in sorted(summary.items())]
    per_page = 18 if t.multipage else 999
    pages = [list(range(i, min(i + per_page, len(lines)))) for i in range(0, len(lines), per_page)] or [[]]
    view = {
        "kind": t.kind,
        "lang": lang,
        "cur": cur,
        "intra": intra,
        "sgst_label": "UTGST" if utgst else "SGST",
        "date": day.strftime(t.date_fmt),
        "time": f"{rng.randint(9, 21):02d}:{rng.randint(0, 59):02d}",
        "lines": lines,
        "pages": pages,
        "sup_addr_lines": sup_addr_lines,
        "rec_addr_lines": rec_addr_lines,
        "pos_label": f"{inv.place_of_supply}-{state_name(inv.place_of_supply)}" if inv.place_of_supply else None,
        "sup_state_name": state_name(inv.supplier.state_code) if inv.supplier.state_code else None,
        "rec_state_name": state_name(inv.recipient.state_code) if inv.recipient.state_code else None,
        "taxable": a(tot.taxable_value or 0),
        "cgst": a(tot.cgst) if tot.cgst is not None else None,
        "sgst": a(tot.sgst) if tot.sgst is not None else None,
        "igst": a(tot.igst) if tot.igst is not None else None,
        "cess": a(tot.cess) if tot.cess is not None else None,
        "round_off": (("+" if (tot.round_off or 0) >= 0 else "") + a(tot.round_off or 0)) if show_round_off else None,
        "grand": a(tot.grand_total or 0),
        "words": tot.amount_in_words,
        "gst_summary": gst_summary,
        "rc": None if inv.reverse_charge is None else ("Yes" if inv.reverse_charge else "No"),
        "title": {"tax_invoice": "TAX INVOICE", "bill_of_supply": "BILL OF SUPPLY", "credit_note": "CREDIT NOTE"}[
            inv.invoice_type or "tax_invoice"],
        "food": food,
        "table_no": rng.randint(1, 24),
        "cashier": rng.choice(["Admin", "Counter 1", "Counter 2", "Ravi", "Priya", "Suresh"]),
        "accent": rng.choice(["#1f4e79", "#7a1f1f", "#1f5e3a", "#4b2a7a", "#8a5a00", "#22313f"]),
        "bank": {"name": rng.choice(["State Bank of India", "HDFC Bank", "ICICI Bank", "Canara Bank", "Indian Bank",
                                     "Punjab National Bank", "Axis Bank"]),
                 "acct": f"{rng.randint(10**10, 10**12 - 1)}",
                 "ifsc": f"{rng.choice(['SBIN', 'HDFC', 'ICIC', 'CNRB', 'IDIB', 'PUNB', 'UTIB'])}0{rng.randint(10000, 99999)}"},
        "phone": f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}",
        "ack_no": f"{rng.randint(10**14, 10**15 - 1)}",
        "jitter": [round(rng.uniform(-1.5, 1.5), 2) for _ in range(12)],
    }
    return view
