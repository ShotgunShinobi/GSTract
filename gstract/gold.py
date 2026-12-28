"""Gold set: real, publicly available invoices labelled by hand in Label Studio.

    gstract gold prepare <folder>        copy the documents, render page images, write Label Studio tasks
    (label them in Label Studio with datasets/gold/label_studio.xml, export as JSON)
    gstract gold import <export.json>    turn the export into ground truth + datasets/gold/manifest.jsonl

The label config has one rectangle label per schema field. Each box carries the value exactly as printed
(normalised on import: dates to ISO, amounts to numbers, state names to codes) and, for line-item fields,
the row number. A field without a box is ground-truth null. See datasets/gold/README.md.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

from PIL import Image, ImageOps

from gstract.gst import gstin as gstin_mod
from gstract.gst.rates import regime_label
from gstract.gst.states import code_for_name
from gstract.normalize import to_bool, to_date_iso, to_number
from gstract.rules import RuleContext, run_rules
from gstract.schema import HEADER_FIELDS, LINE_FIELDS, PARTY_FIELDS, TOTAL_FIELDS, field_kind, leaf, unflatten
from gstract.settings import settings

SPLIT = "gold"
RENDER_DPI = 150
LANGUAGES = {"English": "en", "Hindi": "hi", "Tamil": "ta", "Other": "other"}
CONDITIONS = ["born_digital", "scan", "photo"]
QUALITY = {"clean": None, "light": "light", "medium": "medium", "heavy": "heavy"}
INVOICE_TYPES = {"tax invoice": "tax_invoice", "bill of supply": "bill_of_supply", "credit note": "credit_note",
                 "tax_invoice": "tax_invoice", "bill_of_supply": "bill_of_supply", "credit_note": "credit_note"}


def labels() -> list[str]:
    """Every rectangle label, in schema order. Line-item fields are `line.<field>` plus a row number."""
    out = list(HEADER_FIELDS)
    out += [f"supplier.{f}" for f in PARTY_FIELDS]
    out += [f"recipient.{f}" for f in PARTY_FIELDS]
    out += [f"line.{f}" for f in LINE_FIELDS]
    out += [f"totals.{f}" for f in TOTAL_FIELDS]
    return out


_GROUP_COLOURS = {"supplier": "#1f77b4", "recipient": "#2ca02c", "line": "#ff7f0e", "totals": "#d62728"}


def label_config() -> str:
    """Label Studio labelling config (XML). datasets/gold/label_studio.xml is this, written out."""
    lab = "\n".join(
        f'    <Label value={quoteattr(name)} background="{_GROUP_COLOURS.get(name.split(".")[0], "#9467bd")}"/>'
        for name in labels())
    langs = "\n".join(f"    <Choice value={quoteattr(v)}/>" for v in LANGUAGES)
    conds = "\n".join(f"    <Choice value={quoteattr(v)}/>" for v in CONDITIONS)
    qual = "\n".join(f"    <Choice value={quoteattr(v)}/>" for v in QUALITY)
    return f"""<View>
  <Header value="$doc_id"/>
  <Text name="source" value="$source_url"/>
  <Image name="page" valueList="$pages" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="field" toName="page" showInline="false">
{lab}
  </RectangleLabels>
  <View visibleWhen="region-selected">
    <Header value="Value exactly as printed"/>
    <TextArea name="value" toName="page" perRegion="true" editable="true" maxSubmissions="1" rows="2"/>
    <Header value="Line item row (1 = first row); line.* fields only"/>
    <Number name="row" toName="page" perRegion="true" min="1"/>
  </View>
  <Header value="Languages printed on the invoice"/>
  <Choices name="languages" toName="page" choice="multiple" showInline="true" required="true">
{langs}
  </Choices>
  <Header value="Document condition"/>
  <Choices name="condition" toName="page" choice="single" showInline="true" required="true">
{conds}
  </Choices>
  <Choices name="quality" toName="page" choice="single" showInline="true" required="true">
{qual}
  </Choices>
  <TextArea name="notes" toName="page" rows="2" placeholder="Anything unusual (errors printed on the invoice, unreadable parts)"/>
</View>
"""


# ------------------------------------------------------------------ prepare


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "doc"


def _read_sources(src: Path) -> dict[str, dict[str, str]]:
    """Optional sources.csv next to the documents: file,source_url,license."""
    p = src / "sources.csv"
    if not p.exists():
        return {}
    with p.open(newline="", encoding="utf-8") as f:
        return {row["file"]: {"source_url": row.get("source_url", ""), "license": row.get("license", "")}
                for row in csv.DictReader(f)}


def _render_pages(doc: Path, out_dir: Path, doc_id: str) -> list[Path]:
    """Page images the labeller draws on. Fractions of these equal fractions of the original pages."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if doc.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(doc))
        paths = []
        for i in range(len(pdf)):
            img = pdf[i].render(scale=RENDER_DPI / 72).to_pil().convert("RGB")
            p = out_dir / f"{doc_id}-p{i + 1}.png"
            img.save(p)
            paths.append(p)
        pdf.close()
        return paths
    with Image.open(doc) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")  # the pipeline applies the same EXIF rotation
        p = out_dir / f"{doc_id}-p1.png"
        img.save(p)
        return [p]


def prepare(src_dir: str, url_prefix: str = "/data/local-files/?d=") -> dict[str, Any]:
    """Copy documents into data/gold/docs, render pages and write Label Studio tasks.

    Page URLs are `url_prefix` + the path relative to the data dir, which suits Label Studio's local file
    serving with LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT set to the data dir.
    """
    s = settings()
    src = Path(src_dir)
    base = s.data_dir / SPLIT
    sources = _read_sources(src)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"))
    tasks, seen, missing_source = [], {}, []
    for f in files:
        data = f.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha in seen:
            print(f"skip {f.name}: same bytes as {seen[sha]}")
            continue
        doc_id = f"gold-{_slug(f.stem)}"
        while doc_id in seen.values():
            doc_id += "-x"
        seen[sha] = doc_id
        (base / "docs").mkdir(parents=True, exist_ok=True)
        dest = base / "docs" / f"{doc_id}{f.suffix.lower()}"
        shutil.copyfile(f, dest)
        pages = _render_pages(dest, base / "pages", doc_id)
        meta = sources.get(f.name, {})
        if not meta.get("source_url"):
            missing_source.append(f.name)
        tasks.append({"data": {
            "doc_id": doc_id, "file": f"docs/{dest.name}", "sha256": sha,
            "source_url": meta.get("source_url", ""), "license": meta.get("license", ""),
            "pages": [url_prefix + p.relative_to(s.data_dir).as_posix() for p in pages],
        }})
    out = base / "label_studio_tasks.json"
    out.write_text(json.dumps(tasks, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    return {"documents": len(tasks), "tasks": str(out), "missing_source_url": missing_source}


# ------------------------------------------------------------------ import


@dataclass
class Box:
    label: str
    page: int  # 1-based
    bbox: list[float]  # x0, y0, x1, y1 as page fractions
    text: str | None = None
    row: int | None = None


@dataclass
class GoldDoc:
    doc_id: str
    data: dict[str, Any]
    boxes: list[Box] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    condition: str | None = None
    quality: str | None = None
    notes: str = ""


def _pick_annotation(task: dict) -> dict | None:
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return None
    gt = [a for a in anns if a.get("ground_truth")]
    return (gt or sorted(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or ""))[-1]


def _rect_to_fraction(v: dict) -> list[float]:
    """Label Studio rectangles are percent of the image, top-left anchored, optionally rotated about that corner."""
    import math

    x, y, w, h = v["x"] / 100, v["y"] / 100, v["width"] / 100, v["height"] / 100
    rot = math.radians(v.get("rotation") or 0)
    if not rot:
        pts = [(x, y), (x + w, y + h)]
    else:
        c, s = math.cos(rot), math.sin(rot)
        pts = [(x + dx * c - dy * s, y + dx * s + dy * c) for dx, dy in ((0, 0), (w, 0), (w, h), (0, h))]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    clamp = lambda t: round(min(1.0, max(0.0, t)), 4)  # noqa: E731
    return [clamp(min(xs)), clamp(min(ys)), clamp(max(xs)), clamp(max(ys))]


def parse_task(task: dict) -> GoldDoc | None:
    ann = _pick_annotation(task)
    if ann is None:
        return None
    data = task["data"]
    doc = GoldDoc(doc_id=data["doc_id"], data=data)
    regions: dict[str, Box] = {}
    extra: dict[str, dict[str, Any]] = {}
    for r in ann.get("result", []):
        name, typ, v = r.get("from_name"), r.get("type"), r.get("value", {})
        if typ == "rectanglelabels" and name == "field":
            regions[r["id"]] = Box(label=v["rectanglelabels"][0], page=int(r.get("item_index") or 0) + 1,
                                   bbox=_rect_to_fraction(v))
        elif typ == "textarea" and name == "value" and r.get("id"):
            extra.setdefault(r["id"], {})["text"] = "\n".join(v.get("text", []))
        elif typ == "number" and name == "row" and r.get("id"):
            extra.setdefault(r["id"], {})["row"] = v.get("number")
        elif typ == "choices" and name == "languages":
            doc.languages = [LANGUAGES[c] for c in v.get("choices", []) if c in LANGUAGES]
        elif typ == "choices" and name == "condition":
            doc.condition = (v.get("choices") or [None])[0]
        elif typ == "choices" and name == "quality":
            doc.quality = (v.get("choices") or [None])[0]
        elif typ == "textarea" and name == "notes":
            doc.notes = "\n".join(v.get("text", []))
    for rid, box in regions.items():
        e = extra.get(rid, {})
        box.text = e.get("text")
        box.row = int(e["row"]) if e.get("row") is not None else None
        doc.boxes.append(box)
    return doc


def normalize_value(path: str, text: str | None) -> Any:
    """Printed text -> schema value. Raises ValueError when the text cannot be read as that field."""
    if text is None or not text.strip():
        raise ValueError("box has no value")
    t = " ".join(text.split())
    name = leaf(path)
    if name == "invoice_date":
        v = to_date_iso(t)
    elif name == "reverse_charge":
        v = to_bool(t)
    elif name == "invoice_type":
        v = INVOICE_TYPES.get(re.sub(r"[^a-z_ ]", "", t.lower()).strip())
    elif name in ("place_of_supply", "state_code"):
        v = code_for_name(t)
    elif name == "gstin":
        v = gstin_mod.normalize(t)
    elif field_kind(path) == "amount":
        v = to_number(t)
    else:  # text and other ids keep the printed form; only whitespace is collapsed
        v = t
    if v is None:
        raise ValueError(f"cannot read {t!r} as {name}")
    return v


def _union(a: list[float], b: list[float]) -> list[float]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def to_ground_truth(doc: GoldDoc) -> tuple[dict, list[str]]:
    """GoldDoc -> (ground truth in the generator's format, problems). Problems with severity 'error' block import."""
    values: dict[str, Any] = {}
    evidence: dict[str, dict] = {}
    problems: list[str] = []
    for b in sorted(doc.boxes, key=lambda b: (b.page, b.bbox[1], b.bbox[0])):
        if b.label.startswith("line."):
            if not b.row:
                problems.append(f"error: {b.label} box on page {b.page} has no row number")
                continue
            path = f"line_items[{b.row - 1}].{b.label[5:]}"
        else:
            path = b.label
        try:
            v = normalize_value(path, b.text)
        except ValueError as e:
            problems.append(f"error: {path}: {e}")
            continue
        if path in values:
            if field_kind(path) == "text":  # a name or address drawn as several boxes: join in reading order
                values[path] = f"{values[path]} {v}"
                if evidence[path]["page"] == b.page:
                    evidence[path]["bbox"] = _union(evidence[path]["bbox"], b.bbox)
                continue
            if values[path] != v:
                problems.append(f"error: {path} labelled twice with different values ({values[path]!r}, {v!r})")
            continue
        values[path] = v
        evidence[path] = {"page": b.page, "bbox": b.bbox}
    rows = sorted({int(m.group(1)) for p in values if (m := re.match(r"^line_items\[(\d+)\]", p))})
    if rows and rows != list(range(len(rows))):
        problems.append(f"error: line item rows are not 1..{len(rows)} without gaps: {[r + 1 for r in rows]}")
    for key in ("languages", "condition", "quality"):
        if not getattr(doc, key):
            problems.append(f"error: document choice {key!r} not set")
    inv = unflatten(values)
    day = dt.date.fromisoformat(inv.invoice_date) if inv.invoice_date else None
    for o in run_rules(inv, RuleContext(today=dt.date.today())):
        if o.status == "fail":
            problems.append(f"check: {o.rule} {o.detail} (fine if the invoice itself has this error; say so in notes)")
    gt = {"doc_id": doc.doc_id, "invoice": inv.model_dump(mode="json"), "evidence": evidence, "qr_token": None,
          "attack": None, "source_url": doc.data.get("source_url", ""), "license": doc.data.get("license", ""),
          "notes": doc.notes}
    gt["_meta"] = {"n_lines": len(inv.line_items), "e_invoice": bool(inv.irn), "regime": regime_label(day)}
    return gt, problems


def import_export(export_path: str, strict: bool = True) -> dict[str, Any]:
    """Label Studio JSON export -> data/gold/gt/*.json and datasets/gold/{manifest.jsonl,dataset.json}."""
    s = settings()
    base = s.data_dir / SPLIT
    tasks = json.loads(Path(export_path).read_text(encoding="utf-8"))
    rows, report = [], {}
    for task in tasks:
        doc = parse_task(task)
        if doc is None:
            report[task.get("data", {}).get("doc_id", "?")] = ["skipped: no submitted annotation"]
            continue
        gt, problems = to_ground_truth(doc)
        report[doc.doc_id] = problems
        if strict and any(p.startswith("error") for p in problems):
            continue
        doc_path = base / doc.data["file"]
        if not doc_path.exists():
            report[doc.doc_id].append(f"error: document {doc_path} is missing (run `gstract gold prepare` first)")
            continue
        sha = hashlib.sha256(doc_path.read_bytes()).hexdigest()
        if doc.data.get("sha256") and sha != doc.data["sha256"]:
            report[doc.doc_id].append("error: document bytes changed since the task was created")
            continue
        meta = gt.pop("_meta")
        (base / "gt").mkdir(parents=True, exist_ok=True)
        (base / "gt" / f"{doc.doc_id}.json").write_text(json.dumps(gt, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        pages = len(doc.data.get("pages", [])) or 1
        rows.append({
            "attack": None, "attack_target": None, "degradation_level": QUALITY.get(doc.quality or "clean"),
            "degradation_strength": None, "degradation_types": [], "degradations": [], "doc_id": doc.doc_id,
            "e_invoice": meta["e_invoice"], "file": doc.data["file"], "gt": f"gt/{doc.doc_id}.json",
            "input_kind": doc.condition, "kind": "real", "languages": doc.languages or ["en"],
            "n_lines": meta["n_lines"], "pages": pages, "regime": meta["regime"], "seed": None, "sha256": sha,
            "split": SPLIT, "template": "real", "source_url": gt["source_url"], "license": gt["license"],
        })
    out_dir = s.datasets_dir / SPLIT
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: r["doc_id"])
    manifest = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    (out_dir / "manifest.jsonl").write_text(manifest, encoding="utf-8", newline="\n")
    (out_dir / "dataset.json").write_text(json.dumps({
        "name": SPLIT, "version": f"gold-{dt.date.today().isoformat()}", "documents": len(rows),
        "pages": sum(r["pages"] for r in rows), "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
        "frozen": True, "created": dt.date.today().isoformat(),
        "build_command": f"gstract gold import {Path(export_path).name}",
        "note": "Real public invoices labelled by hand. Documents are not redistributed: fetch them from source_url.",
    }, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"imported": len(rows), "tasks": len(tasks), "manifest": str(out_dir / "manifest.jsonl"),
            "problems": {k: v for k, v in report.items() if v}}
