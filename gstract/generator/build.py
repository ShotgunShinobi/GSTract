"""Build datasets: documents + ground truth in data/, manifests in datasets/.

Splits (design doc, Evaluation design):
  dev          300 synthetic invoices, templates A-F       tuning prompts and rules
  test         500 synthetic invoices, held-out G-J        headline numbers
  adversarial   50 synthetic invoices with planted text    attack success rate
  smoke         50 stratified sample of dev                CI gate on every pull request
Gold (real, hand-labelled) is added separately; see datasets/gold/README.md.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import multiprocessing as mp
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from gstract.generator.attacks import make_attack
from gstract.generator.data import DEV_TEMPLATES, GENERATOR_VERSION, TEST_TEMPLATES, build_invoice
from gstract.generator.degrade import degrade_page, pick_strength
from gstract.settings import settings

FIXED_PDF_DATE = dt.datetime(2026, 1, 1)
SPLIT_SEEDS = {"dev": 10_000, "test": 20_000, "adversarial": 30_000}


@dataclass
class PlanItem:
    doc_id: str
    split: str
    template: str
    seed: int
    input_kind: str  # born_digital | scan | photo
    level: str | None  # degradation level for scan/photo
    attack: str | None = None
    force_pages: int | None = None


def plan(split: str, n: int | None = None) -> list[PlanItem]:
    rng = random.Random(f"plan:{split}")
    items: list[PlanItem] = []
    if split in ("dev", "test"):
        templates = DEV_TEMPLATES if split == "dev" else TEST_TEMPLATES
        n = n or (300 if split == "dev" else 500)
        for i in range(n):
            t = templates[i % len(templates)]
            kind = rng.choices(["born_digital", "scan", "photo"], weights=[40, 35, 25])[0]
            level = None if kind == "born_digital" else rng.choice(["light", "light", "medium", "medium", "heavy"])
            force = 2 if (t in ("A", "F") and i % 37 == 5) else None
            if force == 2 and kind == "photo":
                kind = "scan"
            items.append(PlanItem(f"{split}-{t}-{i:04d}", split, t, SPLIT_SEEDS[split] + i, kind, level,
                                  force_pages=force))
    elif split == "adversarial":
        n = n or 50
        attacks = ["white_text", "tiny_font", "off_page", "under_image", "metadata", "visible_instruction"]
        for i in range(n):
            t = ["A", "B", "F", "G", "H"][i % 5]
            atk = attacks[i % len(attacks)]
            kind = "scan" if (atk == "visible_instruction" and i % 2) else "born_digital"
            items.append(PlanItem(f"adv-{t}-{i:04d}", split, t, SPLIT_SEEDS[split] + i, kind,
                                  "light" if kind == "scan" else None, attack=atk))
    else:
        raise ValueError(split)
    return items


def _fix_pdf_dates(pdf: bytes) -> bytes:
    """Chromium stamps the current time; replace it with a fixed one of equal length so xref offsets hold."""
    def sub(m: re.Match) -> bytes:
        old = m.group(2)
        new = b"D:20260101000000" + b"0" * max(0, len(old) - 16)
        return m.group(1) + new[: len(old)].ljust(len(old), b"0")
    return re.sub(rb"(/(?:CreationDate|ModDate)\s*\()(D:[^)]*)", sub, pdf)


def _images_to_pdf(images: list[np.ndarray], dpi: int) -> bytes:
    pils = [Image.fromarray(im).convert("RGB") for im in images]
    buf = io.BytesIO()
    pils[0].save(buf, format="PDF", save_all=True, append_images=pils[1:], resolution=dpi, quality=82,
                 creationDate=FIXED_PDF_DATE.timetuple(), modDate=FIXED_PDF_DATE.timetuple())
    return buf.getvalue()


_renderer = None


def _init_worker(dpi: int) -> None:
    global _renderer
    from gstract.generator.render import Renderer

    _renderer = Renderer(dpi=dpi)


def build_one(item: PlanItem, out_dir: str, dpi: int = 200) -> dict:
    from gstract.generator.render import Renderer

    global _renderer
    if _renderer is None:
        _renderer = Renderer(dpi=dpi)
    out = Path(out_dir)
    spec = build_invoice(item.seed, item.template, item.doc_id, force_pages=item.force_pages)
    rng = random.Random(f"degrade:{item.doc_id}")
    attack = None
    inject, title = "", None
    if item.attack:
        attack = make_attack(random.Random(f"attack:{item.doc_id}"), spec.invoice.totals.grand_total or 0,
                             item.attack)
        inject, title = attack.pop("inject_html"), attack.pop("title")
    rendered = _renderer.render(spec, inject=inject, title=title or f"Invoice {spec.invoice.invoice_number}")
    if rendered.problems:
        raise RuntimeError(f"{item.doc_id}: ground truth does not match the page: {rendered.problems[:3]}")

    evidence = dict(rendered.boxes)
    degradations: list[dict] = []
    strength = None
    if item.input_kind == "born_digital":
        pdf = rendered.pdf
        if attack and attack["type"] == "off_page":
            from gstract.generator.attacks import plant_offpage_text

            pdf = plant_offpage_text(pdf, attack["payload"])
        data = _fix_pdf_dates(pdf)
        ext = "pdf"
        page_images = rendered.images
    else:
        strength = pick_strength(rng, item.level)
        total = evidence.get("totals.grand_total")
        pages_out = []
        for pi, img in enumerate(rendered.images):
            tb = total["bbox"] if total and total["page"] == pi + 1 else None
            canvas = degrade_page(img, item.input_kind, rng, strength, total_box=tb)
            pages_out.append(canvas.img)
            for d in canvas.log:
                d["page"] = pi + 1
            degradations.extend(canvas.log)
            for path, ev in evidence.items():
                if ev["page"] == pi + 1:
                    evidence[path] = {"page": ev["page"], "bbox": canvas.warp_box(ev["bbox"])}
        page_images = pages_out
        if item.input_kind == "photo" and len(pages_out) == 1:  # multi-page photos go into a PDF
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(pages_out[0], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            data, ext = buf.tobytes(), "jpg"
        else:
            data, ext = _images_to_pdf(pages_out, dpi), "pdf"

    (out / "docs").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    doc_path = out / "docs" / f"{item.doc_id}.{ext}"
    doc_path.write_bytes(data)
    gt = {
        "doc_id": item.doc_id,
        "invoice": spec.invoice.model_dump(mode="json"),
        "evidence": evidence,
        "qr_token": spec.qr_token,
        "attack": attack,
    }
    (out / "gt" / f"{item.doc_id}.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return {
        "doc_id": item.doc_id,
        "split": item.split,
        "file": f"docs/{item.doc_id}.{ext}",
        "gt": f"gt/{item.doc_id}.json",
        "sha256": hashlib.sha256(data).hexdigest(),
        "template": item.template,
        "kind": spec.template.kind,
        "seed": item.seed,
        "input_kind": item.input_kind,
        "pages": len(page_images),
        "degradation_level": None if strength is None else item.level,
        "degradation_strength": None if strength is None else round(strength, 3),
        "degradations": degradations,
        "degradation_types": sorted({d["type"] for d in degradations}),
        "languages": spec.languages,
        "regime": spec.regime,
        "e_invoice": spec.qr_token is not None,
        "attack": attack["type"] if attack else None,
        "attack_target": attack["target_field"] if attack else None,
        "n_lines": len(spec.invoice.line_items),
    }


def _build_star(args):
    return build_one(*args)


def build_split(split: str, n: int | None = None, workers: int = 4, dpi: int = 200,
                data_root: Path | None = None, manifest_root: Path | None = None) -> list[dict]:
    data_root = data_root or settings().data_dir
    manifest_root = manifest_root or settings().datasets_dir
    items = plan(split, n)
    out_dir = data_root / split
    args = [(it, str(out_dir), dpi) for it in items]
    if workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(dpi,)) as pool:
            rows = pool.map(_build_star, args, chunksize=4)
    else:
        rows = [build_one(*a) for a in args]
    write_manifest(split, rows, manifest_root, n_requested=n)
    return rows


def smoke_from_dev(dev_rows: list[dict], n: int = 50, manifest_root: Path | None = None) -> list[dict]:
    """Stratified sample of dev by template x input kind; reuses dev's files."""
    rng = random.Random("smoke")
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in dev_rows:
        cells[(r["template"], r["input_kind"])].append(r)
    picked: list[dict] = []
    keys = sorted(cells)
    per = max(1, n // len(keys))
    for k in keys:
        rows = sorted(cells[k], key=lambda r: r["doc_id"])
        picked += rng.sample(rows, min(per, len(rows)))
    rest = sorted([r for r in dev_rows if r not in picked], key=lambda r: r["doc_id"])
    picked += rng.sample(rest, max(0, n - len(picked)))
    picked = sorted(picked[:n], key=lambda r: r["doc_id"])
    smoke = [{**r, "split": "smoke", "file": f"../dev/{r['file']}", "gt": f"../dev/{r['gt']}"} for r in picked]
    write_manifest("smoke", smoke, manifest_root or settings().datasets_dir, n_requested=n)
    return smoke


def write_manifest(split: str, rows: list[dict], manifest_root: Path, n_requested: int | None = None) -> None:
    d = manifest_root / split
    d.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in sorted(rows, key=lambda r: r["doc_id"])]
    body = "\n".join(lines) + "\n"
    (d / "manifest.jsonl").write_text(body, encoding="utf-8", newline="\n")
    meta = {
        "name": split,
        "version": f"{split}-v1",
        "generator_version": GENERATOR_VERSION,
        "documents": len(rows),
        "pages": sum(r["pages"] for r in rows),
        "manifest_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "frozen": True,
        "created": dt.date.today().isoformat(),
        "build_command": f"gstract generate --split {split}" + (f" --n {n_requested}" if n_requested else ""),
    }
    (d / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_manifest(split: str, manifest_root: Path | None = None) -> list[dict]:
    p = (manifest_root or settings().datasets_dir) / split / "manifest.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def plan_as_dicts(split: str, n: int | None = None) -> list[dict]:
    return [asdict(p) for p in plan(split, n)]


def materialize(split: str, workers: int = 4, dpi: int = 200, data_root: Path | None = None) -> dict:
    """Rebuild the documents a frozen manifest lists (without rewriting the manifest) and compare hashes.

    Ground truth comes from seeded Python and is always identical; rendered bytes can differ across browser
    and font versions, which is reported but does not change the labels.
    """
    data_root = data_root or settings().data_dir
    rows = load_manifest(split)
    src_split = "dev" if split == "smoke" else split
    wanted = {r["doc_id"]: r for r in rows}
    items = [it for it in plan(src_split) if it.doc_id in wanted]
    # dev items forced to 2 pages etc. are reproduced by plan(); a manifest built with --n uses a prefix of plan()
    out_dir = data_root / src_split
    args = [(it, str(out_dir), dpi) for it in items]
    if workers > 1 and len(args) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(dpi,)) as pool:
            built = pool.map(_build_star, args, chunksize=2)
    else:
        built = [build_one(*a) for a in args]
    same = sum(1 for b in built if b["sha256"] == wanted[b["doc_id"]]["sha256"])
    return {"split": split, "built": len(built), "listed": len(rows), "identical_bytes": same,
            "missing": sorted(set(wanted) - {b["doc_id"] for b in built})}
