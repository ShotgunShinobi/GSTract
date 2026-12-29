"""Render an InvoiceSpec to PDF and page images with headless Chromium, recording ground-truth boxes."""

from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import qrcode
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from PIL import Image

from gstract.generator.data import InvoiceSpec
from gstract.schema import flatten
from gstract.settings import settings

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
CHROMIUM_FALLBACK = "/opt/pw-browsers/chromium"
FONT_URL = "http://fonts.gstract.invalid/"  # answered by the renderer itself, never by the network
FONTS = {  # family -> {(weight, style): file in assets/fonts}; used when `gstract fetch-assets` has been run
    "DejaVu Sans": {("normal", "normal"): "DejaVuSans.ttf", ("bold", "normal"): "DejaVuSans-Bold.ttf"},
    "DejaVu Sans Mono": {("normal", "normal"): "DejaVuSansMono.ttf", ("bold", "normal"): "DejaVuSansMono-Bold.ttf"},
    "DejaVu Serif": {("normal", "normal"): "DejaVuSerif.ttf", ("bold", "normal"): "DejaVuSerif-Bold.ttf"},
    "Noto Sans": {("normal", "normal"): "NotoSans-Regular.ttf", ("bold", "normal"): "NotoSans-Bold.ttf",
                  ("normal", "italic"): "NotoSans-Italic.ttf", ("bold", "italic"): "NotoSans-BoldItalic.ttf"},
    "Noto Sans Devanagari": {("normal", "normal"): "NotoSansDevanagari-Regular.ttf",
                             ("bold", "normal"): "NotoSansDevanagari-Bold.ttf"},
    "Noto Sans Tamil": {("normal", "normal"): "NotoSansTamil-Regular.ttf",
                        ("bold", "normal"): "NotoSansTamil-Bold.ttf"},
    "Lohit Devanagari": {("normal", "normal"): "Lohit-Devanagari.ttf"},
    "Lohit Tamil": {("normal", "normal"): "Lohit-Tamil.ttf"},
    "Comic Neue": {("normal", "normal"): "ComicNeue-Regular.otf", ("bold", "normal"): "ComicNeue-Bold.otf",
                   ("normal", "italic"): "ComicNeue-Italic.otf", ("bold", "italic"): "ComicNeue-BoldItalic.otf"},
}

PAGE_SIZES = {  # width, height in mm (height None = fit content)
    "a4": (210, 296.5),
    "a5": (148, 209.5),
    "thermal80": (80, None),
    "thermal58": (58, None),
}

_BOX_JS = """
() => {
  const pages = [...document.querySelectorAll('.page')];
  const boxes = [];
  pages.forEach((p, pi) => {
    const pr = p.getBoundingClientRect();
    p.querySelectorAll('[data-f]').forEach(el => {
      const r = el.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) return;
      boxes.push({f: el.dataset.f, page: pi + 1, text: el.innerText,
        b: [(r.left - pr.left) / pr.width, (r.top - pr.top) / pr.height,
            (r.right - pr.left) / pr.width, (r.bottom - pr.top) / pr.height]});
    });
  });
  return {boxes, sizes: pages.map(p => { const r = p.getBoundingClientRect(); return [r.width, r.height]; })};
}
"""


@dataclass
class Rendered:
    pdf: bytes
    images: list[np.ndarray]  # RGB uint8, one per page
    boxes: dict[str, dict]  # path -> {"page": n, "bbox": [x0, y0, x1, y1]} (first occurrence)
    page_size_mm: tuple[float, float]
    problems: list[str] = field(default_factory=list)


def base_css(page: str, height_mm: float | None) -> str:
    w, h = PAGE_SIZES[page]
    h_css = f"{h}mm" if h else "auto"
    return f"""
@page {{ size: {w}mm {h or 297}mm; margin: 0; }}
html, body {{ margin: 0; padding: 0; background: #fff; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
.page {{ width: {w}mm; height: {h_css}; position: relative; overflow: hidden; box-sizing: border-box;
         break-after: page; page-break-after: always; }}
.page:last-child {{ break-after: auto; page-break-after: auto; }}
.addr {{ display: inline-block; }}
"""


def qr_data_uri(token: str) -> str:
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=6, border=2)
    qr.add_data(token)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_env: Environment | None = None


def env() -> Environment:
    global _env
    if _env is None:
        _env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=True, undefined=StrictUndefined,
                           trim_blocks=True, lstrip_blocks=True)
    return _env


def render_html(spec: InvoiceSpec, inject: str = "") -> str:
    t = spec.template
    html = env().get_template(f"{t.id}.html").render(
        inv=spec.invoice, v=spec.view, base_css=base_css(t.page, None),
        qr_png=qr_data_uri(spec.qr_token) if spec.qr_token else "",
    )
    if inject:
        # inside the first page, positioned relative to it, so it cannot add a page
        import re

        m = re.search(r'<div class="page"[^>]*>', html)
        if m is None:
            raise ValueError("template has no .page element")
        html = html[: m.end()] + inject + html[m.end():]
    return html


def rasterize_pdf(pdf: bytes, dpi: int = 200, max_pages: int | None = None) -> list[np.ndarray]:
    doc = pdfium.PdfDocument(pdf)
    images = []
    try:
        for i in range(len(doc)):
            if max_pages is not None and i >= max_pages:
                break
            page = doc[i]
            pil = page.render(scale=dpi / 72).to_pil().convert("RGB")
            images.append(np.asarray(pil))
    finally:
        doc.close()
    return images


def gt_print_problems(spec: InvoiceSpec, boxes: dict[str, dict]) -> list[str]:
    """Every non-null ground-truth field must be printed, and no null field may be."""
    problems = []
    flat = flatten(spec.invoice)
    for path, value in flat.items():
        if value is not None and path not in boxes:
            problems.append(f"GT field not printed: {path}={value!r}")
        if value is None and path in boxes:
            problems.append(f"printed but GT is null: {path} ({boxes[path].get('text')!r})")
    return problems


def font_css(folder: Path) -> str:
    """@font-face rules for the downloaded fonts; empty when they come from the system (Linux)."""
    return "".join(f'@font-face {{ font-family: "{family}"; font-weight: {weight}; font-style: {style}; '
                   f'src: url("{FONT_URL}{file}"); }}\n'
                   for family, faces in FONTS.items() for (weight, style), file in faces.items()
                   if (folder / file).exists())


class Renderer:
    """One headless Chromium per process; reuse it across documents."""

    def __init__(self, dpi: int = 200):
        from playwright.sync_api import sync_playwright

        self.dpi = dpi
        import playwright

        if (Path(playwright.__file__).parent / "driver" / "package" / ".local-browsers").exists():
            os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "0")  # Chromium installed inside the venv
        self._pw = sync_playwright().start()
        exe = os.environ.get("GSTRACT_CHROMIUM") or (CHROMIUM_FALLBACK if Path(CHROMIUM_FALLBACK).exists() else None)
        self._browser = self._pw.chromium.launch(executable_path=exe) if exe else self._pw.chromium.launch()
        self._page = self._browser.new_page()
        self._fonts = settings().assets_dir / "fonts"
        self._font_css = font_css(self._fonts)
        if self._font_css:
            self._page.route(f"{FONT_URL}*", lambda route: route.fulfill(
                path=self._fonts / route.request.url.removeprefix(FONT_URL),
                headers={"Access-Control-Allow-Origin": "*"}))

    def close(self) -> None:
        try:
            self._browser.close()
        finally:
            self._pw.stop()

    def __enter__(self) -> Renderer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def render(self, spec: InvoiceSpec, inject: str = "", title: str | None = None) -> Rendered:
        html = render_html(spec, inject)
        if title is not None:
            import re

            html = re.sub(r"<title>.*?</title>", f"<title>{title}</title>", html, count=1, flags=re.S)
        if self._font_css:
            html = html.replace("<style>", f"<style>\n{self._font_css}", 1)
        w_mm, h_mm = PAGE_SIZES[spec.template.page]
        self._page.set_viewport_size({"width": int(w_mm / 25.4 * 96) + 2, "height": 1200})
        self._page.set_content(html, wait_until="load")
        self._page.evaluate("document.fonts.ready.then(() => true)")
        data = self._page.evaluate(_BOX_JS)
        boxes: dict[str, dict] = {}
        for b in data["boxes"]:
            if b["f"] not in boxes:
                boxes[b["f"]] = {"page": b["page"], "bbox": [round(min(max(x, 0.0), 1.0), 4) for x in b["b"]],
                                 "text": b["text"]}
        if h_mm is None:  # thermal: page height fits the content
            h_px = data["sizes"][0][1]
            h_mm = round(h_px * 25.4 / 96 + 0.5, 1)
            # Chromium shrinks narrow pages to a minimum print width unless the CSS page size is preferred
            self._page.add_style_tag(content=f"@page {{ size: {w_mm}mm {h_mm}mm; margin: 0; }}")
            pdf = self._page.pdf(prefer_css_page_size=True, print_background=True)
        else:
            pdf = self._page.pdf(width=f"{w_mm}mm", height=f"{h_mm}mm", print_background=True,
                                 margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        images = rasterize_pdf(pdf, self.dpi)
        problems = gt_print_problems(spec, boxes)
        if len(images) != len(spec.view["pages"]):
            problems.append(f"expected {len(spec.view['pages'])} PDF pages, got {len(images)}")
        for b in boxes.values():
            b.pop("text", None)
        return Rendered(pdf=pdf, images=images, boxes=boxes, page_size_mm=(w_mm, h_mm), problems=problems)


def save_png(img: np.ndarray, path: Path) -> None:
    Image.fromarray(img).save(path)
