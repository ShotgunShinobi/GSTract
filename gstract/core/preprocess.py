"""Ingestion: detect input kind, enforce limits, rasterise, read the text layer, OCR, rectify, score quality, read QR.

Every page keeps a homography back to the original page image so evidence boxes found on the
cleaned-up image are reported in the coordinates of the document the user uploaded.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from gstract.core import ocr
from gstract.core.bundle import DocumentBundle, InputKind, Page, Token
from gstract.gst.einvoice import verify_qr
from gstract.settings import settings

PDF_MAGIC = b"%PDF"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
MAX_PIXELS = 60_000_000  # decompression-bomb guard per image
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
logging.getLogger("pdfminer").setLevel(logging.ERROR)


class IngestError(ValueError):
    """The upload is not something we will process (too large, too many pages, not a PDF or image)."""


@dataclass
class IngestOptions:
    dpi: int = 200
    max_pages: int = 10
    max_bytes: int = 20 * 1024 * 1024
    ocr: str = "auto"  # auto (scans/photos, plus born-digital for the security scan) | always | never
    ocr_langs: str = "eng+hin+tam"
    rectify: bool = True
    deskew: bool = True
    read_qr: bool = True

    @classmethod
    def from_settings(cls) -> IngestOptions:
        s = settings()
        return cls(dpi=s.dpi, max_pages=s.max_pages, max_bytes=s.max_upload_mb * 1024 * 1024)


def sniff(data: bytes, filename: str = "") -> str:
    """'pdf' or 'image' by magic bytes; the filename is only a hint."""
    if data[:4] == PDF_MAGIC or data[:1024].find(PDF_MAGIC) != -1:
        return "pdf"
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        return "image"
    except Exception:
        pass
    raise IngestError(f"unsupported file type: {Path(filename).suffix or 'unknown'} (PDF or image expected)")


def load(path: str | Path, opts: IngestOptions | None = None, document_id: str | None = None) -> DocumentBundle:
    p = Path(path)
    return load_bytes(p.read_bytes(), p.name, opts, document_id or p.stem)


def load_bytes(data: bytes, filename: str = "", opts: IngestOptions | None = None,
               document_id: str | None = None) -> DocumentBundle:
    opts = opts or IngestOptions.from_settings()
    if len(data) > opts.max_bytes:
        raise IngestError(f"file is {len(data) / 1e6:.1f} MB; the limit is {opts.max_bytes / 1e6:.0f} MB")
    sha = hashlib.sha256(data).hexdigest()
    kind = sniff(data, filename)
    metadata: dict = {"filename": filename, "bytes": len(data)}
    if kind == "pdf":
        pages, pdf_kind, meta = _load_pdf(data, opts)
        metadata.update(meta)
    else:
        pages, pdf_kind = _load_image(data, opts), None
    bundle = DocumentBundle(document_id=document_id or sha[:16], sha256=sha, input_kind="born_digital",
                            pages=pages, metadata=metadata, ocr_langs=opts.ocr_langs)
    bundle.input_kind = pdf_kind or _image_kind(pages)
    for page in pages:
        if page.kind != "born_digital":
            page.kind = bundle.input_kind if bundle.input_kind != "born_digital" else "scan"
        _prepare_page(page, opts)
    if opts.read_qr:
        bundle.qr = [verify_qr(t) for t in _read_qr(pages)]
    bundle.assign_token_ids()
    return bundle


# ---------------------------------------------------------------- PDF


def _load_pdf(data: bytes, opts: IngestOptions) -> tuple[list[Page], InputKind, dict]:
    import pdfplumber
    import pypdfium2 as pdfium

    try:
        doc = pdfium.PdfDocument(data)
    except Exception as e:
        raise IngestError(f"cannot open PDF: {e}") from e
    n = len(doc)
    if n == 0:
        raise IngestError("PDF has no pages")
    if n > opts.max_pages:
        raise IngestError(f"PDF has {n} pages; the limit is {opts.max_pages}")
    meta = {k: v for k, v in (doc.get_metadata_dict() or {}).items() if v}
    pages: list[Page] = []
    with pdfplumber.open(io.BytesIO(data)) as pl:
        for i in range(n):
            pp = doc[i]
            w_pt, h_pt = pp.get_size()
            scale = opts.dpi / 72
            if w_pt * h_pt * scale * scale > MAX_PIXELS:
                scale = math.sqrt(MAX_PIXELS / (w_pt * h_pt))
            img = np.asarray(pp.render(scale=scale).to_pil().convert("RGB"))
            plp = pl.pages[i]
            chars = [_char_dict(c, plp) for c in plp.chars]
            twice = overprinted(plp.chars)
            text_page = plp.filter(partial(_not_in, twice)) if twice else plp
            words = text_page.extract_words(keep_blank_chars=False, use_text_flow=False, extra_attrs=["size"])
            tokens = []
            for w in words:
                bbox = _clip_box((w["x0"] / plp.width, w["top"] / plp.height, w["x1"] / plp.width,
                                  w["bottom"] / plp.height))
                if bbox is None:  # entirely off the page: the scan reports it, the model never sees it
                    continue
                tokens.append(Token(w["text"], i + 1, bbox, 1.0, "pdf", size=w.get("size")))
            has_images = bool(plp.images)
            # a page counts as born-digital when it has real text and is not just one full-page image
            real_text = sum(1 for c in chars if c["visible"]) >= 30
            full_image = has_images and any(
                (im["x1"] - im["x0"]) * (im["bottom"] - im["top"]) > 0.8 * plp.width * plp.height for im in plp.images)
            kind: InputKind = "born_digital" if real_text and not (full_image and len(chars) < 30) else "scan"
            h, w = img.shape[:2]
            page = Page(index=i + 1, image=img, kind=kind, text_tokens=tokens if kind == "born_digital" else [],
                        original_size=(w, h), chars=chars, width_pt=w_pt, height_pt=h_pt)
            page.quality["images"] = len(plp.images)
            pages.append(page)
    image_pages = [p for p in pages if p.kind != "born_digital"]
    doc_kind: InputKind = _image_kind(image_pages) if image_pages and len(image_pages) * 2 > len(pages) \
        else "born_digital"
    return pages, doc_kind, meta


def _not_in(ids: set[int], obj: dict) -> bool:
    return id(obj) not in ids


def overprinted(chars: list[dict], tol_pt: float = 0.5) -> set[int]:
    """ids of characters that repeat one already printed on the same spot (text shadows, fake bold)."""
    seen: dict[tuple, list[tuple[float, float]]] = {}
    out = set()
    for c in chars:
        spots = seen.setdefault((c["text"], c.get("fontname"), round(float(c.get("size") or 0), 1)), [])
        if any(abs(c["x0"] - x) <= tol_pt and abs(c["top"] - y) <= tol_pt for x, y in spots):
            out.add(id(c))
        else:
            spots.append((c["x0"], c["top"]))
    return out


def _char_dict(c: dict, page) -> dict:
    color = c.get("non_stroking_color")
    x0, top, x1, bottom = c["x0"], c["top"], c["x1"], c["bottom"]
    w, h = page.width, page.height
    off_page = x1 <= 0 or x0 >= w or bottom <= 0 or top >= h
    return {
        "text": c["text"], "size": float(c.get("size") or 0), "color": _rgb(color),
        "bbox": (x0 / w, top / h, x1 / w, bottom / h), "off_page": off_page,
        "visible": not off_page and float(c.get("size") or 0) >= 2,
    }


def _rgb(color) -> tuple[float, float, float] | None:
    if color is None:
        return None
    if isinstance(color, (int, float)):
        color = (color,)
    color = tuple(float(x) for x in color if isinstance(x, (int, float)))
    if len(color) == 1:
        return (color[0],) * 3
    if len(color) == 3:
        return color  # type: ignore[return-value]
    if len(color) == 4:  # CMYK
        c, m, y, k = color
        return ((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))
    return None


def _clip_box(b: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    x0, y0, x1, y1 = b
    if x1 <= 0 or y1 <= 0 or x0 >= 1 or y0 >= 1:
        return None
    return (max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1))


# ---------------------------------------------------------------- images


def _load_image(data: bytes, opts: IngestOptions) -> list[Page]:
    try:
        im = Image.open(io.BytesIO(data))
        frames = []
        for i in range(getattr(im, "n_frames", 1)):
            if i >= opts.max_pages:
                raise IngestError(f"image has more than {opts.max_pages} frames")
            im.seek(i)
            from PIL import ImageOps

            frames.append(np.asarray(ImageOps.exif_transpose(im.convert("RGB"))))
    except IngestError:
        raise
    except Exception as e:
        raise IngestError(f"cannot read image: {e}") from e
    pages = []
    for i, img in enumerate(frames):
        h, w = img.shape[:2]
        pages.append(Page(index=i + 1, image=img, kind="scan", original_size=(w, h)))
    return pages


def _image_kind(pages: list[Page]) -> InputKind:
    """A photo shows a document on a background; a scan fills the frame."""
    if not pages:
        return "scan"
    quad = find_document_quad(pages[0].image)
    return "photo" if quad is not None else "scan"


def find_document_quad(img: np.ndarray) -> np.ndarray | None:
    """Return the 4 corners of a paper sheet clearly smaller than the frame, or None.

    A candidate must contain nearly all of the image's ink, so a shadow edge that cuts the sheet
    (and would crop printed text away) is never taken for the sheet's border.
    """
    h, w = img.shape[:2]
    scale = 800 / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 18)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    total_ink = max(int(ink.sum() // 255), 1)
    masks = []
    sat = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[..., 1]
    # paper is bright and unsaturated compared with most surfaces, even in shadow
    paper = ((sat < 60) & (blurred > 0.6 * np.percentile(blurred, 90))).astype(np.uint8) * 255
    masks.append(cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)))
    masks.append(cv2.dilate(cv2.Canny(blurred, 30, 100), np.ones((5, 5), np.uint8)))
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    best = None
    for bw in masks:
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            area = cv2.contourArea(c) / (small.shape[0] * small.shape[1])
            if not 0.15 < area < 0.95:
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            approx = None
            for eps in (0.02, 0.03, 0.05):
                a = cv2.approxPolyDP(hull, eps * peri, True)
                if len(a) == 4:
                    approx = a
                    break
            if approx is None:
                continue
            poly = np.zeros_like(ink)
            cv2.fillConvexPoly(poly, approx.reshape(4, 2), 255)
            k = max(3, int(0.03 * min(small.shape[:2])))  # the sheet's own edge shows up as ink: allow a band
            poly = cv2.dilate(poly, np.ones((k, k), np.uint8))
            outside = int(cv2.bitwise_and(ink, cv2.bitwise_not(poly)).sum() // 255)
            if outside / total_ink > 0.06:
                continue
            if best is None or area > best[0]:
                best = (area, approx.reshape(4, 2).astype(np.float64) / scale)
        if best is not None:
            break
    return _order_quad(best[1]) if best is not None else None


def _order_quad(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float64)


def rectify(img: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Warp the sheet to a flat rectangle. Returns (image, homography processed->original)."""
    tl, tr, br, bl = quad
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst.astype(np.float32))
    out = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, np.linalg.inv(m)


def estimate_skew(img: np.ndarray) -> float:
    """Text-line angle in degrees (positive = counter-clockwise), from the min-area rectangles of text blobs."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    scale = 1200 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    # join characters into words/lines horizontally, then fit lines to the blobs
    joined = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles, weights = [], []
    for c in contours:
        (cx, cy), (w, h), a = cv2.minAreaRect(c)
        if w < h:
            w, h = h, w
            a = a - 90
        if w < 60 or h < 4 or w / max(h, 1) < 4:
            continue
        a = ((a + 45) % 90) - 45
        angles.append(a)
        weights.append(w)
    if len(angles) < 5:
        return 0.0
    ang = float(np.average(angles, weights=weights))
    med = float(np.median(angles))
    return -(med if abs(med - ang) > 1 else ang)


def rotate(img: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate about the centre keeping the full image. Returns (image, homography processed->original)."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    h3 = np.vstack([m, [0, 0, 1]])
    return out, np.linalg.inv(h3)


def quality(img: np.ndarray) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = 1600 / max(h, w)
    g = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    contrast = float(np.percentile(g, 95) - np.percentile(g, 5))
    return {"sharpness": round(sharp, 1), "contrast": round(contrast, 1), "width": w, "height": h}


def quality_score(q: dict) -> float:
    """0..1: rough readability from sharpness, contrast and OCR confidence (when present)."""
    s = min(1.0, q.get("sharpness", 0) / 400)
    c = min(1.0, q.get("contrast", 0) / 180)
    o = q.get("ocr_conf")
    parts = [s, c] + ([o / 100] if o is not None else [])
    return round(float(np.mean(parts)), 3)


def _prepare_page(page: Page, opts: IngestOptions) -> None:
    if page.kind == "photo" and opts.rectify:
        quad = find_document_quad(page.image)
        if quad is not None:
            page.image, page.to_original = rectify(page.image, quad)
            page.quality["rectified"] = True
    if page.kind in ("scan", "photo") and opts.deskew:
        angle = estimate_skew(page.image)
        if 0.3 <= abs(angle) <= 15:
            page.image, h = rotate(page.image, -angle)
            page.to_original = page.to_original @ h
            page.quality["deskew_deg"] = round(angle, 2)
    page.quality.update(quality(page.image))
    if opts.ocr != "never":
        page.ocr_tokens = ocr_tokens(page.image, page.index, opts.ocr_langs, prepare=page.kind != "born_digital")
        if page.ocr_tokens:
            page.quality["ocr_conf"] = round(float(np.mean([t.conf for t in page.ocr_tokens])) * 100, 1)
    page.quality["score"] = quality_score(page.quality)


def ocr_ready(img: np.ndarray, normalize_light: bool = True) -> np.ndarray:
    """Grayscale, flatten uneven lighting and shadows, upscale small text. Box fractions are unaffected."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if normalize_light:
        k = max(15, (min(gray.shape) // 25) | 1)
        bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
        gray = np.clip(gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1) * 245, 0, 255).astype(np.uint8)
    m = max(4, int(0.012 * min(gray.shape)))  # rectified edges leave dark borders that derail layout analysis
    gray[:m, :] = 255
    gray[-m:, :] = 255
    gray[:, :m] = 255
    gray[:, -m:] = 255
    w = gray.shape[1]
    if w < 1800:
        f = min(2.5, 1800 / w)
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return gray


def remove_rules(gray: np.ndarray) -> np.ndarray:
    """Erase table ruling lines (long thin horizontal/vertical strokes) that Tesseract reads as | [ ] and that
    make it drop whole table rows. Filled header bands are inverted to dark-on-light first."""
    g = gray.copy()
    h, w = g.shape
    # dark filled bands (table headers with white text): invert so their text survives line removal
    dark = (g < 110).astype(np.uint8)
    rows = dark.mean(axis=1)
    band = rows > 0.5
    if band.any():
        k = max(3, h // 400)
        band = np.convolve(band.astype(float), np.ones(k) / k, mode="same") > 0.5
        g[band] = 255 - g[band]
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    lines = np.zeros_like(ink)
    for kern in ((max(40, w // 25), 1), (1, max(40, h // 40))):
        opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kern))
        lines = cv2.bitwise_or(lines, opened)
    lines = cv2.dilate(lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    g[lines > 0] = 255
    return g


def ocr_tokens(img: np.ndarray, page: int, langs: str = "eng+hin+tam", prepare: bool = True) -> list[Token]:
    """OCR one page.

    Born-digital renders (prepare=False) get one automatic-layout pass; they are OCR'd only for the security
    scan. Scans and photos get lighting normalisation and ruling-line removal, then two passes merged by
    confidence: a whole-block pass in every configured language (keeps Hindi/Tamil text and reading order)
    and an English sparse-text pass (reads table cells and boxed values the block pass garbles).
    """
    if prepare:
        img = remove_rules(ocr_ready(img))
        passes = [(langs, "6"), ("eng", "11")]
    else:
        passes = [(langs, "3")]
    key = hashlib.sha256(np.ascontiguousarray(img).tobytes() + f"{img.shape}|{passes}|{ocr.engine()}|v3".encode()).hexdigest()
    cache = settings().cache_dir / "ocr" / key[:2] / f"{key}.json"
    if cache.exists():
        try:
            return [Token(t[0], page, tuple(t[1]), t[2], "ocr") for t in json.loads(cache.read_text(encoding="utf-8"))]
        except (OSError, ValueError, IndexError):
            pass
    results = [_tesseract(img, page, lg, psm) for lg, psm in passes]
    out = results[0] or []
    for r in results[1:]:
        out = merge_ocr(out, r or [])
    if any(r is None for r in results):  # a timeout may not repeat; caching it would lose the page for good
        return out
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps([[t.text, list(t.bbox), t.conf] for t in out]), encoding="utf-8", newline="\n")
        tmp.replace(cache)
    except OSError:
        pass
    return out


def merge_ocr(a: list[Token], b: list[Token], overlap: float = 0.4) -> list[Token]:
    """Merge two OCR passes of the same image. Overlapping tokens form clusters; in each cluster the pass with
    the higher mean confidence wins. Tokens only one pass saw are kept."""
    toks = [(0, t) for t in a] + [(1, t) for t in b]
    parent = list(range(len(toks)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def area(bx) -> float:
        return max(0.0, bx[2] - bx[0]) * max(0.0, bx[3] - bx[1])

    order = sorted(range(len(toks)), key=lambda i: toks[i][1].bbox[0])
    for n, i in enumerate(order):  # sweep by x so only nearby pairs are compared
        bi = toks[i][1].bbox
        for j in order[n + 1:]:
            bj = toks[j][1].bbox
            if bj[0] > bi[2]:
                break
            if toks[i][0] == toks[j][0]:
                continue
            ix = min(bi[2], bj[2]) - max(bi[0], bj[0])
            iy = min(bi[3], bj[3]) - max(bi[1], bj[1])
            if ix > 0 and iy > 0 and ix * iy > overlap * max(1e-9, min(area(bi), area(bj))):
                parent[find(i)] = find(j)
    clusters: dict[int, list[int]] = {}
    for i in range(len(toks)):
        clusters.setdefault(find(i), []).append(i)
    out: list[Token] = []
    for members in clusters.values():
        by_pass: dict[int, list[Token]] = {}
        for i in members:
            by_pass.setdefault(toks[i][0], []).append(toks[i][1])
        if len(by_pass) == 1:
            out.extend(next(iter(by_pass.values())))
            continue
        score = {k: sum(t.conf for t in v) / len(v) for k, v in by_pass.items()}
        out.extend(by_pass[max(score, key=lambda k: (score[k], -k))])
    out.sort(key=lambda t: (t.bbox[1], t.bbox[0]))
    return out


OCR_PASS_TIMEOUT_S = 60  # Tesseract can spin for many minutes on a pathological page; one pass may not


def _tesseract(img: np.ndarray, page: int, langs: str, psm: str) -> list[Token] | None:
    """One OCR pass; None when it failed, so the other pass still counts and the result is not cached."""
    h, w = img.shape[:2]
    try:
        words = ocr.read(img, langs, psm, OCR_PASS_TIMEOUT_S)
    except ocr.OcrError as e:
        logging.getLogger(__name__).warning("OCR pass psm %s failed on page %s: %s", psm, page, e)
        return None
    return [Token(text.strip(), page, (x / w, y / h, (x + bw) / w, (y + bh) / h), conf / 100, "ocr")
            for text, conf, x, y, bw, bh in words if text.strip() and conf >= 0]


def _read_qr(pages: list[Page]) -> list[str]:
    import zxingcpp

    found: list[str] = []
    for p in pages:
        for img in (p.image,):
            try:
                results = zxingcpp.read_barcodes(Image.fromarray(img))
            except Exception:
                results = []
            for r in results:
                if r.format == zxingcpp.BarcodeFormat.QRCode and r.text and r.text not in found:
                    found.append(r.text)
    return found
