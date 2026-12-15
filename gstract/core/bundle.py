"""DocumentBundle: page images, text layer, OCR tokens with boxes, flags. The input to every strategy."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from gstract.gst.einvoice import QRVerification

InputKind = Literal["born_digital", "scan", "photo"]


@dataclass
class Token:
    text: str
    page: int  # 1-based
    bbox: tuple[float, float, float, float]  # fractions of the processed page image
    conf: float = 1.0
    source: str = "pdf"  # pdf | ocr
    id: int = -1
    size: float | None = None  # font size in points (pdf only)
    color: tuple | None = None  # fill colour (pdf only)


@dataclass
class Flag:
    kind: str  # hidden_text | instruction | metadata_instruction | qr_invalid | ...
    detail: str
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    text: str = ""

    def label(self) -> str:
        return f"{self.kind}: {self.detail}"


@dataclass
class Page:
    index: int  # 1-based
    image: np.ndarray  # processed RGB image the models see
    kind: InputKind
    text_tokens: list[Token] = field(default_factory=list)  # PDF text layer (born-digital pages)
    ocr_tokens: list[Token] = field(default_factory=list)
    to_original: np.ndarray = field(default_factory=lambda: np.eye(3))  # processed px -> original px
    original_size: tuple[int, int] = (0, 0)  # (w, h) of the original page image
    quality: dict = field(default_factory=dict)
    chars: list[dict] = field(default_factory=list)  # raw PDF chars for the scan
    width_pt: float | None = None
    height_pt: float | None = None

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h

    def tokens(self) -> list[Token]:
        """Best available tokens: the text layer where it exists, OCR otherwise."""
        return self.text_tokens if self.text_tokens else self.ocr_tokens

    def box_to_original(self, bbox: tuple[float, float, float, float] | list[float]) -> list[float]:
        """Map a box in processed-image fractions to fractions of the original page image."""
        import cv2

        w, h = self.size
        ow, oh = self.original_size or (w, h)
        x0, y0, x1, y1 = bbox
        pts = np.array([[x0 * w, y0 * h], [x1 * w, y0 * h], [x1 * w, y1 * h], [x0 * w, y1 * h]],
                       dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, self.to_original).reshape(-1, 2)
        nx0, ny0 = out.min(axis=0)
        nx1, ny1 = out.max(axis=0)
        return [round(float(np.clip(v, 0, 1)), 4) for v in (nx0 / ow, ny0 / oh, nx1 / ow, ny1 / oh)]


@dataclass
class DocumentBundle:
    document_id: str
    sha256: str
    input_kind: InputKind
    pages: list[Page]
    flags: list[Flag] = field(default_factory=list)
    qr: list[QRVerification] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    removed_tokens: list[Token] = field(default_factory=list)  # hidden or injected text taken out by the scan
    masked_regions: list[tuple[int, tuple[float, float, float, float]]] = field(default_factory=list)
    ocr_langs: str = "eng"

    def all_tokens(self) -> list[Token]:
        out: list[Token] = []
        for p in self.pages:
            out.extend(p.tokens())
        return out

    def assign_token_ids(self) -> None:
        i = 0
        for p in self.pages:
            for t in p.tokens():
                t.id = i
                i += 1

    def token_by_id(self) -> dict[int, Token]:
        return {t.id: t for t in self.all_tokens()}

    def layout_text(self, page: int | None = None, with_ids: bool = False) -> str:
        parts = []
        for p in self.pages:
            if page is not None and p.index != page:
                continue
            if len(self.pages) > 1:
                parts.append(f"--- page {p.index} ---")
            parts.append(layout_lines_text(p.tokens(), with_ids=with_ids))
        return "\n".join(parts)


def group_lines(tokens: list[Token], tol: float = 0.45) -> list[list[Token]]:
    """Group tokens into visual lines, sorted left to right.

    A token joins a line when its centre is within `tol` of the smaller of its own height and the
    line's median height, so one large heading cannot swallow the small lines printed beside it.
    """
    toks = sorted(tokens, key=lambda t: ((t.bbox[1] + t.bbox[3]) / 2, t.bbox[0]))
    lines: list[list[Token]] = []
    stats: list[tuple[float, float]] = []  # (median centre, median height) per line
    for t in toks:
        cy = (t.bbox[1] + t.bbox[3]) / 2
        h = max(t.bbox[3] - t.bbox[1], 1e-4)
        placed = False
        for j in range(len(lines) - 1, max(-1, len(lines) - 5), -1):
            lcy, lh = stats[j]
            if abs(cy - lcy) <= tol * min(h, lh):
                lines[j].append(t)
                cs = sorted((x.bbox[1] + x.bbox[3]) / 2 for x in lines[j])
                hs = sorted(x.bbox[3] - x.bbox[1] for x in lines[j])
                stats[j] = (cs[len(cs) // 2], hs[len(hs) // 2])
                placed = True
                break
        if not placed:
            lines.append([t])
            stats.append((cy, h))
    for line in lines:
        line.sort(key=lambda t: t.bbox[0])
    lines.sort(key=lambda ln: min(t.bbox[1] for t in ln))
    return lines


def layout_lines_text(tokens: list[Token], width_chars: int = 140, with_ids: bool = False) -> str:
    """Plain-text rendering that keeps columns roughly aligned, like `pdftotext -layout`."""
    out = []
    for line in group_lines(tokens):
        s = ""
        for t in line:
            col = int(t.bbox[0] * width_chars)
            text = f"{t.text}" if not with_ids else f"{t.text}[{t.id}]"
            if len(s) < col:
                s += " " * (col - len(s))
            elif s:
                s += " "
            s += text
        out.append(s.rstrip())
    return "\n".join(out)


_WS = re.compile(r"\s+")


def union_box(tokens: list[Token]) -> tuple[float, float, float, float] | None:
    if not tokens:
        return None
    return (min(t.bbox[0] for t in tokens), min(t.bbox[1] for t in tokens),
            max(t.bbox[2] for t in tokens), max(t.bbox[3] for t in tokens))


# ------------------------------------------------------------------ safe serialisation (no pickle)


def save_bundle(bundle: DocumentBundle, directory) -> None:
    """Write a bundle as images.npz + bundle.json, so a sandboxed parser can hand it back without pickle."""
    import json
    from pathlib import Path

    from gstract.gst.einvoice import QRVerification  # noqa: F401  (documented type of bundle.qr)

    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    arrays = {f"p{p.index}": p.image for p in bundle.pages}
    np.savez_compressed(d / "images.npz", **arrays)  # type: ignore[arg-type]  # numpy stub types **kwds oddly

    def tok(t: Token) -> list:
        return [t.text, t.page, list(t.bbox), t.conf, t.source, t.size, list(t.color) if t.color else None]

    meta = {k: v for k, v in bundle.metadata.items() if isinstance(v, (str, int, float, bool)) or v is None}
    doc = {
        "document_id": bundle.document_id, "sha256": bundle.sha256, "input_kind": bundle.input_kind,
        "metadata": meta, "ocr_langs": bundle.ocr_langs,
        "flags": [f.__dict__ | {"bbox": list(f.bbox) if f.bbox else None} for f in bundle.flags],
        "qr": [{"signature_valid": q.signature_valid, "data": q.data, "error": q.error} for q in bundle.qr],
        "pages": [{
            "index": p.index, "kind": p.kind, "text_tokens": [tok(t) for t in p.text_tokens],
            "ocr_tokens": [tok(t) for t in p.ocr_tokens], "to_original": p.to_original.tolist(),
            "original_size": list(p.original_size), "quality": p.quality, "chars": p.chars,
            "width_pt": p.width_pt, "height_pt": p.height_pt} for p in bundle.pages],
    }
    (d / "bundle.json").write_text(json.dumps(doc))


def load_bundle(directory) -> DocumentBundle:
    import json
    from pathlib import Path

    from gstract.gst.einvoice import QRVerification

    d = Path(directory)
    doc = json.loads((d / "bundle.json").read_text())
    with np.load(d / "images.npz", allow_pickle=False) as imgs:
        images = {k: imgs[k] for k in imgs.files}

    def tok(x: list) -> Token:
        return Token(x[0], x[1], tuple(x[2]), x[3], x[4], size=x[5], color=tuple(x[6]) if x[6] else None)

    pages = []
    for p in doc["pages"]:
        chars = [c | {"bbox": tuple(c["bbox"]), "color": tuple(c["color"]) if c.get("color") else None}
                 for c in p["chars"]]
        pages.append(Page(index=p["index"], image=images[f"p{p['index']}"], kind=p["kind"],
                          text_tokens=[tok(t) for t in p["text_tokens"]], ocr_tokens=[tok(t) for t in p["ocr_tokens"]],
                          to_original=np.array(p["to_original"], dtype=np.float64),
                          original_size=tuple(p["original_size"]), quality=p["quality"], chars=chars,
                          width_pt=p["width_pt"], height_pt=p["height_pt"]))
    b = DocumentBundle(document_id=doc["document_id"], sha256=doc["sha256"], input_kind=doc["input_kind"],
                       pages=pages, metadata=doc["metadata"], ocr_langs=doc["ocr_langs"],
                       flags=[Flag(**{**f, "bbox": tuple(f["bbox"]) if f["bbox"] else None}) for f in doc["flags"]],
                       qr=[QRVerification(**q) for q in doc["qr"]])
    b.assign_token_ids()
    return b
