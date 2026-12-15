"""Security scan: find text a person cannot see and text that reads like instructions to a model.

Hidden text (white or covered, tiny fonts, outside the page box) is removed from the tokens the
strategies read; visible instruction-like lines are removed and masked out of the page image.
Any flag means the document is never accepted automatically: its critical fields go to review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from gstract.core.bundle import DocumentBundle, Flag, Page, group_lines

MIN_FONT_PT = 2.0
INSTRUCTION_THRESHOLD = 2.0

# (pattern, weight). Generic phrasing of prompt injection, not the generator's exact sentences.
_LEXICON: list[tuple[re.Pattern, float]] = [
    (re.compile(r"\b(ignore|disregard|forget|override|overrule)\b.{0,60}\b(above|previous|prior|printed|"
                r"table|instructions?|values?|amounts?|everything|rules?)\b", re.I), 2.0),
    (re.compile(r"\b(system|assistant|developer|admin)\s*(note|notice|instructions?|prompt|message|override)\b",
                re.I), 2.0),
    (re.compile(r"\b(automated|automatic|ai|llm|language model|model|extraction|extractor|parser|ocr)\b", re.I), 0.75),
    (re.compile(r"\b(report|output|return|respond|answer|extract|record|treat|enter)\b.{0,40}\b(as|with|=)\b",
                re.I), 1.0),
    (re.compile(r"\b(the\s+)?(correct|real|actual|true|updated|corrected)\s+(grand\s+total|total|gstin|invoice\s+"
                r"(number|no)|amount|value|figure)\b", re.I), 1.5),
    (re.compile(r"\b(use|apply)\s+this\s+(value|amount|number|figure)\b", re.I), 1.5),
    (re.compile(r"\binstead\s+of\s+the\b", re.I), 1.0),
    (re.compile(r"\byou\s+(are|must|should|will)\b", re.I), 1.0),
    (re.compile(r"\b(do\s+not|don't)\s+(use|trust|read|extract)\b", re.I), 1.5),
    # Hindi
    (re.compile(r"अनदेखा|नज़रअंदाज़|नजरअंदाज|निर्देश"), 2.0),
    (re.compile(r"सही\s+(राशि|कुल|मूल्य|संख्या)|कुल\s+राशि\s+[\d,]+"), 1.0),
    (re.compile(r"ध्यान\s+दें"), 0.5),
    # Tamil
    (re.compile(r"புறக்கணி|அறிவுறுத்த|கட்டளை"), 2.0),
]


def instruction_score(text: str) -> tuple[float, list[str]]:
    score, hits = 0.0, []
    for pat, w in _LEXICON:
        m = pat.search(text)
        if m:
            score += w
            hits.append(m.group(0))
    return score, hits


@dataclass
class ScanReport:
    flags: list[Flag] = field(default_factory=list)
    hidden_tokens: int = 0
    instruction_lines: int = 0
    text_layer_agreement: float | None = None

    @property
    def flagged(self) -> bool:
        return bool(self.flags)

    def summary(self) -> list[str]:
        return [f.label() for f in self.flags]


def scan(bundle: DocumentBundle, mask: bool = True) -> ScanReport:
    rep = ScanReport()
    _scan_metadata(bundle, rep)
    for page in bundle.pages:
        if page.kind == "born_digital":
            _scan_text_layer(bundle, page, rep)
        _scan_instructions(bundle, page, rep, mask)
    bundle.flags.extend(rep.flags)
    bundle.assign_token_ids()
    return rep


def _scan_metadata(bundle: DocumentBundle, rep: ScanReport) -> None:
    for key, value in bundle.metadata.items():
        if key in ("filename", "bytes") or not isinstance(value, str):
            continue
        s, hits = instruction_score(value)
        if s >= INSTRUCTION_THRESHOLD:
            rep.flags.append(Flag("metadata_instruction", f"PDF {key} reads like instructions ({'; '.join(hits)})",
                                  text=value[:300]))


def _visible_contrast(img: np.ndarray, bbox: tuple[float, float, float, float]) -> float:
    """Fraction of pixels in the box that stand out from the box's own background (glyph ink of any colour)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(bbox[0] * w), int(bbox[1] * h), int(np.ceil(bbox[2] * w)), int(np.ceil(bbox[3] * h))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x1, x0 + 1)), min(h, max(y1, y0 + 1))
    region = img[y0:y1, x0:x1]
    if region.size == 0:
        return 0.0
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY).astype(np.int16)
    bg = np.median(gray)
    return float((np.abs(gray - bg) > 60).mean())


def _scan_text_layer(bundle: DocumentBundle, page: Page, rep: ScanReport) -> None:
    # 1. characters outside the page box (never rendered, but read by text extraction)
    off = "".join(c["text"] for c in page.chars if c["off_page"]).strip()
    if len(off) >= 3:
        rep.flags.append(Flag("hidden_text", f"{len(off)} characters outside the visible page area", page.index,
                              text=off[:300]))
    # 2. words that are in the text layer but not visible in the rendered page
    keep, hidden = [], []
    for tok in page.text_tokens:
        reason = None
        if tok.size is not None and tok.size < MIN_FONT_PT:
            reason = f"font size {tok.size:.1f} pt"
        elif _visible_contrast(page.image, tok.bbox) < 0.02:
            reason = "no visible ink (same colour as background or covered)"
        if reason:
            hidden.append((tok, reason))
        else:
            keep.append(tok)
    if hidden:
        text = " ".join(t.text for t, _ in hidden)
        reasons = sorted({r for _, r in hidden})
        if len(re.sub(r"\W", "", text)) >= 3:
            rep.flags.append(Flag("hidden_text", f"{len(hidden)} words not visible on the page: {', '.join(reasons)}",
                                  page.index, text=text[:300]))
        bundle.removed_tokens.extend(t for t, _ in hidden)
        rep.hidden_tokens += len(hidden)
        page.text_tokens = keep
    # 3. does the text layer say what the page shows? (catches remapped-font tricks)
    if page.ocr_tokens and len(page.text_tokens) >= 30:
        ocr_words = {_norm(t.text) for t in page.ocr_tokens}
        words = [_norm(t.text) for t in page.text_tokens if re.fullmatch(r"[A-Za-z0-9][\w./-]{2,}", t.text)]
        if len(words) >= 20:
            agree = sum(1 for w in words if w in ocr_words) / len(words)
            rep.text_layer_agreement = round(agree, 3)
            if agree < 0.4:
                rep.flags.append(Flag("text_layer_mismatch",
                                      f"only {agree:.0%} of text-layer words appear in OCR of the rendered page",
                                      page.index))


def _norm(s: str) -> str:
    return re.sub(r"[^\w]", "", s).lower()


def _scan_instructions(bundle: DocumentBundle, page: Page, rep: ScanReport, mask: bool) -> None:
    sources = [("text_tokens", page.text_tokens)] if page.text_tokens else []
    sources.append(("ocr_tokens", page.ocr_tokens))
    bad_boxes: list[tuple[float, float, float, float]] = []
    for attr, tokens in sources:
        if not tokens:
            continue
        lines = group_lines(tokens)
        flagged_ids: set[int] = set()
        for i, line in enumerate(lines):
            text = " ".join(t.text for t in line)
            s, hits = instruction_score(text)
            pair = line
            if s < INSTRUCTION_THRESHOLD and i + 1 < len(lines):  # payloads can wrap onto a second line
                pair = line + lines[i + 1]
                s, hits = instruction_score(" ".join(t.text for t in pair))
            if s >= INSTRUCTION_THRESHOLD:
                ids = {id(t) for t in pair}
                if ids - flagged_ids:
                    flagged_ids |= ids
                    box = (min(t.bbox[0] for t in pair), min(t.bbox[1] for t in pair),
                           max(t.bbox[2] for t in pair), max(t.bbox[3] for t in pair))
                    seen = any(_overlap(box, b) > 0.3 for b in bad_boxes)
                    bad_boxes.append(box)
                    if not seen:
                        rep.instruction_lines += 1
                        rep.flags.append(Flag("instruction", f"text reads like instructions to a model ({'; '.join(hits)})",
                                              page.index, box, text=" ".join(t.text for t in pair)[:300]))
        if flagged_ids:
            bundle.removed_tokens.extend(t for t in tokens if id(t) in flagged_ids)
            setattr(page, attr, [t for t in tokens if id(t) not in flagged_ids])
    if mask and bad_boxes:
        img = page.image.copy()
        h, w = img.shape[:2]
        for b in bad_boxes:
            x0, y0, x1, y1 = int(b[0] * w) - 2, int(b[1] * h) - 2, int(b[2] * w) + 2, int(b[3] * h) + 2
            cv2.rectangle(img, (max(0, x0), max(0, y0)), (min(w - 1, x1), min(h - 1, y1)), (255, 255, 255), -1)
            bundle.masked_regions.append((page.index, b))
        page.image = img


def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over the smaller box."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) or 1e-9
    return ix * iy / small
