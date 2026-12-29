"""Page layout for the rule-based extractor: lines, column segments, and label → value search.

Tokens (PDF words or OCR words) are grouped into lines. Each line is cut into *segments* wherever the
horizontal gap is large, so two side-by-side blocks ("Billed to" | "Shipped to", "Amount in words" | "CGST")
stay apart. A value is looked for after its label in the same segment, then in the next segment to the
right, then directly below the label (for label rows with a value row underneath).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from gstract.core.bundle import DocumentBundle, Token, group_lines, union_box
from gstract.normalize import ascii_digits

JOIN_GAP = 0.15  # gaps under this × text height are inside a word (per-character PDF text, handwriting fonts)
SEG_GAP = 1.6  # gaps over this × text height separate column segments


@dataclass
class Seg:
    tokens: list[Token]
    page: int
    line: Line | None = None
    text: str = ""
    spans: list[tuple[int, int]] = field(default_factory=list)  # char span of each token in text

    def __post_init__(self) -> None:
        parts, spans, pos = [], [], 0
        for t in self.tokens:
            txt = clean(t.text)
            parts.append(txt)
            spans.append((pos, pos + len(txt)))
            pos += len(txt) + 1
        self.text = " ".join(parts)
        self.spans = spans

    @property
    def x0(self) -> float:
        return min(t.bbox[0] for t in self.tokens)

    @property
    def x1(self) -> float:
        return max(t.bbox[2] for t in self.tokens)

    @property
    def y0(self) -> float:
        return min(t.bbox[1] for t in self.tokens)

    @property
    def y1(self) -> float:
        return max(t.bbox[3] for t in self.tokens)

    def tokens_in(self, start: int, end: int) -> list[Token]:
        """Tokens whose text overlaps the character range [start, end) of self.text."""
        return [t for t, (a, b) in zip(self.tokens, self.spans, strict=True) if a < end and b > start]

    def box(self, toks: list[Token] | None = None):
        return union_box(toks or self.tokens)


@dataclass
class Line(Seg):
    segs: list[Seg] = field(default_factory=list)
    index: int = 0
    height: float = 0.01


def clean(text: str) -> str:
    """Token text for matching: ASCII digits, typographic quotes and dashes unified."""
    t = re.sub(r"[\x00-\x1f]", "", ascii_digits(text))
    return t.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")


def _height(toks: list[Token]) -> float:
    hs = sorted(t.bbox[3] - t.bbox[1] for t in toks)
    return hs[len(hs) // 2] if hs else 0.01


def rejoin(tokens: list[Token]) -> list[Token]:
    """Join tokens that touch (gap < JOIN_GAP × height) into words; per-character PDF text needs this."""
    if len(tokens) < 2:
        return tokens
    h = _height(tokens)
    out = [tokens[0]]
    for t in tokens[1:]:
        prev = out[-1]
        gap = t.bbox[0] - prev.bbox[2]
        if gap < JOIN_GAP * h and (len(prev.text) <= 3 or len(t.text) <= 3) and abs(t.bbox[1] - prev.bbox[1]) < 0.6 * h:
            out[-1] = Token(prev.text + t.text, prev.page,
                            (prev.bbox[0], min(prev.bbox[1], t.bbox[1]), t.bbox[2], max(prev.bbox[3], t.bbox[3])),
                            min(prev.conf, t.conf), prev.source, prev.id, prev.size, prev.color)
        else:
            out.append(t)
    return out


INDIC = re.compile(r"[\u0900-\u0DFF]")


def _indic_from_ocr(page) -> list[Token]:
    """PDF text layers store Devanagari/Tamil glyphs in visual order and drop unmapped ligatures
    ("यपूीएस" for "यूपीएस"). For words in those scripts, use the overlapping OCR word instead."""
    toks = page.tokens()
    if not toks or toks[0].source == "ocr" or not page.ocr_tokens:
        return toks
    indic_ocr = [t for t in page.ocr_tokens if INDIC.search(t.text) and t.conf >= 0.5]
    if not indic_ocr:
        return toks
    out: list[Token] = []
    used: dict[int, int] = {}  # id of the OCR word -> index in out of the token that took it
    for t in toks:
        if INDIC.search(t.text) or "\x00" in t.text:
            best, best_ov = None, 0.0
            for o in indic_ocr:
                ix = min(t.bbox[2], o.bbox[2]) - max(t.bbox[0], o.bbox[0])
                iy = min(t.bbox[3], o.bbox[3]) - max(t.bbox[1], o.bbox[1])
                if ix <= 0 or iy <= 0:
                    continue
                ov = ix * iy / max(1e-9, min((t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]),
                                             (o.bbox[2] - o.bbox[0]) * (o.bbox[3] - o.bbox[1])))
                if ov > best_ov:
                    best, best_ov = o, ov
            if best is not None and best_ov > 0.5:
                if id(best) in used:  # another piece of the same word: widen that token instead
                    j = used[id(best)]
                    o = out[j]
                    out[j] = Token(o.text, o.page, (min(o.bbox[0], t.bbox[0]), min(o.bbox[1], t.bbox[1]),
                                                    max(o.bbox[2], t.bbox[2]), max(o.bbox[3], t.bbox[3])),
                                   o.conf, o.source, o.id, o.size, o.color)
                    continue
                used[id(best)] = len(out)
                t = Token(best.text, t.page, t.bbox, min(t.conf, best.conf + 0.1), t.source, t.id, t.size, t.color)
            else:  # glyph-order text with no OCR reading to replace it: keep it, but as an unreliable reading
                t = Token(t.text, t.page, t.bbox, 0.5, t.source, t.id, t.size, t.color)
        out.append(t)
    return out


def join_amounts(tokens: list[Token]) -> list[Token]:
    """OCR often reads '404.60' as '404 60' or '404 .60': rejoin an integer and a following two-digit token."""
    if len(tokens) < 2 or tokens[0].source != "ocr":
        return tokens
    h = _height(tokens)
    out = [tokens[0]]
    for t in tokens[1:]:
        prev = out[-1]
        a, b = clean(prev.text).rstrip("."), clean(t.text).rstrip("._|")
        if re.fullmatch(r"\d{1,3}(?:,\d{2,3})*|\d+", a) and re.fullmatch(r"\.?\d{2}", b) and \
                t.bbox[0] - prev.bbox[2] < 0.7 * h and len(a) >= 1:
            out[-1] = Token(f"{a}.{b.lstrip('.')}", prev.page, (prev.bbox[0], min(prev.bbox[1], t.bbox[1]), t.bbox[2],
                            max(prev.bbox[3], t.bbox[3])), min(prev.conf, t.conf), prev.source, prev.id)
        else:
            out.append(t)
    return out


def build_lines(bundle: DocumentBundle) -> list[Line]:
    lines: list[Line] = []
    for p in bundle.pages:
        lines += lines_from_tokens(_indic_from_ocr(p), p.index, start=len(lines))
    return lines


def lines_from_tokens(tokens: list[Token], page: int = 1, start: int = 0) -> list[Line]:
    """Group one page's tokens into lines and cut each line into column segments."""
    out: list[Line] = []
    # OCR fragments read with almost no confidence ("ட", "-.", "ee") only split lines and add noise
    tokens = [t for t in tokens if not (t.source == "ocr" and t.conf < 0.35 and len(re.sub(r"\W", "", t.text)) <= 2
                                        and not re.search(r"\d", t.text) and t.text.lower() not in ("x", "×"))]
    for raw in group_lines(tokens):
        toks = join_amounts(rejoin(sorted(raw, key=lambda t: t.bbox[0])))
        toks = [t for t in toks if clean(t.text).strip()]
        if not toks:
            continue
        h = _height(toks)
        ln = Line(toks, page, height=h, index=start + len(out))
        ln.line = ln
        cur = [toks[0]]
        for t in toks[1:]:
            if t.bbox[0] - cur[-1].bbox[2] > SEG_GAP * h:
                ln.segs.append(Seg(cur, page, ln))
                cur = [t]
            else:
                cur.append(t)
        ln.segs.append(Seg(cur, page, ln))
        out.append(ln)
    return out


@dataclass
class Hit:
    text: str
    tokens: list[Token]
    seg: Seg
    label: list[Token]
    where: str  # same | right | below

    @property
    def line(self) -> Line:
        assert self.seg.line is not None
        return self.seg.line


def _after(seg: Seg, end: int) -> tuple[str, list[Token]]:
    rest = seg.text[end:]
    return rest, seg.tokens_in(end + (len(rest) - len(rest.lstrip())), len(seg.text))


SEP = re.compile(r"^(?:[\s:#=|]|[.\-–](?!\d))*")  # a minus sign before a digit is part of the value


def find(lines: list[Line], label: str | re.Pattern, value: str | re.Pattern | None = None, *,
         right: bool = True, below: bool = True, below_lines: int = 2, start: int = 0,
         stop: int | None = None, reverse: bool = False,
         accept: Callable[[Seg, re.Match], bool] | None = None) -> Hit | None:
    """First (or last, with reverse) labelled value. `value` is a regex the value must match (search).
    `accept(seg, label_match)` can reject a label occurrence by its context."""
    lab = re.compile(label, re.I) if isinstance(label, str) else label
    val = re.compile(value, re.I) if isinstance(value, str) else value
    rng = range(start, min(len(lines), stop if stop is not None else len(lines)))
    for li in (reversed(rng) if reverse else rng):
        ln = lines[li]
        for si, seg in enumerate(ln.segs):
            m = lab.search(seg.text)
            if not m or (accept is not None and not accept(seg, m)):
                continue
            label_toks = seg.tokens_in(m.start(), m.end())
            hit = _value_after(ln, si, seg, m.end(), val, label_toks, right)
            if hit is None and below:
                hit = _value_below(lines, li, label_toks, val, below_lines, seg)
            if hit is not None:
                return hit
    return None


def _match(text: str, val: re.Pattern | None) -> tuple[int, int] | None:
    text_s = SEP.sub("", text)
    off = len(text) - len(text_s)
    if not text_s.strip():
        return None
    if val is None:
        return off, len(text)
    m = val.search(text_s)
    if not m:
        return None
    g = 1 if m.groups() and m.group(1) is not None else 0
    return off + m.start(g), off + m.end(g)


def _value_after(ln: Line, si: int, seg: Seg, end: int, val, label_toks, right: bool) -> Hit | None:
    rest = seg.text[end:]
    span = _match(rest, val)
    # the value must start right after the label (only separators between), unless a pattern finds it later
    if span is not None and (val is not None or span[0] <= 3):
        a, b = end + span[0], end + span[1]
        return Hit(seg.text[a:b].strip(), seg.tokens_in(a, b), seg, label_toks, "same")
    # nothing usable after the label in its own segment (more label words, a currency sign): look right
    if right and not re.search(r"\d", rest) and si + 1 < len(ln.segs):
        nxt = ln.segs[si + 1]
        span = _match(nxt.text, val)
        if span is not None:
            return Hit(nxt.text[span[0]:span[1]].strip(), nxt.tokens_in(*span), nxt, label_toks, "right")
    return None


def _value_below(lines: list[Line], li: int, label_toks: list[Token], val, n: int, seg: Seg) -> Hit | None:
    if not label_toks:
        return None
    lx0 = min(t.bbox[0] for t in label_toks)
    lx1 = max(t.bbox[2] for t in label_toks)
    ln = lines[li]
    for nl in lines[li + 1: li + 1 + n]:
        if nl.page != ln.page or nl.y0 - ln.y1 > 3.5 * ln.height:
            break
        # tokens under the label (centre within the label's span, widened a little)
        pad = 0.6 * (lx1 - lx0) + ln.height
        toks = [t for t in nl.tokens if lx0 - pad <= (t.bbox[0] + t.bbox[2]) / 2 <= lx1 + pad]
        if not toks:
            continue
        sub = Seg(toks, nl.page, nl)
        span = _match(sub.text, val)
        if span is not None:
            return Hit(sub.text[span[0]:span[1]].strip(), sub.tokens_in(*span), sub, label_toks, "below")
    return None


def page_text(lines: list[Line]) -> str:
    return "\n".join(ln.text for ln in lines)
