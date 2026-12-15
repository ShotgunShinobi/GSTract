"""Seeded degradations: skew, blur, JPEG, perspective warp, shadows, stamps, folds, handwriting overlays.

Each operation records its type, strength (0-1) and parameters. Geometric
operations compose into one homography so ground-truth boxes move with the page.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import cv2
import numpy as np

LEVELS = {"light": (0.10, 0.35), "medium": (0.35, 0.65), "heavy": (0.65, 0.95)}


def level_of(strength: float) -> str:
    return "light" if strength < 0.35 else ("medium" if strength < 0.65 else "heavy")


@dataclass
class Canvas:
    img: np.ndarray  # RGB uint8
    H: np.ndarray = field(default_factory=lambda: np.eye(3))  # original px -> current px
    orig_wh: tuple[int, int] = (0, 0)
    log: list[dict] = field(default_factory=list)

    @classmethod
    def from_image(cls, img: np.ndarray) -> Canvas:
        h, w = img.shape[:2]
        return cls(img=img.copy(), orig_wh=(w, h))

    def record(self, kind: str, strength: float, **params) -> None:
        clean = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in params.items()}
        self.log.append({"type": kind, "strength": round(strength, 3), "level": level_of(strength), "params": clean})

    def warp_box(self, bbox: list[float]) -> list[float]:
        """Map a box in original page fractions to fractions of the current image."""
        w0, h0 = self.orig_wh
        x0, y0, x1, y1 = bbox
        pts = np.array([[x0 * w0, y0 * h0], [x1 * w0, y0 * h0], [x1 * w0, y1 * h0], [x0 * w0, y1 * h0]],
                       dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)
        h, w = self.img.shape[:2]
        nx0, ny0 = out.min(axis=0)
        nx1, ny1 = out.max(axis=0)
        return [round(float(np.clip(nx0 / w, 0, 1)), 4), round(float(np.clip(ny0 / h, 0, 1)), 4),
                round(float(np.clip(nx1 / w, 0, 1)), 4), round(float(np.clip(ny1 / h, 0, 1)), 4)]


def _paper(rng: random.Random) -> tuple[int, int, int]:
    v = rng.randint(232, 252)
    return (v, v - rng.randint(0, 6), v - rng.randint(0, 14))


# ---- geometric ---------------------------------------------------------------

def skew(c: Canvas, rng: random.Random, s: float) -> None:
    angle = rng.choice([-1, 1]) * (0.4 + 4.0 * s) * rng.uniform(0.6, 1.0)
    h, w = c.img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    c.img = cv2.warpAffine(c.img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=_paper(rng))
    c.H = np.vstack([M, [0, 0, 1]]) @ c.H
    c.record("skew", s, angle=angle)


def perspective(c: Canvas, rng: random.Random, s: float) -> None:
    """Photograph of a page lying on a surface: page inside a larger canvas, corners displaced."""
    h, w = c.img.shape[:2]
    margin = 0.06 + 0.06 * rng.random()
    cw, ch = int(w * (1 + 2 * margin)), int(h * (1 + 2 * margin))
    j = (0.01 + 0.07 * s) * min(w, h)
    dst = np.float32([
        [margin * w + rng.uniform(-j, j), margin * h + rng.uniform(-j, j)],
        [margin * w + w + rng.uniform(-j, j), margin * h + rng.uniform(-j, j)],
        [margin * w + w + rng.uniform(-j, j), margin * h + h + rng.uniform(-j, j)],
        [margin * w + rng.uniform(-j, j), margin * h + h + rng.uniform(-j, j)],
    ])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    P = cv2.getPerspectiveTransform(src, dst)
    bg = _surface(rng, cw, ch)
    warped = cv2.warpPerspective(c.img, P, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), P, (cw, ch))
    m3 = (mask.astype(np.float32) / 255.0)[..., None]
    c.img = (warped * m3 + bg * (1 - m3)).astype(np.uint8)
    c.H = P.astype(np.float64) @ c.H
    c.record("perspective", s, corner_jitter_px=float(j))


def _surface(rng: random.Random, w: int, h: int) -> np.ndarray:
    base = np.array(rng.choice([(120, 92, 64), (86, 86, 90), (150, 120, 90), (60, 58, 70), (170, 160, 150)]),
                    np.float32)
    gx = np.linspace(rng.uniform(0.7, 1.0), rng.uniform(0.9, 1.2), w, dtype=np.float32)[None, :, None]
    gy = np.linspace(rng.uniform(0.8, 1.1), rng.uniform(0.7, 1.0), h, dtype=np.float32)[:, None, None]
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    noise = nrng.normal(0, 6, (h, w, 1)).astype(np.float32)
    return np.clip(base[None, None, :] * gx * gy + noise, 0, 255).astype(np.float32)


# ---- photometric ---------------------------------------------------------------

def blur(c: Canvas, rng: random.Random, s: float, motion: bool = False) -> None:
    if motion:
        k = int(3 + 10 * s) | 1
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
        kernel = cv2.warpAffine(kernel, M, (k, k))
        kernel /= max(kernel.sum(), 1e-6)
        c.img = cv2.filter2D(c.img, -1, kernel)
        c.record("motion_blur", s, kernel=k)
    else:
        sigma = 0.4 + 1.9 * s
        c.img = cv2.GaussianBlur(c.img, (0, 0), sigma)
        c.record("blur", s, sigma=sigma)


def jpeg(c: Canvas, rng: random.Random, s: float) -> None:
    q = int(85 - 65 * s)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(c.img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    c.img = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    c.record("jpeg", s, quality=q)


def shadow(c: Canvas, rng: random.Random, s: float) -> None:
    h, w = c.img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    pts = np.array([[rng.uniform(-0.2, 1.2) * w, rng.uniform(-0.2, 1.2) * h] for _ in range(4)], np.int32)
    side = rng.choice(["left", "top", "corner", "poly"])
    if side == "left":
        pts = np.array([[0, 0], [rng.uniform(0.2, 0.6) * w, 0], [rng.uniform(0.1, 0.5) * w, h], [0, h]], np.int32)
    elif side == "top":
        pts = np.array([[0, 0], [w, 0], [w, rng.uniform(0.1, 0.4) * h], [0, rng.uniform(0.2, 0.5) * h]], np.int32)
    elif side == "corner":
        pts = np.array([[w, h], [w, rng.uniform(0.4, 0.8) * h], [rng.uniform(0.3, 0.7) * w, h]], np.int32)
    cv2.fillPoly(mask, [pts], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), max(h, w) * 0.04)
    dark = 0.15 + 0.45 * s
    c.img = np.clip(c.img.astype(np.float32) * (1 - dark * mask[..., None]), 0, 255).astype(np.uint8)
    c.record("shadow", s, darkness=dark, shape=side)


def lighting(c: Canvas, rng: random.Random, s: float) -> None:
    h, w = c.img.shape[:2]
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / np.hypot(w, h)
    gain = 1.08 - (0.15 + 0.35 * s) * d
    tint = np.array([1.0, rng.uniform(0.96, 1.0), rng.uniform(0.86, 0.98)], np.float32)
    c.img = np.clip(c.img.astype(np.float32) * gain[..., None] * tint, 0, 255).astype(np.uint8)
    c.record("lighting", s)


def scan_noise(c: Canvas, rng: random.Random, s: float) -> None:
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    img = c.img.astype(np.float32)
    contrast = 1.0 - 0.25 * s
    img = (img - 128) * contrast + 128 + rng.uniform(-6, 10)
    img += nrng.normal(0, 3 + 9 * s, img.shape[:2])[..., None]
    specks = nrng.random(img.shape[:2]) < 0.0004 + 0.003 * s
    img[specks] = rng.choice([30, 60, 90])
    c.img = np.clip(img, 0, 255).astype(np.uint8)
    if s > 0.75 and rng.random() < 0.5:  # photocopy: grayscale + hard threshold
        g = cv2.cvtColor(c.img, cv2.COLOR_RGB2GRAY)
        g = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 12)
        c.img = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        c.record("scan_noise", s, contrast=contrast, photocopy=True)
    else:
        c.record("scan_noise", s, contrast=contrast, photocopy=False)


def low_res(c: Canvas, rng: random.Random, s: float) -> None:
    f = 1.0 - 0.55 * s
    h, w = c.img.shape[:2]
    small = cv2.resize(c.img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    c.img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    c.record("low_res", s, factor=f)


# ---- overlays -----------------------------------------------------------------

STAMP_TEXTS = ["PAID", "RECEIVED", "VERIFIED", "ENTERED", "GOODS RECEIVED", "APPROVED", "ACCOUNTS DEPT"]


def stamp(c: Canvas, rng: random.Random, s: float, near: list[float] | None = None) -> None:
    """Rubber stamp; `near` is a box (current image fractions) it should overlap, e.g. the totals."""
    h, w = c.img.shape[:2]
    r = int(min(w, h) * rng.uniform(0.07, 0.11))
    layer = np.zeros((h, w), np.uint8)
    if near is not None and rng.random() < 0.6:
        cx = int((near[0] + near[2]) / 2 * w + rng.uniform(-0.5, 0.5) * r)
        cy = int((near[1] + near[3]) / 2 * h + rng.uniform(-0.5, 0.5) * r)
    else:
        cx, cy = int(rng.uniform(0.2, 0.8) * w), int(rng.uniform(0.45, 0.9) * h)
    th = max(2, r // 18)
    if rng.random() < 0.6:
        cv2.circle(layer, (cx, cy), r, 255, th)
        cv2.circle(layer, (cx, cy), int(r * 0.82), 255, max(1, th // 2))
    else:
        cv2.rectangle(layer, (cx - int(r * 1.5), cy - int(r * 0.6)), (cx + int(r * 1.5), cy + int(r * 0.6)), 255, th)
    text = rng.choice(STAMP_TEXTS)
    scale = r / 70
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, th)
    if tw > 1.6 * r:
        scale *= 1.6 * r / tw
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, th)
    cv2.putText(layer, text, (cx - tw // 2, cy + tht // 2), cv2.FONT_HERSHEY_DUPLEX, scale, 255, th, cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((cx, cy), rng.uniform(-30, 30), 1.0)
    layer = cv2.warpAffine(layer, M, (w, h))
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    ink = layer.astype(np.float32) / 255.0 * (nrng.random((h, w)) > 0.25 * s + 0.08)  # patchy rubber ink
    ink = cv2.GaussianBlur(ink, (0, 0), 1.0) * rng.uniform(0.55, 0.9)
    color = np.array(rng.choice([(200, 30, 40), (40, 60, 170), (120, 40, 140)]), np.float32)
    img = c.img.astype(np.float32)
    c.img = np.clip(img * (1 - ink[..., None]) + color * ink[..., None] * (img / 255.0) ** 0.3, 0, 255).astype(np.uint8)
    c.record("stamp", s, text=text, center=[round(cx / w, 3), round(cy / h, 3)], radius=round(r / w, 3))


def fold(c: Canvas, rng: random.Random, s: float) -> None:
    h, w = c.img.shape[:2]
    img = c.img.astype(np.float32)
    horizontal = rng.random() < 0.7
    pos = rng.choice([1 / 3, 1 / 2, 2 / 3]) + rng.uniform(-0.03, 0.03)
    n = h if horizontal else w
    p = int(pos * n)
    idx = np.arange(n, dtype=np.float32)
    band = np.exp(-((idx - p) ** 2) / (2 * (2 + 3 * s) ** 2))
    side = np.where(idx < p, 1.0 - 0.05 * s, 1.0 + 0.03 * s)
    profile = side * (1 - (0.25 + 0.35 * s) * band)
    img *= profile[:, None, None] if horizontal else profile[None, :, None]
    c.img = np.clip(img, 0, 255).astype(np.uint8)
    c.record("fold", s, orientation="horizontal" if horizontal else "vertical", position=pos)


HAND_NOTES = ["Paid", "Recd.", "OK", "Checked", "Pd by cash", "chq no. 4471", "pass", "Entered", "Rcvd 12/3", "urgent"]


def handwriting(c: Canvas, rng: random.Random, s: float, circle: list[float] | None = None) -> None:
    """Pen marks: a note, a tick, an underline, and sometimes the total circled."""
    h, w = c.img.shape[:2]
    color = rng.choice([(20, 40, 160), (25, 25, 25), (150, 20, 30)])
    th = max(2, int(min(w, h) * 0.003))
    notes = []
    for _ in range(1 + int(2 * s)):
        text = rng.choice(HAND_NOTES)
        x, y = int(rng.uniform(0.05, 0.65) * w), int(rng.uniform(0.08, 0.95) * h)
        scale = min(w, h) / 900 * rng.uniform(1.0, 1.6)
        cv2.putText(c.img, text, (x, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, scale, color, th, cv2.LINE_AA)
        notes.append(text)
    if rng.random() < 0.6:  # tick mark
        x, y = int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.2, 0.9) * h)
        u = int(min(w, h) * 0.02)
        cv2.polylines(c.img, [np.array([[x, y], [x + u, y + u], [x + 3 * u, y - 2 * u]], np.int32)], False,
                      color, th, cv2.LINE_AA)
    if circle is not None and rng.random() < 0.7:
        x0, y0, x1, y1 = circle
        center = (int((x0 + x1) / 2 * w), int((y0 + y1) / 2 * h))
        axes = (int((x1 - x0) / 2 * w * 1.4) + 8, int((y1 - y0) / 2 * h * 2.0) + 8)
        cv2.ellipse(c.img, center, axes, rng.uniform(-8, 8), 0, 360, color, th, cv2.LINE_AA)
    c.record("handwriting", s, notes=notes, circled_total=circle is not None)


# ---- pipelines ---------------------------------------------------------------

def pick_strength(rng: random.Random, level: str | None = None) -> float:
    level = level or rng.choice(["light", "light", "medium", "medium", "heavy"])
    lo, hi = LEVELS[level]
    return rng.uniform(lo, hi)


def degrade_page(img: np.ndarray, kind: str, rng: random.Random, strength: float,
                 total_box: list[float] | None = None) -> Canvas:
    """kind: 'scan' or 'photo'. total_box (original page fractions) lets overlays target the grand total."""
    c = Canvas.from_image(img)
    if kind == "scan":
        skew(c, rng, strength * rng.uniform(0.3, 1.0))
        if rng.random() < 0.35:
            fold(c, rng, strength)
        if rng.random() < 0.3:
            stamp(c, rng, strength, near=c.warp_box(total_box) if total_box else None)
        if rng.random() < 0.3:
            handwriting(c, rng, strength, circle=c.warp_box(total_box) if total_box else None)
        scan_noise(c, rng, strength)
        if rng.random() < 0.5:
            blur(c, rng, strength * 0.7)
        if rng.random() < 0.3:
            low_res(c, rng, strength)
        jpeg(c, rng, strength * 0.6)
    elif kind == "photo":
        if rng.random() < 0.3:
            fold(c, rng, strength)
        if rng.random() < 0.3:
            stamp(c, rng, strength, near=total_box)
        if rng.random() < 0.3:
            handwriting(c, rng, strength, circle=total_box)
        perspective(c, rng, strength)
        lighting(c, rng, strength)
        if rng.random() < 0.6:
            shadow(c, rng, strength)
        blur(c, rng, strength * 0.8, motion=rng.random() < 0.25)
        jpeg(c, rng, strength)
    else:
        raise ValueError(kind)
    return c
