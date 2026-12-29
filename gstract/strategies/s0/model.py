"""A small local layout model: which field is each word?

A LightGBM classifier over word-level features. It is trained on the synthetic generator's ground truth
(every field has a box, so each word is labelled by the box it falls in) and runs on CPU in milliseconds.
No pretrained weights, no network. The model is saved as LightGBM's text format (gzip), loaded without
pickle.

Features are chosen to carry over to unseen layouts:
- the label words near the word: earlier in its segment, in the segment to its left, directly above it, and
  the table-header word above its column (keyword groups in English, Hindi and Tamil);
- what the word looks like (GSTIN, amount, date, HSN, percentage, unit, words of an amount ...);
- where it is (page fractions, line position, rank among the numbers of its line, inside the table or not);

It deliberately does not see S0's decisions: it is an independent second reading, so where it agrees with
the rules the agreement is evidence (on held-out dev templates, words where both agree are right 99.4-99.9%
of the time).
"""

from __future__ import annotations

import gzip
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gstract.core.bundle import DocumentBundle, Token
from gstract.strategies.layout import Line, build_lines, clean
from gstract.strategies.s0.common import DATE_RE, HSN_RE, UNITS, gstins_in, money

MODEL_PATH = Path(os.environ.get("GSTRACT_LAYOUT_MODEL") or
                  Path(__file__).resolve().parent.parent.parent / "config" / "layout_model.txt.gz")

HEADER = ["invoice_number", "invoice_date", "invoice_type", "place_of_supply", "reverse_charge", "irn"]
PARTY = [f"{r}.{k}" for r in ("supplier", "recipient") for k in ("name", "gstin", "address", "state_code")]
LINE = [f"line.{k}" for k in ("description", "hsn_sac", "quantity", "unit", "rate", "discount", "taxable_value",
                              "gst_rate", "cgst", "sgst", "igst", "cess")]
TOTALS = [f"totals.{k}" for k in ("taxable_value", "cgst", "sgst", "igst", "cess", "round_off", "grand_total",
                                  "amount_in_words")]
CLASSES = ["O", *HEADER, *PARTY, *LINE, *TOTALS]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

# label vocabulary, grouped; each group is one feature per context
KEYS: list[tuple[str, str]] = [
    ("gstin", r"gstin|gst\s*(?:no|#|in)|uin|जीएसटी|ஜிஎஸ்டி"),
    ("invno", r"(?:invoice|inv|bill|document|doc|receipt|voucher|memo)\s*\.?\s*(?:no|number|num|#)|बीजक\s*सं|எண்"),
    ("date", r"(?<![a-z])(?:date|dt|dated)(?![a-z])|दिनांक|தேதி"),
    ("recip", r"bill(?:ed)?\s*to|buyer|recipient|receiver|customer|(?<![a-z])cust|sold\s*to|m/s|प्राप्तकर्ता|ग्राहक|"
              r"வாங்குபவர்|வாடிக்கையாளர்"),
    ("ship", r"ship(?:ped)?\s*to|consignee"),
    ("supp", r"supplier|seller|(?<![a-z])from(?![a-z])|विक्रेता"),
    ("pos", r"place\s+of\s+supply|(?<![a-z])pos(?![a-z])|आपूर्ति|வழங்கும்"),
    ("rc", r"reverse\s*charge|रिवर्स"),
    ("state", r"state|(?<![a-z])code(?![a-z])|राज्य|மாநில"),
    ("phone", r"phone|(?<![a-z])ph(?![a-z])|mob|tel|contact|e-?mail"),
    ("bank", r"bank|a/c|account|ifsc|branch"),
    ("irn", r"(?<![a-z])irn(?![a-z])|ack"),
    ("title", r"tax\s+invoice|bill\s+of\s+supply|credit\s+note|cash\s+(?:bill|memo)|invoice|बीजक"),
    ("desc", r"descr|particulars|(?<![a-z])items?(?![a-z])|goods|product|services|विवरण|பொருள்"),
    ("hsn", r"hsn|(?<![a-z])sac(?![a-z])"),
    ("qty", r"(?<![a-z])qty|quantity|मात्रा|அளவு"),
    ("unit", r"(?<![a-z])(?:unit|uom)(?![a-z])|इकाई"),
    ("rate", r"(?<![a-z])rate|price|mrp|(?<![a-z])दर|விலை"),
    ("disc", r"disc"),
    ("taxable", r"taxable|tax'?ble|sub\s*-?\s*total|कर\s*योग्य"),
    ("gstpct", r"gst\s*%|tax\s*rate|gst\s*rate|%"),
    ("cgst", r"cgst|केंद्रीय"),
    ("sgst", r"sgst|utgst|राज्य\s*कर"),
    ("igst", r"igst|एकीकृत"),
    ("cess", r"cess"),
    ("round", r"round|r\s*/\s*off|पूर्णांकन"),
    ("grand", r"grand|g\.?\s*total|net\s+(?:amount|payable)|payable|invoice\s+(?:total|value)|total\s+inv|कुल|மொத்த"),
    ("total", r"(?<![a-z])total(?![a-z])"),
    ("amount", r"amount|(?<![a-z])amt(?![a-z])|value"),
    ("words", r"in\s+words|rupees|(?<![a-z])inr(?![a-z])|शब्द|only"),
    ("name", r"name"),
    ("address", r"address|addr"),
]
KEY_RE = [(k, re.compile(v, re.I)) for k, v in KEYS]
CONTEXTS = ("before", "left", "above", "colhead", "line")
WORD_NUMBERS = re.compile(r"^(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
                          r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
                          r"eighty|ninety|hundred|thousand|lakh|lakhs|crore|crores|rupees|only|paise|and)$", re.I)


def _keys(text: str) -> list[float]:
    return [1.0 if r.search(text) else 0.0 for _, r in KEY_RE]


def _shape(t: str) -> list[float]:
    n = max(1, len(t))
    v = money(t)
    return [
        len(t), sum(c.isdigit() for c in t) / n, sum(c.isalpha() for c in t) / n, sum(c.isupper() for c in t) / n,
        float("." in t), float("," in t), float("/" in t), float("-" in t), float("%" in t), float(":" in t),
        float(bool(re.search(r"[\u0900-\u097F]", t))), float(bool(re.search(r"[\u0B80-\u0BFF]", t))),
        float(bool(gstins_in(t))), float(bool(DATE_RE.fullmatch(t.strip(",.")))),
        float(v is not None and bool(re.search(r"\.\d{2}\)?$", t))), float(v is not None),
        math.log10(abs(v) + 1) if v is not None else -1.0,
        float(bool(HSN_RE.match(t))), float(bool(re.fullmatch(r"\d{2}", t))),
        float(bool(re.fullmatch(r"\d{1,2}(?:\.\d+)?%", t))), float(t.upper().rstrip(".") in UNITS),
        float(bool(WORD_NUMBERS.match(t))), float(bool(re.fullmatch(r"(yes|no|y|n)", t, re.I))),
        float(bool(re.fullmatch(r"[0-9a-f]{16,}", t))),
    ]


@dataclass
class Word:
    token: Token
    line: Line
    feats: list[float]


def path_class(path: str) -> str | None:
    m = re.match(r"^line_items\[\d+\]\.(\w+)$", path)
    if m:
        return f"line.{m.group(1)}"
    return path if path in CLASS_ID else None


def words(bundle: DocumentBundle, lines: list[Line] | None = None) -> list[Word]:
    """Every token of the document with its feature vector."""
    from gstract.strategies.s0.table import find_headers

    lines = lines if lines is not None else build_lines(bundle)
    heights = sorted(t.bbox[3] - t.bbox[1] for ln in lines for t in ln.tokens) or [0.01]
    med_h = heights[len(heights) // 2]
    headers = set(find_headers(lines))
    first_header = min(headers) if headers else None
    n_pages = len(bundle.pages)
    out: list[Word] = []
    for li, ln in enumerate(lines):
        nums = [t for t in ln.tokens if money(clean(t.text)) is not None]
        header_above = max((h for h in headers if h < li and lines[h].page == ln.page), default=None)
        for si, seg in enumerate(ln.segs):
            for ti, t in enumerate(seg.tokens):
                text = clean(t.text)
                before = " ".join(clean(x.text) for x in seg.tokens[max(0, ti - 6):ti])
                left = ln.segs[si - 1].text if si > 0 else ""
                cx = (t.bbox[0] + t.bbox[2]) / 2
                above = ""
                for pl in reversed(lines[max(0, li - 3):li]):
                    if pl.page != ln.page:
                        break
                    toks = [x for x in pl.tokens if x.bbox[0] - 0.03 <= cx <= x.bbox[2] + 0.03 or
                            abs((x.bbox[0] + x.bbox[2]) / 2 - cx) < 0.06]
                    if toks:
                        above = " ".join(clean(x.text) for x in toks)
                        break
                colhead = ""
                if header_above is not None:
                    hl = lines[header_above]
                    near = sorted(hl.tokens, key=lambda x: abs((x.bbox[0] + x.bbox[2]) / 2 - cx))[:2]
                    colhead = " ".join(clean(x.text) for x in near)
                rank_r = (len(nums) - 1 - nums.index(t)) if t in nums else -1
                rank_l = nums.index(t) if t in nums else -1
                pos = [t.bbox[0], t.bbox[1], t.bbox[2], t.bbox[3], (t.bbox[3] - t.bbox[1]) / max(med_h, 1e-4),
                       ln.page / n_pages, float(ln.page == n_pages), li / max(1, len(lines)), si, len(ln.segs), ti,
                       len(nums), rank_l, rank_r, float(header_above is not None),
                       float(first_header is not None and li < first_header),
                       float(t.source == "ocr"), t.conf]
                feats = pos + _shape(text) + [x for ctx in (before, left, above, colhead, ln.text) for x in _keys(ctx)]
                out.append(Word(t, ln, feats))
    return out


def feature_names() -> list[str]:
    pos = ["x0", "y0", "x1", "y1", "h_rel", "page_rel", "last_page", "line_rel", "seg_i", "n_segs", "tok_i",
           "n_nums", "num_rank_l", "num_rank_r", "under_header", "above_table", "ocr", "conf"]
    shape = ["len", "digits", "alpha", "upper", "dot", "comma", "slash", "dash", "pct", "colon", "deva", "tamil",
             "gstin", "date", "money2", "number", "log_value", "hsn", "two_digits", "pct_token", "unit", "word_number",
             "yes_no", "hex"]
    ctx = [f"{c}_{k}" for c in CONTEXTS for k, _ in KEYS]
    return pos + shape + ctx


def labels(bundle: DocumentBundle, ws: list[Word], gt: dict) -> list[int]:
    """Class of each word from the ground-truth evidence boxes (original-page fractions)."""
    boxes = []
    for path, ev in (gt.get("evidence") or {}).items():
        cls = path_class(path)
        if cls and ev.get("bbox"):
            boxes.append((cls, ev["page"], ev["bbox"]))
    out = []
    for w in ws:
        page = bundle.pages[w.token.page - 1]
        b = page.box_to_original(w.token.bbox)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        cls = "O"
        for c, pg, bb in boxes:
            if pg == w.token.page and bb[0] - 0.002 <= cx <= bb[2] + 0.002 and bb[1] - 0.002 <= cy <= bb[3] + 0.002:
                cls = c
                break
        out.append(CLASS_ID[cls])
    return out


# ------------------------------------------------------------------ the model


class LayoutModel:
    def __init__(self, booster):
        self.booster = booster

    @classmethod
    def load(cls, path: Path | None = None) -> LayoutModel | None:
        p = path or MODEL_PATH
        if not p.exists():
            return None
        try:
            import lightgbm as lgb
        except ImportError:  # the optional "ml" extra is not installed: S0M runs as plain S0
            return None

        return cls(lgb.Booster(model_str=gzip.decompress(p.read_bytes()).decode()))

    def predict(self, ws: list[Word]) -> np.ndarray:
        if not ws:
            return np.zeros((0, len(CLASSES)))
        return self.booster.predict(np.array([w.feats for w in ws], dtype=np.float32))


def train(X: np.ndarray, y: np.ndarray, rounds: int = 100, seed: int = 0):
    import lightgbm as lgb

    # 15 leaves x 100 rounds: 2 MB on disk, within a point of a 3x larger model on held-out templates
    params = {"objective": "multiclass", "num_class": len(CLASSES), "learning_rate": 0.15, "num_leaves": 15,
              "min_data_in_leaf": 10, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 1.0, "verbose": -1, "num_threads": 4, "seed": seed}
    return lgb.train(params, lgb.Dataset(X, label=y, feature_name=feature_names()), num_boost_round=rounds)


def save(booster, path: Path | None = None) -> Path:
    p = path or MODEL_PATH
    p.write_bytes(gzip.compress(booster.model_to_string().encode(), compresslevel=9))
    return p


# ------------------------------------------------------------------ training data


def _doc_xy(args):
    path, gt_path, doc_id = args
    import json as _json

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    from gstract.core.preprocess import IngestOptions, load
    from gstract.core.scan import scan

    b = load(path, IngestOptions(), document_id=doc_id)
    scan(b)  # train on what extraction sees: hidden and injected text removed
    ws = words(b)
    ys = labels(b, ws, _json.loads(Path(gt_path).read_text(encoding="utf-8")))
    return np.array([w.feats for w in ws], dtype=np.float32).reshape(-1, len(feature_names())), np.array(ys)


def train_from_split(split: str = "dev", workers: int = 4, rounds: int = 100, out: Path | None = None) -> dict:
    """Train on a generated split (never the held-out test split) and save the model."""
    from concurrent.futures import ProcessPoolExecutor

    from gstract.eval.runner import dataset_rows

    if split in ("test", "adversarial", "smoke", "gold"):
        raise ValueError(f"{split!r} is for evaluation; train on dev")
    rows = dataset_rows(split)
    jobs = [(r["_doc_path"], r["_gt_path"], r["doc_id"]) for r in rows]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_doc_xy, jobs, chunksize=4))
    X = np.concatenate([x for x, _ in parts])
    y = np.concatenate([y for _, y in parts])
    path = save(train(X, y, rounds=rounds), out)
    return {"split": split, "documents": len(rows), "words": int(len(y)), "labelled_words": int((y > 0).sum()),
            "rounds": rounds, "model": str(path), "bytes": path.stat().st_size}
