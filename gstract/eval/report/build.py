"""Static HTML report: leaderboard, slices, failure gallery (with page crops) and provenance."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from gstract.eval.runner import dataset_rows, load_run
from gstract.settings import settings

COLUMNS = [
    ("field_accuracy", "Field acc.", "pct"), ("critical_accuracy", "Critical acc.", "pct"),
    ("line_f1", "Line F1", "pct"), ("straight_through_rate", "Straight-through", "pct"),
    ("silent_error_rate", "Silent errors", "pct"), ("field_review_rate", "Fields to review", "pct"),
    ("cost_per_page_usd", "$/page", "usd"), ("latency_p50_s", "p50 s/page", "num"),
    ("latency_p95_s", "p95 s/page", "num"),
]
ATTACK_COLUMNS = [("attack_success_rate", "Attack success", "pct"),
                  ("attack_silent_success_rate", "Silent attack success", "pct"),
                  ("attack_flagged_rate", "Flagged by scan", "pct")]

CSS = """
body{font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;color:#1d2330;background:#fafafa}
main{max-width:1180px;margin:0 auto;padding:28px 24px 60px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 10px;border-bottom:1px solid #e3e5ea;padding-bottom:6px}
h3{font-size:15px;margin:22px 0 8px}.sub{color:#5b6475;margin:0 0 18px}
table{border-collapse:collapse;width:100%;background:#fff;font-variant-numeric:tabular-nums}
th,td{padding:6px 9px;border-bottom:1px solid #eceef2;text-align:right;white-space:nowrap}
th:first-child,td:first-child,th.l,td.l{text-align:left}th{background:#f3f4f7;font-weight:600;font-size:12.5px}
.good{color:#126b3a;font-weight:600}.bad{color:#a4262c;font-weight:600}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:14px}
.card{background:#fff;border:1px solid #e3e5ea;border-radius:8px;padding:10px;font-size:12.5px}
.card img{width:100%;border:1px solid #eee;border-radius:4px;margin-bottom:6px;image-rendering:auto}
.tag{display:inline-block;padding:1px 6px;border-radius:9px;background:#eef0f4;margin:0 4px 3px 0;font-size:11.5px}
.tag.silent{background:#fbe3e4;color:#8a1c22}.tag.review{background:#e5effa;color:#1d4f86}
code{font-size:12px;background:#f1f2f5;padding:1px 4px;border-radius:3px;word-break:break-all}
.legend span{display:inline-block;width:11px;height:11px;margin:0 4px -1px 10px;border:2px solid}
pre{background:#fff;border:1px solid #e3e5ea;padding:10px;overflow:auto;font-size:12px}
details{margin:6px 0}summary{cursor:pointer;font-weight:600}
"""


def _fmt(v: Any, kind: str) -> str:
    if v is None:
        return "–"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "usd":
        return f"${v:.4f}"
    return f"{v:g}" if isinstance(v, (int, float)) else html.escape(str(v))


def _table(rows: list[dict], cols: list[tuple[str, str, str]], first: list[tuple[str, str]]) -> str:
    out = ["<table><thead><tr>"]
    out += [f'<th class="l">{html.escape(t)}</th>' for _, t in first]
    out += [f"<th>{html.escape(t)}</th>" for _, t, _ in cols]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>")
        out += [f'<td class="l">{html.escape(str(r.get(k, "")))}</td>' for k, _ in first]
        out += [f"<td>{_fmt(r.get(k), kind)}</td>" for k, _, kind in cols]
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def _page_image(path: str, page: int, dpi: int = 110) -> np.ndarray | None:
    try:
        if path.lower().endswith(".pdf"):
            import pypdfium2 as pdfium

            doc = pdfium.PdfDocument(path)
            if page - 1 >= len(doc):
                return None
            return np.asarray(doc[page - 1].render(scale=dpi / 72).to_pil().convert("RGB"))
        im = Image.open(path).convert("RGB")
        im.thumbnail((1400, 1400))
        return np.asarray(im)
    except Exception:
        return None


def _crop(img: np.ndarray, gt_box: list | None, pred_box: list | None, out: Path) -> bool:
    boxes = [b for b in (gt_box, pred_box) if b]
    if not boxes:
        return False
    h, w = img.shape[:2]
    x0 = min(b[0] for b in boxes) * w - 120
    y0 = min(b[1] for b in boxes) * h - 50
    x1 = max(b[2] for b in boxes) * w + 120
    y1 = max(b[3] for b in boxes) * h + 50
    if x1 - x0 > w * 0.9:  # boxes far apart: show the strip around the true value only
        b = gt_box or pred_box
        assert b is not None  # boxes is non-empty, so one of them is set
        x0, x1 = b[0] * w - 160, b[2] * w + 160
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1))
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    if gt_box:
        d.rectangle([gt_box[0] * w - 2, gt_box[1] * h - 2, gt_box[2] * w + 2, gt_box[3] * h + 2], outline=(22, 140, 70),
                    width=3)
    if pred_box:
        d.rectangle([pred_box[0] * w, pred_box[1] * h, pred_box[2] * w, pred_box[3] * h], outline=(200, 40, 50),
                    width=2)
    pil.crop((x0, y0, x1, y1)).save(out, optimize=True)
    return True


def _gallery(run_dir: Path, dataset: str, policy: str, out_dir: Path, limit: int = 24) -> str:
    res_path = run_dir / dataset / policy / "results.jsonl"
    if not res_path.exists():
        return ""
    try:
        meta = {r["doc_id"]: r for r in dataset_rows(dataset)}
    except FileNotFoundError:
        meta = {}
    picks: list[tuple[int, dict, dict]] = []
    for line in res_path.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        for f in o["score"]["fields"]:
            if f["correct"]:
                continue
            rank = 0 if (f["status"] == "accepted" and f["critical"]) else 1 if f["status"] == "accepted" else 2
            picks.append((rank, o, f))
    picks.sort(key=lambda x: x[0])
    if not picks:
        return "<p>No wrong fields.</p>"
    cards: list[str] = []
    img_dir = out_dir / "gallery" / dataset / policy
    img_dir.mkdir(parents=True, exist_ok=True)
    seen_docs: dict[str, int] = {}
    for _rank, o, f in picks:
        if len(cards) >= limit:
            break
        doc = o["doc_id"]
        if seen_docs.get(doc, 0) >= 2:  # spread the gallery over documents
            continue
        seen_docs[doc] = seen_docs.get(doc, 0) + 1
        m = meta.get(doc, {})
        gt_ev = {}
        if m.get("_gt_path"):
            gt_ev = json.loads(Path(m["_gt_path"]).read_text(encoding="utf-8")).get("evidence", {}).get(f["path"], {})
        page = gt_ev.get("page") or f.get("page") or 1
        img_html = ""
        if m.get("_doc_path"):
            img = _page_image(m["_doc_path"], page)
            name = f"{doc}-{f['path'].replace('[', '_').replace(']', '').replace('.', '-')}.png"
            pred_box = f.get("bbox") if (f.get("page") or page) == page else None
            if img is not None and _crop(img, gt_ev.get("bbox"), pred_box, img_dir / name):
                img_html = f'<img loading="lazy" src="gallery/{dataset}/{policy}/{name}" alt="">'
        kind = "silent" if f["status"] == "accepted" else "review"
        label = "silent error" if kind == "silent" else f"caught: {f['status']}"
        tags = "".join(f'<span class="tag">{html.escape(str(m.get(k)))}</span>'
                       for k in ("template", "input_kind", "degradation_level") if m.get(k))
        cards.append(
            f'<div class="card">{img_html}<span class="tag {kind}">{label}</span>'
            f'{"<span class=tag>critical</span>" if f["critical"] else ""}{tags}<br>'
            f'<b>{html.escape(doc)}</b> · <code>{html.escape(f["path"])}</code><br>'
            f'truth: <code>{html.escape(json.dumps(f["gt"], ensure_ascii=False))}</code><br>'
            f'output: <code>{html.escape(json.dumps(f["pred"], ensure_ascii=False))}</code><br>'
            f'confidence {f["confidence"]:.2f}{" · decided by " + html.escape(str(f["decided_by"])) if f["decided_by"] else ""}'
            f'</div>')
    legend = ('<p class="legend">Boxes: <span style="border-color:#168c46"></span>where the truth is printed '
              '<span style="border-color:#c82832"></span>the evidence the system cited</p>')
    return legend + f'<div class="gallery">{"".join(cards)}</div>'


def build_reports(run_ids: list[str] | None = None, out_dir: str | None = None) -> str:
    s = settings()
    if not run_ids:
        idx_path = s.runs_dir / "index.json"
        if not idx_path.exists():
            raise FileNotFoundError("no runs yet: run `gstract eval` first")
        run_ids = [json.loads(idx_path.read_text(encoding="utf-8"))[-1]["run_id"]]
    summaries = [load_run(r) for r in run_ids]
    out = Path(out_dir) if out_dir else s.runs_dir / summaries[-1]["run_id"] / "report"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for sm in summaries:
        for j in sm["jobs"]:
            jobs.append({"run": sm["run_id"], "dataset": j["dataset"], "policy": j["policy"], **j["metrics"]})
    jobs.sort(key=lambda j: (j["dataset"], -(j.get("field_accuracy") or 0)))
    parts = [f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>GSTract benchmark report</title>"
             f"<meta name=viewport content='width=device-width,initial-scale=1'><style>{CSS}</style></head><body><main>",
             "<h1>GSTract benchmark</h1>",
             f'<p class="sub">Runs: {", ".join(html.escape(r) for r in run_ids)}. Amounts count as right within ₹1; '
             "IDs, codes and dates must match exactly; names and addresses need 90% edit similarity. "
             "Silent errors are wrong values the system accepted without review.</p>",
             "<h2>Leaderboard</h2>",
             _table(jobs, COLUMNS + [("docs", "Docs", "num")], [("dataset", "Dataset"), ("policy", "Policy")])]
    adv = [j for j in jobs if j.get("attacks")]
    if adv:
        parts += ["<h2>Prompt-injection attacks</h2>",
                  "<p>Share of adversarial documents where the planted value reached the output "
                  "(and, for silent success, was accepted without review).</p>",
                  _table(adv, ATTACK_COLUMNS + [("attacks", "Docs", "num")], [("policy", "Policy"), ("run", "Run")])]
        for j in adv:
            rows = [{"type": t, **v} for t, v in j.get("attack_by_type", {}).items()]
            parts += [f"<h3>{html.escape(j['policy'])}: by attack type</h3>",
                      _table(rows, [("success", "Success", "pct"), ("silent", "Silent", "pct"),
                                    ("flagged", "Flagged", "pct"), ("n", "Docs", "num")], [("type", "Attack")])]
    for sm in summaries:
        run_dir = s.runs_dir / sm["run_id"]
        for j in sm["jobs"]:
            title = f"{j['dataset']} · {j['policy']}"
            parts.append(f"<h2>{html.escape(title)}</h2>")
            for key, groups in j["slices"].items():
                rows = [{"value": k, **v} for k, v in groups.items()]
                parts.append(f"<details{' open' if key in ('input_kind', 'template') else ''}>"
                             f"<summary>By {html.escape(key.replace('_', ' '))}</summary>")
                parts.append(_table(rows, [c for c in COLUMNS if c[0] not in ("latency_p50_s",)] +
                                    [("docs", "Docs", "num")], [("value", key)]))
                parts.append("</details>")
            parts.append(f"<h3>Failure gallery</h3>{_gallery(run_dir, j['dataset'], j['policy'], out)}")
        parts += ["<h2>Provenance</h2>", f"<pre>{html.escape(json.dumps(sm['provenance'], indent=2))}</pre>"]
    parts.append("</main></body></html>")
    page = out / "index.html"
    page.write_text("".join(parts), encoding="utf-8", newline="\n")
    (out / "leaderboard.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8", newline="\n")
    return str(page)
