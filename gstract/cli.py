"""Command line: gstract generate | materialize | extract | eval | report | gate | purge | worker."""

from __future__ import annotations

import argparse
import io
import json
import sys
import time


def cmd_generate(a: argparse.Namespace) -> int:
    from gstract.generator.build import build_split, load_manifest, smoke_from_dev

    splits = ["dev", "test", "adversarial", "smoke"] if a.split == "all" else [a.split]
    for split in splits:
        t0 = time.time()
        if split == "smoke":
            rows = smoke_from_dev(load_manifest("dev"), n=a.n or 50)
        else:
            rows = build_split(split, n=a.n, workers=a.workers, dpi=a.dpi)
        print(f"{split}: {len(rows)} documents, {sum(r['pages'] for r in rows)} pages in {time.time() - t0:.0f}s")
    return 0


def cmd_materialize(a: argparse.Namespace) -> int:
    from gstract.generator.build import materialize

    out = materialize(a.split, workers=a.workers, dpi=a.dpi)
    print(json.dumps(out, indent=2))
    if out["missing"]:
        return 1
    if out["identical_bytes"] < out["built"]:
        print(f"note: {out['built'] - out['identical_bytes']} documents rendered with different bytes than the "
              "frozen manifest (browser or font versions differ); labels are unaffected", file=sys.stderr)
    return 0


def cmd_extract(a: argparse.Namespace) -> int:
    from gstract.core.pipeline import Pipeline

    pipe = Pipeline.from_config(policy=a.policy, security_scan=not a.no_scan)
    result = pipe.run_file(a.file)
    print(json.dumps(result.public_json(), indent=2, ensure_ascii=False))
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    from gstract.eval.runner import EvalConfig, run_matrix

    cfg = EvalConfig(datasets=a.datasets.split(","), policies=a.policies.split(","), limit=a.limit,
                     workers=a.workers, security_scan=not a.no_scan, name=a.name, ocr_langs=a.ocr_langs,
                     today=a.today, cache=not a.no_cache)
    summary = run_matrix(cfg)
    print(json.dumps(summary, indent=2))
    if a.report:
        from gstract.eval.report.build import build_reports

        print(build_reports([summary["run_id"]]))
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    from gstract.eval.report.build import build_reports

    path = build_reports(run_ids=a.runs.split(",") if a.runs else None, out_dir=a.out)
    print(path)
    return 0


def cmd_gate(a: argparse.Namespace) -> int:
    from gstract.eval.gate import check_gate, write_baseline

    if a.write_baseline:
        print(f"baseline written to {write_baseline(a.run, a.baseline)}")
        return 0
    ok, lines = check_gate(a.run, a.baseline, max_drop_points=a.max_drop)
    print("\n".join(lines))
    return 0 if ok else 1


def cmd_purge(a: argparse.Namespace) -> int:
    from gstract.api.retention import purge_old_uploads

    n = purge_old_uploads(days=a.days)
    print(f"deleted {n} uploads older than {a.days} days")
    return 0


def cmd_gold(a: argparse.Namespace) -> int:
    from gstract import gold

    if a.action == "config":
        print(gold.label_config(), end="")
        return 0
    if not a.path:
        print(f"gstract gold {a.action} needs a path", file=sys.stderr)
        return 2
    if a.action == "prepare":
        print(json.dumps(gold.prepare(a.path, url_prefix=a.url_prefix), indent=2))
        return 0
    out = gold.import_export(a.path, strict=not a.allow_errors)
    for doc_id, problems in out["problems"].items():
        print(doc_id)
        for line in problems:
            print(f"  {line}")
    print(f"imported {out['imported']} of {out['tasks']} tasks -> {out['manifest']}")
    blocked = any(p.startswith("error") for ps in out["problems"].values() for p in ps)
    return 1 if blocked and not a.allow_errors else 0


def cmd_export_finetune(a: argparse.Namespace) -> int:
    from gstract.finetune import export_finetune

    print(json.dumps(export_finetune(a.split, a.out, a.model, a.limit), indent=2))
    return 0


def cmd_train_layout(a: argparse.Namespace) -> int:
    from pathlib import Path

    from gstract.strategies.s0.model import train_from_split

    print(json.dumps(train_from_split(a.split, a.workers, a.rounds, Path(a.out) if a.out else None), indent=2))
    return 0


def cmd_fetch_assets(a: argparse.Namespace) -> int:
    from gstract.assets import fetch_assets

    print(f"fonts and OCR language data are in {fetch_assets()}")
    return 0


def cmd_worker(a: argparse.Namespace) -> int:
    from gstract.worker.jobs import run_worker

    run_worker(burst=a.burst)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gstract")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate synthetic datasets")
    g.add_argument("--split", default="all", choices=["all", "dev", "test", "adversarial", "smoke"])
    g.add_argument("--n", type=int, default=None)
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--dpi", type=int, default=200)
    g.set_defaults(fn=cmd_generate)

    mt = sub.add_parser("materialize", help="rebuild the documents a frozen manifest lists (e.g. smoke for CI)")
    mt.add_argument("split", choices=["dev", "test", "adversarial", "smoke"])
    mt.add_argument("--workers", type=int, default=4)
    mt.add_argument("--dpi", type=int, default=200)
    mt.set_defaults(fn=cmd_materialize)

    x = sub.add_parser("extract", help="extract one document and print the result")
    x.add_argument("file")
    x.add_argument("--policy", default=None)
    x.add_argument("--no-scan", action="store_true")
    x.set_defaults(fn=cmd_extract)

    e = sub.add_parser("eval", help="run an evaluation matrix (datasets x policies)")
    e.add_argument("--datasets", default="smoke", help="comma-separated: dev,test,adversarial,smoke")
    e.add_argument("--policies", default="offline", help="comma-separated policies from policies.yaml")
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--no-scan", action="store_true", help="disable the security scan (attack-rate baseline)")
    e.add_argument("--no-cache", action="store_true", help="ignore cached model responses")
    e.add_argument("--ocr-langs", default="eng+hin+tam")
    e.add_argument("--today", default=None, help="ISO date the date rules treat as today")
    e.add_argument("--name", default=None)
    e.add_argument("--report", action="store_true", help="render the HTML report afterwards")
    e.set_defaults(fn=cmd_eval)

    r = sub.add_parser("report", help="render leaderboard, slices and failure gallery")
    r.add_argument("--runs", default=None)
    r.add_argument("--out", default=None)
    r.set_defaults(fn=cmd_report)

    gt = sub.add_parser("gate", help="CI gate: compare a smoke run with the release baseline")
    gt.add_argument("--run", default="latest", help='run id or directory; "latest" is the newest run')
    gt.add_argument("--baseline", default="datasets/baselines/smoke.json")
    gt.add_argument("--max-drop", type=float, default=2.0)
    gt.add_argument("--write-baseline", action="store_true", help="make this run the new baseline")
    gt.set_defaults(fn=cmd_gate)

    pu = sub.add_parser("purge", help="delete uploads older than the retention period")
    pu.add_argument("--days", type=int, default=30)
    pu.set_defaults(fn=cmd_purge)

    gd = sub.add_parser("gold", help="real-invoice gold set: Label Studio tasks in, ground truth out")
    gd.add_argument("action", choices=["prepare", "import", "config"])
    gd.add_argument("path", nargs="?", default="", help="prepare: folder of invoices; import: Label Studio JSON export")
    gd.add_argument("--url-prefix", default="/data/local-files/?d=", help="page URL prefix in the tasks")
    gd.add_argument("--allow-errors", action="store_true", help="import documents with labelling errors anyway")
    gd.set_defaults(fn=cmd_gold)

    ft = sub.add_parser("export-finetune", help="S5 training data: page images + ground-truth answers (dev only)")
    ft.add_argument("--split", default="dev")
    ft.add_argument("--out", default=None, help="output folder (default var/finetune)")
    ft.add_argument("--model", default="qwen-vl", help="models.yaml entry whose image limits to apply")
    ft.add_argument("--limit", type=int, default=None)
    ft.set_defaults(fn=cmd_export_finetune)

    tl = sub.add_parser("train-layout", help="train the local layout model (S0M) on a generated split")
    tl.add_argument("--split", default="dev")
    tl.add_argument("--workers", type=int, default=4)
    tl.add_argument("--rounds", type=int, default=100)
    tl.add_argument("--out", default=None, help="model file (default: gstract/config/layout_model.txt.gz)")
    tl.set_defaults(fn=cmd_train_layout)

    fa = sub.add_parser("fetch-assets", help="download fonts and OCR language data into assets/ (Windows)")
    fa.set_defaults(fn=cmd_fetch_assets)

    w = sub.add_parser("worker", help="run a job worker")
    w.add_argument("--burst", action="store_true")
    w.set_defaults(fn=cmd_worker)

    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a code page without Hindi, Tamil or ₹
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
