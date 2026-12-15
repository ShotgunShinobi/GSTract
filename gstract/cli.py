"""Command line: gstract generate | extract | eval | report | gate | purge | worker."""

from __future__ import annotations

import argparse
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
    gt.add_argument("--run", required=True)
    gt.add_argument("--baseline", default="datasets/baselines/smoke.json")
    gt.add_argument("--max-drop", type=float, default=2.0)
    gt.add_argument("--write-baseline", action="store_true", help="make this run the new baseline")
    gt.set_defaults(fn=cmd_gate)

    pu = sub.add_parser("purge", help="delete uploads older than the retention period")
    pu.add_argument("--days", type=int, default=30)
    pu.set_defaults(fn=cmd_purge)

    w = sub.add_parser("worker", help="run a job worker")
    w.add_argument("--burst", action="store_true")
    w.set_defaults(fn=cmd_worker)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
