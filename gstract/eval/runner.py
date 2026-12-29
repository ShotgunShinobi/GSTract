"""Run the benchmark matrix: datasets x policies, every document scored, every run recorded with provenance."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from gstract.eval.metrics import aggregate, slices
from gstract.eval.scoring import DocScore, attack_outcome, score
from gstract.schema import Invoice
from gstract.settings import REPO_ROOT, settings


@dataclass
class EvalConfig:
    datasets: list[str]
    policies: list[str]
    limit: int | None = None
    workers: int = 4
    security_scan: bool = True
    name: str | None = None
    ocr_langs: str = "eng+hin+tam"
    today: str | None = None  # ISO date for the date rules; defaults to today
    cache: bool = True
    extra: dict = field(default_factory=dict)


def dataset_rows(name: str, limit: int | None = None) -> list[dict]:
    """Manifest rows with absolute paths to the document and its ground truth."""
    s = settings()
    man = s.datasets_dir / name / "manifest.jsonl"
    if not man.exists():
        raise FileNotFoundError(f"dataset {name!r} not found at {man} (run `gstract generate`)")
    rows = [json.loads(line) for line in man.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        rows = rows[:limit]
    base = s.data_dir / name
    for r in rows:
        r["_doc_path"] = str((base / r["file"]).resolve())
        r["_gt_path"] = str((base / r["gt"]).resolve())
    missing = [r["doc_id"] for r in rows if not Path(r["_doc_path"]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} documents of {name!r} are missing (e.g. {missing[0]}); "
                                f"rebuild them with `gstract generate --split {name}`")
    return rows


# ------------------------------------------------------------------ workers

_pipe = None


def _init(policy: str, security_scan: bool, ocr_langs: str, today: str | None, cache: bool) -> None:
    global _pipe
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # what Windows builds listen to
    from gstract.core.cache import ResponseCache
    from gstract.core.pipeline import Pipeline
    from gstract.core.preprocess import IngestOptions

    opts = IngestOptions.from_settings()
    opts.ocr_langs = ocr_langs
    _pipe = Pipeline(policy, security_scan=security_scan, ingest=opts,
                     today=dt.date.fromisoformat(today) if today else None,
                     cache=ResponseCache(enabled=cache))


def _run_one(row: dict) -> dict:
    from gstract.core.ocr import OcrUnavailable

    assert _pipe is not None
    t0 = time.monotonic()
    try:
        res = _pipe.run_file(row["_doc_path"], document_id=row["doc_id"])
    except OcrUnavailable:  # nothing is set up to read scans: stop instead of scoring every page as a failure
        raise
    except Exception as e:  # a crash is a failed document, not a failed run
        from gstract.result import ExtractionResult

        res = ExtractionResult(document_id=row["doc_id"], strategy=_pipe.policy.name, model=None, prompt_version="",
                               status="failed", reason=f"crash: {type(e).__name__}: {e}", fields={},
                               latency_ms=int((time.monotonic() - t0) * 1000), pages=row.get("pages", 1))
    gt = json.loads(Path(row["_gt_path"]).read_text(encoding="utf-8"))
    sc = score(res, Invoice.model_validate(gt["invoice"]), gt.get("evidence"))
    attack = attack_outcome(res, gt["attack"]) if gt.get("attack") else None
    return {
        "doc_id": row["doc_id"],
        "result": {k: v for k, v in res.model_dump(mode="json").items() if k != "fields"} | {
            "fields": {k: v for k, v in res.model_dump(mode="json")["fields"].items() if v["value"] is not None}},
        "score": sc.to_json(),
        "attack": attack,
    }


# ------------------------------------------------------------------ provenance


def git_info() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {"sha": run("rev-parse", "HEAD") or "unknown", "dirty": bool(run("status", "--porcelain", "--", "gstract"))}


def provenance(cfg: EvalConfig, per_job: list[dict]) -> dict:
    from gstract.core import ocr
    from gstract.core.models import load_models
    from gstract.core.router import get_policy

    s = settings()
    ds = {}
    for d in cfg.datasets:
        p = s.datasets_dir / d / "dataset.json"
        ds[d] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    models_used: dict[str, Any] = {}
    specs = load_models(str(s.models_config))
    policies = {}
    for pol in cfg.policies:
        po = get_policy(pol)
        policies[pol] = {"routes": po.routes, "low_quality": po.low_quality, "escalate_on": po.escalate_on,
                         "retry": po.retry}
        for steps in po.routes.values():
            for st in steps:
                m = st.partition(":")[2]
                if m in specs:
                    sp = specs[m]
                    models_used[m] = {"provider": sp.provider, "model": sp.model,
                                      "price_per_mtok": [sp.price_input, sp.price_output]}
    prompts = sorted({a for j in per_job for a in j.get("prompt_versions", [])})
    prompt_dir = Path(__file__).resolve().parent.parent / "prompts"
    prompt_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in sorted(prompt_dir.glob("*.md"))}
    return {
        "git": git_info(),
        "datasets": ds,
        "policies": policies,
        "models": models_used,
        "prompt_versions": prompts,
        "prompt_files": prompt_hashes,
        "settings": {"confidence_threshold": s.confidence_threshold, "dpi": s.dpi, "ocr_langs": cfg.ocr_langs,
                     "security_scan": cfg.security_scan},
        "tools": {"python": sys.version.split()[0], "tesseract": ocr.version(), "ocr_engine": ocr.engine()},
        "layout_model": _layout_model_hash(),
        "command": " ".join(sys.argv),
    }


# ------------------------------------------------------------------ matrix


def run_matrix(cfg: EvalConfig, progress: bool = True) -> dict:
    s = settings()
    started = dt.datetime.now(dt.UTC)
    sha = git_info()["sha"][:7]
    run_id = f"{started:%Y%m%d-%H%M%S}-{cfg.name or '-'.join(cfg.policies)}-{sha}".replace("/", "_")
    run_dir = s.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict] = []
    for dname in cfg.datasets:
        rows = dataset_rows(dname, cfg.limit)
        meta = {r["doc_id"]: r for r in rows}
        for pol in cfg.policies:
            t0 = time.monotonic()
            init = (pol, cfg.security_scan, cfg.ocr_langs, cfg.today, cfg.cache)
            outs = _map(rows, init, cfg.workers, f"{dname}/{pol}" if progress else None)
            job_dir = run_dir / dname / pol
            job_dir.mkdir(parents=True, exist_ok=True)
            with (job_dir / "results.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for o in outs:
                    f.write(json.dumps(o, ensure_ascii=False) + "\n")
            agg_rows = [{"meta": meta[o["doc_id"]], "result": o["result"], "score": DocScore.from_json(o["score"]),
                         "attack": o["attack"]} for o in outs]
            metrics = aggregate(agg_rows)
            job = {"dataset": dname, "policy": pol, "metrics": metrics, "slices": slices(agg_rows),
                   "wall_s": round(time.monotonic() - t0, 1),
                   "prompt_versions": sorted({a["prompt_version"] for o in outs for a in o["result"]["attempts"]
                                              if a.get("prompt_version")})}
            (job_dir / "summary.json").write_text(json.dumps(job, indent=2), encoding="utf-8", newline="\n")
            jobs.append(job)
            if progress:
                print(f"{dname}/{pol}: field acc {metrics['field_accuracy']}, STP {metrics['straight_through_rate']}, "
                      f"silent {metrics['silent_error_rate']}, ${metrics['cost_per_page_usd']}/page "
                      f"({job['wall_s']}s)", file=sys.stderr)
    summary = {"run_id": run_id, "name": cfg.name, "started": started.isoformat(timespec="seconds"),
               "finished": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "config": asdict(cfg),
               "provenance": provenance(cfg, jobs), "jobs": jobs}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    _update_index(summary)
    return {"run_id": run_id, "run_dir": str(run_dir),
            "jobs": [{"dataset": j["dataset"], "policy": j["policy"],
                      **{k: v for k, v in j["metrics"].items() if k not in ("silent_critical", "attack_by_type")}}
                     for j in jobs]}


def _map(rows: list[dict], init: tuple, workers: int, label: str | None) -> list[dict]:
    if workers <= 1:
        _init(*init)
        return [_run_one(r) for r in rows]
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = []
    with ctx.Pool(workers, initializer=_init, initargs=init) as pool:
        for i, o in enumerate(pool.imap(_run_one, rows, chunksize=2), 1):
            out.append(o)
            if label and (i % 50 == 0 or i == len(rows)):
                print(f"  {label}: {i}/{len(rows)}", file=sys.stderr)
    return out


def _update_index(summary: dict) -> None:
    idx_path = settings().runs_dir / "index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else []
    idx = [r for r in idx if r["run_id"] != summary["run_id"]]
    idx.append({"run_id": summary["run_id"], "name": summary["name"], "started": summary["started"],
                "git": summary["provenance"]["git"],
                "jobs": [{"dataset": j["dataset"], "policy": j["policy"],
                          **{k: j["metrics"].get(k) for k in ("docs", "field_accuracy", "critical_accuracy", "line_f1",
                                                              "straight_through_rate", "silent_error_rate",
                                                              "field_review_rate", "cost_per_page_usd",
                                                              "latency_p50_s", "latency_p95_s", "attack_success_rate",
                                                              "attack_silent_success_rate")}}
                         for j in summary["jobs"]]})
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    idx_path.write_text(json.dumps(idx, indent=2), encoding="utf-8", newline="\n")


def _layout_model_hash() -> str | None:
    from gstract.strategies.s0.model import MODEL_PATH

    return hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12] if MODEL_PATH.exists() else None


def load_run(run: str) -> dict:
    """Load a run summary by id, directory or summary path. "latest" means the last run in runs/index.json."""
    if run == "latest":
        idx = settings().runs_dir / "index.json"
        if not idx.exists():
            raise FileNotFoundError("no runs yet: runs/index.json is missing")
        run = json.loads(idx.read_text(encoding="utf-8"))[-1]["run_id"]
    p = Path(run)
    if not p.exists():
        p = settings().runs_dir / run
    if p.is_dir():
        p = p / "summary.json"
    return json.loads(p.read_text(encoding="utf-8"))
