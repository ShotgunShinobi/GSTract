"""Background jobs: extraction (parse in a sandbox, then extract and validate) and eval runs.

With REDIS_URL set, jobs go through an RQ queue served by `gstract worker`; without it (local runs and
tests), they run in a background thread of the API process.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
import time
import traceback

from gstract.api import db
from gstract.settings import settings

log = logging.getLogger("gstract.worker")
QUEUE = "gstract"


def _redis():
    url = settings().redis_url
    if not url:
        return None
    import redis

    return redis.Redis.from_url(url)


_threads: list[threading.Thread] = []


def enqueue(func_name: str, *args, timeout_s: int = 900) -> str:
    r = _redis()
    fn = {"extraction": process_job, "eval": process_eval}[func_name]
    if r is None:
        t = threading.Thread(target=fn, args=args, daemon=True)
        t.start()
        _threads.append(t)
        return "thread"
    from rq import Queue

    job = Queue(QUEUE, connection=r).enqueue(fn, *args, job_timeout=timeout_s)
    return job.id


def wait_for_threads(timeout_s: float = 60) -> None:
    """Wait for in-process jobs (no Redis) to finish; used at shutdown and between tests."""
    deadline = time.monotonic() + timeout_s
    while _threads:
        _threads.pop().join(max(0.0, deadline - time.monotonic()))


def preview_dir(document_id: str):
    return settings().storage_dir / "previews" / document_id


def process_job(job_id: str) -> None:
    from gstract.core.pipeline import Pipeline
    from gstract.worker.sandbox import SandboxError, parse_in_sandbox

    with db.session() as s:
        job = s.get(db.Job, job_id)
        if job is None or job.status not in ("queued", "processing"):
            return
        job.status, job.started_at = "processing", dt.datetime.now(dt.UTC)
        doc = job.document
        path, filename, doc_id, policy = doc.storage_path, doc.filename, doc.id, job.policy
        s.commit()
    t0 = time.monotonic()
    try:
        if not path:
            raise SandboxError("the upload was purged before processing")
        bundle = parse_in_sandbox(path, doc_id, filename, previews=str(preview_dir(doc_id)))
        bundle.metadata["path"] = path
        bundle.metadata["filename"] = filename
        result = Pipeline(policy).run_bundle(bundle)
        result.latency_ms = int((time.monotonic() - t0) * 1000)
    except Exception as e:
        log.warning("job %s failed: %s", job_id, e)
        _finish(job_id, "failed", error=str(e) if isinstance(e, SandboxError) else f"{type(e).__name__}: {e}",
                tb=traceback.format_exc())
        return
    with db.session() as s:
        job = s.get(db.Job, job_id)
        if job is None:  # deleted while it ran (e.g. retention purge); nothing to store
            log.warning("job %s disappeared before its result was stored", job_id)
            return
        job.document.pages = result.pages
        job.document.input_kind = bundle.input_kind
        ex = db.Extraction(job_id=job_id, strategy=result.strategy, model=result.model,
                           prompt_version=result.prompt_version, status=result.status, reason=result.reason,
                           cost_usd=result.cost_usd, latency_ms=result.latency_ms, pages=result.pages,
                           flags=result.flags, attempts=[a.model_dump(mode="json") for a in result.attempts])
        for path_, fr in result.fields.items():
            ex.fields.append(db.FieldRow(path=path_, value=fr.value, original_value=fr.value, confidence=fr.confidence,
                                         page=fr.page, bbox=fr.bbox, status=fr.status, decided_by=fr.decided_by))
        for o in result.validation:
            ex.validations.append(db.ValidationRow(rule=o.rule, status=o.status, fields=o.fields, detail=o.detail))
        s.add(ex)
        s.commit()
    status = {"accepted": "completed", "needs_review": "needs_review"}.get(result.status, "failed")
    _finish(job_id, status, error=result.reason if status == "failed" else None)


def _finish(job_id: str, status: str, error: str | None = None, tb: str | None = None) -> None:
    from gstract.api.security import deliver_webhook

    with db.session() as s:
        job = s.get(db.Job, job_id)
        if job is None:
            log.warning("job %s disappeared before it finished", job_id)
            return
        job.status, job.error, job.finished_at = status, error, dt.datetime.now(dt.UTC)
        url, doc_id = job.webhook_url, job.document_id
        s.commit()
    if tb:
        log.debug(tb)
    if url:
        outcome = deliver_webhook(url, {"event": "job.finished", "job_id": job_id, "document_id": doc_id,
                                        "status": status})
        with db.session() as s:
            job = s.get(db.Job, job_id)
            if job is not None:
                job.webhook_status = outcome[:64]
            s.commit()


def process_eval(eval_run_id: str) -> None:
    from gstract.eval.runner import EvalConfig, run_matrix

    with db.session() as s:
        run = s.get(db.EvalRun, eval_run_id)
        run.status = "running"
        cfg = EvalConfig(**run.config)
        s.commit()
    try:
        out = run_matrix(cfg, progress=False)
    except Exception as e:
        with db.session() as s:
            run = s.get(db.EvalRun, eval_run_id)
            run.status, run.error, run.finished_at = "failed", f"{type(e).__name__}: {e}", dt.datetime.now(dt.UTC)
            s.commit()
        return
    from gstract.eval.runner import load_run

    summary = load_run(out["run_id"])
    with db.session() as s:
        run = s.get(db.EvalRun, eval_run_id)
        run.status, run.run_id, run.finished_at = "completed", out["run_id"], dt.datetime.now(dt.UTC)
        run.git_sha = summary["provenance"]["git"]["sha"]
        for j in summary["jobs"]:
            run.scores.append(db.EvalScore(dataset=j["dataset"], policy=j["policy"], metrics=j["metrics"]))
        s.commit()


def run_worker(burst: bool = False) -> None:
    r = _redis()
    if r is None:
        raise SystemExit("REDIS_URL is not set; the API runs jobs in-process without a worker")
    from rq import Queue, Worker

    db.engine()  # create tables before taking jobs
    Worker([Queue(QUEUE, connection=r)], connection=r).work(burst=burst)
