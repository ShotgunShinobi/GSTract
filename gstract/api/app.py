"""HTTP API (FastAPI). Run: uvicorn gstract.api.app:app"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from gstract import __version__
from gstract.api import db
from gstract.api.security import ApiKey, Limiter, WebhookError, check_webhook_url, lookup, quota_key, rate_key
from gstract.settings import settings

app = FastAPI(title="GSTract", version=__version__,
              description="Extract validated JSON from Indian GST invoices, with evidence and review.")
_limiter: Limiter | None = None


def limiter() -> Limiter:
    global _limiter
    if _limiter is None:
        from gstract.worker.jobs import _redis

        _limiter = Limiter(_redis())
    return _limiter


# ------------------------------------------------------------------ auth


def current_key(authorization: str | None = Header(default=None), x_api_key: str | None = Header(default=None)) -> ApiKey:
    if not settings().api_keys:
        raise HTTPException(503, "no API keys configured: set GSTRACT_API_KEYS")
    token = x_api_key or (authorization.removeprefix("Bearer ").strip() if authorization else None)
    key = lookup(token)
    if key is None:
        raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})
    ok, _ = limiter().hit(rate_key(key.name), 1, settings().rate_limit_per_minute, 60)
    if not ok:
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": "60"})
    return key


def admin_key(key: ApiKey = Depends(current_key)) -> ApiKey:
    if key.role != "admin":
        raise HTTPException(403, "admin key required")
    return key


def _own(obj_owner: str, key: ApiKey) -> None:
    if key.role != "admin" and obj_owner != key.name:
        raise HTTPException(404, "not found")


# ------------------------------------------------------------------ documents and jobs


def _job_json(job: db.Job) -> dict:
    return {"job_id": job.id, "document_id": job.document_id, "status": job.status, "policy": job.policy,
            "created_at": job.created_at, "started_at": job.started_at, "finished_at": job.finished_at,
            "error": job.error, "webhook_status": job.webhook_status,
            "result_url": f"/v1/jobs/{job.id}/result" if job.status in ("completed", "needs_review") else None}


def _count_pages(data: bytes) -> int:
    if data[:4] == b"%PDF" or b"%PDF" in data[:1024]:
        import pypdfium2 as pdfium

        try:
            return len(pdfium.PdfDocument(data))
        except Exception as e:
            raise HTTPException(422, f"cannot read PDF: {e}") from e
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            return getattr(im, "n_frames", 1)
    except Exception as e:
        raise HTTPException(415, "unsupported file type (PDF or image expected)") from e


@app.post("/v1/documents", status_code=202)
async def upload(file: UploadFile = File(...), policy: str | None = Form(default=None),
                 webhook_url: str | None = Form(default=None), key: ApiKey = Depends(current_key)) -> JSONResponse:
    from gstract.core.preprocess import IngestError, sniff
    from gstract.core.router import load_policies
    from gstract.worker.jobs import enqueue

    s = settings()
    policy = policy or s.default_policy
    if policy not in load_policies(str(s.policies_config)):
        raise HTTPException(422, f"unknown policy {policy!r}")
    limit = s.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"file larger than {s.max_upload_mb} MB")
    if not data:
        raise HTTPException(422, "empty file")
    try:
        kind = sniff(data, file.filename or "")
    except IngestError as e:
        raise HTTPException(415, str(e)) from e
    pages = _count_pages(data)
    if pages > s.max_pages:
        raise HTTPException(413, f"{pages} pages; the limit is {s.max_pages}")
    if webhook_url:
        try:
            check_webhook_url(webhook_url)
        except WebhookError as e:
            raise HTTPException(422, str(e)) from e
    sha = hashlib.sha256(data).hexdigest()
    with db.session() as sess:
        existing = sess.scalars(select(db.Job).where(db.Job.owner == key.name, db.Job.sha256 == sha,
                                                     db.Job.policy == policy)).first()
        if existing is not None:
            if existing.status == "failed":
                existing.status, existing.error = "queued", None
                sess.commit()
                enqueue("extraction", existing.id)
            return JSONResponse(jsonable_encoder(_job_json(existing) | {"duplicate": True}), status_code=200)
    ok, used = limiter().hit(quota_key(key.name), pages, s.page_quota_per_day, 86400)
    if not ok:
        raise HTTPException(429, f"daily page quota of {s.page_quota_per_day} reached ({used} used)")
    suffix = ".pdf" if kind == "pdf" else (Path(file.filename or "").suffix.lower() or ".img")[:6]
    with db.session() as sess:
        doc = db.Document(sha256=sha, filename=(file.filename or "")[:255], content_type=file.content_type or "",
                          size_bytes=len(data), pages=pages, owner=key.name)
        sess.add(doc)
        sess.flush()
        path = s.storage_dir / "uploads" / f"{doc.id}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        doc.storage_path = str(path)
        job = db.Job(document_id=doc.id, owner=key.name, sha256=sha, policy=policy, webhook_url=webhook_url)
        sess.add(job)
        try:
            sess.commit()
        except IntegrityError:  # a concurrent upload of the same file won the race
            sess.rollback()
            path.unlink(missing_ok=True)
            existing = sess.scalars(select(db.Job).where(db.Job.owner == key.name, db.Job.sha256 == sha,
                                                         db.Job.policy == policy)).one()
            return JSONResponse(jsonable_encoder(_job_json(existing) | {"duplicate": True}), status_code=200)
        out = _job_json(job) | {"duplicate": False}
    enqueue("extraction", out["job_id"])
    return JSONResponse(jsonable_encoder(out), status_code=202)


@app.get("/v1/jobs")
def list_jobs(limit: int = 25, key: ApiKey = Depends(current_key)) -> dict:
    with db.session() as sess:
        q = select(db.Job).order_by(db.Job.created_at.desc()).limit(max(1, min(limit, 200)))
        if key.role != "admin":
            q = q.where(db.Job.owner == key.name)
        return {"jobs": [_job_json(j) | {"filename": j.document.filename} for j in sess.scalars(q).all()]}


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, key: ApiKey = Depends(current_key)) -> dict:
    with db.session() as sess:
        job = sess.get(db.Job, job_id)
        if job is None:
            raise HTTPException(404, "not found")
        _own(job.owner, key)
        return _job_json(job)


def _result_json(job: db.Job) -> dict:
    from gstract.schema import unflatten

    ex = job.extraction
    fields = {f.path: {"id": f.id, "value": f.value, "confidence": round(f.confidence, 3), "page": f.page,
                       "bbox": f.bbox, "status": f.status, "decided_by": f.decided_by, "reviewed": f.reviewed}
              for f in ex.fields}
    try:
        invoice = unflatten({k: v["value"] for k, v in fields.items()}).model_dump(mode="json")
    except Exception:
        invoice = None
    return {
        "job_id": job.id, "document_id": job.document_id, "status": job.status, "extraction_status": ex.status,
        "strategy": ex.strategy, "model": ex.model, "prompt_version": ex.prompt_version, "reason": ex.reason,
        "flags": ex.flags, "cost_usd": ex.cost_usd, "latency_ms": ex.latency_ms, "pages": ex.pages,
        "invoice": invoice, "fields": fields,
        "validation": [{"rule": v.rule, "status": v.status, "fields": v.fields, "detail": v.detail}
                       for v in ex.validations],
        "attempts": ex.attempts,
        "page_urls": [f"/v1/documents/{job.document_id}/pages/{i}" for i in range(1, ex.pages + 1)],
    }


@app.get("/v1/jobs/{job_id}/result")
def get_result(job_id: str, key: ApiKey = Depends(current_key)) -> dict:
    with db.session() as sess:
        job = sess.get(db.Job, job_id)
        if job is None:
            raise HTTPException(404, "not found")
        _own(job.owner, key)
        if job.extraction is None:
            raise HTTPException(409, f"job is {job.status}; no result yet" + (f": {job.error}" if job.error else ""))
        return _result_json(job)


@app.get("/v1/documents/{document_id}/pages/{n}")
def page_image(document_id: str, n: int, key: ApiKey = Depends(current_key)) -> FileResponse:
    from gstract.worker.jobs import preview_dir

    with db.session() as sess:
        doc = sess.get(db.Document, document_id)
        if doc is None:
            raise HTTPException(404, "not found")
        _own(doc.owner, key)
    p = preview_dir(document_id) / f"page-{int(n)}.png"
    if not p.exists():
        raise HTTPException(404, "page image not available")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


# ------------------------------------------------------------------ review


@app.get("/v1/review/queue")
def review_queue(limit: int = 100, key: ApiKey = Depends(current_key)) -> dict:
    with db.session() as sess:
        q = (select(db.FieldRow, db.Job).join(db.Extraction, db.FieldRow.extraction_id == db.Extraction.id)
             .join(db.Job, db.Extraction.job_id == db.Job.id)
             .where(db.FieldRow.status.in_(["needs_review", "rejected"]), db.FieldRow.reviewed.is_(False))
             .order_by(db.Job.created_at, db.FieldRow.path))
        if key.role != "admin":
            q = q.where(db.Job.owner == key.name)
        items = []
        for fr, job in sess.execute(q.limit(max(1, min(limit, 500)))).all():
            details = [v.detail for v in fr.extraction.validations if v.status == "fail" and fr.path in (v.fields or [])]
            items.append({"field_result_id": fr.id, "job_id": job.id, "document_id": job.document_id,
                          "filename": job.document.filename, "path": fr.path, "value": fr.value,
                          "confidence": round(fr.confidence, 3), "page": fr.page, "bbox": fr.bbox,
                          "status": fr.status, "decided_by": fr.decided_by, "details": details})
        return {"items": items, "count": len(items)}


class ReviewIn(BaseModel):
    action: Literal["accept", "correct", "reject"]
    value: Any = None
    note: str = Field(default="", max_length=2000)


@app.post("/v1/review/{field_result_id}")
def review(field_result_id: str, body: ReviewIn, key: ApiKey = Depends(current_key)) -> dict:
    from gstract.rules import run_rules
    from gstract.schema import field_kind, unflatten

    with db.session() as sess:
        fr = sess.get(db.FieldRow, field_result_id)
        if fr is None:
            raise HTTPException(404, "not found")
        job = fr.extraction.job
        _own(job.owner, key)
        old = fr.value
        if body.action == "correct":
            value = body.value
            if field_kind(fr.path) == "amount" and value is not None:
                from gstract.normalize import to_number

                value = to_number(str(value))
                if value is None:
                    raise HTTPException(422, "value is not a number")
            fr.value, fr.status = value, "accepted"
        elif body.action == "accept":
            fr.status = "accepted"
        else:
            fr.status = "rejected"
        fr.decided_by, fr.reviewed = "review", True
        sess.add(db.Review(field_result_id=fr.id, reviewer=key.name, action=body.action, old_value=old,
                           new_value=fr.value, note=body.note))
        pending = [f for f in fr.extraction.fields if f.status == "needs_review" and not f.reviewed and f.id != fr.id]
        if job.status == "needs_review" and not pending:
            job.status = "completed"
        sess.commit()
        try:
            outcomes = run_rules(unflatten({f.path: f.value for f in fr.extraction.fields}))
            checks = [o.model_dump() for o in outcomes if o.status == "fail"]
        except Exception:
            checks = []
        return {"field_result_id": fr.id, "path": fr.path, "value": fr.value, "status": fr.status,
                "job_status": job.status, "remaining": len(pending), "failing_checks_after_review": checks}


# ------------------------------------------------------------------ evals and leaderboard


class EvalIn(BaseModel):
    datasets: list[str] = ["smoke"]
    policies: list[str] = ["offline"]
    limit: int | None = None
    security_scan: bool = True
    workers: int = 2


@app.post("/v1/eval/runs", status_code=202)
def start_eval(body: EvalIn, key: ApiKey = Depends(admin_key)) -> dict:
    from gstract.core.router import load_policies
    from gstract.worker.jobs import enqueue

    pols = load_policies(str(settings().policies_config))
    bad = [p for p in body.policies if p not in pols]
    if bad:
        raise HTTPException(422, f"unknown policies: {bad}")
    for d in body.datasets:
        if not (settings().datasets_dir / d / "manifest.jsonl").exists():
            raise HTTPException(422, f"unknown dataset {d!r}")
    with db.session() as sess:
        run = db.EvalRun(config={"datasets": body.datasets, "policies": body.policies, "limit": body.limit,
                                 "security_scan": body.security_scan, "workers": max(1, min(body.workers, 8)),
                                 "name": f"api-{key.name}"})
        sess.add(run)
        sess.commit()
        rid = run.id
    enqueue("eval", rid, timeout_s=6 * 3600)
    return {"id": rid, "status": "queued", "url": f"/v1/eval/runs/{rid}"}


@app.get("/v1/eval/runs/{run_id}")
def get_eval(run_id: str, key: ApiKey = Depends(current_key)) -> dict:
    with db.session() as sess:
        run = sess.get(db.EvalRun, run_id)
        if run is None:
            raise HTTPException(404, "not found")
        return {"id": run.id, "status": run.status, "config": run.config, "run_id": run.run_id,
                "git_sha": run.git_sha, "error": run.error, "created_at": run.created_at,
                "finished_at": run.finished_at,
                "report_url": f"/reports/{run.run_id}/report/index.html" if run.run_id else None,
                "scores": [{"dataset": s.dataset, "policy": s.policy,
                            **{k: v for k, v in s.metrics.items() if k not in ("silent_critical",)}}
                           for s in run.scores]}


@app.get("/v1/leaderboard")
def leaderboard() -> dict:
    """Public: the latest result for each dataset and policy across recorded runs."""
    idx = settings().runs_dir / "index.json"
    runs = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else []
    latest: dict[tuple[str, str], dict] = {}
    for r in runs:
        for j in r["jobs"]:
            latest[(j["dataset"], j["policy"])] = j | {"run_id": r["run_id"], "git_sha": r["git"]["sha"][:7],
                                                       "started": r["started"]}
    rows = sorted(latest.values(), key=lambda j: (j["dataset"], -(j.get("field_accuracy") or 0)))
    reports = [r["run_id"] for r in runs if (settings().runs_dir / r["run_id"] / "report" / "index.html").exists()]
    return {"rows": rows, "runs": [r["run_id"] for r in runs], "reports": reports}


@app.get("/v1/config")
def config() -> dict:
    from gstract.core.router import load_policies

    s = settings()
    pols = load_policies(str(s.policies_config))
    return {"default_policy": s.default_policy, "max_upload_mb": s.max_upload_mb, "max_pages": s.max_pages,
            "policies": {k: v.description for k, v in pols.items()}, "version": __version__}


@app.get("/healthz")
def healthz() -> dict:
    out: dict[str, Any] = {"status": "ok", "version": __version__}
    try:
        with db.engine().connect() as c:
            c.exec_driver_sql("SELECT 1")
        out["db"] = "ok"
    except Exception as e:
        out["status"], out["db"] = "degraded", f"error: {type(e).__name__}"
    from gstract.worker.jobs import _redis

    r = _redis()
    if r is not None:
        try:
            r.ping()
            out["redis"] = "ok"
        except Exception as e:
            out["status"], out["redis"] = "degraded", f"error: {type(e).__name__}"
    return out


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code, headers=getattr(exc, "headers", None))


# ------------------------------------------------------------------ static: reports and the web UI

_runs = settings().runs_dir
_runs.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=_runs), name="reports")
_web = settings().web_dir
if _web.exists():
    app.mount("/", StaticFiles(directory=_web, html=True), name="web")
