"""API end to end: upload -> sandboxed parse -> extract (offline policy) -> result -> review. Jobs run in threads."""

from __future__ import annotations

import time

import pytest

from gstract.schema import field_kind


@pytest.fixture
def client(monkeypatch, isolated_var):
    monkeypatch.setenv("GSTRACT_API_KEYS", "alice:key-alice,bob:key-bob,ops:key-admin:admin")
    monkeypatch.setenv("GSTRACT_DEFAULT_POLICY", "offline")
    monkeypatch.setenv("GSTRACT_RATE_LIMIT_PER_MINUTE", "1000")
    monkeypatch.delenv("REDIS_URL", raising=False)
    from gstract.settings import reset_settings

    reset_settings()
    import gstract.api.app as appmod

    appmod._limiter = None
    from fastapi.testclient import TestClient

    return TestClient(appmod.app)


A = {"Authorization": "Bearer key-alice"}
B = {"Authorization": "Bearer key-bob"}
ADMIN = {"X-API-Key": "key-admin"}


def _pdf(renderer, seed=11):
    from gstract.generator.data import build_invoice

    return renderer.render(build_invoice(seed, "A", f"api-{seed}")).pdf


def _wait(client, job_id, headers=A, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
        if j["status"] not in ("queued", "processing"):
            return j
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_auth_required(client):
    assert client.get("/v1/review/queue").status_code == 401
    assert client.get("/v1/review/queue", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/healthz").json()["db"] == "ok"


def test_upload_extract_review_flow(client, renderer, monkeypatch):
    # S0 accepts most fields of a clean PDF; a strict threshold makes sure some go to review
    monkeypatch.setenv("GSTRACT_CONFIDENCE_THRESHOLD", "0.995")
    from gstract.settings import reset_settings

    reset_settings()
    pdf = _pdf(renderer)
    r = client.post("/v1/documents", files={"file": ("inv.pdf", pdf, "application/pdf")}, headers=A)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = _wait(client, job_id)
    assert job["status"] in ("completed", "needs_review"), job

    # same file, same policy: the same job comes back (idempotent)
    again = client.post("/v1/documents", files={"file": ("copy.pdf", pdf, "application/pdf")}, headers=A)
    assert again.status_code == 200 and again.json()["job_id"] == job_id and again.json()["duplicate"]

    # other users cannot see it
    assert client.get(f"/v1/jobs/{job_id}", headers=B).status_code == 404

    res = client.get(f"/v1/jobs/{job_id}/result", headers=A).json()
    assert res["fields"]["invoice_number"]["value"]
    assert res["invoice"]["supplier"]["gstin"]
    page = client.get(res["page_urls"][0], headers=A)
    assert page.status_code == 200 and page.headers["content-type"] == "image/png"

    queue = client.get("/v1/review/queue", headers=A).json()["items"]
    assert queue and all(i["job_id"] == job_id for i in queue)
    assert client.get("/v1/review/queue", headers=B).json()["count"] == 0
    item = queue[0]
    # a correction is coerced to the field's type: amounts become numbers, IDs and text stay as typed
    sent, want = ("1,234.50", 1234.5) if field_kind(item["path"]) == "amount" else ("X-1", "X-1")
    out = client.post(f"/v1/review/{item['field_result_id']}", json={"action": "correct", "value": sent},
                      headers=A).json()
    assert out["status"] == "accepted" and out["value"] == want
    res2 = client.get(f"/v1/jobs/{job_id}/result", headers=A).json()
    assert res2["fields"][item["path"]]["decided_by"] == "review"
    # resolve the rest; the job completes
    for it in client.get("/v1/review/queue", headers=A).json()["items"]:
        client.post(f"/v1/review/{it['field_result_id']}", json={"action": "accept"}, headers=A)
    assert client.get(f"/v1/jobs/{job_id}", headers=A).json()["status"] == "completed"


def test_rejects_bad_uploads(client):
    assert client.post("/v1/documents", files={"file": ("x.txt", b"hello", "text/plain")}, headers=A).status_code == 415
    r = client.post("/v1/documents", files={"file": ("x.pdf", b"%PDF-1.4 garbage", "application/pdf")}, headers=A)
    assert r.status_code == 422
    r = client.post("/v1/documents", data={"policy": "nope"}, files={"file": ("x.pdf", b"%PDF", "application/pdf")},
                    headers=A)
    assert r.status_code == 422


def test_webhook_to_private_address_is_refused(client, renderer):
    r = client.post("/v1/documents", data={"webhook_url": "http://127.0.0.1:9/hook"},
                    files={"file": ("inv.pdf", _pdf(renderer, 12), "application/pdf")}, headers=A)
    assert r.status_code == 422 and "https" in r.json()["error"]


def test_page_quota(client, renderer, monkeypatch):
    monkeypatch.setenv("GSTRACT_PAGE_QUOTA_PER_DAY", "1")
    from gstract.settings import reset_settings

    reset_settings()
    ok = client.post("/v1/documents", files={"file": ("a.pdf", _pdf(renderer, 21), "application/pdf")}, headers=B)
    assert ok.status_code == 202
    over = client.post("/v1/documents", files={"file": ("b.pdf", _pdf(renderer, 22), "application/pdf")}, headers=B)
    assert over.status_code == 429


def test_eval_endpoints_need_admin(client):
    assert client.post("/v1/eval/runs", json={}, headers=A).status_code == 403
    assert client.post("/v1/eval/runs", json={"policies": ["nope"]}, headers=ADMIN).status_code == 422
    assert "rows" in client.get("/v1/leaderboard").json()


def test_sandbox_enforces_limits(tmp_path, monkeypatch):
    from gstract.settings import reset_settings
    from gstract.worker.sandbox import SandboxError, parse_in_sandbox

    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.7\n" + b"0" * 1000)
    with pytest.raises(SandboxError):
        parse_in_sandbox(str(bad), "d")
    monkeypatch.setenv("GSTRACT_PARSE_MEMORY_MB", "16")  # far too little to even start the parser
    reset_settings()
    from PIL import Image

    Image.new("RGB", (100, 100), "white").save(tmp_path / "ok.png")
    with pytest.raises(SandboxError):
        parse_in_sandbox(str(tmp_path / "ok.png"), "d")
    monkeypatch.setenv("GSTRACT_PARSE_MEMORY_MB", "2048")
    reset_settings()
    assert parse_in_sandbox(str(tmp_path / "ok.png"), "d").pages  # the same file parses within normal limits
    monkeypatch.setenv("GSTRACT_PARSE_TIMEOUT_S", "0")
    reset_settings()
    with pytest.raises(SandboxError, match="took longer"):
        parse_in_sandbox(str(tmp_path / "ok.png"), "d")


def test_sandbox_hides_secrets_from_the_parser(tmp_path, monkeypatch):
    from gstract.worker import sandbox

    seen = {}
    monkeypatch.setattr(sandbox, "_run", lambda args, env: seen.update(env) or (1, "stop"))
    secrets = ("GSTRACT_API_KEYS", "GSTRACT_WEBHOOK_SECRET", "DATABASE_URL", "REDIS_URL", "POSTGRES_PASSWORD")
    for name in secrets:
        monkeypatch.setenv(name, "s3cret")
    with pytest.raises(sandbox.SandboxError):
        sandbox.parse_in_sandbox(str(tmp_path / "x.pdf"), "d")
    assert seen and "s3cret" not in seen.values()


def test_webhook_signature():
    from gstract.api.security import sign

    assert sign(b'{"a":1}', "s3cret") == "sha256=" + __import__("hmac").new(
        b"s3cret", b'{"a":1}', "sha256").hexdigest()
