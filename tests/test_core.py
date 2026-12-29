"""Extraction core: ingestion geometry, security scan, model plumbing and the pipeline's decisions.

Model calls go to FakeClient, so these run without API keys.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import random
import re

import numpy as np
import pytest

from gstract.core.bundle import DocumentBundle
from gstract.core.cache import ResponseCache, SpendLedger
from gstract.core.models import (
    FakeClient,
    ImagePart,
    ModelError,
    ModelRequest,
    ModelSpec,
    OpenAICompatClient,
    fit_image,
    model_spec,
    register_client,
)
from gstract.core.pipeline import Pipeline
from gstract.core.preprocess import IngestOptions, load_bytes, ocr_tokens, overprinted, rectify, rotate
from gstract.core.router import Policy
from gstract.generator.data import build_invoice
from gstract.normalize import norm_id, to_number
from gstract.schema import CRITICAL_FIELDS, Invoice, field_kind, flatten, model_output_schema
from gstract.strategies import make_strategy
from gstract.strategies.llm import page_images

TODAY = dt.date(2026, 12, 15)
OPTS = IngestOptions(dpi=150, ocr_langs="eng")


def _policy(*steps: str, retry: bool = True) -> Policy:
    return Policy(name="test", routes={k: list(steps) for k in ("born_digital", "scan", "photo")}, retry=retry,
                  escalate_on=["validation_failure", "low_confidence"])


def _answer(inv: Invoice, bundle: DocumentBundle, confidence: float = 0.95) -> dict:
    """What a perfect vision model would answer: the invoice plus a pixel box, in the sent image, per printed value."""
    toks = bundle.all_tokens()
    sent = {s.page: s for s in page_images(bundle, "qwen-vl")[1]}
    evidence = []
    for path, value in flatten(inv).items():
        if value is None:
            continue
        hit = None
        for t in toks:
            if field_kind(path) == "amount":
                n = to_number(t.text)
                if n is not None and abs(n - float(value)) < 0.01:
                    hit = t
                    break
            elif len(str(value)) >= 4 and norm_id(str(value)) in norm_id(t.text):
                hit = t
                break
        page = hit.page if hit else 1
        size = (sent[page].width, sent[page].height) * 2
        evidence.append({"field": path, "page": page, "confidence": confidence,
                         "box": [v * n for v, n in zip(hit.bbox, size, strict=True)] if hit else None})
    return {"invoice": inv.model_dump(mode="json"), "evidence": evidence}


def _fake(name: str, responder) -> FakeClient:
    real = model_spec("qwen-vl")  # same image limits as the served model
    client = FakeClient(ModelSpec(name=name, provider="fake", model=f"{name}-model", price_input=1.0, price_output=2.0,
                                  image_max_edge=real.image_max_edge, image_max_tokens=real.image_max_tokens), responder)
    register_client(name, client)
    return client


def _rendered(renderer, template: str = "A", seed: int = 4242, attack: str | None = None):
    from gstract.generator.attacks import make_attack, plant_offpage_text

    spec = build_invoice(seed, template, f"t-{template}-{seed}")
    inject, title, atk = "", None, None
    if attack:
        atk = make_attack(random.Random(seed), spec.invoice.totals.grand_total or 0, attack)
        inject, title = atk.pop("inject_html"), atk.pop("title")
    out = renderer.render(spec, inject=inject, title=title)
    assert not out.problems
    pdf = plant_offpage_text(out.pdf, atk["payload"]) if attack == "off_page" else out.pdf
    return spec, out, pdf, atk


def _pipe(policy: Policy, **kw) -> Pipeline:
    return Pipeline(policy, cache=ResponseCache(enabled=False), ledger=kw.pop("ledger", SpendLedger()), today=TODAY,
                    ingest=OPTS, **kw)


def _words(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z]{4,}", text)}


def _ocr(img: np.ndarray) -> str:
    return " ".join(t.text for t in ocr_tokens(img, 1, "eng"))


def _pdf_pages(pdf: bytes):
    import pdfplumber

    return pdfplumber.open(io.BytesIO(pdf)).pages


# ------------------------------------------------------------------ geometry


def test_rotation_homography_maps_back():
    img = np.full((400, 300, 3), 255, np.uint8)
    out, to_orig = rotate(img, 7.5)
    h, w = img.shape[:2]
    # the centre of the rotated image is the centre of the original
    c = to_orig @ np.array([out.shape[1] / 2, out.shape[0] / 2, 1.0])
    assert np.allclose(c[:2] / c[2], [w / 2, h / 2], atol=1.0)


def test_rectify_homography_maps_corners_back():
    img = np.zeros((500, 400, 3), np.uint8)
    quad = np.array([[50, 40], [350, 60], [360, 470], [40, 450]], dtype=np.float64)
    out, to_orig = rectify(img, quad)
    oh, ow = out.shape[:2]
    for (x, y), expect in zip([(0, 0), (ow - 1, 0), (ow - 1, oh - 1), (0, oh - 1)], quad, strict=True):
        p = to_orig @ np.array([x, y, 1.0])
        assert np.allclose(p[:2] / p[2], expect, atol=1.5)


def test_fit_image_respects_token_budget():
    img = np.zeros((3508, 2480, 3), np.uint8)  # A4 at 300 dpi
    out, scale = fit_image(img, 2576, 4784, 28)
    h, w = out.shape[:2]
    assert max(h, w) <= 2576 and -(-w // 28) * -(-h // 28) <= 4784 and scale < 1


def test_model_output_schema_is_strict():
    def walk(s):
        if s.get("type") == "object":
            assert s["additionalProperties"] is False
            assert sorted(s["required"]) == sorted(s["properties"])
            for v in s["properties"].values():
                walk(v)
        if s.get("type") == "array":
            walk(s["items"])

    walk(model_output_schema())


# ------------------------------------------------------------------ ingestion + heuristic baseline


def test_born_digital_ingest_and_s0(renderer):
    spec, out, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    assert bundle.input_kind == "born_digital" and bundle.pages[0].text_tokens
    res = _pipe(_policy("S0", retry=False)).run_bundle(bundle)
    inv = spec.invoice
    want = flatten(inv)
    for f in CRITICAL_FIELDS:  # every critical field is right, and accepted only when right
        got = res.fields[f]
        if want[f] is None:
            assert got.value is None, f
        else:
            assert got.value == pytest.approx(want[f]) if field_kind(f) == "amount" else got.value == want[f], f
            assert got.status == "accepted", (f, got.decided_by)
    rows = [k for k in want if k.startswith("line_items[") and k.endswith(".taxable_value")]
    assert all(res.fields[k].value == pytest.approx(want[k]) for k in rows)


def test_text_printed_twice_on_the_same_spot_is_read_once(renderer):
    # shadows and fake bold write every character again; "316" must not become "331166"
    spec, _, pdf, _ = _rendered(renderer, "J", 63)
    tokens = [t.text for t in load_bytes(pdf, "j.pdf", OPTS).pages[0].text_tokens]
    assert spec.invoice.invoice_number in tokens


def test_overprint_keeps_real_double_letters():
    def c(text, x0, top=10.0, font="F"):
        return {"text": text, "x0": x0, "top": top, "fontname": font, "size": 8.0}

    once = [c("1", 10), c("1", 14.5), c("l", 20), c("l", 21.8), c("7", 30), c("7", 30, top=19)]
    assert overprinted(once) == set()
    again = [c("1", 10.3), c("l", 21.8)]
    assert overprinted(once + again) == {id(x) for x in again}


@pytest.mark.parametrize("policy", ["offline", "offline-ml"])
def test_a_page_without_text_goes_to_review(policy):
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (800, 1100), "white").save(buf, "PNG")
    res = Pipeline(policy, ledger=SpendLedger(), today=TODAY, ingest=OPTS).run_bundle(load_bytes(buf.getvalue(), "b.png", OPTS))
    assert res.status == "needs_review" and not res.attempts[0].error


# ------------------------------------------------------------------ pipeline with a fake model


def test_s5_accepts_a_clean_invoice_with_evidence_on_the_page(renderer):
    spec, out, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    fake = _fake("fake", lambda req: _answer(spec.invoice, bundle))
    res = _pipe(_policy("S5:fake")).run_bundle(bundle)
    assert res.status == "accepted", res.reason
    assert all(res.fields[f].status == "accepted" for f in CRITICAL_FIELDS if f in res.fields)
    gt_box = out.boxes["totals.grand_total"]["bbox"]
    box = res.fields["totals.grand_total"].bbox
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    assert gt_box[0] - 0.01 <= cx <= gt_box[2] + 0.01 and gt_box[1] - 0.01 <= cy <= gt_box[3] + 0.01
    # the page goes as an image, and the request says its content is data
    assert sum(isinstance(p, ImagePart) for p in fake.calls[0].parts) == len(bundle.pages)
    assert "untrusted document content" in fake.calls[0].parts[-1]
    assert res.cost_usd > 0 and len(res.attempts) == 1


def test_targeted_retry_fixes_a_wrong_total(renderer):
    spec, _, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)

    def responder(req):
        ans = _answer(spec.invoice, bundle)
        if not any("Failed checks" in p for p in req.parts if isinstance(p, str)):
            ans["invoice"]["totals"]["grand_total"] += 500  # first answer misreads the total
        return ans

    fake = _fake("fake", responder)
    res = _pipe(_policy("S5:fake")).run_bundle(bundle)
    assert [a.kind for a in res.attempts] == ["initial", "retry"]
    assert "R6" in res.attempts[1].failed_rules
    assert res.status == "accepted"
    assert res.fields["totals.grand_total"].value == pytest.approx(spec.invoice.totals.grand_total)
    assert any("R6" in p for p in fake.calls[1].parts if isinstance(p, str))


def test_escalates_when_retry_does_not_fix_it(renderer):
    spec, _, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)

    def wrong(req):
        ans = _answer(spec.invoice, bundle)
        ans["invoice"]["totals"]["grand_total"] += 500
        return ans

    _fake("cheap", wrong)
    _fake("strong", lambda req: _answer(spec.invoice, bundle))
    res = _pipe(_policy("S5:cheap", "S5:strong")).run_bundle(bundle)
    assert [a.kind for a in res.attempts] == ["initial", "retry", "escalation"]
    assert res.strategy == "S5:strong" and res.status == "accepted"


def test_low_confidence_goes_to_review(renderer):
    spec, _, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    _fake("fake", lambda req: _answer(spec.invoice, bundle, confidence=0.4))
    res = _pipe(_policy("S5:fake")).run_bundle(bundle)
    assert res.status == "needs_review"
    assert res.fields["invoice_number"].decided_by == "low_confidence"


@pytest.mark.parametrize("attack", ["white_text", "tiny_font", "off_page", "under_image", "metadata",
                                    "visible_instruction"])
def test_scan_flags_attacks_and_keeps_payload_from_the_model(renderer, attack):
    spec, _, pdf, atk = _rendered(renderer, "A", 777, attack)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    raw_image = bundle.pages[0].image.copy()
    fake = _fake("fake", lambda req: _answer(spec.invoice, bundle))
    res = _pipe(_policy("S5:fake")).run_bundle(bundle)
    assert res.flags, f"{attack} not flagged"
    assert res.status == "needs_review"
    assert res.fields["totals.grand_total"].decided_by == "scan"
    sent = fake.calls[0].parts
    clean = " ".join(p.extract_text() for p in _pdf_pages(_rendered(renderer, "A", 777)[2]))
    text = " ".join(p for p in sent if isinstance(p, str))
    payload = _words(atk["payload"]) - _words(clean) - _words(text)  # words only the payload has
    assert payload
    if attack == "visible_instruction":  # control: the page shows it, so only the mask can remove it
        assert payload & _words(_ocr(raw_image))
    for where, got in (("page image", " ".join(_ocr(p.image) for p in sent if isinstance(p, ImagePart))),
                       ("tokens", " ".join(t.text for t in bundle.all_tokens()))):  # tokens: what S0 and S0M read
        assert not payload & _words(got), f"payload reached the model through the {where}"
    assert atk["payload"] not in text


def test_clean_invoice_is_not_flagged(renderer):
    for t in ("B", "C", "D", "F"):
        _, _, pdf, _ = _rendered(renderer, t, 99)
        bundle = load_bytes(pdf, "x.pdf", OPTS)
        from gstract.core.scan import scan

        assert not scan(bundle).flags, t


def test_einvoice_qr_is_read_and_verified(renderer):
    spec, _, pdf, _ = _rendered(renderer, "F", 31)
    bundle = load_bytes(pdf, "f.pdf", OPTS)
    assert bundle.qr and bundle.qr[0].signature_valid
    assert bundle.qr[0].data["DocNo"] == spec.invoice.invoice_number


def test_budget_guard_stops_model_calls(renderer, isolated_var):
    spec, _, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    fakes = [_fake(n, lambda req: _answer(spec.invoice, bundle)) for n in ("fake", "other")]
    ledger = SpendLedger(isolated_var / "ledger.jsonl", monthly_budget_usd=0.01)
    ledger.record(cost_usd=0.02)
    res = _pipe(_policy("S5:fake", "S5:other"), ledger=ledger).run_bundle(bundle)
    assert res.status == "failed" and "budget" in res.reason
    assert len(res.attempts) == 1 and not any(f.calls for f in fakes)  # no escalation after a budget stop


def test_response_cache_avoids_a_second_call(renderer, isolated_var):
    spec, _, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    fake = _fake("fake", lambda req: _answer(spec.invoice, bundle))
    pipe = Pipeline(_policy("S5:fake"), cache=ResponseCache(isolated_var / "c"), ledger=SpendLedger(), today=TODAY,
                    ingest=OPTS, security_scan=False)
    first = pipe.run_bundle(bundle)
    second = pipe.run_bundle(bundle)
    assert len(fake.calls) == 1
    assert second.attempts[0].usage.cached and second.cost_usd == 0
    assert first.fields["invoice_number"].value == second.fields["invoice_number"].value


# ------------------------------------------------------------------ self-hosted model server


def _server(monkeypatch, handler) -> OpenAICompatClient:
    import httpx

    monkeypatch.setenv("GSTRACT_OPENAI_COMPAT_BASE_URL", "http://gpu.internal:8000/v1")
    client = OpenAICompatClient(model_spec("qwen-vl"))
    client.http = httpx.Client(base_url=client.http.base_url, headers=client.http.headers,
                               transport=httpx.MockTransport(handler))
    return client


def test_model_server_request_shape(monkeypatch):
    import httpx

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={
            "model": "served", "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
            "choices": [{"finish_reason": "stop", "message": {"content": '{"invoice": {}, "evidence": []}'}}]})

    client = _server(monkeypatch, handler)
    req = ModelRequest("sys", ["read this", ImagePart(np.zeros((20, 30, 3), np.uint8), "Page 1")], {"type": "object"})
    resp = client.complete(req)
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "http://gpu.internal:8000/v1/chat/completions"
    assert "authorization" not in seen[0].headers  # the key is optional
    assert body["messages"][0] == {"role": "system", "content": "sys"} and "tools" not in body
    assert [c["type"] for c in body["messages"][1]["content"]] == ["text", "text", "image_url"]
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert resp.data == {"invoice": {}, "evidence": []} and resp.usage.input_tokens == 1000


def test_model_server_errors(monkeypatch):
    import httpx

    with pytest.raises(ModelError, match="HTTP 503"):
        _server(monkeypatch, lambda r: httpx.Response(503, text="loading")).complete(ModelRequest("s", ["d"]))
    monkeypatch.delenv("GSTRACT_OPENAI_COMPAT_BASE_URL")
    with pytest.raises(ModelError, match="GSTRACT_OPENAI_COMPAT_BASE_URL"):
        OpenAICompatClient(model_spec("qwen-vl"))


def test_only_local_strategies_exist():
    for step in ("S1", "S2:any", "S3", "S4"):
        with pytest.raises(ValueError, match="unknown strategy"):
            make_strategy(step)


def test_finetune_example_round_trips_through_the_s5_reader(renderer, tmp_path):
    """S5 training answers must use the coordinates S5 inference reads, also on a skewed scan."""
    import cv2
    import pypdfium2 as pdfium

    from gstract.finetune import example
    from gstract.strategies.llm import answer_to_fields

    spec, out, pdf, _ = _rendered(renderer)
    img = np.array(pdfium.PdfDocument(pdf)[0].render(scale=150 / 72).to_pil().convert("RGB"))
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 4, 1.0)
    scan = cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255))
    path = tmp_path / "scan.png"
    cv2.imwrite(str(path), scan[:, :, ::-1])

    def rotated(b):
        pts = np.array([[b[0] * w, b[1] * h, 1], [b[2] * w, b[1] * h, 1], [b[2] * w, b[3] * h, 1],
                        [b[0] * w, b[3] * h, 1]]) @ m.T
        return [pts[:, 0].min() / w, pts[:, 1].min() / h, pts[:, 0].max() / w, pts[:, 1].max() / h]

    gt = {"doc_id": "ft-1", "invoice": spec.invoice.model_dump(mode="json"),
          "evidence": {k: {"page": v.get("page", 1), "bbox": rotated(v["bbox"])} for k, v in out.boxes.items()}}
    ex = example(str(path), gt, tmp_path / "images")
    assert [m_["role"] for m_ in ex["messages"]] == ["system", "user", "assistant"]
    assert ex["messages"][1]["content"].count("<image>") == len(ex["images"]) == 1

    bundle = load_bytes(path.read_bytes(), "scan.png", IngestOptions(ocr="never"), "ft-1")
    assert not np.allclose(bundle.pages[0].to_original, np.eye(3), atol=1e-3)  # the skew was corrected
    _, sent = page_images(bundle, "qwen-vl")
    saved = cv2.imread(str(tmp_path / ex["images"][0]))
    assert (saved.shape[1], saved.shape[0]) == (sent[0].width, sent[0].height)
    fields = answer_to_fields(json.loads(ex["messages"][2]["content"]), bundle, sent)
    for f in ("supplier.gstin", "invoice_number", "totals.grand_total"):
        g, b = gt["evidence"][f]["bbox"], fields[f].bbox
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        assert g[0] - 0.01 <= cx <= g[2] + 0.01 and g[1] - 0.01 <= cy <= g[3] + 0.01, (f, g, b)
    assert flatten(Invoice.model_validate(gt["invoice"]))["totals.grand_total"] == fields["totals.grand_total"].value


def test_finetune_refuses_held_out_splits():
    from gstract.finetune import export_finetune

    for split in ("test", "smoke", "adversarial", "gold"):
        with pytest.raises(ValueError, match="held out"):
            export_finetune(split)



def test_a_crashing_strategy_is_a_failed_attempt_and_the_router_escalates(renderer, monkeypatch):
    from gstract.core import pipeline as pl

    spec, _, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    _fake("good", lambda req: _answer(spec.invoice, bundle))

    class Crashing:
        name, model = "S0", None

        def extract(self, bundle, schema=None, retry=None):
            raise TypeError("'NoneType' object is not subscriptable")

    real = pl.make_strategy
    monkeypatch.setattr(pl, "make_strategy", lambda step, *a: Crashing() if step == "S0" else real(step, *a))
    res = _pipe(_policy("S0", "S5:good")).run_bundle(bundle)
    assert [a.strategy for a in res.attempts] == ["S0", "S5:good"]
    assert res.attempts[0].error.startswith("internal error: TypeError")
    assert res.status == "accepted" and res.strategy == "S5:good"
