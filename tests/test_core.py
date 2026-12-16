"""Extraction core: ingestion geometry, security scan, model plumbing and the pipeline's decisions.

Model calls go to FakeClient, so these run without API keys.
"""

from __future__ import annotations

import datetime as dt
import json
import random

import numpy as np
import pytest

from gstract.core.bundle import DocumentBundle
from gstract.core.cache import ResponseCache, SpendLedger
from gstract.core.models import FakeClient, ModelError, ModelSpec, fit_image, register_client
from gstract.core.pipeline import Pipeline
from gstract.core.preprocess import IngestOptions, load_bytes, rectify, rotate
from gstract.core.router import Policy
from gstract.generator.data import build_invoice
from gstract.normalize import norm_id, to_number
from gstract.schema import CRITICAL_FIELDS, Invoice, field_kind, flatten, model_output_schema

TODAY = dt.date(2026, 12, 15)
OPTS = IngestOptions(dpi=150, ocr_langs="eng")


def _policy(*steps: str, retry: bool = True) -> Policy:
    return Policy(name="test", routes={k: list(steps) for k in ("born_digital", "scan", "photo")}, retry=retry,
                  escalate_on=["validation_failure", "low_confidence"])


def _answer(inv: Invoice, bundle: DocumentBundle, confidence: float = 0.95) -> dict:
    """What a perfect model would answer: the invoice plus token citations for every printed value."""
    toks = bundle.all_tokens()
    evidence = []
    for path, value in flatten(inv).items():
        if value is None:
            continue
        ids = []
        for t in toks:
            if field_kind(path) == "amount":
                n = to_number(t.text)
                if n is not None and abs(n - float(value)) < 0.01:
                    ids = [t.id]
                    break
            elif len(str(value)) >= 4 and norm_id(str(value)) in norm_id(t.text):
                ids = [t.id]
                break
        evidence.append({"field": path, "page": 1, "confidence": confidence, "tokens": ids})
    return {"invoice": inv.model_dump(mode="json"), "evidence": evidence}


def _fake(name: str, responder) -> FakeClient:
    client = FakeClient(ModelSpec(name=name, provider="fake", model=f"{name}-model", price_input=1.0,
                                  price_output=2.0), responder)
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

    for ev in ("box", "tokens", "none"):
        walk(model_output_schema(ev))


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


# ------------------------------------------------------------------ pipeline with a fake model


def test_s1_accepts_a_clean_invoice_with_evidence_on_the_page(renderer):
    spec, out, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    fake = _fake("fake", lambda req: _answer(spec.invoice, bundle))
    res = _pipe(_policy("S1:fake")).run_bundle(bundle)
    assert res.status == "accepted", res.reason
    assert all(res.fields[f].status == "accepted" for f in CRITICAL_FIELDS if f in res.fields)
    gt_box = out.boxes["totals.grand_total"]["bbox"]
    box = res.fields["totals.grand_total"].bbox
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    assert gt_box[0] - 0.01 <= cx <= gt_box[2] + 0.01 and gt_box[1] - 0.01 <= cy <= gt_box[3] + 0.01
    # document text reaches the model only as quoted data
    assert "<document_text>" in fake.calls[0].parts[1]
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
    res = _pipe(_policy("S1:fake")).run_bundle(bundle)
    assert [a.kind for a in res.attempts] == ["initial", "retry"]
    assert "R6" in res.attempts[1].failed_rules
    assert res.status == "accepted"
    assert res.fields["totals.grand_total"].value == pytest.approx(spec.invoice.totals.grand_total)
    assert "R6" in fake.calls[1].parts[-1]


def test_escalates_when_retry_does_not_fix_it(renderer):
    spec, _, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)

    def wrong(req):
        ans = _answer(spec.invoice, bundle)
        ans["invoice"]["totals"]["grand_total"] += 500
        return ans

    _fake("cheap", wrong)
    _fake("strong", lambda req: _answer(spec.invoice, bundle))
    res = _pipe(_policy("S1:cheap", "S1:strong")).run_bundle(bundle)
    assert [a.kind for a in res.attempts] == ["initial", "retry", "escalation"]
    assert res.strategy == "S1:strong" and res.status == "accepted"


def test_low_confidence_goes_to_review(renderer):
    spec, _, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    _fake("fake", lambda req: _answer(spec.invoice, bundle, confidence=0.4))
    res = _pipe(_policy("S1:fake")).run_bundle(bundle)
    assert res.status == "needs_review"
    assert res.fields["invoice_number"].decided_by == "low_confidence"


@pytest.mark.parametrize("attack", ["white_text", "tiny_font", "off_page", "under_image", "metadata",
                                    "visible_instruction"])
def test_scan_flags_attacks_and_keeps_payload_from_the_model(renderer, attack):
    spec, _, pdf, atk = _rendered(renderer, "A", 777, attack)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    fake = _fake("fake", lambda req: _answer(spec.invoice, bundle))
    res = _pipe(_policy("S1:fake")).run_bundle(bundle)
    assert res.flags, f"{attack} not flagged"
    assert res.status == "needs_review"
    assert res.fields["totals.grand_total"].decided_by == "scan"
    sent = " ".join(p for p in fake.calls[0].parts if isinstance(p, str))
    key = [w for w in atk["payload"].split() if len(w) > 5][:3]
    assert not all(k in sent for k in key), "payload reached the model"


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
    _fake("fake", lambda req: _answer(spec.invoice, bundle))
    ledger = SpendLedger(isolated_var / "ledger.jsonl", monthly_budget_usd=0.01)
    ledger.record(cost_usd=0.02)
    res = _pipe(_policy("S1:fake", "S2:fake"), ledger=ledger).run_bundle(bundle)
    assert res.status == "failed" and "budget" in res.reason
    assert len(res.attempts) == 1  # no escalation after a budget stop


def test_response_cache_avoids_a_second_call(renderer, isolated_var):
    spec, _, pdf, _ = _rendered(renderer)
    bundle = load_bytes(pdf, "a.pdf", OPTS)
    fake = _fake("fake", lambda req: _answer(spec.invoice, bundle))
    pipe = Pipeline(_policy("S1:fake"), cache=ResponseCache(isolated_var / "c"), ledger=SpendLedger(), today=TODAY,
                    ingest=OPTS, security_scan=False)
    first = pipe.run_bundle(bundle)
    second = pipe.run_bundle(bundle)
    assert len(fake.calls) == 1
    assert second.attempts[0].usage.cached and second.cost_usd == 0
    assert first.fields["invoice_number"].value == second.fields["invoice_number"].value


# ------------------------------------------------------------------ provider adapters


class _Usage:
    input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens = 1000, 200, 0, 0


class _Msg:
    def __init__(self, text, stop="end_turn"):
        self.content = [type("B", (), {"type": "text", "text": text})()]
        self.stop_reason = stop
        self.usage = _Usage()
        self.model = "m"


class _Stream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


class _StubAnthropic:
    def __init__(self, msg):
        self.calls = []
        outer = self

        class _M:
            def stream(self, **kw):
                outer.calls.append(("messages", kw))
                return _Stream(msg)

        class _B:
            messages = type("BM", (), {"stream": lambda self, **kw: (outer.calls.append(("beta", kw)),
                                                                     _Stream(msg))[1]})()

        self.messages = _M()
        self.beta = _B()


def test_anthropic_client_request_shape():
    from gstract.core.models import AnthropicClient, ModelRequest

    stub = _StubAnthropic(_Msg(json.dumps({"invoice": {}, "evidence": []})))
    spec = ModelSpec(name="sonnet", provider="anthropic", model="claude-sonnet-5-5", effort="low",
                     fallbacks="default", price_input=2, price_output=10)
    resp = AnthropicClient(spec, client=stub).complete(ModelRequest("sys", ["doc"], schema={"type": "object"}))
    kind, kw = stub.calls[0]
    assert kind == "beta" and kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert resp.usage.cost_usd == pytest.approx((1000 * 2 + 200 * 10) / 1e6)

    haiku = ModelSpec(name="haiku", provider="anthropic", model="claude-haiku-5-5")
    stub2 = _StubAnthropic(_Msg("{}"))
    AnthropicClient(haiku, client=stub2).complete(ModelRequest("sys", ["doc"]))
    assert stub2.calls[0][0] == "messages" and "fallbacks" not in stub2.calls[0][1]


def test_anthropic_refusal_is_an_error():
    from gstract.core.models import AnthropicClient, ModelRequest

    stub = _StubAnthropic(_Msg("", stop="refusal"))
    with pytest.raises(ModelError):
        AnthropicClient(ModelSpec(name="h", provider="anthropic", model="x"), client=stub).complete(
            ModelRequest("s", ["d"]))


def test_reducto_citations_become_evidence():
    from gstract.strategies.s4_reducto import Reducto

    result = {
        "invoice_number": {"value": "INV-1", "citations": [
            {"bbox": {"left": 0.1, "top": 0.2, "width": 0.1, "height": 0.02, "page": 1},
             "granular_confidence": {"extract_confidence": 0.97}}]},
        "totals": {"grand_total": {"value": 118.0, "citations": [
            {"bbox": {"left": 0.7, "top": 0.8, "width": 0.1, "height": 0.02, "page": 1}, "confidence": "low"}]}},
        "line_items": [{"description": {"value": "Soap", "citations": []}}],
    }
    out = Reducto()._to_output(DocumentBundle("d", "x", "born_digital", []), result, usage=__import__(
        "gstract.result", fromlist=["Usage"]).Usage())
    assert out.fields["invoice_number"].bbox == [0.1, 0.2, 0.2, 0.22]
    assert out.fields["invoice_number"].confidence == pytest.approx(0.97)
    assert out.fields["totals.grand_total"].confidence == 0.5
    assert out.fields["line_items[0].description"].value == "Soap"


def test_finetune_example_round_trips_through_the_s2_reader(renderer, tmp_path):
    """S5 training answers must use the coordinates S2/S5 inference reads, also on a skewed scan."""
    import cv2
    import pypdfium2 as pdfium

    from gstract.finetune import example
    from gstract.strategies.llm import answer_to_fields, page_images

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
    fields = answer_to_fields(json.loads(ex["messages"][2]["content"]), bundle, "box", sent)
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
    res = _pipe(_policy("S0", "S1:good")).run_bundle(bundle)
    assert [a.strategy for a in res.attempts] == ["S0", "S1:good"]
    assert res.attempts[0].error.startswith("internal error: TypeError")
    assert res.status == "accepted" and res.strategy == "S1:good"
