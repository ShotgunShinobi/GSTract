"""Shared machinery for model-backed strategies: prompts, caching, metering, and mapping evidence back to the page."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from gstract.core import telemetry
from gstract.core.bundle import DocumentBundle
from gstract.core.cache import ResponseCache, SpendLedger, cache_key
from gstract.core.models import (
    ImagePart,
    ModelError,
    ModelRequest,
    ModelResponse,
    fit_image,
    get_client,
    model_spec,
)
from gstract.result import FieldResult, StrategyOutput, Usage
from gstract.schema import Invoice, flatten, unflatten
from gstract.strategies.base import RetryHint

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_CONFIDENCE = 0.5


@lru_cache(maxsize=32)
def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8").strip()


def prompt_version(strategy: str, *names: str, schema: dict | None = None) -> str:
    h = hashlib.sha256()
    for n in names:
        h.update(prompt(n).encode())
    if schema:
        h.update(json.dumps(schema, sort_keys=True).encode())
    return f"{strategy.lower()}.v1+{h.hexdigest()[:8]}"


@dataclass
class SentImage:
    page: int
    width: int
    height: int


def page_images(bundle: DocumentBundle, model: str) -> tuple[list[ImagePart], list[SentImage]]:
    spec = model_spec(model)
    parts, sent = [], []
    for p in bundle.pages:
        img, _ = fit_image(p.image, spec.image_max_edge, spec.image_max_tokens, spec.image_patch)
        h, w = img.shape[:2]
        parts.append(ImagePart(img, f"Page {p.index} image ({w} x {h} pixels):"))
        sent.append(SentImage(p.index, w, h))
    return parts, sent


def crop_parts(bundle: DocumentBundle, prev: StrategyOutput, fields: list[str], model: str) -> list[ImagePart]:
    """Upscaled crops around the previous evidence of the failing fields (or the page band they sit in)."""
    spec = model_spec(model)
    out: list[ImagePart] = []
    seen: set[tuple] = set()
    for f in fields:
        fr = prev.fields.get(f)
        if not fr or not fr.bbox or not fr.page:
            continue
        page = bundle.pages[fr.page - 1]
        box = _to_processed(page, fr.bbox)
        x0, y0, x1, y1 = box
        pad_x, pad_y = 0.15, 0.04
        key = (fr.page, round(y0, 2))
        if key in seen:
            continue
        seen.add(key)
        h, w = page.image.shape[:2]
        cx0, cy0 = max(0, int((x0 - pad_x) * w)), max(0, int((y0 - pad_y) * h))
        cx1, cy1 = min(w, int((x1 + pad_x) * w)), min(h, int((y1 + pad_y) * h))
        crop = page.image[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            continue
        scale = min(3.0, 1200 / max(crop.shape[:2]))
        if scale > 1:
            from PIL import Image

            crop = np.asarray(Image.fromarray(crop).resize((int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                                                            Image.Resampling.LANCZOS))
        crop, _ = fit_image(crop, spec.image_max_edge, spec.image_max_tokens // 2, spec.image_patch)
        out.append(ImagePart(crop, f"Close-up of page {fr.page} around {f} (for reading only; give evidence "
                                   f"boxes in the full-page image):"))
        if len(out) >= 4:
            break
    return out


def _to_processed(page, bbox_orig: list[float]) -> tuple[float, float, float, float]:
    """Inverse of Page.box_to_original (approximate: maps the corners back)."""
    import cv2

    ow, oh = page.original_size or page.size
    w, h = page.size
    x0, y0, x1, y1 = bbox_orig
    pts = np.array([[x0 * ow, y0 * oh], [x1 * ow, y0 * oh], [x1 * ow, y1 * oh], [x0 * ow, y1 * oh]],
                   dtype=np.float64).reshape(-1, 1, 2)
    inv = np.linalg.inv(page.to_original)
    q = cv2.perspectiveTransform(pts, inv).reshape(-1, 2)
    return (float(q[:, 0].min() / w), float(q[:, 1].min() / h), float(q[:, 0].max() / w), float(q[:, 1].max() / h))


def retry_text(hint: RetryHint) -> str:
    lines = [prompt("retry.v1")]
    for o in hint.failed:
        names = ", ".join(o.fields) if o.fields else "(document level)"
        lines.append(f"- {o.rule}: {o.detail} [fields: {names}]")
    prev = {"invoice": hint.previous.invoice().model_dump(mode="json")}
    lines.append("\nYour previous answer:\n" + json.dumps(prev, ensure_ascii=False))
    return "\n".join(lines)


def call_model(model: str, req: ModelRequest, bundle: DocumentBundle, strategy: str, version: str,
               cache: ResponseCache | None, ledger: SpendLedger | None) -> tuple[ModelResponse, bool]:
    """Cached, budget-guarded, metered model call. Returns (response, from_cache)."""
    spec = model_spec(model)
    key = cache_key(bundle.sha256, strategy, spec.model, version, req.fingerprint())
    if cache:
        hit = cache.get(key)
        if hit:
            u = Usage(**hit["usage"])
            u.list_cost_usd = u.list_cost_usd or u.cost_usd
            u.cost_usd, u.calls, u.cached = 0.0, 0, True
            return ModelResponse(hit["text"], hit["data"], u, hit.get("model_served"), hit.get("stop_reason")), True
    if ledger:
        ledger.check()
    with telemetry.span("gstract.model_call", model=spec.model, strategy=strategy, prompt_version=version,
                        images=sum(isinstance(p, ImagePart) for p in req.parts)) as sp:
        try:
            resp = get_client(model).complete(req)
        except ModelError:
            raise
        except Exception as e:  # network/server errors become strategy errors, not crashes
            raise ModelError(f"{type(e).__name__}: {e}") from e
        telemetry.set_attrs(sp, input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
                            cost_usd=resp.usage.cost_usd, model_served=resp.model_served or "",
                            stop_reason=resp.stop_reason or "")
    resp.usage.list_cost_usd = resp.usage.cost_usd
    if ledger and resp.usage.cost_usd:
        ledger.record(document=bundle.document_id, sha256=bundle.sha256, strategy=strategy, model=spec.model,
                      prompt_version=version, input_tokens=resp.usage.input_tokens,
                      output_tokens=resp.usage.output_tokens, cost_usd=resp.usage.cost_usd)
    if cache and resp.data is not None:
        cache.put(key, {"text": resp.text, "data": resp.data, "usage": resp.usage.model_dump(),
                        "model_served": resp.model_served, "stop_reason": resp.stop_reason})
    return resp, False


def answer_to_fields(data: Any, bundle: DocumentBundle, sent: list[SentImage]) -> dict[str, FieldResult]:
    """Model JSON -> per-field results with evidence boxes in original-page fractions."""
    if not isinstance(data, dict):
        raise ValueError("model did not return a JSON object")
    raw_inv = data.get("invoice", data)
    inv = unflatten(_flatten_raw(raw_inv)) if isinstance(raw_inv, dict) else Invoice()
    values = flatten(inv)
    ev_by_field: dict[str, dict] = {}
    for e in data.get("evidence") or []:
        if isinstance(e, dict) and isinstance(e.get("field"), str):
            ev_by_field.setdefault(_norm_path(e["field"]), e)
    sent_by_page = {s.page: s for s in sent}
    out: dict[str, FieldResult] = {}
    for path, value in values.items():
        e = ev_by_field.get(path)
        fr = FieldResult(value=value, confidence=DEFAULT_CONFIDENCE if value is not None else 1.0)
        if e is not None and value is not None:
            with contextlib.suppress(TypeError, ValueError):
                fr.confidence = float(np.clip(float(e.get("confidence", DEFAULT_CONFIDENCE)), 0, 1))
            page_no = e.get("page") if isinstance(e.get("page"), int) else None
            if isinstance(e.get("box"), list) and len(e["box"]) == 4 and page_no in sent_by_page:
                s = sent_by_page[page_no]
                x0, y0, x1, y1 = (float(v) for v in e["box"])
                frac = (min(x0, x1) / s.width, min(y0, y1) / s.height, max(x0, x1) / s.width, max(y0, y1) / s.height)
                page = bundle.pages[page_no - 1]
                fr.page, fr.bbox = page_no, page.box_to_original(frac)
            elif page_no:
                fr.page = page_no
        out[path] = fr
    return out


_PATH_FIX = re.compile(r"line_items\.(\d+)\.")


def _norm_path(p: str) -> str:
    p = p.strip().replace("lineItems", "line_items")
    return _PATH_FIX.sub(r"line_items[\1].", p)


def _flatten_raw(inv: dict) -> dict[str, Any]:
    """Accept the nested model answer and produce the flat path -> value map unflatten() expects."""
    out: dict[str, Any] = {}
    for k, v in inv.items():
        if k in ("supplier", "recipient", "totals") and isinstance(v, dict):
            for kk, vv in v.items():
                out[f"{k}.{kk}"] = _leaf(vv)
        elif k == "line_items" and isinstance(v, list):
            for i, li in enumerate(v):
                if isinstance(li, dict):
                    for kk, vv in li.items():
                        out[f"line_items[{i}].{kk}"] = _leaf(vv)
        else:
            out[k] = _leaf(v)
    return out


def _leaf(v: Any) -> Any:
    if isinstance(v, dict) and "value" in v:
        return v["value"]
    if isinstance(v, str) and not v.strip():
        return None
    return v


def build_output(strategy: str, model: str | None, version: str, fields: dict[str, FieldResult], usage: Usage,
                 raw: Any = None, error: str | None = None) -> StrategyOutput:
    spec_model = model_spec(model).model if model else None
    return StrategyOutput(strategy=strategy, model=spec_model, prompt_version=version, fields=fields, usage=usage,
                          raw_response=raw, error=error)


def merge_retry(prev: StrategyOutput, new: StrategyOutput, fields: list[str]) -> StrategyOutput:
    """Keep the retry's answer for the failing fields only, unless the line items changed shape."""
    n_prev = len(prev.invoice().line_items)
    n_new = len(new.invoice().line_items)
    if n_prev != n_new or not fields:
        return new
    merged = dict(prev.fields)
    for f in fields:
        if f in new.fields:
            merged[f] = new.fields[f]
    return new.model_copy(update={"fields": merged})
