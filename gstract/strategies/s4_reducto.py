"""S4: Reducto's hosted extraction API, as the managed-service baseline.

Upload the original file, run /extract with our JSON schema and citations on, and map each cited box
(page fractions) to field evidence. Needs REDUCTO_API_KEY in the environment.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx

from gstract.core.bundle import DocumentBundle
from gstract.core.cache import ResponseCache, SpendLedger, cache_key
from gstract.result import FieldResult, StrategyOutput, Usage
from gstract.schema import flatten, json_schema_for_model, unflatten
from gstract.strategies.base import RetryHint
from gstract.strategies.llm import _flatten_raw, prompt

BASE_URL = "https://platform.reducto.ai"
VERSION = "s4.v1"


class Reducto:
    name = "S4"
    model = "reducto"

    def __init__(self, cache: ResponseCache | None = None, ledger: SpendLedger | None = None,
                 usd_per_credit: float | None = None, base_url: str | None = None, timeout_s: float = 180):
        self.cache = cache
        self.ledger = ledger
        # Price per credit depends on the plan; set REDUCTO_USD_PER_CREDIT to match yours.
        self.usd_per_credit = usd_per_credit if usd_per_credit is not None else float(
            os.environ.get("REDUCTO_USD_PER_CREDIT", "0.015"))
        self.base_url = base_url or os.environ.get("REDUCTO_BASE_URL", BASE_URL)
        self.timeout_s = timeout_s

    def extract(self, bundle: DocumentBundle, schema: dict | None = None,
                retry: RetryHint | None = None) -> StrategyOutput:
        key = cache_key(bundle.sha256, self.name, VERSION)
        hit = self.cache.get(key) if self.cache else None
        if hit:
            usage = Usage(**hit["usage"])
            usage.list_cost_usd = usage.list_cost_usd or usage.cost_usd
            usage.cost_usd, usage.calls, usage.cached = 0.0, 0, True
            return self._to_output(bundle, hit["result"], usage)
        api_key = os.environ.get("REDUCTO_API_KEY")
        if not api_key:
            return StrategyOutput(strategy=self.name, model=self.model, prompt_version=VERSION, fields={},
                                  error="REDUCTO_API_KEY is not set")
        data = bundle.metadata.get("raw_bytes")
        if data is None and bundle.metadata.get("path"):
            data = Path(bundle.metadata["path"]).read_bytes()
        if data is None:
            return StrategyOutput(strategy=self.name, model=self.model, prompt_version=VERSION, fields={},
                                  error="original file bytes not available")
        if self.ledger:
            self.ledger.check()
        t0 = time.monotonic()
        try:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout_s,
                              headers={"Authorization": f"Bearer {api_key}"}) as http:
                up = http.post("/upload", files={"file": (bundle.metadata.get("filename") or "invoice", data)})
                up.raise_for_status()
                file_id = up.json()["file_id"]
                body = {
                    "input": file_id,
                    "instructions": {"schema": schema or json_schema_for_model(with_evidence=False),
                                     "system_prompt": prompt("system.v1").split("Evidence:")[0].strip()},
                    "settings": {"citations": {"enabled": True, "numerical_confidence": True}},
                }
                r = http.post("/extract", json=body)
                r.raise_for_status()
                j = r.json()
        except (httpx.HTTPError, KeyError, ValueError) as e:
            return StrategyOutput(strategy=self.name, model=self.model, prompt_version=VERSION, fields={},
                                  usage=Usage(calls=1), error=f"reducto: {e}")
        credits = float((j.get("usage") or {}).get("credits") or 0)
        usage = Usage(calls=1, latency_ms=int((time.monotonic() - t0) * 1000),
                      cost_usd=round(credits * self.usd_per_credit, 6))
        usage.list_cost_usd = usage.cost_usd
        result = j.get("result")
        if isinstance(result, list):  # older responses wrap the object in a list
            result = result[0] if result else {}
        if self.ledger and usage.cost_usd:
            self.ledger.record(document=bundle.document_id, sha256=bundle.sha256, strategy=self.name, model=self.model,
                               prompt_version=VERSION, credits=credits, cost_usd=usage.cost_usd)
        if self.cache:
            self.cache.put(key, {"result": result, "usage": usage.model_dump()})
        return self._to_output(bundle, result, usage)

    def _to_output(self, bundle: DocumentBundle, result: Any, usage: Usage) -> StrategyOutput:
        values, cites = _split_citations(result or {})
        inv = unflatten(_flatten_raw(values))
        fields: dict[str, FieldResult] = {}
        for path, value in flatten(inv).items():
            fr = FieldResult(value=value, confidence=0.9 if value is not None else 1.0)
            c = cites.get(path)
            if c and value is not None:
                bbox = c.get("bbox") or {}
                page = bbox.get("original_page") or bbox.get("page")
                if page and all(k in bbox for k in ("left", "top", "width", "height")):
                    fr.page = int(page)
                    fr.bbox = [round(bbox["left"], 4), round(bbox["top"], 4), round(bbox["left"] + bbox["width"], 4),
                               round(bbox["top"] + bbox["height"], 4)]
                gc = c.get("granular_confidence") or {}
                conf = gc.get("extract_confidence")
                if isinstance(conf, (int, float)):
                    fr.confidence = float(conf)
                elif c.get("confidence") == "low":
                    fr.confidence = 0.5
            fields[path] = fr
        return StrategyOutput(strategy=self.name, model=self.model, prompt_version=VERSION, fields=fields, usage=usage)


def _split_citations(obj: Any, path: str = "") -> tuple[Any, dict[str, dict]]:
    """Reducto returns each leaf as {value, citations: [...]}; split into plain values and path -> first citation."""
    cites: dict[str, dict] = {}
    if isinstance(obj, dict) and "value" in obj and "citations" in obj:
        cs = obj.get("citations") or []
        if cs and path:
            cites[path] = cs[0]
        return obj["value"], cites
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else k
            out[k], c = _split_citations(v, sub)
            cites.update(c)
        return out, cites
    if isinstance(obj, list):
        out_l = []
        for i, v in enumerate(obj):
            val, c = _split_citations(v, f"{path}[{i}]")
            out_l.append(val)
            cites.update(c)
        return out_l, cites
    return obj, cites
