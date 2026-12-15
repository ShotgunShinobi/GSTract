"""S3: page image plus OCR words with ids. The model reads the image but must cite OCR words.

Citations give exact boxes, and an answer that disagrees with the words it cites loses confidence,
which is what sends a misread to review instead of through.
"""

from __future__ import annotations

from gstract.core.bundle import DocumentBundle
from gstract.core.cache import ResponseCache, SpendLedger
from gstract.core.models import ModelError, ModelRequest
from gstract.result import StrategyOutput, Usage
from gstract.strategies.base import RetryHint
from gstract.strategies.llm import (
    answer_to_fields,
    build_output,
    call_model,
    crop_parts,
    merge_retry,
    output_schema,
    page_images,
    prompt,
    prompt_version,
    retry_text,
    wrap_document,
)


class Hybrid:
    name = "S3"

    def __init__(self, model: str = "haiku", cache: ResponseCache | None = None, ledger: SpendLedger | None = None):
        self.model = model
        self.cache = cache
        self.ledger = ledger

    def extract(self, bundle: DocumentBundle, schema: dict | None = None,
                retry: RetryHint | None = None) -> StrategyOutput:
        schema = schema or output_schema("tokens")
        version = prompt_version(self.name, "system.v1", "s3_hybrid.v1", "retry.v1", schema=schema)
        images, _ = page_images(bundle, self.model)
        parts: list = [prompt("s3_hybrid.v1"), *images, wrap_document(bundle.layout_text(with_ids=True))]
        if retry:
            if retry.crops:
                parts.extend(crop_parts(bundle, retry.previous, retry.fields, self.model))
            parts.append(retry_text(retry))
        req = ModelRequest(system=prompt("system.v1"), parts=parts, schema=schema)
        try:
            resp, _ = call_model(self.model, req, bundle, self.name, version, self.cache, self.ledger)
            fields = answer_to_fields(resp.data, bundle, "tokens", check_tokens=True)
        except (ModelError, ValueError) as e:
            return build_output(self.name, self.model, version, {}, Usage(calls=1), error=str(e))
        out = build_output(self.name, self.model, version, fields, resp.usage, raw=resp.data)
        return merge_retry(retry.previous, out, retry.fields) if retry else out
