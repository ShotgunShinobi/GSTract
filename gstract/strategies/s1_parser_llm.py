"""S1: parse the document to text (PDF text layer, OCR, or Docling), then a text-only model call.

Cheapest model route for born-digital PDFs. Answers cite the ids of the words they came from, so each
field gets a box on the page without asking the model for coordinates.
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
    merge_retry,
    output_schema,
    prompt,
    prompt_version,
    retry_text,
    wrap_document,
)


class ParserLLM:
    name = "S1"

    def __init__(self, model: str = "haiku", parser: str = "layout", cache: ResponseCache | None = None,
                 ledger: SpendLedger | None = None):
        self.model = model
        self.parser = parser  # layout (built-in) | docling (optional extra)
        self.cache = cache
        self.ledger = ledger

    def _text(self, bundle: DocumentBundle) -> tuple[str, str]:
        if self.parser == "docling":
            text = docling_markdown(bundle)
            if text:
                return text, "none"
        return bundle.layout_text(with_ids=True), "tokens"

    def extract(self, bundle: DocumentBundle, schema: dict | None = None,
                retry: RetryHint | None = None) -> StrategyOutput:
        text, evidence = self._text(bundle)
        schema = schema or output_schema(evidence)
        version = prompt_version(self.name, "system.v1", "s1_text.v1", "retry.v1", schema=schema)
        parts: list = [prompt("s1_text.v1") if evidence == "tokens" else "Below is the invoice text.",
                       wrap_document(text)]
        if retry:
            parts.append(retry_text(retry))
        req = ModelRequest(system=prompt("system.v1"), parts=parts, schema=schema)
        try:
            resp, _ = call_model(self.model, req, bundle, self.name, version, self.cache, self.ledger)
            fields = answer_to_fields(resp.data, bundle, evidence)
        except (ModelError, ValueError) as e:
            return build_output(self.name, self.model, version, {}, Usage(calls=1), error=str(e))
        out = build_output(self.name, self.model, version, fields, resp.usage, raw=resp.data)
        return merge_retry(retry.previous, out, retry.fields) if retry else out


def docling_markdown(bundle: DocumentBundle) -> str | None:
    """Docling conversion of the original PDF (optional dependency: pip install '.[docling]')."""
    src = bundle.metadata.get("path")
    if not src:
        return None
    try:
        from docling.document_converter import DocumentConverter
    except ImportError:
        return None
    result = DocumentConverter().convert(src)
    return result.document.export_to_markdown()
