"""Extraction output: the invoice schema with value, confidence, evidence box and status per field."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from gstract.schema import Invoice, flatten, unflatten

FieldStatus = Literal["accepted", "needs_review", "rejected"]
RuleStatus = Literal["pass", "fail", "skip"]
DocStatus = Literal["accepted", "needs_review", "failed"]


class FieldResult(BaseModel):
    value: Any = None
    confidence: float = 0.0
    page: int | None = None
    bbox: list[float] | None = None  # page fractions (x0, y0, x1, y1)
    status: FieldStatus = "accepted"
    decided_by: str | None = None  # rule id, "low_confidence", "scan" or "schema"


class RuleOutcome(BaseModel):
    rule: str
    status: RuleStatus
    fields: list[str] = Field(default_factory=list)
    detail: str = ""


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0  # actually spent (0 on a cache hit)
    list_cost_usd: float = 0.0  # what the call costs uncached: the number the benchmark reports
    latency_ms: int = 0
    calls: int = 0
    cached: bool = False

    def add(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=round(self.cost_usd + other.cost_usd, 6),
            list_cost_usd=round(self.list_cost_usd + other.list_cost_usd, 6),
            latency_ms=self.latency_ms + other.latency_ms,
            calls=self.calls + other.calls,
            cached=self.cached and other.cached,
        )


class Attempt(BaseModel):
    """One strategy attempt: the first try, a targeted retry or an escalation."""

    strategy: str
    model: str | None
    prompt_version: str
    kind: Literal["initial", "retry", "escalation"] = "initial"
    failed_rules: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    error: str | None = None


class StrategyOutput(BaseModel):
    """What a strategy returns before validation decides statuses."""

    strategy: str
    model: str | None
    prompt_version: str
    fields: dict[str, FieldResult]
    usage: Usage = Field(default_factory=Usage)
    raw_response: Any = None
    error: str | None = None

    def invoice(self) -> Invoice:
        return unflatten({k: v.value for k, v in self.fields.items()})


class ExtractionResult(BaseModel):
    document_id: str
    strategy: str
    model: str | None
    prompt_version: str
    status: DocStatus
    reason: str = ""
    fields: dict[str, FieldResult]
    validation: list[RuleOutcome] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    attempts: list[Attempt] = Field(default_factory=list)
    cost_usd: float = 0.0
    list_cost_usd: float = 0.0
    latency_ms: int = 0
    pages: int = 1

    def invoice(self) -> Invoice:
        return unflatten({k: v.value for k, v in self.fields.items()})

    def public_json(self) -> dict:
        """The API output format from the design doc."""
        return self.model_dump(mode="json")


def fields_from_invoice(inv: Invoice, confidence: float = 1.0) -> dict[str, FieldResult]:
    return {k: FieldResult(value=v, confidence=confidence) for k, v in flatten(inv).items()}
