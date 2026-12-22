"""The extraction pipeline: ingest -> security scan -> route -> extract -> validate -> retry / escalate -> decide.

Each field ends accepted, needs_review or rejected, with the rule (or reason) that decided it.
A document flagged by the security scan is never accepted automatically.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gstract.core import telemetry
from gstract.core.bundle import DocumentBundle
from gstract.core.cache import ResponseCache, SpendLedger
from gstract.core.preprocess import IngestOptions, load_bytes
from gstract.core.router import Policy, get_policy, route
from gstract.core.scan import scan
from gstract.result import (
    Attempt,
    DocStatus,
    ExtractionResult,
    FieldResult,
    RuleOutcome,
    StrategyOutput,
    Usage,
)
from gstract.rules import RULES_BY_ID, RuleContext, run_rules
from gstract.schema import CRITICAL_FIELDS
from gstract.settings import settings
from gstract.strategies import RetryHint, make_strategy

# Critical fields that every invoice prints; missing ones go to review.
REQUIRED_FIELDS = ["invoice_number", "invoice_date", "supplier.gstin", "totals.grand_total"]


@dataclass
class Candidate:
    output: StrategyOutput
    outcomes: list[RuleOutcome]
    step: str

    @property
    def failed(self) -> list[RuleOutcome]:
        return [o for o in self.outcomes if o.status == "fail"]

    def rank(self) -> tuple:
        hard = sum(1 for o in self.failed if RULES_BY_ID.get(o.rule) and RULES_BY_ID[o.rule].hard)
        crit = [self.output.fields[f].confidence for f in CRITICAL_FIELDS
                if f in self.output.fields and self.output.fields[f].value is not None]
        return (-hard, -len(self.failed), sum(crit) / len(crit) if crit else 0.0)


log = logging.getLogger(__name__)

def _extract(strat: Any, step: str, bundle: DocumentBundle, retry: RetryHint | None = None) -> StrategyOutput:
    """Run one attempt. A bug inside a strategy becomes a failed attempt, so the router can still escalate."""
    with telemetry.span("gstract.extract", step=step, retry=retry is not None) as sp:
        try:
            out = strat.extract(bundle, retry=retry) if retry else strat.extract(bundle)
        except Exception as e:
            log.exception("strategy %s crashed on %s", step, bundle.document_id)
            out = StrategyOutput(strategy=step.split(":")[0], model=None, prompt_version="", fields={},
                                 error=f"internal error: {type(e).__name__}: {e}")
        telemetry.set_attrs(sp, error=bool(out.error), model=out.model or "", cost_usd=out.usage.cost_usd)
        return out


class Pipeline:
    def __init__(self, policy: str | Policy | None = None, cache: ResponseCache | None = None,
                 ledger: SpendLedger | None = None, today: dt.date | None = None,
                 confidence_threshold: float | None = None, ingest: IngestOptions | None = None,
                 security_scan: bool = True):
        s = settings()
        self.policy = policy if isinstance(policy, Policy) else get_policy(policy or s.default_policy)
        self.cache = cache if cache is not None else ResponseCache()
        self.ledger = ledger if ledger is not None else SpendLedger()
        self.today = today
        self.threshold = s.confidence_threshold if confidence_threshold is None else confidence_threshold
        self.ingest = ingest or IngestOptions.from_settings()
        self.security_scan = security_scan

    @classmethod
    def from_config(cls, policy: str | None = None, **kw) -> Pipeline:
        return cls(policy, **kw)

    # ------------------------------------------------------------------ entry points

    def run_file(self, path: str | Path, document_id: str | None = None) -> ExtractionResult:
        p = Path(path)
        return self.run_bytes(p.read_bytes(), p.name, document_id or p.stem, source_path=str(p))

    def run_bytes(self, data: bytes, filename: str = "", document_id: str | None = None,
                  source_path: str | None = None) -> ExtractionResult:
        t0 = time.monotonic()
        bundle = load_bytes(data, filename, self.ingest, document_id)
        bundle.metadata["raw_bytes"] = data
        if source_path:
            bundle.metadata["path"] = source_path
        result = self.run_bundle(bundle)
        result.latency_ms = int((time.monotonic() - t0) * 1000)
        return result

    # ------------------------------------------------------------------ core

    def run_bundle(self, bundle: DocumentBundle) -> ExtractionResult:
        with telemetry.span("gstract.pipeline", document_id=bundle.document_id, policy=self.policy.name,
                            pages=len(bundle.pages), input_kind=bundle.input_kind) as sp:
            result = self._run(bundle)
            telemetry.set_attrs(sp, status=result.status, strategy=result.strategy, attempts=len(result.attempts),
                                flags=len(result.flags), cost_usd=result.cost_usd)
            return result

    def _run(self, bundle: DocumentBundle) -> ExtractionResult:
        t0 = time.monotonic()
        if self.security_scan:
            scan(bundle)
        ctx = RuleContext(today=self.today or dt.date.today(), qr=bundle.qr)
        steps, why = route(self.policy, bundle)
        attempts: list[Attempt] = []
        candidates: list[Candidate] = []
        for i, step in enumerate(steps):
            strat = make_strategy(step, self.cache, self.ledger)
            out = _extract(strat, step, bundle)
            attempts.append(_attempt(out, step, "initial" if i == 0 else "escalation"))
            if out.error:
                if _fatal(out.error):
                    break
                continue
            cand = Candidate(out, run_rules(out.invoice(), ctx), step)
            retryable = [o for o in cand.failed if RULES_BY_ID.get(o.rule)
                         and RULES_BY_ID[o.rule].on_failure in ("retry_then_review", "retry_then_escalate")]
            if retryable and self.policy.retry and step.split(":")[0].upper() not in ("S0", "S0M"):
                retry_fields = sorted({f for o in retryable for f in o.fields})
                hint = RetryHint(failed=retryable, previous=out, fields=retry_fields,
                                 crops=any(RULES_BY_ID[o.rule].crop_retry for o in retryable))
                out2 = _extract(strat, step, bundle, hint)
                attempts.append(_attempt(out2, step, "retry", [o.rule for o in retryable]))
                if not out2.error:
                    cand2 = Candidate(out2, run_rules(out2.invoice(), ctx), step)
                    if cand2.rank() >= cand.rank():
                        cand = cand2
            candidates.append(cand)
            if not self._should_escalate(cand) or i == len(steps) - 1:
                break
        total = Usage()
        for a in attempts:
            total = total.add(a.usage)
        if not candidates:
            errors = "; ".join(f"{a.strategy}: {a.error}" for a in attempts if a.error) or "no strategy ran"
            return ExtractionResult(document_id=bundle.document_id, strategy=self.policy.name, model=None,
                                    prompt_version="", status="failed", reason=errors, fields={},
                                    flags=[f.label() for f in bundle.flags], attempts=attempts,
                                    cost_usd=total.cost_usd, list_cost_usd=total.list_cost_usd, latency_ms=int((time.monotonic() - t0) * 1000),
                                    pages=len(bundle.pages))
        best = max(reversed(candidates), key=lambda c: c.rank())  # ties go to the later (stronger) attempt
        fields, status, reason = self._decide(best, bundle)
        return ExtractionResult(
            document_id=bundle.document_id, strategy=best.step, model=best.output.model,
            prompt_version=best.output.prompt_version, status=status, reason=f"{reason} (routed by {why})",
            fields=fields, validation=best.outcomes, flags=[f.label() for f in bundle.flags], attempts=attempts,
            cost_usd=round(total.cost_usd, 6), list_cost_usd=round(total.list_cost_usd, 6), latency_ms=int((time.monotonic() - t0) * 1000),
            pages=len(bundle.pages))

    def _should_escalate(self, cand: Candidate) -> bool:
        esc = self.policy.escalate_on
        if "validation_failure" in esc and any(
                RULES_BY_ID.get(o.rule) and RULES_BY_ID[o.rule].on_failure == "retry_then_escalate"
                for o in cand.failed):
            return True
        if "low_confidence" in esc:
            for f in CRITICAL_FIELDS:
                fr = cand.output.fields.get(f)
                if fr is not None and fr.value is not None and fr.confidence < self.threshold:
                    return True
            if any(cand.output.fields.get(f) is None or cand.output.fields[f].value is None for f in REQUIRED_FIELDS):
                return True
        return False

    def _decide(self, cand: Candidate, bundle: DocumentBundle) -> tuple[dict[str, FieldResult], DocStatus, str]:
        fields = {k: v.model_copy() for k, v in cand.output.fields.items()}
        for fr in fields.values():
            fr.status, fr.decided_by = "accepted", None
        doc_level: list[str] = []
        for o in cand.failed:
            rule = RULES_BY_ID.get(o.rule)
            hard = bool(rule and rule.hard)
            if not o.fields:
                doc_level.append(o.rule)
            for f in o.fields:
                hit = fields.get(f)
                if hit is None:
                    continue
                fr = hit
                if hard:
                    fr.status, fr.decided_by = "rejected", o.rule
                elif fr.status == "accepted":
                    fr.status, fr.decided_by = "needs_review", o.rule
        for f in REQUIRED_FIELDS:
            fr = fields.setdefault(f, FieldResult(value=None))
            if fr.value is None and fr.status == "accepted":
                fr.status, fr.decided_by = "needs_review", "missing"
        for fr in fields.values():
            # A confident "not printed" (models give nulls 1.0) stands. An unsure null means "did not find it",
            # and accepting that would pass on a silent omission, so it gets a look like any unsure value.
            if fr.status == "accepted" and fr.confidence < self.threshold:
                fr.status, fr.decided_by = "needs_review", "low_confidence"
        if bundle.flags:
            for f in CRITICAL_FIELDS:
                crit = fields.get(f)
                if crit is not None and crit.status == "accepted" and crit.value is not None:
                    crit.status, crit.decided_by = "needs_review", "scan"
        counts = {s: sum(1 for fr in fields.values() if fr.status == s) for s in ("needs_review", "rejected")}
        failed_rules = sorted({o.rule for o in cand.failed})
        if bundle.flags or doc_level or counts["needs_review"] or counts["rejected"]:
            parts = []
            if bundle.flags:
                parts.append(f"security scan: {len(bundle.flags)} flag(s)")
            if failed_rules:
                parts.append("failed " + ", ".join(failed_rules))
            if counts["needs_review"]:
                parts.append(f"{counts['needs_review']} field(s) need review")
            if counts["rejected"]:
                parts.append(f"{counts['rejected']} field(s) rejected")
            return fields, "needs_review", "; ".join(parts)
        return fields, "accepted", "all checks passed"


def _attempt(out: StrategyOutput, step: str, kind: str, failed: list[str] | None = None) -> Attempt:
    return Attempt(strategy=step, model=out.model, prompt_version=out.prompt_version, kind=kind,  # type: ignore[arg-type]
                   failed_rules=failed or [], usage=out.usage, error=out.error)


def _fatal(error: str) -> bool:
    """Errors that more attempts cannot fix (budget, missing credentials)."""
    e = error.lower()
    return "budget" in e or "api_key" in e or "authentication" in e or "credentials" in e
