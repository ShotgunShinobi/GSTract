"""Validation rules R1-R10 (design doc, Appendix A). Rules run in order; each failure names its fields."""

from __future__ import annotations

from gstract.result import RuleOutcome
from gstract.rules import (
    r01_gstin_format,
    r02_gstin_checksum,
    r03_arithmetic,
    r04_tax_type,
    r05_line_tax,
    r06_grand_total,
    r07_amount_words,
    r08_dates_states,
    r09_einvoice_qr,
    r10_hsn,
)
from gstract.rules.base import Rule, RuleContext
from gstract.schema import Invoice

RULES: list[Rule] = [
    Rule("R1", "GSTIN format", "retry_then_review", r01_gstin_format.check, hard=True, crop_retry=True),
    Rule("R2", "GSTIN check character", "retry_then_review", r02_gstin_checksum.check, hard=True, crop_retry=True),
    Rule("R3", "Line and total arithmetic", "retry_then_escalate", r03_arithmetic.check),
    Rule("R4", "Tax type follows place of supply", "retry_then_review", r04_tax_type.check),
    Rule("R5", "Line tax at a rate valid on the invoice date", "retry_then_escalate", r05_line_tax.check),
    Rule("R6", "Grand total adds up", "retry_then_escalate", r06_grand_total.check),
    Rule("R7", "Amount in words matches grand total", "review", r07_amount_words.check),
    Rule("R8", "Real date, valid state codes", "review", r08_dates_states.check, hard=True),
    Rule("R9", "Signed e-invoice QR matches", "review", r09_einvoice_qr.check),
    Rule("R10", "HSN/SAC is 4, 6 or 8 digits", "review", r10_hsn.check, hard=True),
]
RULES_BY_ID = {r.id: r for r in RULES}


def run_rules(inv: Invoice, ctx: RuleContext | None = None, only: list[str] | None = None) -> list[RuleOutcome]:
    ctx = ctx or RuleContext()
    outcomes: list[RuleOutcome] = []
    for rule in RULES:
        if only and rule.id not in only:
            continue
        try:
            outcomes.extend(rule.check(inv, ctx))
        except Exception as e:  # a rule bug must not crash extraction; it sends the doc to review
            outcomes.append(RuleOutcome(rule=rule.id, status="fail", fields=[], detail=f"rule error: {e!r}"))
    return outcomes


__all__ = ["RULES", "RULES_BY_ID", "Rule", "RuleContext", "run_rules"]
