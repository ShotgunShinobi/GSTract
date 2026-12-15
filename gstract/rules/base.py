"""Rule interface and context. Rules are deterministic: same invoice and context, same outcome."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from gstract.gst.einvoice import QRVerification
from gstract.gst.rates import RateTable, load_rate_table
from gstract.result import RuleOutcome
from gstract.schema import Invoice

OnFailure = Literal["retry_then_review", "retry_then_escalate", "review"]
TOLERANCE = 1.0  # amounts compare within ₹1


@dataclass
class RuleContext:
    today: dt.date = field(default_factory=dt.date.today)
    rates: RateTable = field(default_factory=load_rate_table)
    qr: list[QRVerification] = field(default_factory=list)
    tolerance: float = TOLERANCE


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    on_failure: OnFailure
    check: Callable[[Invoice, RuleContext], list[RuleOutcome]]
    hard: bool = False  # a failure proves the value wrong (status "rejected" rather than "needs_review")
    crop_retry: bool = False  # the targeted retry should include a page crop of the failing fields


def close(a: float | None, b: float | None, tol: float = TOLERANCE) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol + 1e-9


def zero(x: float | None) -> bool:
    return x is None or abs(x) < 0.005


def ok(rule: str, detail: str = "") -> RuleOutcome:
    return RuleOutcome(rule=rule, status="pass", detail=detail)


def skip(rule: str, detail: str) -> RuleOutcome:
    return RuleOutcome(rule=rule, status="skip", detail=detail)


def fail(rule: str, fields: list[str], detail: str) -> RuleOutcome:
    return RuleOutcome(rule=rule, status="fail", fields=fields, detail=detail)
