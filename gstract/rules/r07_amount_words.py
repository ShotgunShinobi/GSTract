"""R7: amount in words, parsed with lakh and crore, equals the grand total."""

from __future__ import annotations

from gstract.gst.words import words_to_amount
from gstract.rules.base import RuleContext, close, fail, ok, skip
from gstract.schema import Invoice

ID = "R7"


def check(inv: Invoice, ctx: RuleContext):
    words = inv.totals.amount_in_words
    if not words:
        return [skip(ID, "no amount in words")]
    parsed = words_to_amount(words)
    if parsed is None:
        return [fail(ID, ["totals.amount_in_words"], f"could not parse amount in words {words!r}")]
    if inv.totals.grand_total is None:
        return [skip(ID, "no grand total to compare")]
    if close(parsed, inv.totals.grand_total, ctx.tolerance):
        return [ok(ID)]
    return [fail(ID, ["totals.amount_in_words", "totals.grand_total"],
                 f"amount in words reads {parsed}, grand total reads {inv.totals.grand_total}")]
