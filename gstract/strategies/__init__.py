"""Extraction strategies behind one interface. All of them run on your own hardware."""

from __future__ import annotations

from gstract.core.cache import ResponseCache, SpendLedger
from gstract.strategies.base import RetryHint, Strategy, label

NAMES = {
    "S0": "Rules: layout parsing, arithmetic, GST checks (no model)",
    "S0M": "Rules + local layout model as a second reading (no network)",
    "S5": "Self-hosted open-weight vision model",
}


def make_strategy(step: str, cache: ResponseCache | None = None, ledger: SpendLedger | None = None) -> Strategy:
    """Build a strategy from a spec such as 'S0M' or 'S5:qwen-vl'."""
    name, _, model = step.partition(":")
    name = name.upper()
    if name == "S0":
        from gstract.strategies.s0 import Heuristic

        return Heuristic()
    if name == "S0M":
        from gstract.strategies.s0.learned import LayoutHeuristic

        return LayoutHeuristic()
    if name == "S5":
        from gstract.strategies.s5_finetuned import FineTuned

        return FineTuned(model or "qwen-vl", cache=cache, ledger=ledger)
    raise ValueError(f"unknown strategy {step!r}; available: {', '.join(NAMES)}")


__all__ = ["NAMES", "RetryHint", "Strategy", "label", "make_strategy"]
