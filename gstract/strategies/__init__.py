"""Extraction strategies S0-S5 behind one interface."""

from __future__ import annotations

from gstract.core.cache import ResponseCache, SpendLedger
from gstract.strategies.base import RetryHint, Strategy, label

NAMES = {
    "S0": "Rules: layout parsing, arithmetic, GST checks (no model)",
    "S0M": "Rules + local layout model as a second reading (no network)",
    "S1": "Parser + LLM",
    "S2": "VLM direct",
    "S3": "Hybrid: OCR words + image",
    "S4": "Reducto API",
    "S5": "Fine-tuned small VLM",
}


def make_strategy(step: str, cache: ResponseCache | None = None, ledger: SpendLedger | None = None) -> Strategy:
    """Build a strategy from 'S1:haiku' style specs."""
    name, _, model = step.partition(":")
    name = name.upper()
    if name == "S0":
        from gstract.strategies.s0 import Heuristic

        return Heuristic()
    if name == "S0M":
        from gstract.strategies.s0.learned import LayoutHeuristic

        return LayoutHeuristic()
    if name == "S1":
        from gstract.strategies.s1_parser_llm import ParserLLM

        return ParserLLM(model or "haiku", cache=cache, ledger=ledger)
    if name == "S2":
        from gstract.strategies.s2_vlm import VLMDirect

        return VLMDirect(model or "haiku", cache=cache, ledger=ledger)
    if name == "S3":
        from gstract.strategies.s3_hybrid import Hybrid

        return Hybrid(model or "haiku", cache=cache, ledger=ledger)
    if name == "S4":
        from gstract.strategies.s4_reducto import Reducto

        return Reducto(cache=cache, ledger=ledger)
    if name == "S5":
        from gstract.strategies.s5_finetuned import FineTuned

        return FineTuned(model or "qwen-vl", cache=cache, ledger=ledger)
    raise ValueError(f"unknown strategy {step!r}")


__all__ = ["NAMES", "RetryHint", "Strategy", "label", "make_strategy"]
