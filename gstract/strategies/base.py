"""Strategy interface: extract(bundle, schema) -> StrategyOutput. Strategies are swappable and compared in the benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from gstract.core.bundle import DocumentBundle
from gstract.result import RuleOutcome, StrategyOutput


@dataclass
class RetryHint:
    """What the targeted retry gets: the failed checks, the fields they name, and whether to send page crops."""

    failed: list[RuleOutcome]
    previous: StrategyOutput
    crops: bool = False
    fields: list[str] = field(default_factory=list)


class Strategy(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str | None: ...

    def extract(self, bundle: DocumentBundle, schema: dict | None = None,
                retry: RetryHint | None = None) -> StrategyOutput: ...


def label(name: str, model: str | None) -> str:
    return f"{name}:{model}" if model else name
