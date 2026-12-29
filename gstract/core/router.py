"""Router: pick the ordered attempts for a document from a configured policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from gstract.core.bundle import DocumentBundle
from gstract.settings import settings

KIND_ORDER = {"born_digital": 0, "scan": 1, "photo": 2}


@dataclass
class Policy:
    name: str
    routes: dict[str, list[str]]
    description: str = ""
    low_quality: dict | None = None
    escalate_on: list[str] = field(default_factory=lambda: ["validation_failure", "low_confidence"])
    retry: bool = True
    max_attempts: int = 3


@lru_cache(maxsize=4)
def load_policies(path: str | None = None) -> dict[str, Policy]:
    p = Path(path) if path else settings().policies_config
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))["policies"]
    out = {}
    for name, cfg in raw.items():
        routes = cfg["routes"]
        default_esc = ["validation_failure", "low_confidence"] if max(len(r) for r in routes.values()) > 1 else []
        out[name] = Policy(name=name, routes=routes, description=cfg.get("description", ""),
                           low_quality=cfg.get("low_quality"), escalate_on=cfg.get("escalate_on", default_esc),
                           retry=cfg.get("retry", True), max_attempts=cfg.get("max_attempts", 3))
    return out


def get_policy(name: str) -> Policy:
    pols = load_policies(str(settings().policies_config))
    if name not in pols:
        raise ValueError(f"unknown policy {name!r}; configured: {sorted(pols)}")
    return pols[name]


def route(policy: Policy, bundle: DocumentBundle) -> tuple[list[str], str]:
    """Return (attempts, reason). Mixed documents take the route of their hardest page."""
    kind = max((p.kind for p in bundle.pages), key=lambda k: KIND_ORDER.get(k, 1), default=bundle.input_kind)
    reason = f"input kind {kind}"
    steps = policy.routes.get(kind) or policy.routes.get("scan") or next(iter(policy.routes.values()))
    lq = policy.low_quality
    if lq and kind != "born_digital":
        worst = min((p.quality.get("score", 1.0) for p in bundle.pages), default=1.0)
        if worst < float(lq.get("threshold", 0)):
            steps = lq["route"]
            reason += f", page quality {worst:.2f} below {lq['threshold']}"
    return list(steps)[: policy.max_attempts], reason
