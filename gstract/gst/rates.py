"""Date- and HSN-keyed GST rate table, read from config/gst_rates.yaml."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "gst_rates.yaml"
REFORM_DATE = dt.date(2025, 9, 22)


@dataclass(frozen=True)
class Regime:
    id: str
    start: dt.date
    end: dt.date | None
    slabs: tuple[float, ...]

    def contains(self, day: dt.date) -> bool:
        return day >= self.start and (self.end is None or day <= self.end)


@dataclass
class CatalogItem:
    hsn: str
    description: str
    unit: str
    price: tuple[float, float]
    rates: dict[str, list[float]]
    cess: dict[str, float] = field(default_factory=dict)
    service: bool = False
    price_dependent: dict | None = None
    description_hi: str | None = None
    description_ta: str | None = None

    def rate_for(self, regime_id: str, unit_price: float) -> float:
        pd = self.price_dependent
        if pd and pd.get("regime") == regime_id:
            return float(pd["below"] if unit_price <= pd["threshold"] else pd["above"])
        return float(self.rates[regime_id][-1] if len(self.rates[regime_id]) > 1 else self.rates[regime_id][0])

    def cess_for(self, regime_id: str) -> float:
        return float(self.cess.get(regime_id, 0.0))


@dataclass
class RateTable:
    regimes: list[Regime]
    catalog: list[CatalogItem]

    def regime_for(self, day: dt.date) -> Regime | None:
        for r in self.regimes:
            if r.contains(day):
                return r
        return None

    def item_for_hsn(self, hsn: str | None) -> CatalogItem | None:
        """Longest-prefix match: a printed 4-, 6- or 8-digit code finds its catalog row."""
        if not hsn:
            return None
        code = "".join(ch for ch in str(hsn) if ch.isdigit())
        if len(code) < 4:
            return None
        best = None
        for item in self.catalog:
            if (item.hsn.startswith(code) or code.startswith(item.hsn)) and (
                    best is None or len(item.hsn) > len(best.hsn)):
                best = item
        return best

    def valid_rates(self, hsn: str | None, day: dt.date) -> list[float] | None:
        """Rates valid for this HSN on this date; None when the HSN is not in the table."""
        regime = self.regime_for(day)
        item = self.item_for_hsn(hsn)
        if regime is None or item is None:
            return None
        return [float(x) for x in item.rates.get(regime.id, [])]

    def cess_rate(self, hsn: str | None, day: dt.date) -> float | None:
        regime = self.regime_for(day)
        item = self.item_for_hsn(hsn)
        if regime is None or item is None:
            return None
        return item.cess_for(regime.id)


def _date(v) -> dt.date | None:
    if v is None:
        return None
    if isinstance(v, dt.date):
        return v
    return dt.date.fromisoformat(str(v))


@lru_cache(maxsize=4)
def load_rate_table(path: str | None = None) -> RateTable:
    raw = yaml.safe_load(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))
    regimes = [
        Regime(id=r["id"], start=dt.date.fromisoformat(str(r["start"])), end=_date(r.get("end")), slabs=tuple(float(s) for s in r["slabs"]))
        for r in raw["regimes"]
    ]
    catalog = []
    for c in raw["catalog"]:
        catalog.append(
            CatalogItem(
                hsn=str(c["hsn"]),
                description=c["description"],
                unit=c["unit"],
                price=(float(c["price"][0]), float(c["price"][1])),
                rates={k: [float(x) for x in v] for k, v in c["rates"].items()},
                cess={k: float(v) for k, v in (c.get("cess") or {}).items()},
                service=bool(c.get("service", False)),
                price_dependent=c.get("price_dependent"),
                description_hi=c.get("description_hi"),
                description_ta=c.get("description_ta"),
            )
        )
    return RateTable(regimes=regimes, catalog=catalog)


def regime_label(day: dt.date | None) -> str:
    if day is None:
        return "unknown"
    return "pre_reform" if day < REFORM_DATE else "post_reform"
