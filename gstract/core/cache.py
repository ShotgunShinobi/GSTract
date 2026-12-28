"""Cost controls: response cache, spend ledger and monthly budget guard.

The cache is keyed by document hash + strategy + model + prompt version + request fingerprint, so a
re-run of the eval over unchanged inputs costs nothing, and any prompt change misses the cache.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from gstract.core.models import BudgetExceeded
from gstract.settings import settings

_lock = threading.Lock()


def cache_key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


class ResponseCache:
    def __init__(self, root: Path | None = None, enabled: bool = True):
        self.root = root or settings().cache_dir / "responses"
        self.enabled = enabled and os.environ.get("GSTRACT_NO_CACHE") != "1"

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        if not self.enabled:
            return None
        p = self._path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, value: dict) -> None:
        if not self.enabled:
            return
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(value), encoding="utf-8", newline="\n")
        tmp.replace(p)


class SpendLedger:
    """Append-only JSONL of every billed call, and a guard that stops calls past the monthly budget."""

    def __init__(self, path: Path | None = None, monthly_budget_usd: float | None = None):
        self.path = path or settings().ledger_path
        self.budget = settings().monthly_budget_usd if monthly_budget_usd is None else monthly_budget_usd

    def month_spend(self, month: str | None = None) -> float:
        month = month or dt.date.today().strftime("%Y-%m")
        if not self.path.exists():
            return 0.0
        total = 0.0
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("ts", "").startswith(month):
                    total += float(row.get("cost_usd", 0))
        return round(total, 6)

    def check(self, estimate_usd: float = 0.0) -> None:
        if self.budget <= 0:
            return
        spent = self.month_spend()
        if spent + estimate_usd > self.budget:
            raise BudgetExceeded(f"monthly budget ${self.budget:.2f} reached (spent ${spent:.4f}); "
                                 "raise GSTRACT_MONTHLY_BUDGET_USD to continue")

    def record(self, **row: Any) -> None:
        row.setdefault("ts", dt.datetime.now(dt.UTC).isoformat(timespec="seconds"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")
