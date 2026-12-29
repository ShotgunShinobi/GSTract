"""Runtime settings from environment variables. Secrets (API keys) come only from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent


def _path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


def _float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v else default


def _int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v else default


@dataclass
class Settings:
    home: Path = field(default_factory=lambda: _path("GSTRACT_HOME", REPO_ROOT))
    data_dir: Path = field(default_factory=lambda: _path("GSTRACT_DATA_DIR", _path("GSTRACT_HOME", REPO_ROOT) / "data"))
    datasets_dir: Path = field(default_factory=lambda: _path("GSTRACT_DATASETS_DIR", _path("GSTRACT_HOME", REPO_ROOT) / "datasets"))
    var_dir: Path = field(default_factory=lambda: _path("GSTRACT_VAR_DIR", _path("GSTRACT_HOME", REPO_ROOT) / "var"))
    runs_dir: Path = field(default_factory=lambda: _path("GSTRACT_RUNS_DIR", _path("GSTRACT_HOME", REPO_ROOT) / "runs"))
    database_url: str = field(default_factory=lambda: os.environ.get("DATABASE_URL", ""))
    redis_url: str = field(default_factory=lambda: os.environ.get("REDIS_URL", ""))
    models_config: Path = field(default_factory=lambda: _path("GSTRACT_MODELS_CONFIG", PACKAGE_DIR / "config" / "models.yaml"))
    policies_config: Path = field(default_factory=lambda: _path("GSTRACT_POLICIES_CONFIG", PACKAGE_DIR / "config" / "policies.yaml"))
    monthly_budget_usd: float = field(default_factory=lambda: _float("GSTRACT_MONTHLY_BUDGET_USD", 50.0))
    confidence_threshold: float = field(default_factory=lambda: _float("GSTRACT_CONFIDENCE_THRESHOLD", 0.80))
    dpi: int = field(default_factory=lambda: _int("GSTRACT_DPI", 200))
    max_pages: int = field(default_factory=lambda: _int("GSTRACT_MAX_PAGES", 10))
    max_upload_mb: int = field(default_factory=lambda: _int("GSTRACT_MAX_UPLOAD_MB", 20))
    retention_days: int = field(default_factory=lambda: _int("GSTRACT_RETENTION_DAYS", 30))
    api_keys: str = field(default_factory=lambda: os.environ.get("GSTRACT_API_KEYS", ""))
    webhook_secret: str = field(default_factory=lambda: os.environ.get("GSTRACT_WEBHOOK_SECRET", ""))
    allow_private_webhooks: bool = field(default_factory=lambda: os.environ.get("GSTRACT_ALLOW_PRIVATE_WEBHOOKS", "") == "1")
    rate_limit_per_minute: int = field(default_factory=lambda: _int("GSTRACT_RATE_LIMIT_PER_MINUTE", 30))
    page_quota_per_day: int = field(default_factory=lambda: _int("GSTRACT_PAGE_QUOTA_PER_DAY", 500))
    parse_timeout_s: int = field(default_factory=lambda: _int("GSTRACT_PARSE_TIMEOUT_S", 60))
    parse_memory_mb: int = field(default_factory=lambda: _int("GSTRACT_PARSE_MEMORY_MB", 2048))
    default_policy: str = field(default_factory=lambda: os.environ.get("GSTRACT_DEFAULT_POLICY", "offline-ml"))

    @property
    def web_dir(self) -> Path:
        return _path("GSTRACT_WEB_DIR", self.home / "web")

    @property
    def storage_dir(self) -> Path:
        return self.var_dir / "storage"

    @property
    def cache_dir(self) -> Path:
        return _path("GSTRACT_CACHE_DIR", self.var_dir / "cache")

    @property
    def assets_dir(self) -> Path:
        """Fonts and OCR language data from `gstract fetch-assets` (Linux gets them from system packages)."""
        return _path("GSTRACT_ASSETS_DIR", self.home / "assets")

    @property
    def ledger_path(self) -> Path:
        return self.var_dir / "spend_ledger.jsonl"

    @property
    def db_url(self) -> str:
        return self.database_url or f"sqlite:///{self.var_dir / 'gstract.db'}"


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings()


def reset_settings() -> None:
    settings.cache_clear()
