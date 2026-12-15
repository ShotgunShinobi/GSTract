"""API keys, per-key rate limits and daily page quotas, and safe webhook delivery."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import ipaddress
import json
import socket
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlparse

from gstract.settings import settings


@dataclass(frozen=True)
class ApiKey:
    name: str
    role: str  # user | admin


def parse_keys(spec: str) -> dict[str, ApiKey]:
    """GSTRACT_API_KEYS="name:key[:role],..." -> {sha256(key): ApiKey}. Keys are never stored or logged raw."""
    out: dict[str, ApiKey] = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        parts = item.split(":")
        if len(parts) < 2 or not parts[1]:
            continue
        role = parts[2] if len(parts) > 2 and parts[2] in ("user", "admin") else "user"
        out[hashlib.sha256(parts[1].encode()).hexdigest()] = ApiKey(parts[0], role)
    return out


def lookup(key: str | None) -> ApiKey | None:
    if not key:
        return None
    keys = parse_keys(settings().api_keys)
    digest = hashlib.sha256(key.encode()).hexdigest()
    for k, v in keys.items():
        if hmac.compare_digest(k, digest):
            return v
    return None


class Limiter:
    """Fixed-window counters in Redis when available, else in process memory."""

    def __init__(self, redis=None):
        self.redis = redis
        self._mem: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, amount: int, limit: int, window_s: int) -> tuple[bool, int]:
        """Add `amount`; return (allowed, current). Over-limit hits are not counted."""
        if limit <= 0:
            return True, 0
        if self.redis is not None:
            cur = int(self.redis.get(key) or 0)
            if cur + amount > limit:
                return False, cur
            pipe = self.redis.pipeline()
            pipe.incrby(key, amount)
            pipe.expire(key, window_s)
            return True, int(pipe.execute()[0])
        now = time.time()
        with self._lock:
            cur, exp = self._mem.get(key, (0, now + window_s))
            if now > exp:
                cur, exp = 0, now + window_s
            if cur + amount > limit:
                return False, cur
            self._mem[key] = (cur + amount, exp)
            return True, cur + amount


def rate_key(name: str) -> str:
    return f"gstract:rate:{name}:{int(time.time() // 60)}"


def quota_key(name: str) -> str:
    return f"gstract:pages:{name}:{dt.date.today().isoformat()}"


# ------------------------------------------------------------------ webhooks


class WebhookError(ValueError):
    pass


def check_webhook_url(url: str) -> None:
    """Only http(s) to public addresses, unless private targets are explicitly allowed (local development)."""
    u = urlparse(url)
    if u.scheme not in ("https", "http") or not u.hostname:
        raise WebhookError("webhook_url must be an http(s) URL")
    if settings().allow_private_webhooks:
        return
    if u.scheme != "https":
        raise WebhookError("webhook_url must use https")
    try:
        infos = socket.getaddrinfo(u.hostname, u.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise WebhookError(f"cannot resolve {u.hostname}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise WebhookError("webhook_url resolves to a private or reserved address")


def sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def deliver_webhook(url: str, payload: dict, attempts: int = 3) -> str:
    import httpx

    body = json.dumps(payload, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json", "User-Agent": "gstract-webhook/1"}
    secret = settings().webhook_secret
    if secret:
        headers["X-GSTract-Signature"] = sign(body, secret)
    try:
        check_webhook_url(url)  # re-check at delivery time (DNS may have changed)
    except WebhookError as e:
        return f"blocked: {e}"
    last = ""
    for i in range(attempts):
        try:
            r = httpx.post(url, content=body, headers=headers, timeout=10, follow_redirects=False)
            if r.status_code < 300:
                return f"delivered {r.status_code}"
            last = f"HTTP {r.status_code}"
        except httpx.HTTPError as e:
            last = type(e).__name__
        time.sleep(2 ** i)
    return f"failed: {last}"
