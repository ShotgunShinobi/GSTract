"""Model clients behind one small interface, with per-call metering.

- OpenAI-compatible HTTP for a server you run yourself (vLLM, TGI, LM Studio...), used by S5.
- Fake: deterministic responses for tests and dry runs.

Models get no tools. Document text and images are passed as quoted data in the user turn.
The server's URL and optional key come only from environment variables, never from config files.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from gstract.result import Usage
from gstract.settings import settings


class ModelError(RuntimeError):
    pass


class BudgetExceeded(ModelError):
    pass


@dataclass
class ModelSpec:
    name: str
    provider: str  # openai_compat | fake
    model: str
    price_input: float = 0.0  # USD per million tokens
    price_output: float = 0.0
    max_tokens: int = 16000
    image_max_edge: int = 2576
    image_max_tokens: int = 4784
    image_patch: int = 28
    base_url_env: str | None = None
    api_key_env: str | None = None
    timeout_s: float = 120.0
    extra: dict = field(default_factory=dict)

    def cost(self, u: Usage) -> float:
        return round((u.input_tokens * self.price_input + u.output_tokens * self.price_output) / 1e6, 6)


@dataclass
class ImagePart:
    image: np.ndarray
    label: str = ""


@dataclass
class ModelRequest:
    system: str
    parts: list[str | ImagePart]  # user-turn content in order
    schema: dict | None = None  # JSON schema for structured output
    max_tokens: int | None = None

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.system.encode())
        for p in self.parts:
            if isinstance(p, ImagePart):
                h.update(b"img:" + p.label.encode())
                h.update(hashlib.sha256(np.ascontiguousarray(p.image).tobytes()).digest())
                h.update(str(p.image.shape).encode())
            else:
                h.update(b"txt:" + p.encode())
        h.update(json.dumps(self.schema, sort_keys=True).encode() if self.schema else b"")
        return h.hexdigest()


@dataclass
class ModelResponse:
    text: str
    data: Any  # parsed JSON (dict) when a schema was requested or the text is JSON
    usage: Usage
    model_served: str | None = None
    stop_reason: str | None = None


class ModelClient:
    spec: ModelSpec

    def complete(self, req: ModelRequest) -> ModelResponse:  # pragma: no cover - interface
        raise NotImplementedError


# ------------------------------------------------------------------ images


def fit_image(img: np.ndarray, max_edge: int, max_tokens: int, patch: int = 28) -> tuple[np.ndarray, float]:
    """Resize so the model sees the image at its native resolution (no server-side downscale).

    Returns (image, scale). Coordinates the model gives in this image's pixels divide by the size to get fractions.
    """
    h, w = img.shape[:2]
    scale = min(1.0, max_edge / max(h, w))
    while math.ceil(w * scale / patch) * math.ceil(h * scale / patch) > max_tokens:
        scale *= 0.97
    if scale >= 0.999:
        return img, 1.0
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.LANCZOS)), scale


def encode_image(img: np.ndarray, fmt: str = "PNG") -> tuple[str, str]:
    buf = io.BytesIO()
    pil = Image.fromarray(img)
    if fmt == "JPEG":
        pil.save(buf, "JPEG", quality=90)
        media = "image/jpeg"
    else:
        pil.save(buf, "PNG", optimize=True)
        media = "image/png"
    return base64.b64encode(buf.getvalue()).decode(), media


def parse_json(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            return None
    return None


# ------------------------------------------------------------------ OpenAI-compatible (open weights)


class OpenAICompatClient(ModelClient):
    def __init__(self, spec: ModelSpec):
        import httpx

        self.spec = spec
        base = os.environ.get(spec.base_url_env or "", "") or spec.extra.get("base_url", "")
        if not base:
            raise ModelError(f"{spec.name}: set {spec.base_url_env} to the server's /v1 URL")
        headers = {}
        key = os.environ.get(spec.api_key_env or "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self.http = httpx.Client(base_url=base.rstrip("/"), headers=headers, timeout=spec.timeout_s)

    def complete(self, req: ModelRequest) -> ModelResponse:
        content: list[dict] = []
        for p in req.parts:
            if isinstance(p, ImagePart):
                data, media = encode_image(p.image, "JPEG")
                if p.label:
                    content.append({"type": "text", "text": p.label})
                content.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}})
            else:
                content.append({"type": "text", "text": p})
        body: dict[str, Any] = {
            "model": self.spec.model,
            "max_tokens": req.max_tokens or self.spec.max_tokens,
            "temperature": 0,
            "messages": [{"role": "system", "content": req.system}, {"role": "user", "content": content}],
        }
        if req.schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "invoice", "schema": req.schema}}
        t0 = time.monotonic()
        r = self.http.post("/chat/completions", json=body)
        if r.status_code >= 400:
            raise ModelError(f"{self.spec.name}: HTTP {r.status_code}: {r.text[:300]}")
        j = r.json()
        latency = int((time.monotonic() - t0) * 1000)
        text = j["choices"][0]["message"].get("content") or ""
        u = j.get("usage") or {}
        usage = Usage(input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0),
                      latency_ms=latency, calls=1)
        gpu_hour = float(self.spec.extra.get("gpu_cost_per_hour", 0) or 0)
        usage.cost_usd = round(self.spec.cost(usage) + gpu_hour * latency / 3.6e6, 6)
        return ModelResponse(text=text, data=parse_json(text), usage=usage, model_served=j.get("model"),
                             stop_reason=j["choices"][0].get("finish_reason"))


# ------------------------------------------------------------------ fake


class FakeClient(ModelClient):
    """Returns whatever `responder(req)` returns (dict or JSON text). Usage is estimated from sizes."""

    def __init__(self, spec: ModelSpec, responder: Callable[[ModelRequest], Any]):
        self.spec = spec
        self.responder = responder
        self.calls: list[ModelRequest] = []

    def complete(self, req: ModelRequest) -> ModelResponse:
        self.calls.append(req)
        out = self.responder(req)
        text = out if isinstance(out, str) else json.dumps(out)
        n_in = len(req.system) // 4 + sum(len(p) // 4 if isinstance(p, str) else 1500 for p in req.parts)
        usage = Usage(input_tokens=n_in, output_tokens=len(text) // 4, latency_ms=1, calls=1)
        usage.cost_usd = self.spec.cost(usage)
        return ModelResponse(text=text, data=parse_json(text), usage=usage, model_served=self.spec.model,
                             stop_reason="end_turn")


# ------------------------------------------------------------------ registry


@lru_cache(maxsize=4)
def load_models(path: str | None = None) -> dict[str, ModelSpec]:
    p = Path(path) if path else settings().models_config
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))["models"]
    out = {}
    for name, m in raw.items():
        price = m.pop("price", {}) or {}
        known = set(ModelSpec.__dataclass_fields__)
        extra = {k: m.pop(k) for k in list(m) if k not in known}
        out[name] = ModelSpec(name=name, price_input=price.get("input", 0), price_output=price.get("output", 0),
                              extra=extra, **m)
    return out


_CLIENT_OVERRIDES: dict[str, ModelClient] = {}


def register_client(name: str, client: ModelClient) -> None:
    """Install a client for a model name (tests use FakeClient here)."""
    _CLIENT_OVERRIDES[name] = client


def clear_clients() -> None:
    _CLIENT_OVERRIDES.clear()
    _client_cache.clear()


_client_cache: dict[str, ModelClient] = {}


def get_client(name: str) -> ModelClient:
    if name in _CLIENT_OVERRIDES:
        return _CLIENT_OVERRIDES[name]
    if name in _client_cache:
        return _client_cache[name]
    specs = load_models(str(settings().models_config))
    if name not in specs:
        raise ModelError(f"unknown model {name!r}; configured: {sorted(specs)}")
    spec = specs[name]
    if spec.provider != "openai_compat":
        raise ModelError(f"{name}: provider {spec.provider!r} needs a registered client")
    client = OpenAICompatClient(spec)
    _client_cache[name] = client
    return client


def model_spec(name: str) -> ModelSpec:
    if name in _CLIENT_OVERRIDES:
        return _CLIENT_OVERRIDES[name].spec
    return load_models(str(settings().models_config))[name]
