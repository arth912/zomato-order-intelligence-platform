"""Shared plumbing for the local Ollama server (spec D v2, REQ-D-18, REQ-D-21).

The address comes only from the `OLLAMA_URL` environment variable (set in `.env`) and must be a
loopback host, so prompts never leave the machine and no request or document can redirect them.
"""
from __future__ import annotations

import os
from urllib.parse import urlparse

import httpx

LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
DEFAULT_TIMEOUT_S = 120.0


class OllamaError(RuntimeError):
    """Ollama is not running, or the requested model has not been pulled."""


def base_url(url: str | None = None) -> str:
    """Return the validated Ollama address; raise ValueError if unset or not loopback http(s)."""
    url = (url if url is not None else os.environ.get("OLLAMA_URL", "")).strip().rstrip("/")
    if not url:
        raise ValueError("OLLAMA_URL is not set; copy it from .env.example")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in LOOPBACK_HOSTS:
        raise ValueError("OLLAMA_URL must point to this machine (localhost, 127.0.0.1 or ::1)")
    return url


def timeout_s() -> float:
    return float(os.environ.get("OLLAMA_TIMEOUT_S", DEFAULT_TIMEOUT_S))


def make_client(url: str | None, timeout: float | None, transport: httpx.BaseTransport | None) -> httpx.Client:
    return httpx.Client(base_url=base_url(url), timeout=timeout if timeout is not None else timeout_s(),
                        transport=transport)


def request(client: httpx.Client, method: str, path: str, model: str | None = None, **kw) -> dict:
    """One HTTP call with errors turned into OllamaError messages that say what to do."""
    try:
        resp = client.request(method, path, **kw)
    except httpx.HTTPError as exc:
        raise OllamaError("Ollama is not reachable at OLLAMA_URL; open the Ollama app and try again "
                          f"({type(exc).__name__})") from exc
    if resp.status_code == 404 and model:
        raise OllamaError(f"model {model!r} is not available in Ollama; run: ollama pull {model}")
    if resp.status_code >= 400:
        raise OllamaError(f"Ollama returned HTTP {resp.status_code} for {path}")
    return resp.json()


def ensure_model(client: httpx.Client, model: str) -> None:
    """Fail with the exact `ollama pull` command when the model is missing (no silent fallback)."""
    names = {m.get("name", "") for m in request(client, "GET", "/api/tags").get("models", [])}
    wanted = {model} if ":" in model else {model, f"{model}:latest"}
    if not names & wanted:
        raise OllamaError(f"model {model!r} is not pulled; run: ollama pull {model}")


def version(client: httpx.Client) -> str:
    return str(request(client, "GET", "/api/version").get("version", "unknown"))
