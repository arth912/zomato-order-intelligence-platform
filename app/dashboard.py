"""Serving the OrderIQ Kitchen Console (spec F v1, REQ-F-9, REQ-F-10).

The console is static text under `dashboard/`, mounted read-only at /ui/. Responses under /ui carry a
strict Content-Security-Policy. CORS is opt-in: DASHBOARD_ORIGINS lists exact origins, comma separated.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"
UI_PREFIX = "/ui"
_ORIGIN_RE = re.compile(r"^https?://[A-Za-z0-9.-]+(:\d{1,5})?$")


def parse_origins(raw: str | None) -> list[str]:
    """Exact origins only (scheme://host[:port]); a wildcard, path or bare host raises ValueError."""
    out: list[str] = []
    for part in (raw or "").split(","):
        o = part.strip()
        if not o:
            continue
        if "*" in o or not _ORIGIN_RE.match(o):
            raise ValueError("DASHBOARD_ORIGINS must list exact origins like scheme://host:port")
        out.append(o)
    return out


def csp_header(origins: list[str]) -> str:
    connect = " ".join(["'self'", *origins])
    return ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
            f"connect-src {connect}; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; "
            "object-src 'none'")


class UICSP:
    """Pure ASGI middleware: adds the CSP and nosniff headers to responses under /ui."""

    def __init__(self, app, csp: str):
        self.app = app
        self.csp = csp.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope.get("path", "").startswith(UI_PREFIX):
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers += [(b"content-security-policy", self.csp), (b"x-content-type-options", b"nosniff"),
                            (b"referrer-policy", b"no-referrer")]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def install_dashboard(app: FastAPI, origins: list[str]) -> None:
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"], allow_credentials=False)
    app.add_middleware(UICSP, csp=csp_header(origins))
    if DASHBOARD_DIR.is_dir():
        app.mount(UI_PREFIX, StaticFiles(directory=DASHBOARD_DIR, html=True), name="ui")


def origins_from_env() -> list[str]:
    return parse_origins(os.environ.get("DASHBOARD_ORIGINS"))
