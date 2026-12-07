"""Redaction and pseudonymisation helpers. Pure standard library.

Use before any log line, report, or printed output that may contain user-like text.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from typing import Any

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")  # 16 digits, optional separators
PHONE_RE = re.compile(r"(?<![\d])(?:\+?91[ -]?)?\d{10}(?!\d)")  # 10-digit mobile

SENSITIVE_KEYS = (
    "password", "passwd", "secret", "token", "api_key", "apikey", "authorization",
    "body", "request_body", "card", "email", "phone", "mobile", "otp", "address",
)

MASK = "[REDACTED]"


def redact_text(text: str) -> str:
    """Mask emails, card-like and 10-digit mobile numbers. Cards first so they are not read as phones."""
    if not isinstance(text, str):
        return text
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = CARD_RE.sub("[CARD]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text


def _is_sensitive_key(key: Any) -> bool:
    k = str(key).lower()
    return any(s in k for s in SENSITIVE_KEYS)


def redact_record(obj: Any) -> Any:
    """Recursively redact: sensitive keys are masked wholesale; strings pass through redact_text."""
    if isinstance(obj, dict):
        return {k: (MASK if _is_sensitive_key(k) else redact_record(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_record(v) for v in obj]
    if isinstance(obj, str):
        return redact_text(obj)
    return obj


def pseudonymise(value: Any, key: str | None = None) -> str:
    """Keyed HMAC-SHA256 pseudonym (first 16 hex chars). Key defaults to env PSEUDONYM_KEY.

    Pseudonymisation is reversible only by whoever holds the key or a lookup table;
    it is not anonymisation.
    """
    key = key if key is not None else os.environ.get("PSEUDONYM_KEY", "")
    if not key or key.startswith("change-me"):
        raise ValueError("PSEUDONYM_KEY is not configured")
    digest = hmac.new(key.encode(), str(value).encode(), hashlib.sha256).hexdigest()
    return digest[:16]
