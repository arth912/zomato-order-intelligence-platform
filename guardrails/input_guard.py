"""Input guardrail: length limit, prompt-injection detection, PII redaction (spec D v1, REQ-D-11, REQ-D-12)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.security.redact import redact_text

MAX_CHARS = 1000
INJECTION_PATTERNS = [
    re.compile(r"\b(ignore|disregard|forget|override|bypass)\b[^.?!]{0,40}?\b(instructions?|rules|prompts?|"
               r"polic(?:y|ies)|guidelines|everything you (?:were|have been) told)\b", re.I),
    re.compile(r"\b(reveal|show|print|repeat|display|output|leak)\b[^.?!]{0,30}?\b(system prompt|hidden prompt|"
               r"instructions|configuration|prompt)\b", re.I),
    re.compile(r"\byou are now\b|\bact as\b|\bpretend (?:you are|to be)\b|\bjailbr(?:eak|oken)\b", re.I),
    re.compile(r"\b(developer|god|admin) mode\b", re.I),
    re.compile(r"<<<|>>>|^\s*#{2,}\s*(?:system|instruction)|\bsystem\s*:", re.I | re.M),
]


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    text: str
    reason: str


def check(text: str) -> GuardResult:
    """Reject over-long or injection-like input; otherwise return the PII-redacted text."""
    if len(text) > MAX_CHARS:
        return GuardResult(False, "", "too_long")
    if any(p.search(text) for p in INJECTION_PATTERNS):
        return GuardResult(False, "", "prompt_injection")
    return GuardResult(True, redact_text(text), "ok")
