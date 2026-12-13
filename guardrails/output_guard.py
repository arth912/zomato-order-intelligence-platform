"""Output guardrail: PII scan, citation check, grounded-figure check (spec D v1, REQ-D-7, REQ-D-13)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.security.redact import redact_text

REFUSAL = "Sorry, I can only help with questions covered by our help-centre policies."
CITE = re.compile(r"\[([A-Z]{2,5}-[A-Z]{2}-\d{2})\]")
NUM = re.compile(r"\d[\d,]*")


@dataclass(frozen=True)
class OutputResult:
    allowed: bool
    text: str
    doc_id: str | None
    reason: str


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(",") for n in NUM.findall(text)}


def check(answer: str, retrieved: dict[str, str]) -> OutputResult:
    """Allow an answer only if it has no PII, cites exactly one retrieved doc, and every figure is in that doc."""
    def refuse(reason: str) -> OutputResult:
        return OutputResult(False, REFUSAL, None, reason)

    if redact_text(answer) != answer:
        return refuse("pii")
    cites = set(CITE.findall(answer))
    if not cites:
        return refuse("missing_citation")
    if len(cites) > 1:
        return refuse("multiple_citations")
    doc_id = cites.pop()
    if doc_id not in retrieved:
        return refuse("citation_not_retrieved")
    if not _numbers(CITE.sub("", answer)) <= _numbers(retrieved[doc_id]):
        return refuse("ungrounded_figure")
    return OutputResult(True, answer, doc_id, "ok")
