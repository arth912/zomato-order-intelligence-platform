"""Rubric judge for assistant answers (spec D v1, REQ-D-9)."""
from __future__ import annotations

import re

from src import prompts
from src.llm import LLMClient
from src.rag import format_context

CRITERIA = ("faithfulness", "relevance", "citation")


def judge(question: str, answer: str, context: list[tuple[str, str]], llm: LLMClient) -> dict[str, int]:
    """Score one answer 1..5 per criterion; an unparseable line scores 1."""
    prompt = prompts.fill("judge_rubric", context=format_context(context), question=question, answer=answer)
    out = llm.complete(prompt, task="judge")
    scores = {}
    for c in CRITERIA:
        m = re.search(rf"{c}\s*:\s*([1-5])", out, re.I)
        scores[c] = int(m.group(1)) if m else 1
    return scores
