"""Prompt templates loaded from `prompts/` (spec D v1, REQ-D-2, REQ-D-8).

Prompts live as text files so they can be reviewed and versioned; code only fills placeholders.
"""
from __future__ import annotations

from pathlib import Path
from string import Template

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
NAMES = ("triage_zero_shot", "triage_few_shot", "rag_select", "rag_answer", "judge_rubric")


def load(name: str) -> Template:
    """Return the template for one of the known prompt names; any other name raises ValueError."""
    if name not in NAMES:
        raise ValueError(f"unknown prompt {name!r}")
    return Template((PROMPT_DIR / f"{name}.txt").read_text())


def fill(name: str, **values: str) -> str:
    """Fill every placeholder; a missing value raises KeyError instead of leaking a raw `$name`."""
    return load(name).substitute(**values)
