"""Language-model client interface and the deterministic offline stub (spec D v1).

`StubLLM` reads only the filled prompt, like a real model would, so the prompt files drive its
behaviour. It is a stand-in for a real LLM: results obtained with it are not evidence about one.
"""
from __future__ import annotations

import os
import re
from typing import Protocol

import httpx
import numpy as np

from src import ollama
from src.embeddings import HashedNgramEmbedder

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "and", "or", "of", "to", "for", "is", "my", "i", "it", "in", "on", "be",
         "can", "do", "what", "how", "was", "are", "me", "this", "that", "with", "not", "but", "has",
         "have", "at", "by", "from", "your", "you", "get", "any", "when", "which", "does", "am", "will"}
_DOC = re.compile(r"<<<DOC id=([A-Z0-9\-]+)>>>\n(.*?)\nDOC>>>", re.S)
_CITE = re.compile(r"\[([A-Z]{2,5}-[A-Z]{2}-\d{2})\]")
# A closed reasoning block, or an unclosed one cut off by the token limit (REQ-D-20, REQ-D-27).
_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.S | re.I)
SEED = 42
# Tasks that run with Qwen thinking on by default (spec D v6, REQ-D-24); OLLAMA_THINK_TASKS overrides.
THINK_TASKS = frozenset({"rag_select", "rag_answer"})
# Token cap for thinking tasks (thinking + reply), so one step cannot run for minutes (REQ-D-24).
THINK_MAX_TOKENS = 2048


class LLMTruncated(RuntimeError):
    """The model ran out of tokens before writing any visible reply (spec D v5, REQ-D-27)."""


class LLMClient(Protocol):
    def complete(self, prompt: str, *, task: str, think: bool | None = None) -> str:  # pragma: no cover
        ...


def think_tasks() -> frozenset[str]:
    """Tasks that run with thinking on: OLLAMA_THINK_TASKS (comma-separated) or the default (REQ-D-24)."""
    raw = os.environ.get("OLLAMA_THINK_TASKS")
    if raw is None:
        return THINK_TASKS
    return frozenset(t.strip() for t in raw.split(",") if t.strip())


def tokens(text: str) -> set[str]:
    """Lower-case content words with a crude suffix strip (plural / past / gerund)."""
    out = set()
    for w in _WORD.findall(text.lower()):
        if w in _STOP:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > len(suf) + 2 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.add(w)
    return out


def _between(prompt: str, tag: str) -> str:
    m = re.search(rf"<<<{tag}\n(.*?)\n{tag}>>>", prompt, re.S)
    return m.group(1) if m else ""


class StubLLM:
    """Deterministic keyword / overlap model for the tasks triage, rag_select, rag_answer and judge."""

    def __init__(self) -> None:
        self._emb = HashedNgramEmbedder()

    def complete(self, prompt: str, *, task: str, think: bool | None = None) -> str:
        """`think` is accepted for interface parity and ignored: the stub never thinks (REQ-D-27)."""
        if task == "triage":
            return self._triage(prompt)
        if task == "rag_select":
            return self._select(prompt)
        if task == "rag_answer":
            return self._answer(prompt)
        if task == "judge":
            return self._judge(prompt)
        raise ValueError(f"unknown task {task!r}")

    # -- triage: overlap with category descriptions, plus nearest labelled example if any
    def _triage(self, prompt: str) -> str:
        ticket = tokens(_between(prompt, "TICKET"))
        scores: dict[str, float] = {}
        for label, desc in re.findall(r"^- ([a-z_]+): (.+)$", prompt, re.M):
            scores[label] = float(len(ticket & tokens(desc)))
        for text, label in re.findall(r"^Example: (.+?) => ([a-z_]+)$", prompt, re.M):
            ex = tokens(text)
            if ex and label in scores:
                scores[label] = max(scores[label], scores[label] + len(ticket & ex) / len(ex | ticket))
        if not scores or max(scores.values()) == 0:
            return "Category: unknown"
        return f"Category: {max(scores, key=lambda k: scores[k])}"

    # -- select: the first (top-ranked) document, as v1/v2 answered from it; NONE if there is none
    def _select(self, prompt: str) -> str:
        docs = _DOC.findall(prompt)
        return docs[0][0] if docs else "NONE"

    # -- answer: the first (top-ranked) document's text with its citation
    def _answer(self, prompt: str) -> str:
        docs = _DOC.findall(prompt)
        if not docs:
            m = re.search(r"reply exactly with: (.+)$", prompt, re.M)
            return m.group(1).strip() if m else ""
        doc_id, text = docs[0]
        return f"{text.strip()} [{doc_id}]"

    # -- judge: overlap-based rubric scores on a 1..5 scale
    def _judge(self, prompt: str) -> str:
        docs = dict(_DOC.findall(prompt))
        question, answer = _between(prompt, "QUESTION"), _between(prompt, "ANSWER")
        cites = _CITE.findall(answer)
        body = tokens(_CITE.sub("", answer))
        ctx = set().union(*(tokens(t) for t in docs.values())) if docs else set()
        faith = len(body & ctx) / len(body) if body else 0.0
        q, a = self._emb.embed([question, _CITE.sub("", answer)])
        rel = float(np.clip(q @ a / 0.5, 0.0, 1.0))
        if cites and cites[0] in docs:
            support = len(body & tokens(docs[cites[0]])) / len(body) if body else 0.0
            cit = 0.5 + 0.5 * support
        else:
            cit = 0.0

        def s(x: float) -> int:
            return int(1 + round(4 * x))
        return f"faithfulness: {s(faith)}\nrelevance: {s(rel)}\ncitation: {s(cit)}"


def strip_think(text: str) -> str:
    """Remove any reasoning block a Qwen model may emit before its answer."""
    return _THINK.sub("", text).strip()


class OllamaLLM:
    """Local Qwen chat model served by Ollama (spec D v2, REQ-D-16). Output is untrusted text."""

    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: float | None = None,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
        self.client = ollama.make_client(base_url, timeout, transport)

    def check_ready(self) -> None:
        ollama.ensure_model(self.client, self.model)

    def version(self) -> str:
        return ollama.version(self.client)

    def complete(self, prompt: str, *, task: str, think: bool | None = None) -> str:
        """One chat call. Thinking follows REQ-D-24 unless `think` overrides it; a reply cut off by the
        token limit before any visible text raises LLMTruncated (REQ-D-27)."""
        thinking = task in think_tasks() if think is None else think
        options: dict = {"temperature": 0, "seed": SEED}
        if thinking:
            options["num_predict"] = int(os.environ.get("OLLAMA_THINK_MAX_TOKENS", THINK_MAX_TOKENS))
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                "think": thinking, "options": options}
        data = ollama.request(self.client, "POST", "/api/chat", model=self.model, json=body)
        reply = strip_think(str(data.get("message", {}).get("content", "")))
        if not reply and data.get("done_reason") == "length":
            raise LLMTruncated(f"{task}: token limit reached before any reply")
        return reply
