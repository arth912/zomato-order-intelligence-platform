"""Guarded retrieval-augmented support assistant (spec D v1 REQ-D-7, -8, -10, -14; v3 REQ-D-22, -23).

Flow: input guard -> retrieve top-k -> scope check on top dense score -> select prompt -> LLM picks one
retrieved doc or NONE -> answer prompt with that doc only -> LLM -> code adds the citation -> output guard -> log.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from guardrails import input_guard, output_guard
from src import prompts
from src.llm import LLMClient
from src.retrieval import TOP_K
from src.security.redact import pseudonymise, redact_text

REFUSAL = output_guard.REFUSAL
HELP_CENTER = Path(__file__).resolve().parents[1] / "data" / "help_center.json"
DOC_ID = re.compile(r"[A-Z]{2,5}-[A-Z]{2}-\d{2}")


def parse_selection(reply: str, retrieved: list[str]) -> str | None:
    """The one retrieved doc_id the model picked, or None (NONE, no id, an id not retrieved, or two ids)."""
    ids = set(DOC_ID.findall(reply))
    if len(ids) != 1:
        return None
    doc_id = ids.pop()
    return doc_id if doc_id in retrieved else None


def cite(reply: str, doc_id: str) -> str:
    """Drop any doc_id-shaped text the model wrote and append the selected doc's citation."""
    body = DOC_ID.sub("", reply).replace("[]", "")
    body = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"[ \t]+", " ", body)).strip()
    return f"{body} [{doc_id}]"


def format_context(docs: list[tuple[str, str]]) -> str:
    """Delimit each retrieved document so the prompt can label it as data."""
    return "\n".join(f"<<<DOC id={doc_id}>>>\n{text}\nDOC>>>" for doc_id, text in docs)


def choose_threshold(in_scope: list[float], out_scope: list[float]) -> tuple[float, float]:
    """Pick the refusal threshold (refuse if score < t) that maximises balanced accuracy; ties keep the lowest t."""
    values = sorted(set(in_scope) | set(out_scope))
    candidates = [values[0] - 1e-9] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [values[-1] + 1e-9]
    best_t, best_b = candidates[0], -1.0
    for t in candidates:
        tpr = sum(s >= t for s in in_scope) / len(in_scope)
        tnr = sum(s < t for s in out_scope) / len(out_scope)
        b = (tpr + tnr) / 2
        if b > best_b + 1e-12:
            best_t, best_b = t, b
    return best_t, best_b


class SupportAssistant:
    def __init__(self, retriever, dense, llm: LLMClient, threshold: float, docs: list[dict] | None = None,
                 log_path: str | Path | None = None, top_k: int = TOP_K) -> None:
        self.retriever, self.dense, self.llm = retriever, dense, llm
        self.threshold, self.top_k = threshold, top_k
        docs = docs if docs is not None else json.loads(HELP_CENTER.read_text())
        self.texts = {d["doc_id"]: d["text"] for d in docs}
        self.log_path = Path(log_path) if log_path else None

    def scope_score(self, question: str) -> float:
        return float(self.dense.rank(question)[0][1])

    def answer(self, question: str, session_id: str | None = None) -> dict:
        g = input_guard.check(question)
        if not g.allowed:
            return self._finish(question, session_id, REFUSAL, None, 0.0, True, g.reason)
        q = g.text
        score = self.scope_score(q)
        if score < self.threshold:
            return self._finish(q, session_id, REFUSAL, None, score, True, "out_of_scope")
        ctx = [(d, self.texts[d]) for d, _ in self.retriever.rank(q)[: self.top_k]]
        pick = self.llm.complete(prompts.fill("rag_select", context=format_context(ctx), question=q), task="rag_select")
        doc_id = parse_selection(pick, [d for d, _ in ctx])
        if doc_id is None:
            return self._finish(q, session_id, REFUSAL, None, score, True, "model_refused")
        prompt = prompts.fill("rag_answer", context=format_context([(doc_id, self.texts[doc_id])]), question=q)
        raw = self.llm.complete(prompt, task="rag_answer").strip()
        if not raw or REFUSAL in raw:
            return self._finish(q, session_id, REFUSAL, None, score, True, "model_refused")
        o = output_guard.check(cite(raw, doc_id), dict(ctx), question=q)
        return self._finish(q, session_id, o.text, o.doc_id, score, not o.allowed, o.reason)

    def _finish(self, question: str, session_id: str | None, answer: str, doc_id: str | None,
                score: float, refused: bool, reason: str) -> dict:
        out = {"answer": answer, "doc_id": doc_id, "score": round(score, 4), "refused": refused, "reason": reason}
        if self.log_path:
            self._log(question, session_id, out)
        return out

    def _log(self, question: str, session_id: str | None, out: dict) -> None:
        """One JSON line: pseudonymised session, redacted question, outcome; never raw text or ids."""
        session = None
        if session_id is not None:
            try:
                session = pseudonymise(session_id)
            except ValueError:
                session = "unkeyed"
        line = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "session": session,
                "question": redact_text(question)[:200] if out["reason"] not in ("prompt_injection", "too_long")
                else "[blocked]",
                "doc_id": out["doc_id"], "score": out["score"], "refused": out["refused"], "reason": out["reason"]}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
