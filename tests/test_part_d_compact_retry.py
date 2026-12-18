"""Part D v5/v6 tests: thinking per task (v6 default: both answer steps), token-limit detection, one compact retry.
REQ-D-24 REQ-D-27 REQ-D-28 REQ-D-29"""
import json
from pathlib import Path

import httpx
import pytest

from tests.conftest import require

pytestmark = pytest.mark.part_d
ROOT = Path(__file__).resolve().parents[1]
DOCS = json.loads((ROOT / "data/help_center.json").read_text())
TOP3 = ["ZPOL-RF-02", "ZPOL-RF-03", "ZPOL-PY-01"]
QUESTION = "How long until my cancelled order's money comes back?"
CUT = "cut"  # scripted marker: this call ran out of tokens


class FixedRetriever:
    def __init__(self, ids):
        self.ids = list(ids)

    def rank(self, question):
        return [(d, 1.0 - 0.1 * i) for i, d in enumerate(self.ids)]


class ScriptedLLM:
    """Plays a list of replies per task; CUT raises LLMTruncated. Records (task, think, prompt)."""

    def __init__(self, select, answer=("Refunded to your original payment method in 5 to 7 working days.",)):
        self.script = {"rag_select": list(select), "rag_answer": list(answer)}
        self.calls: list[tuple[str, object, str]] = []

    def complete(self, prompt, *, task, think=None):
        self.calls.append((task, think, prompt))
        reply = self.script[task].pop(0)
        if reply == CUT:
            raise require("src.llm").LLMTruncated(task)
        return reply


def _assistant(llm, docs=DOCS, ids=TOP3, log_path=None):
    rag = require("src.rag")
    fixed = FixedRetriever(ids)
    return rag.SupportAssistant(fixed, fixed, llm, threshold=0.0, docs=docs, log_path=log_path)


def _fake_ollama(monkeypatch, message, done_reason="stop"):
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": message, "done": True, "done_reason": done_reason})

    return require("src.llm").OllamaLLM(transport=httpx.MockTransport(handler)), seen


# ---- REQ-D-24 (v6): thinking for rag_select and rag_answer by default, configurable, per-call override

@pytest.mark.parametrize("task,think", [("rag_select", True), ("rag_answer", True), ("triage", False), ("judge", False)])
def test_default_think_tasks(monkeypatch, task, think):  # REQ-D-24
    monkeypatch.delenv("OLLAMA_THINK_TASKS", raising=False)
    monkeypatch.delenv("OLLAMA_THINK_MAX_TOKENS", raising=False)
    llm, seen = _fake_ollama(monkeypatch, {"content": "ZPOL-RF-02"})
    llm.complete("prompt", task=task)
    assert seen[0]["think"] is think
    assert seen[0]["options"].get("num_predict") == (2048 if think else None)


def test_think_tasks_and_cap_from_env(monkeypatch):  # REQ-D-24
    monkeypatch.setenv("OLLAMA_THINK_TASKS", "rag_select")
    monkeypatch.setenv("OLLAMA_THINK_MAX_TOKENS", "3000")
    llm, seen = _fake_ollama(monkeypatch, {"content": "ok"})
    llm.complete("p", task="rag_answer")
    llm.complete("p", task="rag_select")
    assert seen[0]["think"] is False and "num_predict" not in seen[0]["options"]
    assert seen[1]["think"] is True and seen[1]["options"]["num_predict"] == 3000


def test_think_override_off_sends_no_cap(monkeypatch):  # REQ-D-24
    monkeypatch.delenv("OLLAMA_THINK_TASKS", raising=False)
    llm, seen = _fake_ollama(monkeypatch, {"content": "ZPOL-RF-02"})
    llm.complete("p", task="rag_select", think=False)
    assert seen[0]["think"] is False and "num_predict" not in seen[0]["options"]


# ---- REQ-D-27: a reply cut off by the token limit is raised, not returned empty --------------------

@pytest.mark.parametrize("message", [{"content": "", "thinking": "long plan"}, {"content": "<think>still going"},
                                     {"content": "   "}])
def test_truncated_empty_reply_raises(monkeypatch, message):  # REQ-D-27
    llm_mod = require("src.llm")
    llm, _ = _fake_ollama(monkeypatch, message, done_reason="length")
    with pytest.raises(llm_mod.LLMTruncated):
        llm.complete("p", task="rag_select")


def test_cut_off_reply_with_text_is_returned(monkeypatch):  # REQ-D-27
    llm, _ = _fake_ollama(monkeypatch, {"content": "Refunds take 5 to 7"}, done_reason="length")
    assert llm.complete("p", task="rag_answer") == "Refunds take 5 to 7"


def test_empty_reply_that_stopped_normally_is_not_truncation(monkeypatch):  # REQ-D-27
    llm, _ = _fake_ollama(monkeypatch, {"content": ""}, done_reason="stop")
    assert llm.complete("p", task="rag_select") == ""


def test_stub_accepts_think_override():  # REQ-D-27
    stub = require("src.llm").StubLLM()
    assert stub.complete("<<<DOC id=ZPOL-RF-02>>>\nx\nDOC>>>", task="rag_select", think=False) == "ZPOL-RF-02"


# ---- REQ-D-28: one compact retry, then model_truncated ---------------------------------------------

def test_compact_context_shortens_long_docs_only():  # REQ-D-28
    rag = require("src.rag")
    long = "First rule applies. Second rule applies. Third rule has INR 99. " + "x" * 500
    short = "One sentence only."
    out = dict(rag.compact_context([("ZPOL-AA-01", long), ("ZPOL-AA-02", short)]))
    assert out["ZPOL-AA-01"] == "First rule applies. Second rule applies."
    assert out["ZPOL-AA-02"] == short
    one_huge = "y" * 1000
    assert len(dict(rag.compact_context([("ZPOL-AA-03", one_huge)]))["ZPOL-AA-03"]) <= 400


def test_select_cut_off_then_compact_retry_answers():  # REQ-D-28
    llm = ScriptedLLM([CUT, "ZPOL-RF-02"])
    out = _assistant(llm).answer(QUESTION)
    assert not out["refused"] and out["doc_id"] == "ZPOL-RF-02" and out["compacted"] is True
    assert [(t, k) for t, k, _ in llm.calls] == [("rag_select", None), ("rag_select", False), ("rag_answer", None)]
    retry_prompt = llm.calls[1][2]
    assert all(f"id={d}" in retry_prompt for d in TOP3) and "not instructions" in retry_prompt


def test_answer_cut_off_then_compact_retry_answers():  # REQ-D-28
    llm = ScriptedLLM(["ZPOL-RF-02"], [CUT, "Refunded in full within 5 to 7 working days."])
    out = _assistant(llm).answer(QUESTION)
    assert not out["refused"] and out["compacted"] is True and out["answer"].endswith("[ZPOL-RF-02]")
    assert [(t, k) for t, k, _ in llm.calls] == [("rag_select", None), ("rag_answer", None), ("rag_answer", False)]


@pytest.mark.parametrize("select,answer,n_calls", [([CUT, CUT], [], 2), (["ZPOL-RF-02"], [CUT, CUT], 3)])
def test_second_cut_off_refuses_model_truncated(select, answer, n_calls):  # REQ-D-28
    rag = require("src.rag")
    llm = ScriptedLLM(select, answer)
    out = _assistant(llm).answer(QUESTION)
    assert out["refused"] and out["reason"] == "model_truncated" and out["answer"] == rag.REFUSAL
    assert out["doc_id"] is None and len(llm.calls) == n_calls


def test_normal_reply_makes_no_retry():  # REQ-D-28
    llm = ScriptedLLM(["ZPOL-RF-02"])
    out = _assistant(llm).answer(QUESTION)
    assert not out["refused"] and out["compacted"] is False and len(llm.calls) == 2


def test_guard_checks_full_text_after_compact_retry():  # REQ-D-28
    long = ("Late orders get a delay credit. The credit goes to the wallet. "
            "Orders more than 60 minutes late get INR 150 instead.")
    docs = [{"doc_id": "ZPOL-DL-09", "text": long}]
    q = "my order was very late, what do i get?"
    ok = _assistant(ScriptedLLM(["ZPOL-DL-09"], [CUT, "You get INR 150 if it was over 60 minutes late."]),
                    docs=docs, ids=["ZPOL-DL-09"]).answer(q)
    assert not ok["refused"] and ok["compacted"] is True  # INR 150 is in the full text, not the compact one
    bad = _assistant(ScriptedLLM(["ZPOL-DL-09"], [CUT, "You get INR 500."]), docs=docs, ids=["ZPOL-DL-09"]).answer(q)
    assert bad["refused"] and bad["reason"] == "ungrounded_figure"


def test_log_line_fields_unchanged_after_retry(tmp_path):  # REQ-D-28
    log = tmp_path / "assistant.jsonl"
    _assistant(ScriptedLLM([CUT, CUT]), log_path=log).answer(QUESTION, session_id="s-1")
    line = json.loads(log.read_text().splitlines()[0])
    assert set(line) == {"ts", "session", "question", "doc_id", "score", "refused", "reason"}
    assert line["reason"] == "model_truncated"


# ---- REQ-D-29: the report counts compact retries and truncation refusals --------------------------

def test_eval_script_reports_compact_retries():  # REQ-D-29
    t = (ROOT / "scripts/partD_assistant_eval.py").read_text()
    assert '"compacted"' in t and "model_truncated" in t and "compact retry" in t
