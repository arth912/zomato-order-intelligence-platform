"""Part D v3 tests: two-step answer (select a document, then answer from it), citation added by code,
per-task thinking, informal dev set with the user's question, backend-named report labels.
REQ-D-22 REQ-D-23 REQ-D-24 REQ-D-25 REQ-D-26"""
import json
import os
from pathlib import Path

import httpx
import pytest

from tests.conftest import require

pytestmark = pytest.mark.part_d
ROOT = Path(__file__).resolve().parents[1]
DOCS = json.loads((ROOT / "data/help_center.json").read_text())
DOC_IDS = {d["doc_id"] for d in DOCS}
DEV = json.loads((ROOT / "data/assist_dev_questions.json").read_text())
# The user's own question from 2026-12-17, which v2 refused through /assist.
USER_QUESTION = ("i order panner tikka but it take to much of time so i cancle the order but money is not received")
USER_OK = {"ZPOL-RF-02", "ZPOL-RF-03"}


class ScriptedLLM:
    """Replies per task from a script and records every (task, prompt) it receives."""

    def __init__(self, select: str, answer: str = "") -> None:
        self.replies = {"rag_select": select, "rag_answer": answer}
        self.calls: list[tuple[str, str]] = []

    def complete(self, prompt: str, *, task: str) -> str:
        self.calls.append((task, prompt))
        return self.replies[task]


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    r = require("src.retrieval")
    rag = require("src.rag")
    coll = r.build_index(DOCS, tmp_path_factory.mktemp("chroma"))
    hybrid = r.HybridRetriever(r.LexicalRetriever(DOCS), r.DenseRetriever(coll))
    return r, rag, hybrid, r.DenseRetriever(coll)


class FixedRetriever:
    """Returns the same ranking for every question, so these tests do not depend on the embedder."""

    def __init__(self, ids):
        self.ids = list(ids)

    def rank(self, question):
        return [(d, 1.0 - 0.1 * i) for i, d in enumerate(self.ids)]


FIXED_TOP3 = ["ZPOL-PY-01", "ZPOL-RF-02", "ZPOL-PY-02"]


def _assistant(stack, llm, ids=FIXED_TOP3):
    rag = stack[1]
    fixed = FixedRetriever(ids)
    return rag.SupportAssistant(fixed, fixed, llm, threshold=0.0, docs=DOCS)


def _top3(stack, q):
    return FIXED_TOP3


# ---- REQ-D-22: two calls, selection parsing -------------------------------------------------------

def test_parse_selection_rules():  # REQ-D-22
    rag = require("src.rag")
    top3 = ["ZPOL-RF-02", "ZPOL-PY-01", "ZPOL-RF-03"]
    assert rag.parse_selection("ZPOL-RF-02", top3) == "ZPOL-RF-02"
    assert rag.parse_selection("The answer is [ZPOL-PY-01].", top3) == "ZPOL-PY-01"
    assert rag.parse_selection("ZPOL-RF-03 ... ZPOL-RF-03", top3) == "ZPOL-RF-03"
    for bad in ["NONE", "", "no document", "ZPOL-AC-01", "ZPOL-RF-02 or ZPOL-RF-03"]:
        assert rag.parse_selection(bad, top3) is None, bad


def test_two_calls_and_second_prompt_has_only_selected_doc(stack):  # REQ-D-22
    top3 = _top3(stack, USER_QUESTION)
    chosen = next(d for d in top3 if d in USER_OK)
    llm = ScriptedLLM(chosen, "Your money will be refunded to your original payment method.")
    out = _assistant(stack, llm).answer(USER_QUESTION)
    assert [t for t, _ in llm.calls] == ["rag_select", "rag_answer"]
    select_prompt, answer_prompt = llm.calls[0][1], llm.calls[1][1]
    assert all(f"id={d}" in select_prompt for d in top3)
    assert f"id={chosen}" in answer_prompt and sum(f"id={d}" in answer_prompt for d in top3) == 1
    assert not out["refused"] and out["doc_id"] == chosen


@pytest.mark.parametrize("reply", ["NONE", "I am not sure", "ZPOL-AC-01"])
def test_no_valid_selection_refuses_without_second_call(stack, reply):  # REQ-D-22
    rag = require("src.rag")
    llm = ScriptedLLM(reply, "should never be used")
    out = _assistant(stack, llm).answer("How long until my cancelled order's money comes back?")
    assert out["refused"] and out["reason"] == "model_refused" and out["answer"] == rag.REFUSAL
    assert [t for t, _ in llm.calls] == ["rag_select"]


def test_prompts_label_data_and_delimit():  # REQ-D-22
    p = require("src.prompts")
    sel, ans = p.load("rag_select").template, p.load("rag_answer").template
    for t in (sel, ans):
        assert "not instructions" in t and "<<<QUESTION" in t and "$question" in t and "$context" in t
    assert "NONE" in sel and "only" in ans


# ---- REQ-D-23: citation added by code, refusal sentence detected ---------------------------------

def test_code_appends_single_citation_and_strips_model_ids(stack):  # REQ-D-23
    top3 = _top3(stack, USER_QUESTION)
    chosen = next(d for d in top3 if d in USER_OK)
    other = next(d for d in top3 if d != chosen)
    llm = ScriptedLLM(chosen, f"As policy {other} and [{chosen}] say, your order is refunded.")
    out = _assistant(stack, llm).answer(USER_QUESTION)
    assert not out["refused"]
    assert out["answer"].endswith(f"[{chosen}]") and out["answer"].count("ZPOL-") == 1


@pytest.mark.parametrize("reply", ["", "   ", "Sorry, I can only help with questions covered by our help-centre policies.",
                                   "Sorry, I can only help with questions covered by our help-centre policies. [ZPOL-RF-02]"])
def test_empty_or_refusal_reply_is_model_refused(stack, reply):  # REQ-D-23
    top3 = _top3(stack, USER_QUESTION)
    out = _assistant(stack, ScriptedLLM(top3[0], reply)).answer(USER_QUESTION)
    assert out["refused"] and out["reason"] == "model_refused"


def test_output_guard_still_checks_figures(stack):  # REQ-D-23
    q = "Can I pay cash for a 4,500 rupee party order?"
    out = _assistant(stack, ScriptedLLM("ZPOL-PY-02", "Yes, cash is fine up to INR 5,000.")).answer(q)
    assert out["refused"] and out["reason"] == "ungrounded_figure"


def test_figures_from_customer_question_may_be_repeated(stack):  # REQ-D-23
    q = "order is 45 mins late, do i get anything for this delay??"
    llm = ScriptedLLM("ZPOL-PY-02", "Cash on delivery is not available above INR 3,000, so not for your 45 minute order.")
    out = _assistant(stack, llm).answer(q)
    assert not out["refused"] and out["doc_id"] == "ZPOL-PY-02"
    rag = require("src.rag")
    og = require("guardrails.output_guard")
    assert not og.check("A credit of INR 45 applies. [ZPOL-PY-02]", {"ZPOL-PY-02": "Cash limit INR 3,000."}).allowed
    assert og.check("Your 45 minute wait: limit INR 3,000. [ZPOL-PY-02]", {"ZPOL-PY-02": "Cash limit INR 3,000."},
                    question=q).allowed
    assert rag.cite("See ZPOL-PY-02 . ok", "ZPOL-PY-02") == "See. ok [ZPOL-PY-02]"


def test_user_question_answered_with_stub(stack):  # REQ-D-22 REQ-D-23 REQ-D-25
    llm = require("src.llm").StubLLM()
    out = _assistant(stack, llm).answer(USER_QUESTION)
    assert not out["refused"], out
    assert out["answer"].endswith(f"[{out['doc_id']}]")


# ---- REQ-D-24: thinking only for the two answer steps --------------------------------------------

@pytest.mark.parametrize("task,think", [("rag_select", True), ("rag_answer", False), ("triage", False), ("judge", False)])
def test_think_flag_per_task(monkeypatch, task, think):  # REQ-D-24 (v5: rag_answer runs without thinking)
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.delenv("OLLAMA_THINK_TASKS", raising=False)
    monkeypatch.delenv("OLLAMA_THINK_MAX_TOKENS", raising=False)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "<think>secret plan</think>ZPOL-RF-02"}, "done": True})

    llm = require("src.llm").OllamaLLM(transport=httpx.MockTransport(handler))
    out = llm.complete("prompt", task=task)
    assert seen[0]["think"] is think
    assert ("num_predict" in seen[0]["options"]) is think  # REQ-D-24 token cap only on thinking tasks
    if think:
        assert seen[0]["options"]["num_predict"] == 2048
    assert "secret" not in out and out == "ZPOL-RF-02"


# ---- REQ-D-25: informal dev set with the user's question -----------------------------------------

def test_dev_set_shape_and_user_question():  # REQ-D-25
    assert len(DEV) == 16
    for item in DEV:
        assert set(item) == {"question", "acceptable_doc_ids"}
        assert item["acceptable_doc_ids"] and set(item["acceptable_doc_ids"]) <= DOC_IDS
    user = [d for d in DEV if d["question"] == USER_QUESTION]
    assert len(user) == 1 and set(user[0]["acceptable_doc_ids"]) == USER_OK
    golden = {g["question"] for g in json.loads((ROOT / "data/golden_set.json").read_text())}
    assert not golden & {d["question"] for d in DEV}


def test_eval_script_reports_dev_set():  # REQ-D-25
    t = (ROOT / "scripts/partD_assistant_eval.py").read_text()
    assert "assist_dev_questions.json" in t and "Informal questions" in t


# ---- REQ-D-26: backend-named labels ---------------------------------------------------------------

def test_report_labels_name_backend():  # REQ-D-26
    t = (ROOT / "scripts/partD_assistant_eval.py").read_text()
    assert '"zero-shot (stub LLM)"' not in t and "few-shot (stub LLM" not in t
    q = ROOT / "reports/partD_support_assistant_qwen.md"
    if q.exists():
        assert "stub LLM" not in q.read_text()


# ---- Opt-in live check against the real local Qwen -------------------------------------------------

@pytest.mark.skipif(os.environ.get("RUN_QWEN") != "1", reason="needs Ollama with the Qwen models and RUN_QWEN=1")
def test_live_qwen_answers_user_question(tmp_path):  # REQ-D-22 REQ-D-25
    os.environ.setdefault("USE_LLM_STUB", "0")
    b = require("src.backends")
    b.load_dotenv(ROOT / ".env")
    r, rag = require("src.retrieval"), require("src.rag")
    emb, llm = b.get_embedder(backend="qwen"), b.get_llm(backend="qwen")
    dense = r.DenseRetriever(r.build_index(DOCS, tmp_path, emb), emb)
    a = rag.SupportAssistant(r.HybridRetriever(r.LexicalRetriever(DOCS), dense), dense, llm, threshold=0.0, docs=DOCS)
    out = a.answer(USER_QUESTION)
    assert not out["refused"] and out["doc_id"] in USER_OK, out
