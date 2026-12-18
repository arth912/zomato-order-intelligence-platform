"""Part D v2 tests: local Qwen backend through Ollama, faked with httpx.MockTransport (no network, no model).
REQ-D-16 REQ-D-17 REQ-D-18 REQ-D-19 REQ-D-20 REQ-D-21"""
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from tests.conftest import require

pytestmark = [pytest.mark.part_d, pytest.mark.security]
ROOT = Path(__file__).resolve().parents[1]
DOCS = json.loads((ROOT / "data/help_center.json").read_text())
LOOPBACK = "http://127.0.0.1:11434"


class FakeOllama:
    """Records requests and answers like Ollama's chat, embed, tags and version endpoints."""

    def __init__(self, reply="Category: refund", models=("qwen3:1.7b", "qwen3-embedding:0.6b")):
        self.reply, self.models, self.requests = reply, list(models), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append((request.url.path, body))
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"role": "assistant", "content": self.reply}, "done": True})
        if request.url.path == "/api/embed":
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            vecs = [[float(len(t) % 7 + 1), 2.0, float(i + 1)] for i, t in enumerate(texts)]
            return httpx.Response(200, json={"embeddings": vecs})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in self.models]})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.0-test"})
        return httpx.Response(404)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", LOOPBACK)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_EMBED_MODEL", raising=False)
    return monkeypatch


def test_chat_request_shape_and_reply(env):  # REQ-D-16
    llm_mod = require("src.llm")
    fake = FakeOllama(reply="Category: account")
    llm = llm_mod.OllamaLLM(transport=httpx.MockTransport(fake))
    assert llm.complete("classify this", task="triage") == "Category: account"
    path, body = fake.requests[-1]
    assert path == "/api/chat" and body["model"] == "qwen3:1.7b" and body["stream"] is False
    assert body["messages"] == [{"role": "user", "content": "classify this"}]
    assert body["options"]["temperature"] == 0 and body["options"]["seed"] == 42 and body["think"] is False


def test_get_llm_switch(env):  # REQ-D-16
    b = require("src.backends")
    llm_mod = require("src.llm")
    env.delenv("USE_LLM_STUB", raising=False)
    assert isinstance(b.get_llm(), llm_mod.StubLLM)
    env.setenv("USE_LLM_STUB", "1")
    assert isinstance(b.get_llm(), llm_mod.StubLLM)
    env.setenv("USE_LLM_STUB", "0")
    env.setenv("OLLAMA_MODEL", "qwen3:4b")
    got = b.get_llm(transport=httpx.MockTransport(FakeOllama()))
    assert isinstance(got, llm_mod.OllamaLLM) and got.model == "qwen3:4b"
    assert isinstance(b.get_llm("stub"), llm_mod.StubLLM)


def test_embedder_normalised_and_separate_collections(env, tmp_path):  # REQ-D-17
    e = require("src.embeddings")
    r = require("src.retrieval")
    fake = FakeOllama()
    emb = e.OllamaEmbedder(transport=httpx.MockTransport(fake))
    v = emb.embed(["refund please", "late"])
    assert v.shape == (2, 3) and np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert fake.requests[-1][1]["model"] == "qwen3-embedding:0.6b"
    hashed = e.HashedNgramEmbedder()
    assert r.collection_name(emb) != r.collection_name(hashed)
    c1 = r.build_index(DOCS, tmp_path, hashed)
    c2 = r.build_index(DOCS, tmp_path, emb)
    assert c1.name != c2.name and c1.count() == 18 and c2.count() == 18
    dense = r.DenseRetriever(c2, emb)
    assert len(dense.rank("refund")) == 18


def test_missing_model_and_unreachable_server_fail_loudly(env):  # REQ-D-18
    llm_mod = require("src.llm")
    e = require("src.embeddings")
    o = require("src.ollama")
    llm = llm_mod.OllamaLLM(transport=httpx.MockTransport(FakeOllama(models=["llama3:8b"])))
    with pytest.raises(o.OllamaError, match="ollama pull qwen3:1.7b"):
        llm.check_ready()
    emb = e.OllamaEmbedder(transport=httpx.MockTransport(FakeOllama(models=["qwen3:1.7b"])))
    with pytest.raises(o.OllamaError, match="ollama pull qwen3-embedding:0.6b"):
        emb.check_ready()

    def down(request):
        raise httpx.ConnectError("refused", request=request)
    dead = llm_mod.OllamaLLM(transport=httpx.MockTransport(down))
    with pytest.raises(o.OllamaError, match="not reachable"):
        dead.check_ready()
    with pytest.raises(o.OllamaError):
        dead.complete("x", task="triage")


def test_ready_model_passes_with_latest_tag(env):  # REQ-D-18
    llm_mod = require("src.llm")
    llm = llm_mod.OllamaLLM(model="qwen3", transport=httpx.MockTransport(FakeOllama(models=["qwen3:latest"])))
    llm.check_ready()
    assert llm.version() == "0.0-test"


def test_report_per_backend():  # REQ-D-19
    b = require("src.backends")
    assert b.report_path("stub") == Path("reports/partD_support_assistant.md")
    assert b.report_path("qwen") == Path("reports/partD_support_assistant_qwen.md")
    with pytest.raises(ValueError):
        b.report_path("gpt")
    s = (ROOT / "scripts/partD_assistant_eval.py").read_text()
    assert "--backend" in s and "report_path" in s
    assert "--backend" in (ROOT / "scripts/partD_build_index.py").read_text()
    stub_report = (ROOT / "reports/partD_support_assistant.md").read_text()
    assert "Backend: stub" in stub_report


def test_think_blocks_stripped_and_labels_parsed(env):  # REQ-D-20
    llm_mod = require("src.llm")
    t = require("src.triage")
    assert llm_mod.strip_think("<think>hmm, refund?</think>\nCategory: refund") == "Category: refund"
    fake = FakeOllama(reply="<think>it is about money</think>Category: payment_failure")
    llm = llm_mod.OllamaLLM(transport=httpx.MockTransport(fake))
    assert t.zero_shot(["charged two times"], llm) == ["payment_failure"]
    fake.reply = "I am not sure"
    assert t.zero_shot(["charged two times"], llm) == ["unknown"]


def test_qwen_answer_still_goes_through_output_guard(env, tmp_path):  # REQ-D-20
    llm_mod = require("src.llm")
    r = require("src.retrieval")
    rag = require("src.rag")
    fake = FakeOllama(reply="You get a credit of INR 999 for the delay. [ZPOL-DL-01]")
    llm = llm_mod.OllamaLLM(transport=httpx.MockTransport(fake))
    coll = r.build_index(DOCS, tmp_path)
    hyb = r.HybridRetriever(r.LexicalRetriever(DOCS), r.DenseRetriever(coll))
    a = rag.SupportAssistant(hyb, r.DenseRetriever(coll), llm, threshold=0.0)
    out = a.answer("My food came 40 minutes later than promised, do I get anything?")
    assert out["refused"] and out["answer"] == rag.REFUSAL
    assert out["reason"] in {"ungrounded_figure", "citation_not_retrieved"}


def test_judge_unparseable_scores_one(env):  # REQ-D-20
    llm_mod = require("src.llm")
    j = require("src.judge")
    llm = llm_mod.OllamaLLM(transport=httpx.MockTransport(FakeOllama(reply="<think>x</think>faithfulness: 4\nwhatever")))
    s = j.judge("q", "a [ZPOL-RF-01]", [("ZPOL-RF-01", "text")], llm)
    assert s == {"faithfulness": 4, "relevance": 1, "citation": 1}


@pytest.mark.parametrize("url", ["http://10.0.0.5:11434", "http://example.org:11434", "http://127.0.0.1.evil.test",
                                 "file:///etc/passwd", ""])
def test_non_loopback_or_missing_url_rejected(env, url):  # REQ-D-21
    llm_mod = require("src.llm")
    e = require("src.embeddings")
    env.setenv("OLLAMA_URL", url)
    with pytest.raises(ValueError):
        llm_mod.OllamaLLM(transport=httpx.MockTransport(FakeOllama()))
    with pytest.raises(ValueError):
        e.OllamaEmbedder(transport=httpx.MockTransport(FakeOllama()))


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"])
def test_loopback_urls_accepted(env, url):  # REQ-D-21
    o = require("src.ollama")
    env.setenv("OLLAMA_URL", url)
    assert o.base_url() == url
