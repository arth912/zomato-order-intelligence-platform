"""Part D Stage 2 tests: index, retrievers, answers, judge. REQ-D-4 REQ-D-5 REQ-D-6 REQ-D-7 REQ-D-8 REQ-D-9"""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import require

pytestmark = pytest.mark.part_d
ROOT = Path(__file__).resolve().parents[1]
DOCS = json.loads((ROOT / "data/help_center.json").read_text())
GOLDEN = json.loads((ROOT / "data/golden_set.json").read_text())


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    r = require("src.retrieval")
    rag = require("src.rag")
    llm = require("src.llm").StubLLM()
    coll = r.build_index(DOCS, tmp_path_factory.mktemp("chroma"))
    hybrid = r.HybridRetriever(r.LexicalRetriever(DOCS), r.DenseRetriever(coll))
    return r, rag, llm, hybrid, coll


def test_embedder_shape_norm_determinism():  # REQ-D-4
    e = require("src.embeddings").HashedNgramEmbedder()
    a, b = e.embed(["refund for my order"]), e.embed(["refund for my order"])
    assert a.shape == (1, 384) and np.allclose(a, b)
    assert np.linalg.norm(a[0]) == pytest.approx(1.0)


def test_build_index_idempotent(tmp_path):  # REQ-D-4
    r = require("src.retrieval")
    assert r.build_index(DOCS, tmp_path).count() == 18
    c = r.build_index(DOCS, tmp_path)
    assert c.count() == 18
    assert sorted(c.get()["ids"]) == sorted(d["doc_id"] for d in DOCS)


def test_metrics_on_fixture():  # REQ-D-5
    r = require("src.retrieval")
    ranks = [1, 2, 5]  # positions of the expected doc for three questions
    assert r.mrr(ranks) == pytest.approx((1 + 0.5 + 0.2) / 3)
    assert r.hit_at_k(ranks, 1) == pytest.approx(1 / 3)
    assert r.hit_at_k(ranks, 3) == pytest.approx(2 / 3)


def test_rrf_fusion_fixture():  # REQ-D-5
    r = require("src.retrieval")
    fused = r.rrf([["a", "b", "c"], ["b", "c", "a"]], k=60)
    assert [d for d, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_four_retrievers_and_rerank_equals_hybrid(stack):  # REQ-D-5
    r, _, _, hybrid, coll = stack
    rr = r.RerankHybridRetriever(hybrid)
    q = GOLDEN[0]["question"]
    assert [d for d, _ in rr.rank(q)] == [d for d, _ in hybrid.rank(q)]
    for ret in (r.LexicalRetriever(DOCS), r.DenseRetriever(coll), hybrid, rr):
        ranked = ret.rank(q)
        assert len(ranked) == 18 and len({d for d, _ in ranked}) == 18


def test_settings_fixed_and_golden_not_used_in_src():  # REQ-D-6
    r = require("src.retrieval")
    assert r.TOP_K == 3 and r.RRF_K == 60
    for f in ["retrieval.py", "rag.py", "embeddings.py", "triage.py"]:
        assert "golden" not in (ROOT / "src" / f).read_text().lower()


def test_answers_cite_top3_and_figures_grounded(stack):  # REQ-D-7
    r, rag, llm, hybrid, coll = stack
    a = rag.SupportAssistant(hybrid, r.DenseRetriever(coll), llm, threshold=0.0)
    text = {d["doc_id"]: d["text"] for d in DOCS}
    answered = 0
    for g in GOLDEN:
        out = a.answer(g["question"])
        assert set(out) >= {"answer", "doc_id", "score", "refused", "reason"}
        if out["refused"]:
            assert out["answer"] == rag.REFUSAL
            continue
        answered += 1
        top3 = [d for d, _ in hybrid.rank(g["question"])[:3]]
        assert out["doc_id"] in top3
        assert f"[{out['doc_id']}]" in out["answer"]
        for num in re.findall(r"\d+", out["answer"].replace(f"[{out['doc_id']}]", "")):
            assert num in text[out["doc_id"]]
    assert answered >= 12


def test_rag_prompt_rules():  # REQ-D-8 (v3: select prompt + answer prompt)
    p = require("src.prompts")
    sel, t = p.load("rag_select").template, p.load("rag_answer").template
    rag = require("src.rag")
    assert "doc_id" in sel and "NONE" in sel and "not instructions" in sel
    assert "only" in t and "not instructions" in t and "$context" in t
    ctx = rag.format_context([("ZPOL-RF-01", "Refunds are approved.")])
    assert ctx.startswith("<<<DOC id=ZPOL-RF-01") and ctx.rstrip().endswith("DOC>>>")


def test_judge_scores_and_sanity_check():  # REQ-D-9
    llm = require("src.llm").StubLLM()
    j = require("src.judge")
    text = {d["doc_id"]: d["text"] for d in DOCS}
    ids = [d["doc_id"] for d in DOCS]
    wins = 0
    for g in GOLDEN:
        # Reference-guided sanity check: the judge sees the expected document as context, so a
        # wrong-document answer should lose on faithfulness and citation regardless of retrieval.
        good_id = g["expected_doc_id"]
        bad_id = ids[(ids.index(good_id) + 9) % len(ids)]
        ctx = [(good_id, text[good_id])]
        good = j.judge(g["question"], f"{text[good_id]} [{good_id}]", ctx, llm)
        bad = j.judge(g["question"], f"{text[bad_id]} [{bad_id}]", ctx, llm)
        for s in (good, bad):
            assert set(s) == {"faithfulness", "relevance", "citation"}
            assert all(1 <= v <= 5 for v in s.values())
        wins += sum(good.values()) > sum(bad.values())
    assert wins >= 14
