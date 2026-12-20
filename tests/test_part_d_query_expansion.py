"""Query expansion and the 100-word answer cap (spec D v7)."""
import json
from pathlib import Path

from src import rag
from src.retrieval import HybridRetriever, InMemoryDenseRetriever, LexicalRetriever, expand_query

ROOT = Path(__file__).resolve().parents[1]
DOCS = json.loads((ROOT / "data" / "help_center.json").read_text())
HYBRID = HybridRetriever(LexicalRetriever(DOCS), InMemoryDenseRetriever(DOCS))


def test_reported_wrong_dish_question_retrieves_rf01_first():
    q = "I have order biriyani and they deliver chines I request refund but it didn't added to my bank"
    assert HYBRID.rank(q)[0][0] == "ZPOL-RF-01"


def test_every_failure_scenario_in_top3():
    for s in json.loads((ROOT / "data" / "assist_failure_scenarios.json").read_text()):
        top = [d for d, _ in HYBRID.rank(s["question"])[:3]]
        assert set(top) & set(s["acceptable_doc_ids"]), s["question"]


def test_cancelled_order_never_gets_wrong_item_words():
    q = expand_query("i order panner tikka but it take to much of time so i cancle the order but money is not received")
    assert "wrong or missing" not in q and "cancel the order" in q


def test_plain_question_unchanged():
    assert expand_query("How can I change the mobile number linked to my profile?") == \
        "How can I change the mobile number linked to my profile?"


def test_answer_capped_at_100_words():
    long = " ".join(["Your refund is approved within one day."] * 30)
    out = rag.cap_words(long)
    assert len(out.split()) <= 100 and out.endswith(".")
    assert rag.cap_words("short answer.") == "short answer."
