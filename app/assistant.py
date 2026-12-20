"""Build Part D's guarded support assistant for the /assist endpoint (spec E v1, REQ-E-19; spec E v3, REQ-E-26).

The scope threshold is re-derived at start-up with Part D's own rule (REQ-D-10): balanced accuracy on the
calibration half (golden questions 1-8 and the first half of the out-of-scope set). The holdout half is never used.
Dense retrieval uses an in-memory cosine index over the 18 documents, built on the first /assist call and never
written to disk, so the serving image needs no chromadb. Its scores match Part D's Chroma retriever (REQ-E-26).
"""
from __future__ import annotations

import json
from pathlib import Path

from src import rag
from src.backends import get_embedder, get_llm
from src.retrieval import HybridRetriever, InMemoryDenseRetriever, LexicalRetriever

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> list[dict]:
    return json.loads((ROOT / "data" / name).read_text())


def build_assistant(log_path: Path | str | None) -> rag.SupportAssistant:
    docs = _load("help_center.json")
    golden, oos = _load("golden_set.json"), _load("oos_questions.json")
    embedder, llm = get_embedder(), get_llm()
    dense = InMemoryDenseRetriever(docs, embedder)
    hybrid = HybridRetriever(LexicalRetriever(docs), dense)
    probe = rag.SupportAssistant(hybrid, dense, llm, 0.0, docs=docs)
    half = len(oos) // 2
    threshold, _ = rag.choose_threshold([probe.scope_score(g["question"]) for g in golden[:8]],
                                        [probe.scope_score(o["question"]) for o in oos[:half]])
    return rag.SupportAssistant(hybrid, dense, llm, threshold, docs=docs, log_path=log_path)
