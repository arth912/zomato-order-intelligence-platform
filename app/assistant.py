"""Build Part D's guarded support assistant for the /assist endpoint (spec E v1, REQ-E-19).

The scope threshold is re-derived at start-up with Part D's own rule (REQ-D-10): balanced accuracy on the
calibration half (golden questions 1-8 and the first half of the out-of-scope set). The holdout half is never used.
The Chroma index lives in a writable working directory (ASSIST_CHROMA_PATH), never in the image.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from src import rag
from src.backends import get_embedder, get_llm
from src.retrieval import DenseRetriever, HybridRetriever, LexicalRetriever, build_index

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> list[dict]:
    return json.loads((ROOT / "data" / name).read_text())


def build_assistant(log_path: Path | str | None) -> rag.SupportAssistant:
    docs = _load("help_center.json")
    golden, oos = _load("golden_set.json"), _load("oos_questions.json")
    embedder, llm = get_embedder(), get_llm()
    chroma = os.environ.get("ASSIST_CHROMA_PATH") or tempfile.mkdtemp(prefix="orderiq-chroma-")
    dense = DenseRetriever(build_index(docs, chroma, embedder), embedder)
    hybrid = HybridRetriever(LexicalRetriever(docs), dense)
    probe = rag.SupportAssistant(hybrid, dense, llm, 0.0, docs=docs)
    half = len(oos) // 2
    threshold, _ = rag.choose_threshold([probe.scope_score(g["question"]) for g in golden[:8]],
                                        [probe.scope_score(o["question"]) for o in oos[:half]])
    return rag.SupportAssistant(hybrid, dense, llm, threshold, docs=docs, log_path=log_path)
