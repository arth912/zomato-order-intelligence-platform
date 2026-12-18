"""Help-centre index and retrievers (spec D v1, REQ-D-4..6).

(a) lexical TF-IDF, (b) dense via Chroma with hashed n-gram embeddings, (c) hybrid by reciprocal-rank
fusion, (d) hybrid + re-rank. No cross-encoder is available offline, so (d) returns (c)'s ranking.
Settings are fixed here, before any evaluation; nothing in this module reads an evaluation set.

Serving (spec E v3, REQ-E-26): chromadb is imported only inside `build_index`, and `InMemoryDenseRetriever`
gives the same cosine scores without it, so the API image does not need chromadb.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.embeddings import HashedNgramEmbedder

TOP_K = 3
RRF_K = 60
COLLECTION = "help_center"


class Embedder(Protocol):
    """`HashedNgramEmbedder` (stub) or `OllamaEmbedder` (Qwen): a name and L2-normalised vectors."""

    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class Ranker(Protocol):
    """Anything that ranks all help-centre documents for a query: (doc_id, score), best first."""

    def rank(self, query: str) -> list[tuple[str, float]]: ...


def _doc_text(d: dict) -> str:
    return f"{d['doc_id']} {d['text']}"


def collection_name(embedder: Embedder) -> str:
    """One collection per embedder, so stub and Qwen vectors are never mixed (spec D v2, REQ-D-17)."""
    return f"{COLLECTION}__{re.sub(r'[^a-zA-Z0-9._-]', '-', embedder.name)}"


def build_index(docs: list[dict], path: str | Path, embedder: Embedder | None = None):
    """Create or update the embedder's persistent Chroma collection; upsert keeps a rebuild idempotent."""
    import chromadb  # lazy: only Part D's evaluation and index scripts need Chroma (spec E v3, REQ-E-26)
    from chromadb.config import Settings

    emb = embedder or HashedNgramEmbedder()
    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    coll = client.get_or_create_collection(collection_name(emb), metadata={"hnsw:space": "cosine"},
                                           embedding_function=None)
    texts = [_doc_text(d) for d in docs]
    coll.upsert(ids=[d["doc_id"] for d in docs], documents=[d["text"] for d in docs],
                embeddings=emb.embed(texts).tolist())
    return coll


class LexicalRetriever:
    name = "(a) lexical TF-IDF"

    def __init__(self, docs: list[dict]) -> None:
        self.ids = [d["doc_id"] for d in docs]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.mat = self.vec.fit_transform([_doc_text(d) for d in docs])

    def rank(self, query: str) -> list[tuple[str, float]]:
        s = (self.mat @ self.vec.transform([query]).T).toarray().ravel()
        order = sorted(range(len(self.ids)), key=lambda i: -s[i])
        return [(self.ids[i], float(s[i])) for i in order]


class DenseRetriever:
    name = "(b) dense (Chroma, cosine)"

    def __init__(self, collection, embedder: Embedder | None = None) -> None:
        self.coll = collection
        self.emb = embedder or HashedNgramEmbedder()

    def rank(self, query: str) -> list[tuple[str, float]]:
        res = self.coll.query(query_embeddings=self.emb.embed([query]).tolist(), n_results=self.coll.count())
        return [(i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0])]


class InMemoryDenseRetriever:
    """Exact cosine search over the help-centre embeddings, held in memory and never written to disk
    (spec E v3, REQ-E-26). Scores equal `DenseRetriever`'s (1 - Chroma cosine distance) up to float error;
    ties keep document order (stable sort), while Chroma may order exact ties differently."""
    name = "(b) dense (in-memory, cosine)"

    def __init__(self, docs: list[dict], embedder: Embedder | None = None) -> None:
        self.emb = embedder or HashedNgramEmbedder()
        self.ids = [d["doc_id"] for d in docs]
        self.mat = self._unit(np.asarray(self.emb.embed([_doc_text(d) for d in docs]), dtype=np.float64))

    @staticmethod
    def _unit(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1.0, norms)

    def rank(self, query: str) -> list[tuple[str, float]]:
        q = self._unit(np.asarray(self.emb.embed([query]), dtype=np.float64))[0]
        s = self.mat @ q
        order = np.argsort(-s, kind="stable")
        return [(self.ids[i], float(s[i])) for i in order]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal-rank fusion: score(d) = sum over rankings of 1 / (k + rank), rank starting at 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for pos, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + pos)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class HybridRetriever:
    name = "(c) hybrid RRF"

    def __init__(self, lexical: LexicalRetriever, dense: Ranker, k: int = RRF_K) -> None:
        self.lexical, self.dense, self.k = lexical, dense, k

    def rank(self, query: str) -> list[tuple[str, float]]:
        return rrf([[d for d, _ in self.lexical.rank(query)], [d for d, _ in self.dense.rank(query)]], self.k)


class RerankHybridRetriever:
    """Placeholder for a cross-encoder re-ranker: none is available offline, so the order is unchanged."""
    name = "(d) hybrid + re-rank (identity, no cross-encoder)"

    def __init__(self, hybrid: HybridRetriever) -> None:
        self.hybrid = hybrid

    def rank(self, query: str) -> list[tuple[str, float]]:
        return self.hybrid.rank(query)


def rank_of(ranked: list[tuple[str, float]], doc_id: str) -> int:
    ids = [d for d, _ in ranked]
    return ids.index(doc_id) + 1 if doc_id in ids else len(ids) + 1


def hit_at_k(ranks: list[int], k: int) -> float:
    return sum(r <= k for r in ranks) / len(ranks)


def mrr(ranks: list[int]) -> float:
    return sum(1.0 / r for r in ranks) / len(ranks)
