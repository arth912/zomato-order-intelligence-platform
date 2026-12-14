"""Hashed character n-gram embeddings (spec D v1, REQ-D-4).

A labelled offline stand-in for a sentence-transformer: char 3..5-grams of the lower-cased text are
hashed (BLAKE2b) into 384 signed buckets and the vector is L2-normalised. Deterministic, no downloads.
"""
from __future__ import annotations

import hashlib
import os

import httpx
import numpy as np

from src import ollama


class HashedNgramEmbedder:
    def __init__(self, dim: int = 384, ngram_range: tuple[int, int] = (3, 5)) -> None:
        self.dim = dim
        self.ngram_range = ngram_range
        self.name = f"hashed-ngram-{dim}"

    def _one(self, text: str) -> np.ndarray:
        t = f" {' '.join(text.lower().split())} "
        v = np.zeros(self.dim)
        lo, hi = self.ngram_range
        for n in range(lo, hi + 1):
            for i in range(len(t) - n + 1):
                h = int.from_bytes(hashlib.blake2b(t[i:i + n].encode(), digest_size=8).digest(), "big")
                v[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._one(t) for t in texts]) if texts else np.zeros((0, self.dim))


class OllamaEmbedder:
    """Qwen3 embedding model served by Ollama (spec D v2, REQ-D-17); vectors are L2-normalised."""

    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: float | None = None,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.model = model or os.environ.get("OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b")
        self.name = f"ollama-{self.model}"
        self.client = ollama.make_client(base_url, timeout, transport)

    def check_ready(self) -> None:
        ollama.ensure_model(self.client, self.model)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0))
        data = ollama.request(self.client, "POST", "/api/embed", model=self.model,
                              json={"model": self.model, "input": list(texts)})
        v = np.asarray(data["embeddings"], dtype=float)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(norms == 0, 1.0, norms)
