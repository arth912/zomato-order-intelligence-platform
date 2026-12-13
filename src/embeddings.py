"""Hashed character n-gram embeddings (spec D v1, REQ-D-4).

A labelled offline stand-in for a sentence-transformer: char 3..5-grams of the lower-cased text are
hashed (BLAKE2b) into 384 signed buckets and the vector is L2-normalised. Deterministic, no downloads.
"""
from __future__ import annotations

import hashlib

import numpy as np


class HashedNgramEmbedder:
    def __init__(self, dim: int = 384, ngram_range: tuple[int, int] = (3, 5)) -> None:
        self.dim = dim
        self.ngram_range = ngram_range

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
