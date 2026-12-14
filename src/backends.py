"""Backend switch for Part D (spec D v2, REQ-D-16, REQ-D-19): offline stub or local Qwen via Ollama."""
from __future__ import annotations

import os
from pathlib import Path

import httpx

from src.embeddings import HashedNgramEmbedder, OllamaEmbedder
from src.llm import OllamaLLM, StubLLM

BACKENDS = ("stub", "qwen")
REPORTS = {"stub": Path("reports/partD_support_assistant.md"),
           "qwen": Path("reports/partD_support_assistant_qwen.md")}


def load_dotenv(path: str | Path = ".env") -> None:
    """Read KEY=VALUE lines from .env into the environment without overriding variables already set."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def resolve(backend: str | None = None) -> str:
    """Explicit backend wins; otherwise USE_LLM_STUB (unset or 1 -> stub, 0 -> qwen)."""
    if backend is None:
        backend = "stub" if os.environ.get("USE_LLM_STUB", "1").strip() != "0" else "qwen"
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose one of {BACKENDS}")
    return backend


def get_llm(backend: str | None = None, transport: httpx.BaseTransport | None = None):
    return StubLLM() if resolve(backend) == "stub" else OllamaLLM(transport=transport)


def get_embedder(backend: str | None = None, transport: httpx.BaseTransport | None = None):
    return HashedNgramEmbedder() if resolve(backend) == "stub" else OllamaEmbedder(transport=transport)


def report_path(backend: str) -> Path:
    if backend not in REPORTS:
        raise ValueError(f"unknown backend {backend!r}")
    return REPORTS[backend]
