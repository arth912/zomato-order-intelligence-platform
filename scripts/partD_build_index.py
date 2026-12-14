"""Part D: build the help-centre Chroma index.
Run: PYTHONPATH=. python scripts/partD_build_index.py [--backend stub|qwen]
Default backend comes from USE_LLM_STUB in .env (1 = stub). Writes chroma_store/ (gitignored); idempotent."""
import argparse
import json
import sys

from src.backends import get_embedder, load_dotenv, resolve
from src.ollama import OllamaError
from src.retrieval import build_index

load_dotenv()
ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["stub", "qwen"], default=None)
backend = resolve(ap.parse_args().backend)
try:
    embedder = get_embedder(backend)
    if backend == "qwen":
        embedder.check_ready()
    coll = build_index(json.load(open("data/help_center.json")), "chroma_store", embedder)
except (OllamaError, ValueError) as exc:
    sys.exit(f"error: {exc}")
print(f"Chroma collection count {coll.count()} ({coll.name})")
