"""Part D: build the help-centre Chroma index. Run: PYTHONPATH=. python scripts/partD_build_index.py
Writes chroma_store/ (gitignored). Idempotent: rebuilding keeps 18 documents."""
import json

from src.retrieval import build_index

docs = json.load(open("data/help_center.json"))
coll = build_index(docs, "chroma_store")
print(f"Chroma collection count {coll.count()}")
