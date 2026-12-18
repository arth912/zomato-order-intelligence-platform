# Decisions and risks
## Decision record 1 — Exclude prep_time_min
Context: realised kitchen time is only known after the order starts. Decision: exclude it from both models and use restaurants.avg_prep_min. Consequence: slightly lower accuracy, no training-serving skew.
## Decision record 2 — Threshold by business cost
Context: a missed cancellation costs INR 120, a false alarm INR 15. Decision: choose the threshold on training out-of-fold predictions by minimum expected cost. Consequence: more flags than at 0.5, accepted because calls are cheap.
## Decision record 3 — Deterministic stubs for language-model parts
Context: the machine runs offline with no model downloads. Decision: stub triage, generator and judge; hashed n-gram embeddings; no cross-encoder. Consequence: reproducible, weaker language quality than a real LLM; interfaces stay identical so real models can be swapped in.
## Decision record 4 — No identifiers in prediction logs
Context: logs outlive requests. Decision: log only timestamp, version, endpoint, prediction, confidence, latency. Consequence: harder per-order debugging, lower privacy risk.
## Decision record 5 — No chromadb in the serving image (spec E v3)
Context: the serving image was 1,128 MB, above the 1 GB target; chromadb and its 62 dependencies added about 480 MB only to rank 18 documents for `/assist`. Decision: `/assist` uses an exact in-memory cosine index (`InMemoryDenseRetriever`) whose scores match Chroma within 1e-6; Part D's evaluation keeps Chroma. Consequence: image 644 MiB, and chromadb's known advisories are no longer in the served attack surface.
## Decision record 6 — Size gate before any model load (spec E v3)
Context: an oversized (25 MB padded) model file made `run_gates` load it anyway, using 9.6 GB on the Mac and over 14 GB here. Decision: the size gate runs first with `stat()` only; when it fails no model file is opened. Consequence: the full test suite runs in one go, and the gate protects the deserialiser as intended.
## Decision record 7 — Part D golden misses stay as they are
Context: three golden questions miss in retrieval and the 1.7B model refuses some very short questions. Decision: document them (README "Known limitations") rather than change retrieval, because REQ-D-6 forbids tuning on known golden questions and Part D v6 is Verified. Consequence: honest numbers; a character n-gram retriever is recorded as future work.
## Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Data drift in distance or weather | Medium | ETA error rises | PSI monitoring, retrain rule |
| Unsafe model file loaded | Low | Code execution | Load only from models/, hash recorded |
| Prompt injection into the assistant | Medium | Policy leak or wrong refunds | Two-level input guard, output guard |
| Small positive counts per city | High | Unreliable fairness estimates | Report counts, review with more data |
| PII leaking in logs or answers | Low | Privacy breach | Redaction helpers, no identifiers logged |
| chromadb known vulnerabilities (pip-audit, no fix available) | Medium | Depends on the advisory | Not in the serving image since spec E v3; used in-process only by Part D's evaluation scripts; re-audit on each release |
