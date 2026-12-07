# Decisions and risks
## Decision record 1 — Exclude prep_time_min
Context: realised kitchen time is only known after the order starts. Decision: exclude it from both models and use restaurants.avg_prep_min. Consequence: slightly lower accuracy, no training-serving skew.
## Decision record 2 — Threshold by business cost
Context: a missed cancellation costs INR 120, a false alarm INR 15. Decision: choose the threshold on training out-of-fold predictions by minimum expected cost. Consequence: more flags than at 0.5, accepted because calls are cheap.
## Decision record 3 — Deterministic stubs for language-model parts
Context: the machine runs offline with no model downloads. Decision: stub triage, generator and judge; hashed n-gram embeddings; no cross-encoder. Consequence: reproducible, weaker language quality than a real LLM; interfaces stay identical so real models can be swapped in.
## Decision record 4 — No identifiers in prediction logs
Context: logs outlive requests. Decision: log only timestamp, version, endpoint, prediction, confidence, latency. Consequence: harder per-order debugging, lower privacy risk.
## Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Data drift in distance or weather | Medium | ETA error rises | PSI monitoring, retrain rule |
| Unsafe model file loaded | Low | Code execution | Load only from models/, hash recorded |
| Prompt injection into the assistant | Medium | Policy leak or wrong refunds | Two-level input guard, output guard |
| Small positive counts per city | High | Unreliable fairness estimates | Report counts, review with more data |
| PII leaking in logs or answers | Low | Privacy breach | Redaction helpers, no identifiers logged |
| chromadb known vulnerabilities (pip-audit, no fix available) | Medium | Depends on the advisory | Used in-process only, never exposed as a server; re-audit on each release |
