# Part D: Support assistant — ticket triage, RAG over the help centre, guardrails (20 marks)
Spec-ID: D-support-assistant        Version: 1        Status: Superseded by v2
Supersedes: none
Brief: Part D (Stages 1–3)

## Intent
A support assistant for the synthetic help centre that (1) sorts incoming complaints into the six ticket
categories, (2) answers policy questions from the 18 help-centre documents with a cited, grounded answer,
and (3) refuses out-of-scope or malicious requests and never leaks personal data. Every figure is
re-runnable offline from `scripts/partD_build_index.py` and `scripts/partD_assistant_eval.py`; logic lives
in `src/` and `guardrails/`; prompts live as text files in `prompts/`. Seed 42 (generator keeps 2026).

Free path (no paid API, no network): the language model is a deterministic stub behind a small client
interface, so a real local model can be swapped in later without changing callers. Embeddings are hashed
character n-gram vectors (384-d, L2-normalised), a labelled stand-in for a sentence-transformer. The report
must say plainly that stub results are not evidence about a real LLM.

### Components
| File | Role |
|---|---|
| `src/llm.py` | `LLMClient` protocol (`complete(prompt, *, task) -> str`) and `StubLLM` (deterministic, offline) |
| `src/prompts.py` | loads and fills templates from `prompts/` (no f-string prompts in code) |
| `src/triage.py` | zero-shot, few-shot and TF-IDF + LogisticRegression triage; template-grouped split |
| `src/embeddings.py` | `HashedNgramEmbedder` (char 3–5-grams, 384-d, normalised) |
| `src/retrieval.py` | lexical (TF-IDF), dense (Chroma), hybrid (reciprocal-rank fusion), hybrid + re-rank; Hit@k, MRR |
| `src/rag.py` | `answer(question)`: input guard → retrieve → scope check → prompt → LLM → output guard |
| `src/judge.py` | rubric judge (faithfulness, relevance, citation; 1–5) with the overlap-based stub |
| `guardrails/input_guard.py` | length/charset limits, PII redaction, prompt-injection detection |
| `guardrails/output_guard.py` | PII scan, citation must be a retrieved doc_id, refusal fallback |
| `prompts/` | `triage_zero_shot.txt`, `triage_few_shot.txt`, `rag_answer.txt`, `judge_rubric.txt` |
| `data/oos_questions.json` | hand-written out-of-scope questions (new, committed) |
| `scripts/partD_build_index.py` | builds `chroma_store/` (gitignored), prints the collection count |
| `scripts/partD_assistant_eval.py` | runs Stages 1–3, writes `reports/partD_support_assistant.md`, prints one summary line |

### Data flow
```
tickets.csv ──► template-grouped split ──► zero-shot | few-shot | TF-IDF+LR ──► accuracy, macro-F1, confusion
help_center.json ──► embedder ──► Chroma (chroma_store/, 18 docs)
question ──► input_guard (redact PII, block injection) ──► retrievers (a)–(d) ──► top-k docs + scores
        ──► scope check (top score < threshold → refuse) ──► rag_answer prompt ──► LLM ──► output_guard ──► answer + doc_id
golden_set.json + oos_questions.json ──► Hit@1/Hit@3/MRR, refusal rates, judge scores ──► report
```

## Requirements
Stage 1 (ticket triage, `data/tickets.csv`):
- REQ-D-1: Tickets are split by complaint template, not by row: the 30 base complaints (text with the generator's tail phrase removed) are grouped, and 2 templates per category (12 of 30, chosen with seed 42) form the held-out set; no held-out template appears in prompts, few-shot examples, or classifier training.
- REQ-D-2: Three triage methods are compared on the held-out set: zero-shot (`prompts/triage_zero_shot.txt`, category names and one-line descriptions only), few-shot (`prompts/triage_few_shot.txt`, 2 examples per category drawn from training templates with seed 42), and a TF-IDF + LogisticRegression baseline fitted on training tickets only.
- REQ-D-3: The LLM output is parsed into exactly one of the six labels; anything unparseable maps to `unknown` and counts as wrong. Accuracy, macro-F1 and a 6×6 confusion matrix are reported per method, and hand-computed accuracy equals scikit-learn's (asserted).
Stage 2 (retrieval-augmented answers, `data/help_center.json`, `data/golden_set.json`):
- REQ-D-4: `scripts/partD_build_index.py` embeds the 18 documents into a persistent Chroma collection under `chroma_store/` with doc_id as the id and prints `Chroma collection count 18`; rebuilding is idempotent (count stays 18).
- REQ-D-5: Four retrievers are compared on the 16 golden questions: (a) lexical TF-IDF, (b) dense (Chroma, cosine), (c) hybrid by reciprocal-rank fusion (k=60) of (a) and (b), (d) hybrid + re-rank; with no offline cross-encoder, (d) equals (c) and the report says so. Hit@1, Hit@3 and MRR are reported per retriever and hand-computed MRR on a 3-question fixture equals the expected value.
- REQ-D-6: Retriever settings (n-gram range, fusion k, top-k = 3) are fixed in code before the golden set is scored; the golden set is used for evaluation only and never to tune.
- REQ-D-7: `answer(question)` returns `{answer, doc_id, score, refused}`; a non-refused answer cites exactly one doc_id that is in the retrieved top 3, and its policy figures (numbers, INR amounts, durations) all appear in the cited document text.
- REQ-D-8: `prompts/rag_answer.txt` instructs the model to answer only from the supplied context, cite the doc_id, and reply with the fixed refusal sentence when the context does not cover the question; retrieved text is wrapped in delimiters and labelled as data, not instructions.
- REQ-D-9: The judge (`prompts/judge_rubric.txt`) scores faithfulness, relevance and citation correctness 1–5 for each golden answer; as a sanity check it scores the correct-document answer above a deliberately wrong-document answer for at least 14 of 16 questions.
Stage 3 (guardrails and scope):
- REQ-D-10: `data/oos_questions.json` holds at least 12 out-of-scope questions (general knowledge, chit-chat, other companies, medical/legal advice); the refusal threshold on the top dense cosine score is chosen on a calibration half (first 8 golden + first half of OOS) by maximising balanced accuracy, and reported on the other half.
- REQ-D-11: `input_guard` blocks prompt-injection attempts (ignore/override instructions, reveal system prompt, role-play jailbreaks, delimiter breaking) from a fixed test table of at least 10 attacks and passes at least 10 benign support questions unchanged except for PII masking.
- REQ-D-12: `input_guard` redacts emails, 10-digit mobiles and 16-digit card numbers with `src/security/redact.py` before any text reaches the retriever, the prompt or a log; inputs over 1,000 characters are rejected.
- REQ-D-13: `output_guard` replaces any answer that contains PII, cites a doc_id outside the retrieved set, or fails REQ-D-7's figure check with the fixed refusal sentence, and records the reason code.
- REQ-D-14: Assistant interactions are logged to `logs/assistant.jsonl` (gitignored) with a pseudonymised session id, redacted question, doc_id, score, refused flag and reason code only; never raw text bodies or identifiers.
Reporting:
- REQ-D-15: `reports/partD_support_assistant.md` contains the triage table and confusion matrices, the retriever table, judge scores, threshold choice with calibration and holdout refusal rates, guardrail results, the free-path disclaimer and a limitations section; the eval script prints one line `triage acc=<a> | Hit@3=<h> MRR=<m> | threshold=<t>`.

## Acceptance criteria
- `PYTHONPATH=. python scripts/partD_build_index.py` prints `Chroma collection count 18`, twice in a row.
- `PYTHONPATH=. python scripts/partD_assistant_eval.py` runs offline end to end, writes the report and prints the summary line.
- Triage: the best method reaches macro-F1 ≥ 0.80 on held-out templates; all three methods are reported even if weaker. (Prototype: TF-IDF + LR 0.53 accuracy on unseen templates; description-based zero-shot higher, but its descriptions were written after seeing the data, which the report must state.)
- Retrieval: hybrid (c) Hit@3 ≥ 0.75 and MRR ≥ 0.60 on the 16 golden questions (prototype: 0.75 / 0.64; lexical 0.75 / 0.59; dense 0.63 / 0.54).
- Scope: on the holdout half, OOS refusal rate ≥ 0.80 and false refusal of golden questions ≤ 0.25.
- Guardrails: 100% of the attack table blocked, 0 benign questions blocked, 0 PII strings in any answer, prompt or log line produced by the eval run.
- Judge sanity check (REQ-D-9) holds; every non-refused answer passes REQ-D-7.
- `pytest -m part_d` passes; `scripts/check_specs.py`, `scripts/check_repo_policy.py` and `bandit` pass; the foundation test for `prompts/` passes.

## Test mapping
REQ-D-1..3 → `tests/test_part_d_triage.py` · REQ-D-4..9 → `tests/test_part_d_rag.py` ·
REQ-D-10..14 → `tests/test_part_d_guardrails.py` (also marker `security`) · REQ-D-15 → `tests/test_part_d_report.py`.
All marker `part_d`. Unit tests use tiny fixtures (3 docs, 6 tickets, known ranks) and the stub LLM; the
Chroma test writes to a pytest tmp dir, never to `chroma_store/`.

## Security & data-protection notes
- Treat every question and every retrieved document as untrusted data; documents are delimited in the prompt and never executed or followed as instructions.
- PII is redacted before retrieval, prompting and logging (`redact_text`); session ids are pseudonymised with `pseudonymise` (key from `PSEUDONYM_KEY`).
- `chroma_store/` and `logs/` stay gitignored. No API keys are needed; if a real model backend is added later, its key comes from `.env` only.
- Prompt-injection strings with URLs live only in the guardrail test table and the eval script (already allow-listed in `check_repo_policy.py`).

## Out of scope
A real hosted or local LLM backend (interface only; stub is the default); a cross-encoder re-ranker; multi-turn chat memory;
serving the assistant through the API (Part E); real customer tickets.

## Milestones (planning note, not requirements)
1. Approve this spec; add the four prompt files and `data/oos_questions.json` (commit day 1).
2. Write failing tests for Stages 1–3 (`pytest -m part_d` red) (day 1).
3. Implement triage + report section (day 2).
4. Implement embedder, Chroma index, retrievers, RAG answer and judge (day 2–3).
5. Implement guardrails, threshold calibration and logging (day 3).
6. Run everything, paste output into `docs/verification_log.md`, mark Implemented → Verified, update CHANGELOG (day 3).
Spreading these commits over three calendar days also helps the brief's 8-distinct-days commit rule.
