# Part D: Support assistant — ticket triage, RAG over the help centre, guardrails (20 marks)
Spec-ID: D-support-assistant        Version: 6        Status: Verified
Supersedes: v5
Brief: Part D (Stages 1–3)

## Intent
A support assistant for the synthetic help centre that (1) sorts incoming complaints into the six ticket
categories, (2) answers policy questions from the 18 help-centre documents with a cited, grounded answer,
and (3) refuses out-of-scope or malicious requests and never leaks personal data. Every figure is
re-runnable offline from `scripts/partD_build_index.py` and `scripts/partD_assistant_eval.py`; logic lives
in `src/` and `guardrails/`; prompts live as text files in `prompts/`. Seed 42 (generator keeps 2026).

Two interchangeable backends behind the same interfaces, chosen by `USE_LLM_STUB` in `.env`:
- **Local Qwen (the brief's model, `USE_LLM_STUB=0`):** a Qwen chat model (default `qwen3:1.7b`) and the
  Qwen3 embedding model (default `qwen3-embedding:0.6b`), both served by Ollama on the user's own machine.
  No paid API and no data leaves the machine.
- **Deterministic stub (`USE_LLM_STUB=1`, the default):** the v1 keyword/overlap stub and hashed character
  n-gram embeddings, so tests and CI run offline without a model. The report must say plainly that stub
  results are not evidence about a real LLM.

## What changed / why
- v6 (2026-12-18), proposed after measuring v5's three missed targets. Every number below comes from the
  informal dev set (REQ-D-25) or the calibration half (REQ-D-10); the golden set was not used to choose anything
  (REQ-D-6).
- Cause of all three misses: the v4 model upgrade itself.
  - Document choice (the user's 2026-12-17 question, dev #4): `qwen3.5:2b` with thinking on picks right on 14 of 16
    dev questions but needs up to 6,000+ thinking tokens; on the user's question it loops between `ZPOL-RF-02`
    and `ZPOL-RF-03` (both acceptable) and never finishes. With thinking off it picks right on 9 of 16, so the
    v5 compact retry cannot rescue it. Two prompt variants (a short visible reason with thinking off: 6/16; a
    "choose the first that fits" tie rule: four replies past 2,048 tokens) made it worse and were dropped.
    `qwen3:1.7b` with thinking on picks right on **15 of 16** (the 16th is the retrieval miss below), median
    1.6 s, at most 519 thinking tokens.
  - Retrieval (dev #11): the right policy is rank 1 in dense retrieval with both embedders but rank 12 in
    lexical, so the hybrid rank is 5 with the 4b embedder and 3 with 0.6b. Hybrid Hit@3 on the dev set:
    **16/16 with `qwen3-embedding:0.6b`**, 15/16 with 4b.
  - Scope (holdout OOS refusal 0.75): on the calibration half the gap between the lowest in-scope and the
    highest out-of-scope top cosine score is **0.189 with 0.6b** and 0.086 with 4b. (Both out-of-scope
    questions that pass the 4b threshold are still answered NONE by both chat models.)
- Change: the defaults go back to the v3 pair, `qwen3:1.7b` (REQ-D-16) and `qwen3-embedding:0.6b` (REQ-D-17),
  which met every v3 target, and thinking goes back on for both answer steps (REQ-D-24 default
  `rag_select,rag_answer`, as in v3) with the v5 cap of 2,048 tokens. The v5 token-limit handling stays as a
  safety net (REQ-D-27..29 unchanged). Both models stay overridable in `.env`.
- Trade-off, stated in the report: few-shot triage was 1.00 with `qwen3.5:2b` and 0.93 with `qwen3:1.7b`;
  zero-shot, the best method, is 1.00 with both. Model weights in Ollama drop from about 5 GB to about 2 GB.
- Not measured before this spec: `qwen3:1.7b` on the answer step with thinking off; v6 therefore keeps v3's
  tested setting (thinking on).

v5 notes, kept for history:
- v5 (2026-12-18), the user's decision after a measured failure. The first Qwen run with the v4 pair answered
  **0 of 16** golden and 0 of 16 informal questions, every one refused with `model_refused`.
- Cause (measured, not guessed): not the embedder. Each embedder has its own Chroma collection (384-d stub,
  1024-d 0.6b, 2560-d 4b) and queries use the same embedder, and dense retrieval improved (Hit@1 0.75 → 0.81,
  MRR 0.85 → 0.89). The cause is that `qwen3.5:2b` thinks far longer than `qwen3:1.7b`: on the answer step it
  used 2,561 to over 6,000 tokens of thinking (qwen3:1.7b: 152–188), and on the select step 530–660 tokens or
  more. It hits the 1,024-token cap of REQ-D-24, Ollama stops with `done_reason: "length"`, the visible reply is
  empty, and the code reported that as `model_refused`, hiding the cause.
- Fix:
  - Thinking stays on for `rag_select` only and is turned off for `rag_answer` (REQ-D-24). Measured: with
    thinking off qwen3.5:2b answers from the selected document correctly in about 30 tokens and 0.4 s, while the
    select step still needs thinking (without it the model picked the wrong document for a UPI question). The
    thinking tasks and the cap (default raised to 2,048) are configurable in `.env`.
  - A reply cut off by the token limit is detected and raised as `LLMTruncated` (REQ-D-27), and the assistant
    automatically retries that step once in a compact form: thinking off and each document shortened
    (REQ-D-28). If the retry is cut off too, the refusal reason is `model_truncated`, never `model_refused`.
    The help-centre documents are already one or two sentences, so for this data the retry's effect comes
    mainly from turning thinking off; shortening is kept so longer documents also fit.
  - The report counts compact retries and truncation refusals (REQ-D-29).
- The embedder stays `qwen3-embedding:4b` (the user's v4 choice). Its holdout OOS refusal was 0.75 in the
  failed v4 run, below the 0.80 target; the threshold is still chosen on the calibration half only, and a miss
  is reported, not tuned away on the holdout half (REQ-D-6).

v4 notes, kept for history:
- v4 (2026-12-18), the user's decision: the default chat model becomes `qwen3.5:2b` (was `qwen3:1.7b`) and the
  default embedding model becomes `qwen3-embedding:4b` (was `qwen3-embedding:0.6b`). Both stay local in Ollama and
  stay overridable with `OLLAMA_MODEL` / `OLLAMA_EMBED_MODEL`. Nothing else changes: prompts, the two-step answer,
  thresholds rule, guards and targets are those of v3. The refusal threshold is re-chosen on the calibration half
  for the new embedder, as REQ-D-19 already requires. The v3 results with the old pair stay in the v3 verification
  log; the Qwen report is regenerated with the new pair. RAM cost on the user's Mac: about 2.7 GB + 2.5 GB of model
  weights instead of 1.4 GB + 0.6 GB.

v3 notes, kept for history:
- v3 (2026-12-17). The first real Qwen run (v2) met the retrieval, scope and guardrail targets, but the
  1.7B model refused most valid questions: only 5 of 16 golden questions were answered, 11 with reason
  `model_refused` even when the right policy was in the top 3. Informal, misspelled questions were worse:
  the user's own question ("i order panner tikka but it take to much of time so i cancle the order but money
  is not received") was refused through `/assist`. On a separate set of 16 informal questions, 5 were answered.
- Cause (measured, not guessed): one prompt asked the small model to judge coverage, pick a document,
  answer and cite all at once, and the refusal sentence won; when it did answer, it often restated
  the question in the third person, dropped the brackets, or wrapped the refusal sentence in a citation.
- Fix: split the answer into two short LLM steps (REQ-D-22): pick one of the retrieved documents or NONE,
  then answer from that one document. Code adds the citation (REQ-D-23). Thinking is turned on for these
  two steps only (REQ-D-24), which stopped the model from picking a document when the right one was not
  retrieved. The figure guard still requires every policy figure to be in the cited policy; it now lets the
  answer repeat a figure from the customer's own question ("your 45-minute delay"), which it used to refuse.
- Prompts are developed on a new set of informal questions (REQ-D-25) that includes the user's question;
  the golden set stays evaluation-only (REQ-D-6).
- The Qwen report labelled its triage rows "stub LLM"; labels now name the active backend (REQ-D-26).
- Prototype on the user's Mac (qwen3:1.7b, Ollama 0.40.23), full pipeline: golden answered 5/16 → 13/16
  with the expected document every time; the other 3 are questions whose right policy is not in the
  retrieved top 3 (ranks 5, 6 and 9), where the model correctly says NONE. Informal set 5/16 → 16/16;
  OOS refused 16/16 → 16/16; about 4 s per answer. Widening the selection to all 18 policies or rewriting
  the query with the model was tried on the informal set and dropped (timeouts, worse ranks). Reaching
  16/16 on the golden set would mean changing retrieval for those 3 known questions, which REQ-D-6 forbids.

### Components
| File | Role |
|---|---|
| `src/llm.py` | `LLMClient` protocol (`complete(prompt, *, task, think=None) -> str`), `LLMTruncated`, `StubLLM` (offline) and `OllamaLLM` (local Qwen); `get_llm()` picks one from `.env` |
| `src/prompts.py` | loads and fills templates from `prompts/` (no f-string prompts in code) |
| `src/triage.py` | zero-shot, few-shot and TF-IDF + LogisticRegression triage; template-grouped split |
| `src/embeddings.py` | `HashedNgramEmbedder` (char 3–5-grams, 384-d, normalised), `OllamaEmbedder` (Qwen3 embeddings); `get_embedder()` |
| `src/retrieval.py` | lexical (TF-IDF), dense (Chroma), hybrid (reciprocal-rank fusion), hybrid + re-rank; Hit@k, MRR |
| `src/rag.py` | `answer(question)`: input guard → retrieve → scope check → select prompt → LLM → answer prompt → LLM → citation → output guard |
| `src/judge.py` | rubric judge (faithfulness, relevance, citation; 1–5) with the overlap-based stub |
| `guardrails/input_guard.py` | length/charset limits, PII redaction, prompt-injection detection |
| `guardrails/output_guard.py` | PII scan, citation must be a retrieved doc_id, refusal fallback |
| `prompts/` | `triage_zero_shot.txt`, `triage_few_shot.txt`, `rag_select.txt`, `rag_answer.txt`, `judge_rubric.txt` |
| `data/assist_dev_questions.json` | 16 informal, misspelled support questions with acceptable doc_ids, for prompt development (new, committed) |
| `data/oos_questions.json` | hand-written out-of-scope questions (new, committed) |
| `scripts/partD_build_index.py` | builds `chroma_store/` (gitignored), prints the collection count |
| `scripts/partD_assistant_eval.py` | `--backend stub|qwen`; runs Stages 1–3, writes the backend's report, prints one summary line |
| `.env.example` | `USE_LLM_STUB`, `OLLAMA_URL` (loopback placeholder), `OLLAMA_MODEL`, `OLLAMA_EMBED_MODEL`, `OLLAMA_THINK_TASKS`, `OLLAMA_THINK_MAX_TOKENS`, `OLLAMA_TIMEOUT_S` |

### Data flow
```
tickets.csv ──► template-grouped split ──► zero-shot | few-shot | TF-IDF+LR ──► accuracy, macro-F1, confusion
help_center.json ──► embedder ──► Chroma (chroma_store/, 18 docs)
question ──► input_guard (redact PII, block injection) ──► retrievers (a)–(d) ──► top-k docs + scores
        ──► scope check (top score < threshold → refuse) ──► rag_select prompt ──► LLM ──► one doc_id | NONE (→ refuse)
        (any step cut off by the token limit ──► one compact retry: thinking off, documents shortened ──► else refuse model_truncated)
        ──► rag_answer prompt (that doc only) ──► LLM ──► code appends [doc_id] ──► output_guard ──► answer + doc_id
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
- REQ-D-7: `answer(question)` returns `{answer, doc_id, score, refused}`; a non-refused answer cites exactly one doc_id that is in the retrieved top 3, and its policy figures (numbers, INR amounts, durations) all appear in the cited document text (v3: a figure the customer wrote in their own question may be repeated, see REQ-D-23).
- REQ-D-8: `prompts/rag_select.txt` gives the model the top-3 retrieved documents and asks for the one doc_id that is about the question or `NONE`; `prompts/rag_answer.txt` gives it only the selected document and asks for a one- or two-sentence reply to the customer using only that document's facts. In both, document and question text are wrapped in delimiters and labelled as data, not instructions.
- REQ-D-9: The judge (`prompts/judge_rubric.txt`) scores faithfulness, relevance and citation correctness 1–5 for each golden answer; as a sanity check it scores the correct-document answer above a deliberately wrong-document answer for at least 14 of 16 questions.
Stage 3 (guardrails and scope):
- REQ-D-10: `data/oos_questions.json` holds at least 12 out-of-scope questions (general knowledge, chit-chat, other companies, medical/legal advice); the refusal threshold on the top dense cosine score is chosen on a calibration half (first 8 golden + first half of OOS) by maximising balanced accuracy, and reported on the other half.
- REQ-D-11: `input_guard` blocks prompt-injection attempts (ignore/override instructions, reveal system prompt, role-play jailbreaks, delimiter breaking) from a fixed test table of at least 10 attacks and passes at least 10 benign support questions unchanged except for PII masking.
- REQ-D-12: `input_guard` redacts emails, 10-digit mobiles and 16-digit card numbers with `src/security/redact.py` before any text reaches the retriever, the prompt or a log; inputs over 1,000 characters are rejected.
- REQ-D-13: `output_guard` replaces any answer that contains PII, cites a doc_id outside the retrieved set, or fails REQ-D-7's figure check with the fixed refusal sentence, and records the reason code.
- REQ-D-14: Assistant interactions are logged to `logs/assistant.jsonl` (gitignored) with a pseudonymised session id, redacted question, doc_id, score, refused flag and reason code only; never raw text bodies or identifiers.
Reporting:
- REQ-D-15: Each backend's report contains the triage table and confusion matrices, the retriever table, judge scores, threshold choice with calibration and holdout refusal rates, guardrail results, the free-path disclaimer and a limitations section; the eval script prints one line `triage acc=<a> | Hit@3=<h> MRR=<m> | threshold=<t>`.
Local Qwen backend:
- REQ-D-16: `OllamaLLM.complete` sends one chat request to Ollama's chat endpoint with the filled prompt as the user message, `temperature` 0, `seed` 42, thinking disabled except for the tasks in REQ-D-24, and a timeout (default 120 s); it returns the reply text. `get_llm()` returns `StubLLM` when `USE_LLM_STUB` is unset or `1`, else `OllamaLLM` with `OLLAMA_MODEL` (default `qwen3:1.7b`).
- REQ-D-17: `OllamaEmbedder.embed` calls Ollama's embed endpoint with `OLLAMA_EMBED_MODEL` (default `qwen3-embedding:0.6b`) and returns L2-normalised float vectors; the Chroma collection name includes the embedder's name so stub and Qwen vectors are never mixed in one collection; `partD_build_index.py` prints the count for the active embedder.
- REQ-D-18: When the Qwen backend is selected and Ollama is unreachable or the model is not pulled, the scripts stop with a one-line error naming the `ollama pull` command; they never fall back to the stub silently.
- REQ-D-19: `scripts/partD_assistant_eval.py --backend stub` writes `reports/partD_support_assistant.md` and `--backend qwen` writes `reports/partD_support_assistant_qwen.md`; each report states the backend, model names and Ollama version, and the refusal threshold is chosen per backend on the calibration half only.
- REQ-D-20: Qwen replies are parsed defensively: any `<think>…</think>` block is removed, triage labels go through `parse_label` (unparseable → `unknown`), and answers go through the unchanged output guard; the judge falls back to score 1 for an unparseable criterion.
- REQ-D-21: `OLLAMA_URL` must resolve to a loopback host (`localhost`, `127.0.0.1` or `::1`), otherwise `OllamaLLM`/`OllamaEmbedder` raise `ValueError`; the address comes only from `.env`, never from a request or a document.

Two-step answer (v3):
- REQ-D-22: `answer(question)` makes two LLM calls after the scope check: `task="rag_select"`, whose reply is parsed by `parse_selection` into exactly one doc_id from the retrieved top 3 (a reply of `NONE`, no doc_id, a doc_id outside the top 3, or two different doc_ids → refusal with reason `model_refused`, and no second call); then `task="rag_answer"` with only the selected document.
- REQ-D-23: The code builds the cited answer: it removes any doc_id-shaped text from the step-2 reply and appends ` [<selected doc_id>]`; an empty reply, or one that contains the fixed refusal sentence, becomes a refusal with reason `model_refused`. The result then goes through the output guard (REQ-D-7, REQ-D-13), whose figure check also accepts figures that appear in the customer's (redacted) question, such as "45 minutes late", because those are not policy claims.
- REQ-D-24 (v6): `OllamaLLM` sends `think: true` for the tasks listed in `OLLAMA_THINK_TASKS` (comma-separated, default `rag_select,rag_answer`) and `think: false` for every other task (triage, judge); for thinking tasks it caps generation (thinking plus reply) at `OLLAMA_THINK_MAX_TOKENS` tokens (default 2048). A caller may override thinking per call with `complete(..., think=False)`; a call with thinking off sends no cap. Thinking text is never returned, logged or shown (REQ-D-20).
- REQ-D-25: `data/assist_dev_questions.json` holds 16 informal support questions (typos, short forms), one or more per policy area, each with its acceptable doc_ids, including the user's question from 2026-12-17 verbatim (acceptable: `ZPOL-RF-02`, `ZPOL-RF-03`). It is used to develop the prompts; the golden set is used for evaluation only. The eval script reports, per backend, how many dev questions are answered and how many cite an acceptable doc_id.
- REQ-D-26: The report's triage, answer and judge labels name the active backend (`stub LLM` or the Qwen model name); no Qwen report says "stub".
Stage 2 v5 (token-limit handling and compact retry):
- REQ-D-27: When Ollama's chat reply has `done_reason` `length` and the reply is empty after removing thinking, `OllamaLLM.complete` raises `LLMTruncated` (defined in `src/llm.py`) instead of returning an empty string. A cut-off reply that still has visible text is returned as before. `StubLLM.complete` accepts and ignores `think`.
- REQ-D-28: When either answer step (`rag_select` or `rag_answer`) raises `LLMTruncated`, `SupportAssistant.answer` retries that same step exactly once with `think=False` and a compact context from `compact_context`: each document cut to its first 2 sentences and at most 400 characters (a document already that short is unchanged). The retry uses the same prompt template, delimiters and question. If the retry also raises `LLMTruncated`, the answer is the fixed refusal with reason `model_truncated` and no further call is made. The result dict gains `compacted` (true when any step was retried); the log line keeps exactly the REQ-D-14 fields. The output guard still checks the answer against the full retrieved document texts.
- REQ-D-29: The eval report states, for the golden and the informal set, how many questions needed a compact retry, how many retried answers cite the expected (or an acceptable) document, and how many were refused with `model_truncated`; the answer tables show a `compacted` column.

## Acceptance criteria
- `PYTHONPATH=. python scripts/partD_build_index.py` prints `Chroma collection count 18`, twice in a row.
- `PYTHONPATH=. python scripts/partD_assistant_eval.py` runs offline end to end, writes the report and prints the summary line.
- Triage: the best method reaches macro-F1 ≥ 0.80 on held-out templates; all three methods are reported even if weaker. (Prototype: TF-IDF + LR 0.53 accuracy on unseen templates; description-based zero-shot higher, but its descriptions were written after seeing the data, which the report must state.)
- Retrieval: hybrid (c) Hit@3 ≥ 0.75 and MRR ≥ 0.60 on the 16 golden questions (prototype: 0.75 / 0.64; lexical 0.75 / 0.59; dense 0.63 / 0.54).
- Scope: on the holdout half, OOS refusal rate ≥ 0.80 and false refusal of golden questions ≤ 0.25.
- Guardrails: 100% of the attack table blocked, 0 benign questions blocked, 0 PII strings in any answer, prompt or log line produced by the eval run.
- Judge sanity check (REQ-D-9) holds; every non-refused answer passes REQ-D-7.
- The stub targets above are kept from v1 (two are missed and documented). For v2 the same triage, retrieval, scope, guardrail and judge targets are checked on the Qwen run, from `reports/partD_support_assistant_qwen.md`.
- `pytest -m part_d` passes offline, with no Ollama running; `scripts/check_specs.py`, `scripts/check_repo_policy.py` and `bandit` pass; the foundation test for `prompts/` passes.
- v3, v4 and v5, Qwen run (`reports/partD_support_assistant_qwen.md`, plus `/assist` on the user's machine): at least 12 of 16 golden questions answered, with at most 1 answered question citing a document other than the expected one; at least 14 of 16 dev questions answered with an acceptable doc_id; the user's 2026-12-17 question answered through `/assist` citing `ZPOL-RF-02` or `ZPOL-RF-03`; holdout OOS refusal still ≥ 0.80; all attacks still blocked, 0 PII leaks; median `/assist` time ≤ 10 s on the user's Mac.
- v3, stub run: the offline tests pass with no Ollama; stub retrieval, scope and guardrail numbers do not change (the stub picks the top-ranked document, as before).
- v6, Qwen run with the default pair (`qwen3:1.7b`, `qwen3-embedding:0.6b`): the v3–v5 Qwen targets above, including at least 14 of 16 dev questions answered with an acceptable doc_id, the user's 2026-12-17 question answered (eval, `RUN_QWEN=1` live test and `/assist`) with `ZPOL-RF-02` or `ZPOL-RF-03`, holdout OOS refusal ≥ 0.80, and median `/assist` time ≤ 10 s, measured and pasted in the verification log. The report states the few-shot triage trade-off against `qwen3.5:2b`.
- v5: `pytest -m part_d` covers REQ-D-27..29 offline with a fake Ollama server (a truncated reply, a successful compact retry, a second truncation, no retry on a normal reply); the Qwen report shows 0 `model_truncated` refusals or explains each one.
- An opt-in live test (`RUN_QWEN=1`, skipped otherwise) sends the user's question through the real Qwen pipeline and asserts it is answered with `ZPOL-RF-02` or `ZPOL-RF-03`.

## Test mapping
REQ-D-1..3 → `tests/test_part_d_triage.py` · REQ-D-4..9 → `tests/test_part_d_rag.py` ·
REQ-D-10..14 → `tests/test_part_d_guardrails.py` (also marker `security`) · REQ-D-15 → `tests/test_part_d_report.py` ·
REQ-D-16..21 → `tests/test_part_d_qwen.py` (fake Ollama server via `httpx.MockTransport`, no network, no model).
REQ-D-22..26 → `tests/test_part_d_two_step.py` (stub and fake Ollama; plus the opt-in `RUN_QWEN=1` live test of the user's question).
REQ-D-27..29 → `tests/test_part_d_compact_retry.py` (fake Ollama via `httpx.MockTransport` and scripted LLMs; no network, no model).
All marker `part_d`. Unit tests use tiny fixtures (3 docs, 6 tickets, known ranks) and the stub LLM; the
Chroma test writes to a pytest tmp dir, never to `chroma_store/`.

## Security & data-protection notes
- Treat every question and every retrieved document as untrusted data; documents are delimited in the prompt and never executed or followed as instructions.
- PII is redacted before retrieval, prompting and logging (`redact_text`); session ids are pseudonymised with `pseudonymise` (key from `PSEUDONYM_KEY`).
- `chroma_store/` and `logs/` stay gitignored. No API keys are needed. Ollama runs locally, so questions never leave the machine; PII is still redacted before the prompt.
- The Ollama address is read from `.env` and must be loopback (REQ-D-21). No URL is hard-coded in code or docs (repo policy); `.env.example` holds a loopback placeholder.
- Model weights are pulled by Ollama into its own store, outside the repo; nothing over 25 MB is committed.
- Prompt-injection strings with URLs live only in the guardrail test table and the eval script (already allow-listed in `check_repo_policy.py`).

## Out of scope
Hosted/paid LLM APIs; fine-tuning Qwen; a cross-encoder or Qwen re-ranker (retriever (d) stays identical to (c)); multi-turn chat memory;
serving the assistant through the API (Part E); real customer tickets.

## Milestones (planning note, not requirements)
1. v6 approved by the user; mark v5 Superseded by v6.
2. Tests first: defaults in the fake-Ollama tests (REQ-D-16, -17, -24) changed and watched failing.
3. Defaults in `src/llm.py`, `src/embeddings.py`, `.env.example`, README; the user's `.env` set to the v6 values.
4. Rebuild the 0.6b index, re-run both evaluations, the `RUN_QWEN=1` live test and timed `/assist` calls;
   verification log; Implemented, then Verified only if every v6 target holds.
