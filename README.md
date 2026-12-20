# OrderIQ — Zomato Order Intelligence Platform

A reproducible, spec-driven machine-learning system for a food-delivery platform: delivery-time (ETA)
regression, cancellation-risk classification with a neural challenger, customer segmentation, anomaly
detection, a restaurant recommender, a guarded RAG support assistant, and a served, monitored,
fairness-checked API. **All data is synthetic** (generator seed 2026); no real Zomato data or policy is used.

Status (newest spec version in `specs/`; `PYTHONPATH=. python scripts/check_submission.py` checks these lines):
- Part A (data foundation): Verified
- Part B (predictive models): Verified
- Part C (customer intelligence): Verified
- Part D (support assistant, spec v6): Verified on local Qwen (qwen3:1.7b with qwen3-embedding:0.6b): 14 of 16 golden questions answered, 16 of 16 informal ones with an acceptable document, median /assist time 3.4 s. Two stub targets are missed and documented in the stub report.
- Part E (serving, MLOps, responsible AI, spec v4): Implemented. The API also serves the brief's routes `GET /`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk` and `POST /support/ask`. The serving image is 644 MiB (limit < 1,024 MiB, REQ-E-27): `/assist` now ranks the 18 help-centre documents with an in-memory cosine index, so chromadb is no longer in the image. `docker compose` runs the API with Qwen and the whole pipeline in Docker. Verified needs one Compose run with Qwen on the Mac.
- Part F (web dashboard, OrderIQ Kitchen Console at `/ui/`): Implemented.
- The commit-history rule (12+ commits on 8+ days in 1–20 Dec 2026) and the main-only rule are checked by `scripts/check_submission.py`.

## How this project is run (spec-driven)

1. **Spec** → `specs/<part>.v<N>.md` states requirements (`REQ-*`) and acceptance criteria.
2. **Tests** → `tests/` encodes each requirement; they fail until the code exists.
3. **Implement** → code in `src/`, `app/`, `guardrails/`, `mlops/`; scripts stay thin.
4. **Verify** → real command output pasted into `docs/verification_log.md`.
5. **Change** → never edit an implemented spec's meaning; add `v<N+1>` with "What changed / why", update `specs/CHANGELOG.md`.

Rules for contributors live in [PROJECT_RULES.md](PROJECT_RULES.md).

## Data protection and security

- No secrets in git: only `.env.example` (placeholders). Copy to `.env` locally.
- `src/security/redact.py` masks emails, 10-digit mobiles and 16-digit card numbers, masks sensitive keys, and
  provides keyed HMAC pseudonyms (`PSEUDONYM_KEY`). Logs never contain request bodies or raw identifiers.
- `scripts/check_repo_policy.py` blocks secrets, `.env`, notebooks, images/PDF/video, external links, models > 25 MB.
- `bandit` (static analysis) and `pip-audit` (dependency CVEs) via `make security`; AST test forbids `eval`, `exec`, `shell=True`, `pickle.loads`.
- Models load only from `models/`; never load a model file from an untrusted source.

## Setup

Stack: Python 3.12, CPU PyTorch, local open-source models (or deterministic stubs; see "Free-path choices").

```bash
make setup                       # creates .venv with Python 3.12 and installs requirements.txt
cp .env.example .env             # then set PSEUDONYM_KEY to a random value
```

## Checks (run before every commit)

```bash
make test-foundation             # layout, redaction, repo policy, spec gate, static security
make specs                       # spec headers, sections, every REQ referenced by a test
make policy                      # secrets / banned files / links / model size
make test                        # everything (Part tests are red until implemented)
```

## Reproduction commands (in order, from repository root)

Each prints its key result in one line; reports are written to `reports/`.

| # | Command | Prints |
|---|---|---|
| 1 | `python data/generate_data.py` | row counts, cancel rate 0.0653, sparsity ~0.918 |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | cleaned rows 11,960; max NumPy/pandas diff |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | FINAL ETA test RMSE vs baseline |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | best approach, threshold, cost per 1,000 orders |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | parameter counts, best epoch, comparison |
| 6 | `PYTHONPATH=. python scripts/partC_intelligence.py` | chosen K, anomaly F1, recommender RMSE |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py [--backend stub\|qwen]` | Chroma collection count 18 |
| 8 | `PYTHONPATH=. python scripts/partD_assistant_eval.py [--backend stub\|qwen]` | triage accuracy, Hit@3/MRR, threshold |
| 9 | `PSEUDONYM_KEY=<key> PYTHONPATH=. python scripts/partE_mlops.py` | gates, p95 latency, drift alerts, max FPR gap |
| 10 | `PYTHONPATH=. python tests/api_checks.py` | all API assertions pass |
| 11 | `PYTHONPATH=. python scripts/build_dashboard_data.py` | figures, restaurants and segments written to `dashboard/insights.json` |

Run the API: `PSEUDONYM_KEY=<key> PYTHONPATH=. .venv/bin/uvicorn app.main:app --port 8000` then call `GET /`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk` or `POST /support/ask` (the brief's routes; `/predict`, `/predict/batch` and `/assist` remain) or open `/docs` locally, or `/ui/` for the OrderIQ Kitchen Console (check an order, compare what-ifs, ask the help bot, read the model report). To host the console's static files elsewhere, set `DASHBOARD_ORIGINS` to that page's exact origin and enter the API address under Model report. The API refuses to start without `PSEUDONYM_KEY` or if a model file differs from `models/manifest.json` (rewrite it with `PYTHONPATH=. python -m mlops.pipeline_gates`).

## Repository layout

```
README.md PROJECT_RULES.md requirements.txt Dockerfile .dockerignore .gitignore .env.example Makefile pytest.ini
specs/        versioned specs + CHANGELOG (source of truth)
data/         generate_data.py, generated files, train/test splits, oos_questions.json
src/          cleaning.py features.py ... security/redact.py
scripts/      partA_*.py partB_*.py partC_*.py partD_*.py partE_*.py, check_specs.py, check_repo_policy.py
reports/      partA_data_audit.md partB_*.md partC_customer_intelligence.md partD_support_assistant.md partE_serving_and_responsible_ai.md
experiments/  experiment_log.csv
models/       eta_pipeline.joblib cancel_pipeline.joblib cancel_threshold.json cancel_mlp.pt
prompts/      triage_zero_shot.txt triage_few_shot.txt rag_answer.txt judge_rubric.txt
app/          main.py (FastAPI), dashboard.py (/ui/ mount, CSP, CORS)       guardrails/  input_guard.py output_guard.py
dashboard/    index.html styles.css app.js insights.json   (static console, no build, no outside requests)
mlops/        pipeline_gates.py monitoring.py drift.py
tests/        pytest suite + api_checks.py       docs/  verification_log.md model cards decisions.md
logs/ chroma_store/   gitignored runtime output
```

## Data dictionary

**orders.csv** (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time, text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | inconsistent case, stray spaces, "Bangalore" spelling |
| items | number of items |
| order_value_inr | basket value in INR; some rows text like `INR 1,240` |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text `NA` |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 |
| refund_issued | 0/1, recorded after the order outcome (leaky) |

Other files:
- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden segments, Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); a separate rating panel, user_id is not customer_id.
- `tickets.csv`: ticket_id, text, category (six categories).
- `help_center.json`, `golden_set.json`: 18 policy documents (doc_id, text) and 16 questions with expected_doc_id.
- `anomaly_truth.csv`: order_id of the 120 injected abnormal baskets; only for scoring detectors in Part C.

## Free-path choices

- **Local Qwen (Part D, spec D v6):** install Ollama, run `ollama pull qwen3:1.7b` and `ollama pull qwen3-embedding:0.6b`, set `USE_LLM_STUB=0` in `.env` (keep `OLLAMA_URL` on 127.0.0.1), then run steps 7 and 8 with `--backend qwen`; this writes `reports/partD_support_assistant_qwen.md`. Without Ollama the scripts stop with a one-line error; they never fall back silently.
- **Language model (default, offline):** deterministic stub (keyword/example-similarity triage, top retrieved policy text as the answer, overlap-based judge). Its keyword rules were written against the 30 known synthetic complaints, so triage accuracy there is not evidence about a real LLM.
- **Embeddings:** hashed character n-gram vectors (384-d, normalised), a stand-in for all-MiniLM-L6-v2; labelled as such in the report.
- **Re-ranker:** no cross-encoder available offline, so retriever (d) is identical to (c).
- **Docker:** `docker build -t orderiq .` then `docker run --rm -p 8000:8000 -e PSEUDONYM_KEY=<random hex> orderiq`. Built and smoke-tested with `PYTHONPATH=. python scripts/partE_docker_smoke.py` (output in docs/verification_log.md). Behind a TLS-inspecting proxy, set `PIP_CA_BUNDLE` to its CA file; it is passed as a build secret and never stored in the image.
- **Run everything in Docker (spec E v2, defaults updated in v3):** copy `.env.example` to `.env` and set `PSEUDONYM_KEY`. Then:
  - `docker compose up -d --build` starts Ollama, pulls the two Qwen models into the `ollama-models` volume (first run only, a few GB), and serves the API with the Qwen assistant on `127.0.0.1:8001` (`API_PORT` in `.env`). Stop with `docker compose down`.
  - `docker compose --profile pipeline run --rm pipeline` runs README steps 1–10 and the tests with the stub assistant, writing data, models and reports into this checkout (set `ORDERIQ_WORKDIR` to run it on a copy instead).
  - `docker compose --profile pipeline run --rm pipeline --backend qwen` runs the Part D steps on Qwen too; add `--skip-tests` to skip pytest.
  The API and pipeline containers share the Ollama container's network, so Ollama stays at 127.0.0.1 and is never published. Qwen runs on CPU inside Docker (no Apple GPU), so answers are slower than with the Ollama app; give Docker Desktop at least 8 GB of memory.
- **Stack:** Python 3.12, CPU PyTorch, versions pinned in requirements.txt (macOS arm64). On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`, or point the XGBoost library's rpath at the libomp bundled with PyTorch.
- **Regenerating docs:** `scripts/partE_mlops.py` rewrites `reports/partE_serving_and_responsible_ai.md` and `models/manifest.json` only; `docs/verification_log.md` is pasted by hand after each run.

## Known limitations (Part D assistant)

- **Short questions and a small model.** qwen3:1.7b sometimes refuses a very short phrasing ("order is 45 mins late, do i get anything"), seen in a manual `/assist` call on the user's Mac on 2026-12-17 (qwen3:1.7b); the dev-set phrasing "…for this delay??" is answered (Qwen report, informal question 5). Rephrasing with one more detail, or handing off to an agent, is the mitigation; a larger Qwen would help but needs more memory.
- **Three golden questions miss in retrieval.** The expected document is outside the hybrid top 3 for golden #1 (lexical rank 8, dense 10, hybrid 9), #5 (13, 1, 6) and #10 (12, 1, 5) in the Qwen run, so #1 and #10 are refused and #5 cites another policy. They are left as honest results: changing retrieval for known golden questions is forbidden by REQ-D-6.
- **Judge noise.** The LLM judge grades groundedness, not correctness, and is noisy: golden #8 was answered with the expected document but scored 1/1/1.
- **Future work.** An exploratory check on the informal development questions looked better with a character n-gram (3–5) TF-IDF lexical retriever than with the word n-gram one. It was found after the golden misses were known and is not backed by repo code, so adopting it needs a new spec version, fresh non-golden questions and a Qwen run.

## Submission

One public repository, branch `main` only, text only (no notebooks, images, PDFs), no other links inside it.
