# Part E: Serving, MLOps and responsible AI — API, gates, monitoring, drift, fairness, Docker (16 marks)
Spec-ID: E-serving-mlops-responsible-ai        Version: 4        Status: Implemented
Supersedes: v3
Brief: Part E (serving, MLOps, responsible AI, packaging)

## What changed / why
A check of `main` against the full capstone brief on 2026-12-20 found two names that differ from the brief:
1. The brief names the Part E report `reports/partE_serving_and_responsible_ai.md`; v1–v3 wrote
   `reports/partE_serving_and_responsible_ai.md`. Graders look for the brief's path.
2. The brief's API task asks for `GET /`, `GET /info`, `POST /predict/eta` (eta_minutes, model_version),
   `POST /predict/cancel-risk` (cancel_probability, flag, threshold, model_version) and `POST /support/ask`
   (answer, refused, sources, guardrail decisions). v1–v3 serve `/health`, `/predict`, `/predict/batch` and `/assist`.
v4 keeps every v3 requirement and route, renames the report (REQ-E-17 and REQ-E-28 now name the new path) and adds
Stage 8 (REQ-E-29, REQ-E-30): the brief's routes as thin wrappers over the same serving code path, so their
numbers equal `/predict` and `/assist` exactly. Approved by the user's decision on 2026-12-20.

## Intent
Turn the two Part B models (ETA regression, cancellation risk) into a small, safe, monitored service and
show the full model-operations loop on synthetic data:

```
trained models ─► release gates ─► promote (hash manifest) ─► FastAPI serve ─► prediction log
     ▲                                                                              │
     └──── retrain recommendation ◄── drift + fairness + monitoring reports ◄───────┘
```

Every figure is re-runnable from `scripts/partE_mlops.py`; logic lives in `app/`, `mlops/` and `src/`;
scripts stay thin. Seed 42 (generator keeps 2026). The test set is used for gate checks and reporting
only, never to choose a threshold, bin edge or setting.

Note on history: `specs/CHANGELOG.md` has 2026-12-05 lines saying E v1 was created and implemented, but no
Part E spec or code exists in the repository. This file is the first Part E spec; the changelog gets a
correcting line instead of an edit to old lines.

### Components
| File | Role |
|---|---|
| `app/schemas.py` | Pydantic v2 request/response models (`extra="forbid"`, bounds, enums) |
| `app/model_store.py` | loads the fixed model files from `models/` once, checks SHA-256 against `models/manifest.json` |
| `app/main.py` | FastAPI app: `GET /health`, `POST /predict`, `POST /predict/batch`; size limit, safe errors, prediction logging |
| `mlops/pipeline_gates.py` | release gates on the saved models; writes `models/manifest.json` only when all gates pass |
| `mlops/monitoring.py` | summarises `logs/predictions.jsonl` (volume, errors, latency, flag rate, missing rates) and raises alerts |
| `mlops/drift.py` | PSI (numeric and categorical) with train-fixed bins, KS test, drift scenarios |
| `src/fairness.py` | per-group classification and regression metrics, gaps with bootstrap intervals, threshold what-if |
| `scripts/partE_mlops.py` | gates → promote → API replay → monitoring → drift → fairness → report, one summary line |
| `tests/api_checks.py` | stand-alone API assertions (README reproduction step 10) |
| `scripts/check_submission.py` | commit history, branch and README-status checks before submission |
| `Dockerfile`, `requirements-serve.txt` | slim serving image with a pinned subset of `requirements.txt` |
| `docker-compose.yml` | Ollama + model pull + API (+ pipeline profile), one command to run everything (v2) |
| `Dockerfile.pipeline` | full-requirements image for the training/evaluation pipeline and tests (v2) |
| `scripts/run_pipeline.py` | runs README reproduction steps 1–10 (+ pytest) in order, stops at the first failure (v2) |
| `reports/partE_serving_and_responsible_ai.md` | gates, latency, monitoring, drift, fairness, responsible-use sections |

### Data flow
```
data/test_imputed.csv ─► pipeline_gates (RMSE, PR-AUC, cost, size, smoke) ─► PASS ─► models/manifest.json
request JSON ─► size limit ─► OrderRequest validation ─► build DataFrame ─► eta / cancel pipelines (models/)
            ─► response {eta_min, cancel_probability, cancel_flag, threshold, model_versions, request_id}
            └► logs/predictions.jsonl (no body, no raw ids; restaurant pseudonym; features; outputs; latency)
logs/predictions.jsonl ─► monitoring summary + alerts
data/train_imputed.csv (reference) + log / scenario frames ─► PSI, KS ─► drift table, alerts
test predictions + city / payment_mode ─► per-group TPR, FPR, flag rate, ETA error ─► gaps, CIs, what-if
```

## Requirements
Stage 1 (serving API):
- REQ-E-1: `app/main.py` exposes `GET /health` (status, model versions, threshold), `POST /predict` (one order) and `POST /predict/batch` (1 to 100 orders); `/predict` returns `eta_min`, `cancel_probability`, `cancel_flag`, `threshold`, `model_versions` (first 12 hex characters of each model file's SHA-256) and a server-generated `request_id`.
- REQ-E-2: `OrderRequest` rejects unknown fields and validates: `restaurant_id` present in `data/restaurants.csv`; `order_ts` ISO datetime; `city` in the 5 cleaned cities; `weather` in {clear, rain, heavy_rain}; `payment_mode` in {upi, card, cod, wallet}; `promo_used` in {0, 1}; `items` 1–50; `order_value_inr` > 0 and ≤ 50,000; `distance_km` 0–50 or null; `rider_load` 0–20 or null. It has no customer, order or contact fields. Invalid input gets 422; bodies over 16 KB get 413 (64 KB for `/predict/batch`, since 100 orders take about 25 KB).
- REQ-E-3: Models are loaded once at startup, only from fixed file names under `models/`; if a file's SHA-256 differs from `models/manifest.json` the app refuses to start. No path, URL or file name from a request ever reaches a loader.
- REQ-E-4: For 20 test rows, `/predict` outputs equal the in-process pipeline outputs within 1e-9 (one feature code path, no train/serve skew), and `cancel_flag` equals `cancel_probability >= threshold` with the threshold read from `models/cancel_threshold.json`.
- REQ-E-5: Error responses never echo submitted values (422 lists field names and messages only) and unhandled errors return a generic 500 body with a request id and no traceback.
- REQ-E-6: Every prediction appends one line to `logs/predictions.jsonl` (path from `PREDICTION_LOG_PATH`, gitignored) holding only: timestamp, request_id, model_versions, latency_ms, the order's model inputs without identifiers, `restaurant_ref = pseudonymise(restaurant_id)`, and the outputs; no raw request body and no raw restaurant_id.
- REQ-E-7: Over 200 sequential `/predict` calls on test rows (TestClient, after one warm-up call), p95 latency is ≤ 150 ms and the p50/p95 values are reported (prototype in-process p95 for both models: 32 ms).
Stage 2 (MLOps: gates, monitoring, drift):
- REQ-E-8: `mlops/pipeline_gates.py` runs named gates and returns a pass/fail table: model files exist and are < 25 MB; ETA test RMSE ≤ 0.70 × the train-mean baseline RMSE; cancel test PR-AUC ≥ 2 × test prevalence; test cost per 1,000 orders at the saved threshold ≤ cost at 0.5; 5 smoke predictions are finite with ETA in 5–180 min. Only when all gates pass does it write `models/manifest.json` (file → SHA-256, gate results, data_version); any failure exits non-zero and leaves the manifest unchanged.
- REQ-E-9: `mlops/monitoring.py` summarises a prediction log into request count, error count, latency p50/p95, cancel flag rate, mean ETA and per-input missing rate, and raises an alert when p95 > 150 ms or the flag rate is outside 0.5×–1.5× the reference flag rate (the saved model's flag rate on the training set).
- REQ-E-10: `mlops/drift.py` computes PSI per feature with bins fixed on training data (numeric: training deciles with open ends; categorical: training categories plus "other"), floor 1e-4 on shares; status `stable` < 0.1 ≤ `watch` < 0.2 ≤ `alert`. Numeric features also get a two-sample KS p-value. Hand-computed PSI on a small fixture equals the function's value.
- REQ-E-11: Four scenarios are evaluated against the training reference: S0 the test set as is; S1 "monsoon", test rows resampled with replacement (seed 42) so heavy_rain is 40% of orders; S2 "long-haul", resampled so orders over 5 km are twice their test share; S3 "price inflation", order_value_inr × 1.25. S0 and S1 are replayed through the API and their drift is computed from the prediction log, not from the data frame. For S1 and S2 (real labels kept by resampling) ETA RMSE, cancel recall and flag rate are reported next to S0. The report states a retrain rule (alert on any of the top-5 features in two consecutive windows).
Stage 3 (responsible AI):
- REQ-E-12: `src/fairness.py` reports, on the test set at the saved threshold, per city and per payment_mode: n, positives, flag rate, TPR (recall), FPR and precision; and per city the ETA RMSE and mean signed error. For each attribute it reports the max−min gap in TPR, FPR and flag rate with a bootstrap 95% interval (1,000 resamples, seed 42); groups with fewer than 20 positives are marked "insufficient data" and kept out of the TPR gap. Hand-computed TPR/FPR on a fixture equal the function's values.
- REQ-E-13: A mitigation what-if sets one threshold per payment_mode, each chosen on training out-of-fold probabilities (stratified 5-fold, seed 42, same model configuration as the saved pipeline) so that the group's training FPR is as close as possible to the overall training FPR; the report gives test FPR gap and test cost per 1,000 orders before and after. The saved model and threshold are not changed.
- REQ-E-14: The report has a responsible-use section: intended use (soft actions such as a confirmation call or a rider buffer, never refusing cash on delivery or a customer), human oversight, why payment mode is a proxy risk, limits of synthetic data, and what the monitoring would and would not catch; both model cards in `docs/` gain a "Monitoring and fairness" section pointing to it.
Stage 4 (packaging, reporting, submission):
- REQ-E-15: `Dockerfile` builds from `python:3.12-slim`, installs `requirements-serve.txt` (exact pins copied from `requirements.txt`, no torch and no chromadb), copies only `app/ src/ mlops/ models/ data/restaurants.csv` plus, for REQ-E-19, `guardrails/ prompts/` and the three help-centre JSON files, runs as a non-root user, exposes 8000, has a `HEALTHCHECK` on `/health` and starts uvicorn; it sets no `ASSIST_CHROMA_PATH`; `.dockerignore` excludes `.env`, `logs/`, `.git`, `tests/`. A static test checks these lines. (Changed in v3: chromadb removed, see REQ-E-26.)
- REQ-E-16: The image is built and run here (Docker is available in the build environment): the container answers `/health` with 200 and `/predict` on 5 test rows within 1e-6 of in-process predictions; build output, image size and smoke output are pasted into `docs/verification_log.md`. The pytest version of this check is skipped when Docker is absent.
- REQ-E-17: `scripts/partE_mlops.py` runs gates, promotion, API replay, monitoring, drift and fairness, writes `reports/partE_serving_and_responsible_ai.md`, and prints one line `gates=<PASS|FAIL> | p95=<ms> | drift alerts=<k>/3 scenarios, S0 max PSI=<x> | max FPR gap=<g> (<attribute>)`; `PYTHONPATH=. python tests/api_checks.py` runs the API assertions without pytest and exits 0.
- REQ-E-18: `scripts/check_submission.py` fails unless the history has ≥ 12 commits with messages of ≥ 5 words on ≥ 8 distinct days within 2026-12-01..2026-12-20, `main` is the only remote branch, and every "Implemented"/"Verified" claim in README matches the newest spec status; its logic is tested on a temporary git repository. The README status line is corrected to the real per-part state.
Stage 5 (assistant endpoint, kept at approval; built after Part D is merged):
- REQ-E-19: If Part D is merged first, `POST /assist` takes `{question}` (1–1,000 characters, unknown fields rejected), calls Part D's `answer()` behind its input and output guards, returns `{answer, doc_id, refused}`, and logs only the fields Part D's assistant log allows (pseudonymised session id, redacted question, doc_id, score, refused flag, reason code).

Stage 6 (run everything in Docker, added in v2):
- REQ-E-20: `docker-compose.yml` defines services `ollama` (image `ollama/ollama` with a pinned tag, named volume `ollama-models`, healthcheck `ollama list`), `ollama-init` (one-shot; pulls `OLLAMA_MODEL` and `OLLAMA_EMBED_MODEL`, defaults as in `.env.example`), and `api` (built from `Dockerfile`, `USE_LLM_STUB=0`, `OLLAMA_URL` on loopback (127.0.0.1, port 11434), `network_mode: service:ollama`, starts only after `ollama-init` completes successfully). Because `api` shares the `ollama` network namespace, the API port is published on the `ollama` service and only on loopback (`127.0.0.1:${API_PORT:-8001}:8000`); Ollama's 11434 is not published to the host. Services read `.env` if present (`required: false`); `PSEUDONYM_KEY` is never written in the Compose file and the API refuses to start without it (REQ-E-6 behaviour unchanged).
- REQ-E-21: `Dockerfile.pipeline` builds from `python:3.12-slim`, installs the full `requirements.txt` (CPU torch wheels), runs as a non-root user with `WORKDIR /work` and `PYTHONPATH=/work`. The Compose service `pipeline` (profile `pipeline`, so `docker compose up` does not start it) bind-mounts the repository at `/work` so data, models, reports and `chroma_store/` are written to the host checkout, joins the `ollama` network namespace, and runs `python scripts/run_pipeline.py` by default.
- REQ-E-22: `scripts/run_pipeline.py` runs README reproduction steps 1–10 in order, then `pytest` (unless `--skip-tests`), with fixed argument lists and no shell; it prints one line per step `step <n> <name>: OK|FAIL (<s>s)`, stops at the first failing step and exits non-zero; `--backend stub|qwen` is passed to the two Part D steps. It never writes `models/manifest.json` itself (only the existing gates do, via step 9). The step logic is a function tested with a fake runner.
- REQ-E-23: `.env.example` documents `API_PORT` (default 8001) and README has a "Run everything in Docker" section with the three commands (start the API with Qwen, run the pipeline with the stub, run it with Qwen). `.dockerignore` is unchanged; the serving `Dockerfile` changes only as REQ-E-15 says. (Changed in v3.)
- REQ-E-24: Verified here with Docker: `docker compose up -d --build` brings up all services; `/health` returns 200 on `127.0.0.1:8001`, `/predict` returns 200 for a test row, `/assist` answers a golden-set question through the Qwen backend; `docker compose --profile pipeline run --rm pipeline --backend stub` ends with every step OK. Command output is pasted into `docs/verification_log.md`. The live check in pytest is skipped unless Docker is present and `RUN_DOCKER=1`.

Stage 7 (memory-safe gates, smaller image, consistent defaults, added in v3):
- REQ-E-25: `run_gates` evaluates the file gate (all model files exist and are < 25 MB) first, using only `stat()`. If it fails, no model file is opened: every load-based gate (ETA RMSE, PR-AUC, cost, smoke) is reported `passed=false` with value `skipped: size gate failed`, the gate table keeps its names and order, and promotion is refused with the manifest unchanged. If it passes, each model file is loaded at most once per run. Tested with a `joblib.load` call counter (0 calls after a failed size gate, 1 per model otherwise) and with the oversized-model case run in a subprocess capped at 2 GB of address space.
- REQ-E-26: The serving path does not use chromadb. `src/retrieval.py` imports chromadb only inside the functions that build or query a Chroma collection, and gains `InMemoryDenseRetriever`: exact cosine similarity over L2-normalised embeddings of the 18 help-centre documents from `get_embedder()`, with the same `rank()` interface and score scale as `DenseRetriever`, built on the first `/assist` call and never written to disk. `app/assistant.py` uses it, so the app imports and answers `/assist` with `chromadb` unavailable (tested in a subprocess that blocks the import). On the stub embedder, over the golden, out-of-scope and informal dev questions, its scores are within 1e-6 of the Chroma `DenseRetriever`, its top-3 documents and the hybrid ranking are identical, and the calibrated scope threshold is within 1e-6. Part D's evaluation and REQ-D-4 keep Chroma.
- REQ-E-27: The serving image is smaller than 1,024 MiB: `scripts/partE_docker_smoke.py` prints the image size from `docker image inspect` and fails when it is 1,024 MiB or more; the measured size is pasted into `docs/verification_log.md`.
- REQ-E-28: Every `${VAR:-default}` for `OLLAMA_MODEL` and `OLLAMA_EMBED_MODEL` in `docker-compose.yml` equals the value of that variable in `.env.example`, and no service sets `ASSIST_CHROMA_PATH`; a static test checks this. `reports/partE_serving_and_responsible_ai.md` names the newest Part E spec version.

Stage 8 (brief route names and report path, added in v4):
- REQ-E-29: The Part E report is `reports/partE_serving_and_responsible_ai.md` (the brief's path); the old name no longer exists, and README, model cards, the dashboard data and `scripts/partE_mlops.py` use the new path.
- REQ-E-30: `app/main.py` also serves the brief's routes, sharing the `/predict` and `/assist` code paths, validation, body limits and logging: `GET /` returns a welcome message; `GET /info` returns each model's name and version, the threshold and the feature lists (request fields and each pipeline's engineered features after `build_features`); `POST /predict/eta` returns `eta_minutes` and `model_version`; `POST /predict/cancel-risk` returns `cancel_probability`, `flag` (0/1 at the saved threshold), `threshold` and `model_version`; `POST /support/ask` returns `answer`, `refused`, `sources` (the cited doc_id, or empty) and `guardrails` (input guard passed/blocked, threshold guard passed/refused/not_reached, output guard passed/blocked/not_reached, and the reason). Values equal `/predict` and `/assist` exactly; invalid input gives 422; `tests/api_checks.py` checks the new routes too.

## Acceptance criteria
- `PYTHONPATH=. python scripts/partE_mlops.py` runs offline end to end, writes the report and manifest, and prints the summary line; all gates pass on the committed Part B models.
- API: all REQ-E-1..6 checks pass; p95 ≤ 150 ms (REQ-E-7).
- Drift: S0 has no feature at or above 0.1 (prototype max PSI 0.003); S1 and S2 each raise an `alert` on the shifted feature; S3 reaches at least `watch` on order_value_inr and its KS p-value is below 0.01 (a uniform +25% moves PSI to only about 0.14; the report shows a price sweep); S1 drift computed from the API log matches the data-frame PSI within 0.01.
- Fairness: every table in REQ-E-12 is reported with intervals, whatever the gaps are. The prototype already shows large gaps that the report must discuss rather than hide: flag rate by payment_mode 0.07 (wallet) to 0.37 (cash on delivery), FPR 0.05 to 0.31; recall by city 0.46 to 0.69; ETA RMSE Pune 6.3 min vs 5.3–5.5 elsewhere. The what-if (REQ-E-13) reports its cost honestly even if cost rises.
- Docker: image builds, runs as non-root, smoke check passes; image size < 1,024 MiB (REQ-E-27, measured without chromadb at 644 MiB on amd64).
- Gates (v3): the oversized-model test opens no model file and the whole `pytest` suite runs to the end with nothing deselected on a 16 GB machine.
- `/assist` (v3): in-memory retrieval matches Chroma as stated in REQ-E-26; on the user's Mac the Compose stack answers a golden question through Qwen and the D v6 `/assist` timing check (median ≤ 10 s, the user's 2026-12-17 question answered) still holds.
- Compose (v2): `docker compose up -d --build` serves `/health`, `/predict` and a Qwen `/assist` answer on 127.0.0.1:8001; the pipeline profile finishes every step OK with the stub backend (REQ-E-24).
- `pytest -m part_e` passes (Docker test skipped only where Docker is absent); `scripts/check_specs.py`, `scripts/check_repo_policy.py` and `bandit` pass; `scripts/check_submission.py` passes on `main` by 2026-12-20.

## Test mapping
REQ-E-1..7, 19 → `tests/test_part_e_api.py` (also marker `security` for REQ-E-2, 3, 5, 6) ·
REQ-E-8..11 → `tests/test_part_e_mlops.py` · REQ-E-12..14 → `tests/test_part_e_fairness.py` ·
REQ-E-15..18 → `tests/test_part_e_packaging.py` · REQ-E-20..24 → `tests/test_part_e_compose.py` · REQ-E-25..28 → `tests/test_part_e_v3.py` · REQ-E-29..30 → `tests/test_part_e_brief_routes.py`. All marker `part_e`. Unit tests use small fixtures
(known PSI, known confusion cells, a fake failing model for the gates, a temporary git repo); API tests use
`fastapi.testclient` with the log path pointed at a pytest tmp dir, never at `logs/`.

## Security & data-protection notes
- The API accepts no customer, order or contact identifiers (data minimisation); `restaurant_id` is pseudonymised with `pseudonymise` (key from `PSEUDONYM_KEY`) before logging.
- Strict validation (unknown fields rejected, bounds, enums), 16 KB body limit, no echo of input values in errors, no tracebacks to clients.
- Models load only from fixed `models/` paths with a SHA-256 check against the gate-written manifest; nothing from a request selects a file.
- The container runs as a non-root user, contains no `.env`, logs or tests, and gets `PSEUDONYM_KEY` at run time from the environment; no secret is baked into the image.
- Compose (v2): only the API port is published, and only on 127.0.0.1; Ollama is reachable only inside the shared network namespace, so prompts stay on this machine and the loopback rule in `src/ollama.py` still holds. The pipeline container bind-mounts the checkout but runs as a non-root user; `.env` is read at run time and never copied into an image.
- `logs/` stays gitignored; reports contain group-level aggregates only, never rows or identifiers.
- No authentication or rate limiting in v1 (local, synthetic prototype); the report lists them as required before any real deployment.

## Out of scope
Authentication, rate limiting, HTTPS termination and cloud deployment; online learning or automatic retraining
(the loop ends in a retrain recommendation); serving Part C segments or recommendations; the neural challenger
(the Stage 2 model is the served cancel model, per the Part B recommendation); real traffic or real customer data.

## Milestones (planning note, not requirements)
The brief needs commits on ≥ 8 distinct days by 2026-12-20; the history has 4 (Dec 7, 8, 12, 13). One
day per milestone below brings it to 8 on Dec 17 with two buffer days. Merge pull requests with a merge
commit (not squash), so the original commit dates stay in `main`'s history.
1. Dec 13: this draft spec on a branch; approval decision.
2. Dec 14: failing Part E tests (`pytest -m part_e` red), `requirements-serve.txt`, CHANGELOG Approved.
3. Dec 15: `app/` (schemas, model store, API, logging) and `mlops/pipeline_gates.py` with manifest; API tests green.
4. Dec 16: `mlops/monitoring.py`, `mlops/drift.py`, `src/fairness.py`, `scripts/partE_mlops.py`, report.
5. Dec 17: Dockerfile build and container smoke check, `/assist` if kept, model-card sections, README status fix, `check_submission.py`, verification log, status Implemented/Verified.
6. Dec 18–19: buffer; PRs 2 and 3 and Part E merged into `main`, other branches deleted, `check_submission.py` run on `main`.
