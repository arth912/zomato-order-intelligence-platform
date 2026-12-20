# PROJECT_RULES.md — OrderIQ project rules

OrderIQ is a synthetic, reproducible order-intelligence system (ETA model, cancellation-risk model,
neural challenger, segmentation/anomaly/recommender, RAG support assistant, served API).
All data is synthetic (generator seed 2026). The source of truth for *what* to build is `specs/`.

## 1. Spec-driven workflow (mandatory, in this order)

1. **Spec first.** Before writing or changing any implementation code, a spec in `specs/` must
   describe it: requirements (`REQ-<part>-<n>`), acceptance criteria, and the tests that prove them.
   No spec → write the spec first, get it approved by the user, then implement.
2. **Tests second.** Write the tests that encode the acceptance criteria and watch them fail
   (`pytest -m part_x`). Every `REQ-*` id must appear in at least one test (`scripts/check_specs.py` enforces this).
3. **Implement third**, in `src/` modules (scripts stay thin). Seeds are 42 (generator keeps 2026).
4. **Verify fourth.** Run the tests and the repo checks, paste real output into
   `docs/verification_log.md`. Never claim "done" without command output as evidence.
5. **Close the loop.** Update the spec status (`Draft → Approved → Implemented → Verified`) and `specs/CHANGELOG.md`.

## 2. Changing an existing spec

- A spec with status `Implemented` or `Verified` is **immutable in meaning**. Typo/clarity fixes only.
- A behavioural change = a **new version file** `specs/<part>-<name>.v<N+1>.md` that has
  `Supersedes: v<N>` and a "What changed / why" section; mark the old file `Status: Superseded by v<N+1>`.
- Small additive follow-ups may be a numbered amendment (`vN.1`) in the same way.
- Always add a line to `specs/CHANGELOG.md`. Then update tests, then code (steps 2–5 above).
- Only the newest non-superseded version of a spec is authoritative.

## 3. Data protection rules

- Never commit `.env`, keys, tokens, passwords. Only `.env.example` (placeholders) is committed.
- Never log raw request bodies, emails, phone numbers, card numbers, or identifiers.
  Use `src/security/redact.py` (`redact_text`, `redact_record`, `pseudonymise`) before any log/report/print of user-like text.
- Prediction logs (`logs/`) and the Chroma store are gitignored and must stay so.
- Pseudonymise IDs with the keyed HMAC in `redact.pseudonymise` (key from `PSEUDONYM_KEY` env var); never store raw IDs in logs.
- The data is synthetic, but code must be written as if it were real PII.

## 4. Security rules

- Load joblib/pickle/torch files only from `models/` (trusted, repo-local); never from request input or URLs.
- No `eval`, `exec`, `pickle.loads` on external data, `shell=True`, or hard-coded secrets (`bandit` must pass).
- All API inputs validated with Pydantic (bounds, enums); reject unknown fields.
- Prompt-injection and PII guardrails (`guardrails/`) sit in front of and behind every LLM call.
- Pin dependencies; run `pip-audit` before release.
- Run `python scripts/check_repo_policy.py` before every commit (secrets, notebooks, images, external links, model size).

## 5. Repository policy (from the brief — graded)

- One branch: `main` only for the submission. Short-lived branches merge before the deadline.
- Text only: no `.ipynb`, no images/plots/PDF/video. No external URLs in README/reports/code
  (except test strings inside guardrail tests/tables).
- Required layout is fixed (see README). Scripts run from repo root: `PYTHONPATH=. python scripts/<name>.py`.
- Model files < 25 MB. Every reported number must come from re-runnable repo code.
- At least 12 meaningful commits (>= 5 words each) over >= 8 days in 1–20 Dec 2026.

## 6. Code conventions

- Python 3.11/3.12. Type hints on public functions. Logic in `src/`, `app/`, `guardrails/`, `mlops/`.
- Leakage: test set never used to choose anything. All statistics learned on train only.
- Tests: `pytest`; markers `foundation, part_a … part_e, security`. Run `make test`.
- Commit messages: imperative, >= 5 words, reference the spec (e.g. `A: add cleaning step 2 per spec A v1`).
