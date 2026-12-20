# Foundation: repository, data protection and security
Spec-ID: 00-foundation        Version: 2        Status: Verified
Supersedes: v1
Brief: Submission Guidelines, Repository layout, Secrets

## What changed / why
The user asked on 2026-12-20 that no file on `main` mention the coding assistant by name. The project-rules
file `CLAUDE.md` is renamed `PROJECT_RULES.md` (same content); REQ-F-8 and the layout list now name the new
file. Every other requirement is unchanged.

## Intent
Give every later Part a safe, checkable base: fixed layout, redaction of sensitive data, secret
scanning, and policy checks that mirror the grading rules (text only, no external links, one branch).

## Requirements
- REQ-F-1: The required top-level layout directories and files exist (see README layout).
- REQ-F-2: `redact_text` masks emails, 10-digit mobile numbers and 16-digit card-like numbers.
- REQ-F-3: `redact_record` masks sensitive keys wholesale (passwords, tokens, api keys, request bodies) and recurses into nested data.
- REQ-F-4: `pseudonymise` is deterministic for the same key, differs for different keys/values, never returns the input, and raises if no key is configured.
- REQ-F-5: `check_repo_policy.py` fails on: committed `.env`, secret-looking strings, `.ipynb`, image/PDF/video files, external URLs in README/reports/docs/code (except allow-listed test files), model files over 25 MB.
- REQ-F-6: `.gitignore` excludes `.env`, `logs/`, `chroma_store/`, `__pycache__/`, virtualenvs, notebooks; `.env.example` holds placeholders only.
- REQ-F-7: `check_specs.py` fails on a spec missing its header/sections, an untested `REQ-*`, or a superseded spec without a successor.
- REQ-F-8: `PROJECT_RULES.md` contains the spec-first, versioning, data-protection and security rules.
- REQ-F-9: No unsafe code patterns in source (`eval`, `exec`, `shell=True`, `pickle.load` outside `models/` loaders).

## Acceptance criteria
`pytest -m "foundation or security"` passes; `python scripts/check_repo_policy.py` and `python scripts/check_specs.py` exit 0 on a clean tree and non-zero on seeded violations (covered by tests).

## Test mapping
REQ-F-1,6,8 → tests/test_foundation_layout.py · REQ-F-2..4 → tests/test_redact.py · REQ-F-5 → tests/test_repo_policy.py · REQ-F-7 → tests/test_specs_check.py · REQ-F-9 → tests/test_security_static.py

## Security & data-protection notes
Redaction is applied before any log/report output. Pseudonym key comes from `PSEUDONYM_KEY` only; never from code.

## Out of scope
Implementations of Parts A–E.
