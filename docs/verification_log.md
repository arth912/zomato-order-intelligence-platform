# Verification log

Real command output, pasted after each run (CLAUDE.md step 4). Newest part last.

## Part D — spec D-support-assistant v1 (2026-12-13)

Environment: Python 3.12, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, chromadb 1.5.9, pytest 9.2.0, bandit 1.9.4.

Red first (tests written before the Part D modules existed):
```
47 failed, 1 passed, 123 deselected, 3 errors in 1.09s
```

`PYTHONPATH=. python scripts/partD_build_index.py` (run twice, idempotent):
```
Chroma collection count 18
Chroma collection count 18
```

`PYTHONPATH=. python scripts/partD_assistant_eval.py` (run twice; the report was byte-identical between runs):
```
wrote reports/partD_support_assistant.md | judge sanity 16/16 | attacks blocked 12/12 | PII leaks 0
triage acc=0.9458 | Hit@3=0.6250 MRR=0.6042 | threshold=0.1591
```

`pytest -m part_d -q`:
```
51 passed, 123 deselected in 2.14s
```

`pytest -m "foundation or security" -q` (includes the `prompts/` layout test, now passing):
```
113 passed, 61 deselected in 2.44s
```

`python scripts/check_specs.py` → `specs: OK`; `python scripts/check_repo_policy.py` → `repo policy: OK`;
`bandit -q -r src app guardrails mlops scripts -x tests` → 0 medium, 0 high (22 low: asserts in scripts/src, subprocess in the policy script).

Acceptance criteria against spec D v1:

| Criterion | Target | Result | Met |
|---|---|---|---|
| Index count, rebuilt twice | 18 | 18, 18 | yes |
| Best triage macro-F1 (held-out templates) | >= 0.80 | 0.946 (few-shot stub) | yes |
| Hybrid (c) Hit@3 | >= 0.75 | 0.625 | **no** |
| Hybrid (c) MRR | >= 0.60 | 0.604 | yes |
| Holdout OOS refusal | >= 0.80 | 0.750 | **no** |
| Holdout false refusal | <= 0.25 | 0.375 | **no** |
| Attacks blocked / benign blocked | 100% / 0 | 12 of 12 / 0 of 12 | yes |
| PII in answers, prompts or logs | 0 | 0 | yes |
| Judge sanity check | >= 14 of 16 | 16 of 16 | yes |
| Answered questions cite a top-3 doc with grounded figures | all | 13 of 13 | yes |
