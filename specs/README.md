# Specs — how this project is specified

Naming: `specs/<id>-<name>.v<N>.md`. Only the highest non-superseded version is authoritative.

Required header in every spec:

```
# <Title>
Spec-ID: <id>        Version: <N>        Status: Draft | Approved | Implemented | Verified | Superseded by v<N+1>
Supersedes: <none | v<N-1>>
Brief: <section of the capstone brief>
```

Required sections: **Intent**, **Requirements** (`REQ-<ID>-<n>`: one testable sentence each),
**Acceptance criteria**, **Test mapping** (REQ id → test file), **Security & data-protection notes**,
**Out of scope**, and for v2+ **What changed / why**.

Lifecycle: Draft → (user approves) Approved → (code merged) Implemented → (tests + log evidence) Verified.

`scripts/check_specs.py` fails if a spec lacks a header/section, a `REQ-*` id has no test referencing it
(tests reference ids in a docstring/comment or the `REQ` list), or a superseded spec has no successor.

| Spec | Part | Marks |
|---|---|---|
| 00-foundation | repo, security, data protection | – |
| A-data-foundation | Part A | 10 |
| B-predictive-models | Part B | 42 |
| C-customer-intelligence | Part C | 12 |
| D-support-assistant | Part D | 20 |
| E-serving-mlops-responsible-ai | Part E | 16 |
