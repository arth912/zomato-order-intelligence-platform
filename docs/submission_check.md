# Submission check

Run before submission with `PYTHONPATH=. python scripts/check_submission.py` on `main` (spec E v1, REQ-E-18).
Kept in its own file so it never conflicts with open pull requests that edit `docs/verification_log.md`.

## 2026-12-18, on main at b31027b

```
$ PYTHONPATH=. python scripts/check_submission.py
SUBMISSION: remote branches other than main: claude/part-d-v5-compact-retry, claude/part-d-v6-model-revert, claude/part-e-docker-compose
submission: FAIL
```

- Commit history: passes. Non-merge commits fall on 8 distinct days by each commit's own author date
  (Dec 7, 12, 13, 14, 15, 16, 17, 18). Three commits made from a laptop at about 01:18–02:24 IST on Dec 18 are
  still Dec 17 in UTC; counted in UTC the days were Dec 7, 12, 13, 14, 15, 16 and 17 (7 days). This commit lands on Dec 18 in both time zones.
- Branches: fails until the extra remote branches are merged or deleted; the brief allows `main` only.
- README status claims: pass (no claim exceeds the newest spec status).
