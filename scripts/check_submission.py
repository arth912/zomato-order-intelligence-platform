"""Submission gate: commit history, branches, README honesty (spec E v1, REQ-E-18).

Usage: PYTHONPATH=. python scripts/check_submission.py     (run on main before 2026-12-20)
"""
from __future__ import annotations

import re
import shutil
import subprocess  # nosec B404 - fixed git argument lists, no shell
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WINDOW = (date(2026, 12, 1), date(2026, 12, 20))
MIN_COMMITS, MIN_WORDS, MIN_DAYS = 12, 5, 8
RANK = {"Draft": 0, "Approved": 1, "Implemented": 2, "Verified": 3}


def _git(repo: Path, *args: str) -> str:
    exe = shutil.which("git")
    if exe is None:
        raise SystemExit("git not found")
    return subprocess.run([exe, *args], cwd=repo, capture_output=True, text=True, check=True).stdout  # nosec B603


def history_errors(repo: Path | str = ROOT, ref: str = "HEAD") -> list[str]:
    out = _git(Path(repo), "log", ref, "--no-merges", "--date=short", "--format=%ad%x09%s")
    good_days, good = set(), 0
    for line in out.splitlines():
        day, _, subject = line.partition("\t")
        d = date.fromisoformat(day)
        if WINDOW[0] <= d <= WINDOW[1] and len(subject.split()) >= MIN_WORDS:
            good += 1
            good_days.add(d)
    errs = []
    if good < MIN_COMMITS:
        errs.append(f"only {good} commits in the window with messages of >= {MIN_WORDS} words (need {MIN_COMMITS})")
    if len(good_days) < MIN_DAYS:
        errs.append(f"commits on only {len(good_days)} distinct days in the window (need {MIN_DAYS})")
    return errs


def branch_errors(remote_branches: list[str]) -> list[str]:
    others = sorted(b for b in remote_branches if b.split("/", 1)[-1] not in {"main", "HEAD"})
    return [f"remote branches other than main: {', '.join(others)}"] if others else []


def spec_statuses(root: Path | str = ROOT) -> dict[str, str]:
    """Part letter (or spec id) -> status of its newest version that is not superseded."""
    best: dict[str, tuple[int, str]] = {}
    for p in sorted(Path(root, "specs").glob("*.v*.md")):
        m = re.search(r"^Spec-ID:\s*(\S+)\s+Version:\s*(\d+)\s+Status:\s*(\w+)", p.read_text(), re.M)
        if not m or m.group(3) == "Superseded":
            continue
        key = m.group(1).split("-")[0]
        if key not in best or int(m.group(2)) > best[key][0]:
            best[key] = (int(m.group(2)), m.group(3))
    return {k: v for k, (_, v) in best.items()}


def readme_errors(text: str, statuses: dict[str, str]) -> list[str]:
    """Every 'Part X ... <status>' or 'Parts X–Y are <status>' claim must not exceed the spec's real status."""
    errs = []
    def compare(part: str, claimed: str) -> None:
        actual = statuses.get(part)
        if actual is None or RANK[claimed] > RANK.get(actual, -1):
            errs.append(f"README claims Part {part} is {claimed}; spec status is {actual}")
    for a, b, claim in re.findall(r"Parts\s+([A-E])\s*[–-]\s*([A-E])\s+(?:are|is)\s+(\w+)", text):
        claim = claim.capitalize()
        if claim in RANK:
            for part in "ABCDE"[ "ABCDE".index(a): "ABCDE".index(b) + 1]:
                compare(part, claim)
    for part, claim in re.findall(r"\bPart\s+([A-E])\b[^.\n|]*?\b(Draft|Approved|Implemented|Verified)\b", text):
        compare(part, claim)
    return errs


def main() -> int:
    errs = history_errors(ROOT)
    heads = _git(ROOT, "ls-remote", "--heads", "origin")
    errs += branch_errors([ln.split("refs/heads/")[-1] for ln in heads.splitlines() if ln.strip()])
    errs += readme_errors((ROOT / "README.md").read_text(), spec_statuses(ROOT))
    for e in errs:
        print("SUBMISSION:", e)
    print("submission:", "FAIL" if errs else "OK")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
