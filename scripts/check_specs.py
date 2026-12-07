"""Spec gate: headers, sections, REQ coverage by tests, supersession chain.

Usage: PYTHONPATH=. python scripts/check_specs.py [root]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HEADER_RE = re.compile(r"^Spec-ID:\s*(\S+)\s+Version:\s*(\d+)\s+Status:\s*(.+?)\s*$", re.M)
STATUSES = ("Draft", "Approved", "Implemented", "Verified", "Superseded")
SECTIONS = ["## Intent", "## Requirements", "## Acceptance criteria", "## Test mapping",
            "## Security & data-protection notes", "## Out of scope"]
REQ_RE = re.compile(r"REQ-[A-Z]-\d+")
NAME_RE = re.compile(r"^(.+)\.v(\d+)\.md$")


def check(root: str | Path = ".") -> list[str]:
    root = Path(root)
    errs: list[str] = []
    specs = sorted(p for p in (root / "specs").glob("*.v*.md"))
    if not specs:
        return ["no specs found"]
    by_id: dict[str, dict[int, Path]] = {}
    test_text = "\n".join(p.read_text(errors="ignore") for p in (root / "tests").glob("*.py"))
    for p in specs:
        m = NAME_RE.match(p.name)
        text = p.read_text()
        h = HEADER_RE.search(text)
        if not m or not h:
            errs.append(f"{p.name}: missing/invalid header or filename")
            continue
        if int(h.group(2)) != int(m.group(2)):
            errs.append(f"{p.name}: header version does not match filename")
        if not h.group(3).startswith(STATUSES):
            errs.append(f"{p.name}: invalid status {h.group(3)!r}")
        for s in SECTIONS:
            if s not in text:
                errs.append(f"{p.name}: missing section {s}")
        if int(h.group(2)) > 1 and "## What changed / why" not in text:
            errs.append(f"{p.name}: v2+ needs '## What changed / why'")
        by_id.setdefault(h.group(1), {})[int(h.group(2))] = p
        if h.group(3).startswith("Superseded"):
            continue
        for req in sorted(set(REQ_RE.findall(text))):
            if req not in test_text:
                errs.append(f"{p.name}: {req} is not referenced by any test")
    for sid, vers in by_id.items():
        top = max(vers)
        for v, p in vers.items():
            superseded = "Status: Superseded" in p.read_text()
            if v < top and not superseded:
                errs.append(f"{p.name}: older version not marked Superseded")
            if v == top and superseded:
                errs.append(f"{p.name}: superseded but has no successor")
    return errs


def main(argv: list[str]) -> int:
    errs = check(argv[1] if len(argv) > 1 else ".")
    for e in errs:
        print("SPEC ERROR:", e)
    print("specs:", "FAIL" if errs else "OK")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
