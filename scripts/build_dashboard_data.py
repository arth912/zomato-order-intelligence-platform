"""Write dashboard/insights.json from the repo's own outputs (spec F v1, REQ-F-7).

Usage: PYTHONPATH=. python scripts/build_dashboard_data.py [--check]
--check builds in memory and fails if the committed file differs.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from src.dashboard_data import OUT, ROOT, write_insights


def main(argv: list[str]) -> int:
    if "--check" in argv:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "insights.json"
            data = write_insights(ROOT, tmp)
            same = tmp.read_bytes() == (ROOT / OUT).read_bytes()
    else:
        data = write_insights(ROOT)
        same = True
    print(f"insights: {len(data['figures'])} figures, {len(data['restaurants'])} restaurants, "
          f"{len(data['segments'])} segments -> {OUT}" + ("" if same else " (STALE: rebuild it)"))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
