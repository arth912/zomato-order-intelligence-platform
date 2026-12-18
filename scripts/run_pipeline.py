"""Run README reproduction steps 1-10, then pytest, in order (spec E v2, REQ-E-22).

Usage: PYTHONPATH=. python scripts/run_pipeline.py [--backend stub|qwen] [--skip-tests]
Made for the Compose `pipeline` service (`docker compose --profile pipeline run --rm pipeline`), but runs the
same on the host. Stops at the first failing step. It never writes models/manifest.json itself: only the
release gates inside step 9 do.
"""
from __future__ import annotations

import argparse
import os
import subprocess  # nosec B404 - fixed argument lists, no shell
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
# Needs ~9.6 GB RAM on its own (known issue in docs/verification_log.md); too big for a default Docker VM.
DESELECT = "tests/test_part_e_mlops.py::test_oversized_model_fails_size_gate"

Step = tuple[str, list[str]]


def steps(backend: str = "stub", run_tests: bool = True) -> list[Step]:
    """The README table, in order; `backend` goes to the two Part D steps."""
    out: list[Step] = [
        ("generate_data", [PY, "data/generate_data.py"]),
        ("partA_clean", [PY, "scripts/partA_clean_and_audit.py"]),
        ("partB_eta", [PY, "scripts/partB_eta.py"]),
        ("partB_cancel", [PY, "scripts/partB_cancel.py"]),
        ("partB_neural", [PY, "scripts/partB_neural.py"]),
        ("partC_intelligence", [PY, "scripts/partC_intelligence.py"]),
        ("partD_build_index", [PY, "scripts/partD_build_index.py", "--backend", backend]),
        ("partD_eval", [PY, "scripts/partD_assistant_eval.py", "--backend", backend]),
        ("partE_mlops", [PY, "scripts/partE_mlops.py"]),
        ("api_checks", [PY, "tests/api_checks.py"]),
    ]
    if run_tests:
        out.append(("pytest", [PY, "-m", "pytest", "-q", "--deselect", DESELECT]))
    return out


def _subprocess_runner(argv: list[str]) -> int:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run(argv, cwd=ROOT, env=env, check=False).returncode  # nosec B603 - fixed argv


def run(plan: list[Step], runner: Callable[[list[str]], int] = _subprocess_runner) -> int:
    """Run each step; print `step <n> <name>: OK|FAIL (<s>s)`; stop at the first failure."""
    for n, (name, argv) in enumerate(plan, start=1):
        t0 = time.time()
        code = runner(argv)
        status = "OK" if code == 0 else "FAIL"
        print(f"step {n} {name}: {status} ({time.time() - t0:.1f}s)", flush=True)
        if code != 0:
            return code or 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["stub", "qwen"], default="stub")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args(argv)
    if not os.environ.get("PSEUDONYM_KEY"):
        print("PSEUDONYM_KEY is not set (copy .env.example to .env and set it); step 9 needs it")
        return 2
    code = run(steps(a.backend, run_tests=not a.skip_tests))
    print("pipeline OK" if code == 0 else "pipeline FAILED", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
