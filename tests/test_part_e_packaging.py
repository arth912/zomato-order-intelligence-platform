"""Part E Stage 4: Docker image, run script, API checks, submission gate.

REQ-E-15 REQ-E-16 REQ-E-17 REQ-E-18
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import require

pytestmark = pytest.mark.part_e
ROOT = Path(__file__).resolve().parents[1]


def _lines(name: str) -> list[str]:
    p = ROOT / name
    assert p.exists(), f"{name} missing"
    return [ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]


# ---- REQ-E-15: Dockerfile and serving requirements -----------------------------------------------

def test_dockerfile_static():  # REQ-E-15
    lines = _lines("Dockerfile")
    text = "\n".join(lines)
    assert lines[0].startswith("FROM python:3.12-slim")
    assert "requirements-serve.txt" in text
    users = [ln for ln in lines if ln.startswith("USER ")]
    assert users and users[-1].split()[1] not in {"root", "0"}
    assert "EXPOSE 8000" in lines
    assert any(ln.startswith("HEALTHCHECK") and "/health" in ln for ln in lines)
    assert "uvicorn" in [ln for ln in lines if ln.startswith("CMD")][-1]
    assert not any(ln.startswith("ADD ") and "://" in ln for ln in lines)
    assert not re.search(r"(PSEUDONYM_KEY|API_KEY|TOKEN|PASSWORD)\s*=", text)
    copies = " ".join(ln for ln in lines if ln.startswith("COPY "))
    for d in ["app", "src", "mlops", "models", "data/restaurants.csv"]:
        assert d in copies
    for banned in ["tests", ".env", "logs", "COPY . "]:
        assert banned not in copies


def test_dockerignore():  # REQ-E-15
    entries = set(_lines(".dockerignore"))
    assert {".env", "logs/", ".git", "tests/"} <= entries


def test_serve_requirements_are_pinned_subset():  # REQ-E-15
    full = dict(ln.split("==") for ln in _lines("requirements.txt"))
    serve = _lines("requirements-serve.txt")
    assert serve
    for ln in serve:
        assert "==" in ln, ln
        name, ver = ln.split("==")
        assert full.get(name) == ver, f"{name} must match requirements.txt"
    names = {ln.split("==")[0] for ln in serve}
    assert {"fastapi", "uvicorn", "pydantic", "scikit-learn", "pandas", "joblib", "scipy"} <= names
    assert "torch" not in names


# ---- REQ-E-16: container smoke check -------------------------------------------------------------

@pytest.mark.skipif(shutil.which("docker") is None or os.environ.get("RUN_DOCKER") != "1",
                    reason="needs Docker and RUN_DOCKER=1 (slow image build)")
def test_container_smoke():  # REQ-E-16
    script = ROOT / "scripts/partE_docker_smoke.py"
    r = subprocess.run([sys.executable, str(script)], cwd=ROOT, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "smoke OK" in r.stdout


def test_verification_log_has_docker_evidence():  # REQ-E-16
    t = (ROOT / "docs/verification_log.md").read_text()
    assert "docker build" in t and "smoke OK" in t and "image size" in t.lower()


# ---- REQ-E-17: run script, report, stand-alone API checks ----------------------------------------

def test_run_script_and_report_exist():  # REQ-E-17
    assert (ROOT / "scripts/partE_mlops.py").exists()
    t = (ROOT / "reports/partE_serving_and_responsible_ai.md").read_text().lower()
    for s in ["gates", "latency", "monitoring", "drift", "fairness", "responsible use"]:
        assert s in t


def test_summary_line_format():  # REQ-E-17
    m = require("scripts.partE_mlops")
    line = m.summary_line(gates_pass=True, p95=12.3, alerts=3, s0_max_psi=0.0033, gap=0.26, attribute="payment_mode")
    assert re.fullmatch(r"gates=PASS \| p95=\d+(\.\d+)? ms \| drift alerts=3/3 scenarios, S0 max PSI=0\.\d+ \| "
                        r"max FPR gap=0\.\d+ \(payment_mode\)", line), line


def test_api_checks_script_runs():  # REQ-E-17
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PSEUDONYM_KEY": "test-key-not-secret"}
    r = subprocess.run([sys.executable, str(ROOT / "tests/api_checks.py")], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr


# ---- REQ-E-18: submission gate -------------------------------------------------------------------

def _git(repo: Path, *args: str, date: str | None = None) -> None:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    if date:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = date
    subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)


def _make_repo(tmp_path: Path, days: int, words: int = 6) -> Path:
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    msg = " ".join(["word"] * words)
    for i in range(12):
        (repo / f"f{i}.txt").write_text(str(i))
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", msg, date=f"2026-12-{1 + i % days:02d}T12:00:00+00:00")
    return repo


def test_submission_history_passes(tmp_path):  # REQ-E-18
    c = require("scripts.check_submission")
    assert c.history_errors(_make_repo(tmp_path, days=8)) == []


def test_submission_history_too_few_days(tmp_path):  # REQ-E-18
    c = require("scripts.check_submission")
    errs = c.history_errors(_make_repo(tmp_path, days=7))
    assert any("days" in e for e in errs)


def test_submission_history_short_messages(tmp_path):  # REQ-E-18
    c = require("scripts.check_submission")
    errs = c.history_errors(_make_repo(tmp_path, days=8, words=4))
    assert any("words" in e or "commits" in e for e in errs)


def test_submission_branch_rule():  # REQ-E-18
    c = require("scripts.check_submission")
    assert c.branch_errors(["origin/main"]) == []
    assert c.branch_errors(["origin/main", "origin/feature"]) != []


def test_submission_readme_claims(tmp_path):  # REQ-E-18
    c = require("scripts.check_submission")
    specs = {"A": "Verified", "E": "Approved"}
    assert c.readme_errors("Part A: Verified. Part E: Approved.", specs) == []
    assert c.readme_errors("Parts A–E are implemented", specs) != []


def test_readme_status_is_honest():  # REQ-E-18
    c = require("scripts.check_submission")
    assert c.readme_errors((ROOT / "README.md").read_text(), c.spec_statuses(ROOT)) == []
