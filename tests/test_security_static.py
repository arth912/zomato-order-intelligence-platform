"""REQ-F-9: no unsafe patterns in source (AST based, plus bandit when installed)."""
import ast, shutil, subprocess
from pathlib import Path
import pytest

pytestmark = pytest.mark.security
ROOT = Path(__file__).resolve().parents[1]
SRC_DIRS = ["src", "app", "guardrails", "mlops", "scripts"]


def _py_files():
    for d in SRC_DIRS:
        yield from (ROOT / d).rglob("*.py")


def _violations(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if isinstance(f, ast.Name) and name in {"eval", "exec"}:
                yield name
            for kw in n.keywords:
                if kw.arg == "shell" and getattr(kw.value, "value", None) is True:
                    yield "shell=True"
            if name in {"loads"} and getattr(getattr(f, "value", None), "id", "") == "pickle":
                yield "pickle.loads"


def test_no_unsafe_calls():  # REQ-F-9
    found = [(str(p.relative_to(ROOT)), v) for p in _py_files() for v in _violations(ast.parse(p.read_text()))]
    assert found == []


def test_detector_catches_bad_code():  # REQ-F-9
    assert list(_violations(ast.parse("eval('1')")))
    assert list(_violations(ast.parse("import subprocess\nsubprocess.run('x', shell=True)")))
    assert list(_violations(ast.parse("import pickle\npickle.loads(b'')")))


@pytest.mark.skipif(not (ROOT / ".venv/bin/bandit").exists() and not shutil.which("bandit"),
                    reason="bandit not installed")
def test_bandit_clean():  # REQ-F-9
    exe = str(ROOT / ".venv/bin/bandit") if (ROOT / ".venv/bin/bandit").exists() else "bandit"
    r = subprocess.run([exe, "-q", "-r", *SRC_DIRS, "-ll"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
