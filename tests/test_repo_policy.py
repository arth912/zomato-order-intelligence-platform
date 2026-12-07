"""REQ-F-5: repo policy gate catches seeded violations."""
import subprocess, sys
from pathlib import Path
import pytest
from scripts.check_repo_policy import scan

pytestmark = pytest.mark.foundation
ROOT = Path(__file__).resolve().parents[1]


def _w(root, rel, content="x"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)


def test_clean_tree_passes(tmp_path):  # REQ-F-5
    _w(tmp_path, "README.md", "hello")
    assert scan(tmp_path) == []


@pytest.mark.parametrize("rel", [".env", ".env.local", "nb.ipynb", "a/plot.png", "r.pdf", "x.jpg"])
def test_banned_files(tmp_path, rel):  # REQ-F-5
    _w(tmp_path, rel)
    assert scan(tmp_path)


def test_env_example_allowed(tmp_path):  # REQ-F-5
    _w(tmp_path, ".env.example", "A=1")
    assert scan(tmp_path) == []


@pytest.mark.parametrize("secret", [
    "AKIA" + "ABCDEFGHIJKLMNOP", "sk" + "-abcdefghijklmnopqrstuvwxyz", "ghp" + "_" + "a" * 36,
    "api_key" + " = 'abcdefghijklmnop1234'", "-----BEGIN RSA " + "PRIVATE KEY-----",
])
def test_secret_detected(tmp_path, secret):  # REQ-F-5
    _w(tmp_path, "src/a.py", f"X = '''{secret}'''\n")
    assert any("secret" in v for v in scan(tmp_path))


def test_external_url_in_report_flagged(tmp_path):  # REQ-F-5
    _w(tmp_path, "reports/r.md", "see https://example.com/page")
    assert any("URL" in v for v in scan(tmp_path))


def test_url_in_tests_allowed(tmp_path):  # REQ-F-5
    _w(tmp_path, "tests/test_g.py", "S='https://example.com'")
    assert scan(tmp_path) == []


def test_big_model_flagged(tmp_path):  # REQ-F-5
    p = tmp_path / "models"; p.mkdir()
    with open(p / "m.joblib", "wb") as f:
        f.truncate(26 * 1024 * 1024)
    assert any("25 MB" in v for v in scan(tmp_path))


def test_cli_exit_codes(tmp_path):  # REQ-F-5
    _w(tmp_path, "a.ipynb")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/check_repo_policy.py"), str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "FAIL" in r.stdout


def test_real_repo_is_clean():  # REQ-F-5
    assert scan(ROOT) == []
