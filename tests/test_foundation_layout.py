"""REQ-F-1 REQ-F-6 REQ-F-8: layout, ignore rules, PROJECT_RULES.md rules."""
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.foundation

DIRS = ["data", "src", "scripts", "reports", "experiments", "models", "prompts", "app",
        "guardrails", "mlops", "tests", "docs", "specs"]
FILES = ["README.md", "requirements.txt", ".gitignore", ".dockerignore", "PROJECT_RULES.md", ".env.example"]


@pytest.mark.parametrize("d", DIRS)
def test_required_dirs_exist(d):  # REQ-F-1
    assert (ROOT / d).is_dir()


@pytest.mark.parametrize("f", FILES)
def test_required_files_exist(f):  # REQ-F-1
    assert (ROOT / f).is_file()


@pytest.mark.parametrize("pat", [".env", "logs/", "chroma_store/", "__pycache__/", ".venv/", "*.ipynb"])
def test_gitignore_entries(pat):  # REQ-F-6
    assert pat in (ROOT / ".gitignore").read_text().splitlines()


def test_env_example_has_placeholders_only():  # REQ-F-6
    text = (ROOT / ".env.example").read_text()
    assert "change-me" in text
    assert "sk-" not in text


@pytest.mark.parametrize("phrase", [
    "Spec first", "Tests second", "Verify fourth", "new version file", "Supersedes",
    "redact", "PSEUDONYM_KEY", "bandit", "pip-audit", "check_repo_policy",
])
def test_project_rules_md(phrase):  # REQ-F-8
    assert phrase in (ROOT / "PROJECT_RULES.md").read_text()
