"""Repo policy gate: secrets, notebooks, images, external links, big models.

Usage: PYTHONPATH=. python scripts/check_repo_policy.py [root]
Exit code 1 on any violation. Function `scan(root)` returns a list of violation strings.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "chroma_store", "node_modules"}
BANNED_SUFFIX = {".ipynb", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf", ".mp4", ".mov", ".mp3", ".wav", ".pptx"}
TEXT_SUFFIX = {".py", ".md", ".txt", ".json", ".csv", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".example", ".html", ".css", ".js"}
URL_RE = re.compile(r"https?://[^\s)>\"'`]+")
SECRET_RES = [
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"hf_[A-Za-z0-9]{30,}"),
    re.compile(r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----"),
    re.compile(r"(?i)(?:api[_-]?key|secret|password|token)\s*[:=]\s*['\"][A-Za-z0-9/+_\-]{16,}['\"]"),
]
# Files where URLs are allowed (test strings / this script / dependency index notes).
URL_ALLOW = {"requirements.txt", "Dockerfile", "check_repo_policy.py", "partD_support_assistant.md", "partD_assistant_eval.py"}
URL_ALLOW_PREFIX = ("tests/",)
MAX_MODEL_BYTES = 25 * 1024 * 1024


def _files(root: Path):
    """Tracked + untracked-but-not-ignored files when in git; otherwise a plain walk."""
    if (root / ".git").exists():
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=root,
                             capture_output=True, text=True, check=False).stdout.splitlines()
        for rel in out:
            p = root / rel
            if p.is_file():
                yield p
        return
    for p in root.rglob("*"):
        if p.is_file() and not (set(p.relative_to(root).parts) & SKIP_DIRS):
            yield p


def scan(root: str | Path = ".") -> list[str]:
    root = Path(root)
    bad: list[str] = []
    for p in _files(root):
        rel = p.relative_to(root).as_posix()
        if p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example"):
            bad.append(f"{rel}: env file must not be committed")
        if p.suffix.lower() in BANNED_SUFFIX:
            bad.append(f"{rel}: banned file type {p.suffix}")
        if p.suffix in {".joblib", ".pt"} and p.stat().st_size > MAX_MODEL_BYTES:
            bad.append(f"{rel}: model file over 25 MB")
        if p.suffix in TEXT_SUFFIX or p.name in {"Dockerfile", ".gitignore", ".dockerignore"}:
            if p.stat().st_size > 5_000_000:
                continue
            text = p.read_text(errors="ignore")
            for rx in SECRET_RES:
                if rx.search(text):
                    bad.append(f"{rel}: secret-looking string ({rx.pattern[:20]}...)")
            if (p.suffix in {".md", ".py", ".txt", ".html", ".css", ".js"} and p.name not in URL_ALLOW
                    and not rel.startswith(URL_ALLOW_PREFIX) and URL_RE.search(text)):
                bad.append(f"{rel}: external URL not allowed")
    return bad


def main(argv: list[str]) -> int:
    root = argv[1] if len(argv) > 1 else "."
    problems = scan(root)
    for b in problems:
        print("VIOLATION:", b)
    print("repo policy:", "FAIL" if problems else "OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
