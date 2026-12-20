"""Part F: the console is a few self-contained text files with no outside requests.

REQ-F-1 REQ-F-5 REQ-F-11
"""
from __future__ import annotations

import re

import pytest

from tests._dash_helpers import DASH, ROOT, parse_index

pytestmark = pytest.mark.part_f
ALLOWED = {"index.html", "styles.css", "app.js", "insights.json"}
IMAGE_RE = re.compile(r"\.(png|jpe?g|gif|svg|webp|ico|avif)\b", re.I)


def _texts():
    return {p.name: p.read_text() for p in DASH.iterdir() if p.is_file()}


def test_only_the_four_files():  # REQ-F-1
    assert DASH.is_dir(), "dashboard/ missing"
    assert {p.name for p in DASH.iterdir()} == ALLOWED


def test_no_external_urls_or_images():  # REQ-F-1
    for name, text in _texts().items():
        assert not re.search(r"https?://", text), f"{name} has an external URL"
        assert not IMAGE_RE.search(text), f"{name} references an image file"
    for tag, a in parse_index().tags:
        if tag == "script" and a.get("src"):
            assert not a["src"].startswith(("/", "http", "//")) and ".." not in a["src"]
        if tag == "link" and a.get("href"):
            assert not a["href"].startswith(("/", "http", "//")) and ".." not in a["href"]


def test_policy_scans_web_files(tmp_path):  # REQ-F-1
    import importlib.util
    spec = importlib.util.spec_from_file_location("pol", ROOT / "scripts/check_repo_policy.py")
    pol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pol)
    for suffix in (".html", ".css", ".js"):
        d = tmp_path / suffix.strip(".")
        d.mkdir()
        (d / f"page{suffix}").write_text("fetch('https://example.org/x')")
        assert any("external URL" in v for v in pol.scan(d)), suffix


def test_only_the_four_endpoints_and_no_innerhtml():  # REQ-F-5
    js = (DASH / "app.js").read_text()
    paths = set(re.findall(r"""['"`](/(?:health|predict|predict/batch|assist|[a-z_/]+))['"`]""", js))
    api_paths = {p for p in paths if not p.startswith("/ui")}
    assert api_paths <= {"/health", "/predict", "/predict/batch", "/assist"}, api_paths
    assert {"/health", "/predict", "/predict/batch", "/assist"} <= api_paths
    assert "innerHTML" not in js and "outerHTML" not in js and "insertAdjacentHTML" not in js
    assert "eval(" not in js and "new Function" not in js


def test_422_messages_shown_without_values():  # REQ-F-5
    js = (DASH / "app.js").read_text()
    assert "422" in js and "detail" in js


def test_history_is_session_only():  # REQ-F-11
    js = (DASH / "app.js").read_text()
    assert "sessionStorage" in js
    assert "orderiq.history" in js
    # localStorage may only hold the API address setting, never history
    for m in re.finditer(r"localStorage\.(?:setItem|getItem)\(\s*['\"]([^'\"]+)", js):
        assert m.group(1) == "orderiq.apiBase", m.group(1)
    ids = {a.get("id") for t, a in parse_index().tags}
    assert "clear-history" in ids
