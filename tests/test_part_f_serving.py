"""Part F: the API serves the console at /ui/ with a strict CSP; CORS is opt-in by exact origin.

REQ-F-9 REQ-F-10
"""
from __future__ import annotations

import pytest

from tests.conftest import require
from tests.test_part_e_api import MODEL_FILES, model_dir  # noqa: F401  (fixture reuse)

pytestmark = pytest.mark.part_f


def _client(model_dir, tmp_path, monkeypatch, origins=None):  # noqa: F811
    monkeypatch.setenv("PSEUDONYM_KEY", "test-key-not-secret")
    if origins is None:
        monkeypatch.delenv("DASHBOARD_ORIGINS", raising=False)
    else:
        monkeypatch.setenv("DASHBOARD_ORIGINS", origins)
    main = require("app.main")
    from fastapi.testclient import TestClient
    return TestClient(main.create_app(models_dir=model_dir, log_path=tmp_path / "p.jsonl"))


def test_ui_served_with_csp(model_dir, tmp_path, monkeypatch):  # noqa: F811  REQ-F-9
    with _client(model_dir, tmp_path, monkeypatch) as c:
        r = c.get("/ui/")
        assert r.status_code == 200 and "OrderIQ" in r.text
        csp = r.headers["content-security-policy"]
        for d in ("default-src 'self'", "script-src 'self'", "style-src 'self'", "connect-src 'self'",
                  "frame-ancestors 'none'"):
            assert d in csp, d
        assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
        for f in ("app.js", "styles.css", "insights.json"):
            assert c.get(f"/ui/{f}").status_code == 200
        assert c.get("/ui/../models/manifest.json").status_code == 404


def test_csp_lists_configured_origins(model_dir, tmp_path, monkeypatch):  # noqa: F811  REQ-F-9
    with _client(model_dir, tmp_path, monkeypatch, origins="http://localhost:5173") as c:
        csp = c.get("/ui/").headers["content-security-policy"]
        assert "connect-src 'self' http://localhost:5173" in csp


def test_existing_endpoints_unchanged(model_dir, tmp_path, monkeypatch):  # noqa: F811  REQ-F-9
    with _client(model_dir, tmp_path, monkeypatch) as c:
        h = c.get("/health").json()
        assert h["status"] == "ok" and set(h) == {"status", "model_versions", "threshold"}
        assert "content-security-policy" not in c.get("/health").headers


def test_cors_off_by_default(model_dir, tmp_path, monkeypatch):  # noqa: F811  REQ-F-10
    with _client(model_dir, tmp_path, monkeypatch) as c:
        r = c.get("/health", headers={"Origin": "http://evil.example"})
        assert "access-control-allow-origin" not in r.headers


def test_cors_exact_origin_only(model_dir, tmp_path, monkeypatch):  # noqa: F811  REQ-F-10
    with _client(model_dir, tmp_path, monkeypatch, origins="http://localhost:5173") as c:
        ok = c.get("/health", headers={"Origin": "http://localhost:5173"})
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
        bad = c.get("/health", headers={"Origin": "http://evil.example"})
        assert "access-control-allow-origin" not in bad.headers


@pytest.mark.parametrize("bad", ["*", "http://a.example,*", "localhost:5173", "http://a.example/path"])
def test_wildcards_and_malformed_rejected(model_dir, tmp_path, monkeypatch, bad):  # noqa: F811  REQ-F-10
    monkeypatch.setenv("PSEUDONYM_KEY", "test-key-not-secret")
    monkeypatch.setenv("DASHBOARD_ORIGINS", bad)
    main = require("app.main")
    with pytest.raises(ValueError):
        main.create_app(models_dir=model_dir, log_path=tmp_path / "p.jsonl")
