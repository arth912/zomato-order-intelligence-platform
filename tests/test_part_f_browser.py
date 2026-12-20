"""Part F: headless-browser smoke test of the console against a real local API.

REQ-F-12
"""
from __future__ import annotations

import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from tests.conftest import require
from tests.test_part_e_api import MODEL_FILES, model_dir  # noqa: F401  (fixture reuse)

pytestmark = pytest.mark.part_f
SMOKE_JS = Path(__file__).with_name("part_f_smoke.cjs")


def _has_playwright() -> bool:
    node = shutil.which("node")
    if not node:
        return False
    r = subprocess.run([node, "-e", "require('playwright')"], capture_output=True, check=False)
    return r.returncode == 0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(not _has_playwright(), reason="Node Playwright with Chromium not installed")
def test_console_predicts_in_browser(model_dir, tmp_path, monkeypatch):  # noqa: F811  REQ-F-12
    monkeypatch.setenv("PSEUDONYM_KEY", "test-key-not-secret")
    monkeypatch.delenv("DASHBOARD_ORIGINS", raising=False)
    main = require("app.main")
    import uvicorn
    port = _free_port()
    app = main.create_app(models_dir=model_dir, log_path=tmp_path / "p.jsonl")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        r = subprocess.run([shutil.which("node"), str(SMOKE_JS), f"http://127.0.0.1:{port}/ui/"],
                           capture_output=True, text=True, timeout=120, check=False)
    finally:
        server.should_exit = True
        t.join(timeout=10)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "SMOKE OK" in r.stdout
