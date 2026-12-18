"""Part E Stage 6 (spec E v2): run everything in Docker — Compose file, pipeline image, pipeline runner.

REQ-E-20 REQ-E-21 REQ-E-22 REQ-E-23 REQ-E-24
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
COMPOSE = ROOT / "docker-compose.yml"


def _text(name: str) -> str:
    p = ROOT / name
    assert p.exists(), f"{name} missing"
    return p.read_text()


def _service(name: str) -> str:
    """Text of one top-level service block in docker-compose.yml (indent-based, no YAML dependency)."""
    lines = _text("docker-compose.yml").splitlines()
    out, inside = [], False
    for ln in lines:
        if re.match(rf"^  {re.escape(name)}:\s*$", ln):
            inside = True
            continue
        if inside and (re.match(r"^  \S", ln) or re.match(r"^\S", ln)):
            break
        if inside:
            out.append(ln)
    assert out, f"service {name!r} missing from docker-compose.yml"
    return "\n".join(out)


# ---- REQ-E-20: Compose services, loopback-only port, shared network namespace -------------------

def test_compose_services():  # REQ-E-20
    for s in ["ollama", "ollama-init", "api", "pipeline"]:
        _service(s)
    oll = _service("ollama")
    assert re.search(r"image:\s*ollama/ollama:\d", oll), "pin the ollama image tag"
    assert "ollama-models:" in oll and re.search(r'"ollama",\s*"list"|ollama list', oll)
    init = _service("ollama-init")
    assert "OLLAMA_MODEL" in init and "OLLAMA_EMBED_MODEL" in init and "pull" in init
    api = _service("api")
    assert "network_mode: service:ollama" in api
    assert "dockerfile: Dockerfile" in api and "Dockerfile.pipeline" not in api
    assert re.search(r"USE_LLM_STUB:\s*\"?0", api)
    assert "service_completed_successfully" in api


def test_compose_network_and_secrets():  # REQ-E-20
    t = _text("docker-compose.yml")
    ports = re.findall(r'^\s*-\s*"?([^"\n]+:\d+)"?\s*$', _service("ollama"), re.M)
    assert ports == ["127.0.0.1:${API_PORT:-8001}:8000"], ports
    assert "11434:" not in t, "Ollama must not be published to the host"
    for name in ["api", "pipeline", "ollama-init"]:
        s = _service(name)
        if name != "ollama-init":
            assert "network_mode: service:ollama" in s
            assert "ports:" not in s
    for m in re.findall(r"OLLAMA_URL:\s*\"?(\S+?)\"?\s*$", t, re.M):
        assert m.startswith(("http://127.0.0.1", "http://localhost")), m
    assert not re.search(r"PSEUDONYM_KEY:\s*\S", t), "PSEUDONYM_KEY must come from .env / the environment"
    assert t.count("required: false") >= 2


# ---- REQ-E-21: pipeline image ------------------------------------------------------------------

def test_pipeline_dockerfile():  # REQ-E-21
    t = _text("Dockerfile.pipeline")
    assert re.search(r"^FROM python:3\.12-slim", t, re.M)
    assert re.search(r"-r \S*requirements\.txt", t) and "whl/cpu" in t
    user = re.findall(r"^USER\s+(\S+)", t, re.M)
    assert user and user[-1] not in ("root", "0")
    assert re.search(r"^WORKDIR /work", t, re.M) and "PYTHONPATH=/work" in t
    p = _service("pipeline")
    assert "dockerfile: Dockerfile.pipeline" in p
    assert "profiles:" in p and "pipeline" in p
    assert re.search(r"-\s*\$\{ORDERIQ_WORKDIR:-\.\}:/work", p), "bind-mount the checkout at /work"
    assert "scripts/run_pipeline.py" in p


# ---- REQ-E-22: pipeline runner -----------------------------------------------------------------

def test_run_pipeline_steps_match_readme():  # REQ-E-22
    rp = require("scripts.run_pipeline")
    readme = _text("README.md")
    steps = rp.steps("stub", run_tests=False)
    assert len(steps) == 10
    for _, argv in steps:
        script = next(a for a in argv if a.endswith(".py"))
        assert script in readme, script
    d = [argv for name, argv in steps if "partD" in " ".join(argv)]
    assert len(d) == 2 and all(argv[-2:] == ["--backend", "stub"] for argv in d)
    assert rp.steps("qwen", run_tests=True)[-1][1][1:3] == ["-m", "pytest"]
    import ast
    tree = ast.parse(_text("scripts/run_pipeline.py"))
    code_strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                    and n is not tree.body[0].value]
    assert not any(isinstance(n, ast.keyword) and n.arg == "shell" for n in ast.walk(tree))
    assert not any("manifest" in s for s in code_strings), "only the release gates write the manifest"


def test_run_pipeline_stops_at_first_failure(capsys):  # REQ-E-22
    rp = require("scripts.run_pipeline")
    calls: list[list[str]] = []

    def fake(argv: list[str]) -> int:
        calls.append(argv)
        return 1 if len(calls) == 3 else 0

    code = rp.run(rp.steps("stub", run_tests=True), runner=fake)
    out = capsys.readouterr().out
    assert code != 0 and len(calls) == 3
    assert re.search(r"step 3 \S+: FAIL \(\d+(\.\d+)?s\)", out)
    assert len(re.findall(r": OK \(", out)) == 2
    calls.clear()
    assert rp.run(rp.steps("stub", run_tests=False), runner=lambda a: calls.append(a) or 0) == 0
    assert len(calls) == 10


# ---- REQ-E-23: docs and env template -----------------------------------------------------------

def test_docs_and_env_example():  # REQ-E-23
    env = _text(".env.example")
    assert re.search(r"^API_PORT=8001$", env, re.M)
    readme = _text("README.md")
    assert "Run everything in Docker" in readme
    for cmd in ["docker compose up -d --build", "--profile pipeline run --rm pipeline",
                "--backend qwen"]:
        assert cmd in readme, cmd


# ---- REQ-E-24: live check and evidence ---------------------------------------------------------

@pytest.mark.skipif(shutil.which("docker") is None or os.environ.get("RUN_DOCKER") != "1",
                    reason="needs Docker and RUN_DOCKER=1")
def test_compose_config_valid():  # REQ-E-24
    r = subprocess.run([shutil.which("docker"), "compose", "--profile", "pipeline", "config", "-q"],
                       cwd=ROOT, capture_output=True, text=True, timeout=120,
                       env={**os.environ, "PSEUDONYM_KEY": "x" * 64})
    assert r.returncode == 0, r.stderr


def test_verification_log_has_compose_evidence():  # REQ-E-24
    t = _text("docs/verification_log.md")
    assert "spec E v2" in t
    assert "docker compose up -d --build" in t and re.search(r"--profile pipeline run --rm (--build )?pipeline", t)
    assert "/assist" in t and "backend=qwen" in t.lower().replace(" ", "")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
