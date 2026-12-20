"""Part E Stage 7 (spec E v3): memory-safe gates, chromadb-free serving, image size, Compose defaults.

REQ-E-25 REQ-E-26 REQ-E-27 REQ-E-28
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from tests.conftest import require

pytestmark = pytest.mark.part_e
ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = ["eta_pipeline.joblib", "cancel_pipeline.joblib", "cancel_threshold.json"]
GATE_ORDER = ["files_present_and_small", "eta_rmse_vs_baseline", "cancel_pr_auc_vs_prevalence",
              "cost_at_threshold_vs_0_5", "smoke_predictions"]
SKIPPED = "skipped: size gate failed"
QUESTION = "How long do refunds take?"


def _data():
    return pd.read_csv(ROOT / "data/train_imputed.csv"), pd.read_csv(ROOT / "data/test_imputed.csv")


def _json(name: str) -> list[dict]:
    return json.loads((ROOT / "data" / name).read_text())


@pytest.fixture
def model_dir(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    for f in MODEL_FILES:
        shutil.copy(ROOT / "models" / f, d / f)
    return d


def _oversize(model_dir: Path) -> None:
    with open(model_dir / "cancel_pipeline.joblib", "ab") as fh:
        fh.write(b"\0" * (25 * 1024 * 1024))


def _count_loads(monkeypatch, g, passthrough: bool = True) -> list[str]:
    """Count `joblib.load` calls. With passthrough=False the model file is never read: any call raises."""
    calls: list[str] = []
    real = g.joblib.load

    def counting(path, *a, **k):
        calls.append(Path(path).name)
        if not passthrough:
            raise AssertionError("model file opened after failed size gate")
        return real(path, *a, **k)
    monkeypatch.setattr(g.joblib, "load", counting)
    return calls


# ---- REQ-E-25: size gate first, no load after it fails, each model loaded once -------------------

def test_size_gate_failure_opens_no_model(model_dir, monkeypatch):  # REQ-E-25
    g = require("mlops.pipeline_gates")
    calls = _count_loads(monkeypatch, g, passthrough=False)
    _oversize(model_dir)
    (model_dir / "manifest.json").write_text('{"marker": "old"}')
    train, test = _data()
    results = g.run_gates(model_dir, train, test)
    assert calls == []
    assert [r["name"] for r in results] == GATE_ORDER
    assert not results[0]["passed"]
    for r in results[1:]:
        assert r["passed"] is False and r["value"] == SKIPPED, r
    assert g.promote(results, model_dir, data_version="abc") is False
    assert json.loads((model_dir / "manifest.json").read_text()) == {"marker": "old"}


def test_missing_model_file_opens_no_model(model_dir, monkeypatch):  # REQ-E-25
    g = require("mlops.pipeline_gates")
    calls = _count_loads(monkeypatch, g, passthrough=False)
    (model_dir / "eta_pipeline.joblib").unlink()
    train, test = _data()
    results = g.run_gates(model_dir, train, test)
    assert calls == [] and all(r["value"] == SKIPPED for r in results[1:])


def test_each_model_loaded_once(model_dir, monkeypatch):  # REQ-E-25
    g = require("mlops.pipeline_gates")
    calls = _count_loads(monkeypatch, g)
    train, test = _data()
    results = g.run_gates(model_dir, train, test)
    assert [r["name"] for r in results] == GATE_ORDER and all(r["passed"] for r in results), results
    assert sorted(calls) == ["cancel_pipeline.joblib", "eta_pipeline.joblib"]


@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS is enforced reliably only on Linux")
def test_oversized_gate_runs_under_memory_cap(model_dir):  # REQ-E-25
    _oversize(model_dir)
    code = textwrap.dedent(f"""
        import resource, sys
        cap = 2 * 2**30          # 2 GB of address space (REQ-E-25)
        try:
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        except (ValueError, OSError):
            print("NOCAP")
            sys.exit(0)
        import pandas as pd
        from mlops.pipeline_gates import run_gates
        tr, te = pd.read_csv("data/train_imputed.csv"), pd.read_csv("data/test_imputed.csv")
        res = run_gates({str(model_dir)!r}, tr, te)
        print("OVERSIZED", res[0]["passed"], sum(r["value"] == {SKIPPED!r} for r in res))
    """)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=120, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    if "NOCAP" in out.stdout:
        pytest.skip("address-space cap could not be set on this platform")
    assert "OVERSIZED False 4" in out.stdout


# ---- REQ-E-26: serving without chromadb, in-memory retriever equivalent to Chroma ----------------

def test_serve_requirements_have_no_chromadb():  # REQ-E-26
    names = {ln.split("==")[0].strip().lower() for ln in (ROOT / "requirements-serve.txt").read_text().splitlines()
             if ln.strip() and not ln.startswith("#")}
    assert "chromadb" not in names


def test_retrieval_imports_chromadb_lazily():  # REQ-E-26
    tree = ast.parse((ROOT / "src/retrieval.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith("chromadb") for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("chromadb")


def test_assist_works_without_chromadb(tmp_path):  # REQ-E-26
    code = textwrap.dedent(f"""
        import sys
        sys.modules["chromadb"] = None          # any import of chromadb now raises ImportError
        from fastapi.testclient import TestClient
        import app.main as m
        with TestClient(m.app) as c:
            r = c.post("/assist", json={{"question": {QUESTION!r}}})
        body = r.json()
        print("ASSIST", r.status_code, body["refused"], body["doc_id"])
        print("CHROMA_LOADED", any(k.startswith("chromadb") and sys.modules[k] is not None for k in sys.modules))
    """)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "USE_LLM_STUB": "1", "PSEUDONYM_KEY": "test-key-not-secret",
           "PREDICTION_LOG_PATH": str(tmp_path / "pred.jsonl")}
    env.pop("ASSIST_CHROMA_PATH", None)
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=180, check=False)
    assert out.returncode == 0, out.stderr[-3000:]
    assert "ASSIST 200 False" in out.stdout, out.stdout
    assert "CHROMA_LOADED False" in out.stdout


@pytest.fixture(scope="module")
def both_dense(tmp_path_factory):
    r = require("src.retrieval")
    emb = require("src.embeddings").HashedNgramEmbedder()
    docs = _json("help_center.json")
    chroma = r.DenseRetriever(r.build_index(docs, tmp_path_factory.mktemp("chroma"), emb), emb)
    mem = r.InMemoryDenseRetriever(docs, emb)
    lex = r.LexicalRetriever(docs)
    questions = ([g["question"] for g in _json("golden_set.json")] + [o["question"] for o in _json("oos_questions.json")]
                 + [q["question"] for q in _json("assist_dev_questions.json")])
    return r, chroma, mem, lex, questions, docs


def test_in_memory_scores_match_chroma(both_dense):  # REQ-E-26
    r, chroma, mem, lex, questions, _ = both_dense
    assert len(questions) >= 40
    for q in questions:
        a, b = dict(chroma.rank(q)), dict(mem.rank(q))
        assert set(a) == set(b) and len(b) == 18
        assert max(abs(a[d] - b[d]) for d in a) < 1e-6, q
        assert [d for d, _ in chroma.rank(q)[:r.TOP_K]] == [d for d, _ in mem.rank(q)[:r.TOP_K]], q


def _untied_prefix(ranked: list[tuple[str, float]], dense: list[tuple[str, float]], eps: float = 1e-6) -> list[str]:
    """Hybrid ranking cut before the first document whose dense score is within eps of another document's:
    below that point Chroma's HNSW order and the in-memory stable order may break exact ties differently."""
    scores = [s for _, s in dense]
    tied = {d for d, s in dense if sum(abs(s - t) <= eps for t in scores) > 1}
    out = []
    for d, _ in ranked:
        if d in tied:
            break
        out.append(d)
    return out


def test_in_memory_hybrid_ranking_matches_chroma(both_dense):  # REQ-E-26
    r, chroma, mem, lex, questions, _ = both_dense
    for q in questions:
        a, b = r.HybridRetriever(lex, chroma).rank(q), r.HybridRetriever(lex, mem).rank(q)
        assert [d for d, _ in a[:r.TOP_K]] == [d for d, _ in b[:r.TOP_K]], q
        dense = mem.rank(q)
        prefix = _untied_prefix(b, dense)
        assert [d for d, _ in a[:len(prefix)]] == prefix, q


def test_in_memory_threshold_matches_chroma(both_dense):  # REQ-E-26
    r, chroma, mem, lex, _, docs = both_dense
    rag = require("src.rag")
    llm = require("src.llm").StubLLM()
    golden, oos = _json("golden_set.json"), _json("oos_questions.json")
    half = len(oos) // 2

    def threshold(dense):
        probe = rag.SupportAssistant(r.HybridRetriever(lex, dense), dense, llm, 0.0, docs=docs)
        return rag.choose_threshold([probe.scope_score(g["question"]) for g in golden[:8]],
                                    [probe.scope_score(o["question"]) for o in oos[:half]])[0]
    assert abs(threshold(chroma) - threshold(mem)) < 1e-6


def test_assistant_uses_in_memory_retriever():  # REQ-E-26
    src = (ROOT / "app/assistant.py").read_text()
    assert "InMemoryDenseRetriever" in src and "build_index" not in src and "ASSIST_CHROMA_PATH" not in src


# ---- REQ-E-27: image size limit -------------------------------------------------------------------

def test_image_size_limit():  # REQ-E-27
    g = require("mlops.packaging")
    assert g.MAX_IMAGE_MIB == 1024
    assert g.image_size_ok(644 * 2**20) and g.image_size_ok(1024 * 2**20 - 1)
    assert not g.image_size_ok(1024 * 2**20) and not g.image_size_ok(1128 * 2**20)
    smoke = (ROOT / "scripts/partE_docker_smoke.py").read_text()
    assert "image_size_ok" in smoke and "mlops.packaging" in smoke


def test_image_size_evidence_in_verification_log():  # REQ-E-27
    log = (ROOT / "docs/verification_log.md").read_text()
    assert re.search(r"image size: \d+ MiB .*limit < 1024 MiB: OK", log)


# ---- REQ-E-28: Compose defaults follow .env.example; no Chroma path in the serving stack ---------

def _env_example() -> dict[str, str]:
    out = {}
    for ln in (ROOT / ".env.example").read_text().splitlines():
        if "=" in ln and not ln.lstrip().startswith("#"):
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def test_compose_model_defaults_match_env_example():  # REQ-E-28
    env = _env_example()
    compose = (ROOT / "docker-compose.yml").read_text()
    for var in ("OLLAMA_MODEL", "OLLAMA_EMBED_MODEL"):
        defaults = re.findall(r"\$\{" + var + r":-([^}]*)\}", compose)
        assert defaults, var
        assert set(defaults) == {env[var]}, (var, defaults, env[var])


def test_no_chroma_path_in_serving_stack():  # REQ-E-28
    for name in ("docker-compose.yml", "Dockerfile"):
        assert "ASSIST_CHROMA_PATH" not in (ROOT / name).read_text(), name


def test_part_e_report_names_newest_spec():  # REQ-E-28
    script = (ROOT / "scripts/partE_mlops.py").read_text()
    assert "spec E v4" in script and "spec E v1" not in script
    assert "(spec E v4)" in (ROOT / "reports/partE_serving_and_responsible_ai.md").read_text()
