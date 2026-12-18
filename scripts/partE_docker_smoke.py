"""Build the serving image, run it, and compare its predictions with in-process ones (spec E v1, REQ-E-16; image size limit since spec E v3, REQ-E-27).

Usage: PYTHONPATH=. python scripts/partE_docker_smoke.py     (needs Docker; prints 'smoke OK' on success)
"""
from __future__ import annotations

import http.client
import json
import os
import secrets
import shutil
import subprocess  # nosec B404 - fixed argument lists, no shell
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlops.pipeline_gates import MAX_IMAGE_MIB, image_size_ok  # noqa: E402
from mlops.replay import order_payload  # noqa: E402

IMAGE, NAME, PORT = "orderiq:smoke", "orderiq-smoke", 18000
HOST = "127.0.0.1"  # the container port is published on loopback only


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    exe = shutil.which("docker")
    if exe is None:
        raise SystemExit("docker not found")
    return subprocess.run([exe, *args], cwd=ROOT, capture_output=True, text=True, check=check)  # nosec B603


def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(HOST, PORT, timeout=10)
    try:
        conn.request(method, path, body=json.dumps(body) if body is not None else None,
                     headers={"content-type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read())
    finally:
        conn.close()


def main() -> int:
    t0 = time.time()
    extra: list[str] = []
    ca = os.environ.get("PIP_CA_BUNDLE")  # only behind a TLS-inspecting proxy; see the Dockerfile
    if ca:
        extra = ["--network", "host", "--secret", f"id=pip_ca,src={ca}"]
        for var in ("HTTPS_PROXY", "HTTP_PROXY"):
            if os.environ.get(var):
                extra += ["--build-arg", f"{var}={os.environ[var]}"]
    build = docker("build", "-q", *extra, "-t", IMAGE, ".")
    print(f"docker build: OK in {time.time() - t0:.0f} s, image id {build.stdout.strip()[:19]}")
    size = int(docker("image", "inspect", IMAGE, "--format", "{{.Size}}").stdout.strip())
    size_ok = image_size_ok(size)
    print(f"image size: {size / 2**20:.0f} MiB ({size:,} bytes; limit < {MAX_IMAGE_MIB} MiB: {'OK' if size_ok else 'FAIL'})")
    user = docker("image", "inspect", IMAGE, "--format", "{{.Config.User}}").stdout.strip()
    print(f"image user: {user}")
    docker("rm", "-f", NAME, check=False)
    docker("run", "-d", "--name", NAME, "-p", f"127.0.0.1:{PORT}:8000",
           "-e", f"PSEUDONYM_KEY={secrets.token_hex(32)}", IMAGE)
    try:
        for _ in range(60):
            try:
                status, health = call("GET", "/health")
                break
            except OSError:
                time.sleep(1)
        else:
            print(docker("logs", NAME, check=False).stdout[-2000:])
            raise SystemExit("container did not become healthy")
        print(f"/health: {status} {health}")
        rows = pd.read_csv(ROOT / "data/test_imputed.csv").head(5)
        eta = joblib.load(ROOT / "models/eta_pipeline.joblib").predict(rows)  # nosec B301 - repo-local model
        prob = joblib.load(ROOT / "models/cancel_pipeline.joblib").predict_proba(rows)[:, 1]  # nosec B301
        worst = 0.0
        for i, (_, row) in enumerate(rows.iterrows()):
            s, b = call("POST", "/predict", order_payload(row))
            assert s == 200, s
            worst = max(worst, abs(b["eta_min"] - eta[i]), abs(b["cancel_probability"] - prob[i]))
        print(f"/predict on 5 test rows: max abs difference vs in-process = {worst:.2e}")
        s, a = call("POST", "/assist", {"question": "How long do refunds take?"})
        print(f"/assist: {s} doc_id={a['doc_id']} refused={a['refused']}")
        ok = status == 200 and worst <= 1e-6 and user not in ("", "root", "0") and s == 200 and size_ok
    finally:
        docker("rm", "-f", NAME, check=False)
    print("smoke OK" if ok else "smoke FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
