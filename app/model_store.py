"""Load the served models from fixed file names under models/ with a SHA-256 check (REQ-E-3).

Nothing from a request ever selects a file: the loader takes only the trusted models directory.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FILES = {"eta": "eta_pipeline.joblib", "cancel": "cancel_pipeline.joblib", "threshold": "cancel_threshold.json"}
MANIFEST = "manifest.json"


class ModelIntegrityError(RuntimeError):
    """A model file is missing, unlisted or differs from the gate-written manifest."""


@dataclass(frozen=True)
class LoadedModels:
    eta: object
    cancel: object
    threshold: float
    versions: dict[str, str]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_models(models_dir: Path = MODELS_DIR) -> LoadedModels:
    models_dir = Path(models_dir)
    manifest_path = models_dir / MANIFEST
    if not manifest_path.is_file():
        raise ModelIntegrityError("models/manifest.json missing: run the release gates first")
    expected = json.loads(manifest_path.read_text()).get("files", {})
    digests = {}
    for name in FILES.values():
        path = models_dir / name
        if not path.is_file():
            raise ModelIntegrityError(f"{name} missing")
        digests[name] = sha256(path)
        if expected.get(name) != digests[name]:
            raise ModelIntegrityError(f"{name} does not match the manifest")
    threshold = float(json.loads((models_dir / FILES["threshold"]).read_text())["threshold"])
    # Trusted, repo-local, hash-verified files only (PROJECT_RULES.md section 4).
    eta = joblib.load(models_dir / FILES["eta"])  # nosec B301
    cancel = joblib.load(models_dir / FILES["cancel"])  # nosec B301
    versions = {"eta": digests[FILES["eta"]][:12], "cancel": digests[FILES["cancel"]][:12]}
    return LoadedModels(eta=eta, cancel=cancel, threshold=threshold, versions=versions)
