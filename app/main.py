"""OrderIQ serving API (spec E v1, REQ-E-1..7, REQ-E-19; console at /ui/ per spec F v1).

Run: PYTHONPATH=. uvicorn app.main:app --port 8000   (needs PSEUDONYM_KEY and models/manifest.json)
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.dashboard import install_dashboard, origins_from_env
from app.model_store import MODELS_DIR, LoadedModels, load_models
from app.schemas import (AssistRequest, AssistResponse, BatchRequest, BatchResponse, OrderRequest,
                         Prediction)
from src.security.redact import pseudonymise

ROOT = Path(__file__).resolve().parents[1]
MAX_BODY = 16 * 1024
MAX_BATCH_BODY = 64 * 1024
log = logging.getLogger("orderiq.api")


def predict_frame(models: LoadedModels, frame: pd.DataFrame) -> tuple[list[float], list[float]]:
    """The one serving code path: the saved pipelines (build_features is their first step)."""
    eta = models.eta.predict(frame)
    prob = models.cancel.predict_proba(frame)[:, 1]
    return [float(x) for x in eta], [float(x) for x in prob]


def _frame(orders: list[OrderRequest]) -> pd.DataFrame:
    return pd.DataFrame([o.model_dump() for o in orders])


def _log_inputs(order: OrderRequest) -> dict:
    d = order.model_dump(exclude={"restaurant_id"})
    d["order_ts"] = order.order_ts.isoformat()
    return d


class BodyLimit:
    """Pure ASGI middleware: 413 for bodies over the limit, checked before any parsing."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = MAX_BATCH_BODY if scope["path"] == "/predict/batch" else MAX_BODY
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            return await _too_large(send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    raise _BodyTooLarge
            return msg

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await _too_large(send)


class _BodyTooLarge(Exception):
    pass


async def _too_large(send) -> None:
    body = b'{"detail":"request body too large"}'
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


def create_app(models_dir: Path | str = MODELS_DIR, log_path: Path | str | None = None) -> FastAPI:
    log_path = Path(log_path or os.environ.get("PREDICTION_LOG_PATH", "logs/predictions.jsonl"))
    if not log_path.is_absolute():
        log_path = ROOT / log_path
    state: dict = {}
    origins = origins_from_env()  # REQ-F-10: fails fast on a wildcard or malformed origin

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not os.environ.get("PSEUDONYM_KEY"):
            raise RuntimeError("PSEUDONYM_KEY is not set; refusing to start")
        state["models"] = load_models(Path(models_dir))  # raises ModelIntegrityError on mismatch
        yield
        state.clear()

    app = FastAPI(title="OrderIQ", version="1", lifespan=lifespan)
    app.add_middleware(BodyLimit)
    install_dashboard(app, origins)  # REQ-F-9: static console at /ui/ with a strict CSP

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # Field names and messages only: never echo submitted values.
        errors = [{"loc": [str(p) for p in e.get("loc", ())], "msg": e.get("msg", ""), "type": e.get("type", "")}
                  for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        rid = uuid.uuid4().hex
        log.error("unhandled error request_id=%s type=%s", rid, type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "internal error", "request_id": rid})

    def _write_log(records: list[dict]) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")

    def _predict(orders: list[OrderRequest]) -> list[Prediction]:
        models: LoadedModels = state["models"]
        t0 = time.perf_counter()
        etas, probs = predict_frame(models, _frame(orders))
        latency = (time.perf_counter() - t0) * 1000
        now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        preds, records = [], []
        for order, eta, prob in zip(orders, etas, probs):
            p = Prediction(eta_min=eta, cancel_probability=prob, cancel_flag=prob >= models.threshold,
                           threshold=models.threshold, model_versions=models.versions, request_id=uuid.uuid4().hex)
            preds.append(p)
            records.append({"ts": now, "request_id": p.request_id, "model_versions": models.versions,
                            "latency_ms": round(latency, 3), "inputs": _log_inputs(order),
                            "restaurant_ref": pseudonymise(order.restaurant_id),
                            "outputs": {"eta_min": eta, "cancel_probability": prob, "cancel_flag": p.cancel_flag}})
        _write_log(records)
        return preds

    @app.get("/health")
    def health() -> dict:
        m: LoadedModels = state["models"]
        return {"status": "ok", "model_versions": m.versions, "threshold": m.threshold}

    @app.post("/predict", response_model=Prediction)
    def predict(order: OrderRequest) -> Prediction:
        return _predict([order])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(batch: BatchRequest) -> BatchResponse:
        return BatchResponse(predictions=_predict(batch.orders))

    @app.post("/assist", response_model=AssistResponse)
    def assist(req: AssistRequest) -> AssistResponse:
        # Built on first use: Part D's guards run before and after the model; its log holds no raw text.
        if "assistant" not in state:
            from app.assistant import build_assistant
            state["assistant"] = build_assistant(log_path.parent / "assistant.jsonl")
        out = state["assistant"].answer(req.question, session_id=uuid.uuid4().hex)
        return AssistResponse(answer=out["answer"], doc_id=out["doc_id"], refused=out["refused"])

    return app


app = create_app()
