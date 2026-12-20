"""OrderIQ serving API (spec E v1, REQ-E-1..7, REQ-E-19; brief route names per spec E v4, REQ-E-30;
console at /ui/ per spec F v1).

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
from app.schemas import (AssistRequest, AssistResponse, BatchRequest, BatchResponse, CancelRiskResponse,
                         EtaResponse, GuardDecisions, OrderRequest, Prediction, SupportAskResponse)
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


INPUT_BLOCK = {"too_long", "prompt_injection"}
OUTPUT_BLOCK = {"citation_not_retrieved", "missing_citation", "multiple_citations", "pii", "ungrounded_figure"}
MODEL_STOP = {"model_refused", "model_truncated"}


def guard_decisions(reason: str) -> GuardDecisions:
    """Map the assistant's single refusal reason to the three guard decisions the brief asks for."""
    if reason in INPUT_BLOCK:
        return GuardDecisions(input_guard="blocked", threshold_guard="not_reached", output_guard="not_reached",
                              reason=reason)
    if reason == "out_of_scope":
        return GuardDecisions(input_guard="passed", threshold_guard="refused", output_guard="not_reached",
                              reason=reason)
    return GuardDecisions(input_guard="passed", threshold_guard="passed",
                          output_guard="blocked" if reason in OUTPUT_BLOCK else
                          "not_reached" if reason in MODEL_STOP else "passed", reason=reason)


def feature_lists(models: LoadedModels) -> dict:
    """Request fields plus each saved pipeline's engineered feature names (after build_features)."""
    out = {"request_fields": list(OrderRequest.model_fields)}
    for name, pipe in (("eta", models.eta), ("cancel", models.cancel)):
        prep = pipe.named_steps.get("prep")
        names = getattr(prep, "feature_names_in_", None)
        out[name] = [str(f) for f in names] if names is not None else [n for n, _ in pipe.steps]
    return out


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

    def _assistant():
        # Built on first use: Part D's guards run before and after the model; its log holds no raw text.
        if "assistant" not in state:
            from app.assistant import build_assistant
            state["assistant"] = build_assistant(log_path.parent / "assistant.jsonl")
        return state["assistant"]

    @app.get("/")
    def welcome() -> dict:  # REQ-E-30
        return {"message": "Welcome to the OrderIQ order-intelligence API. See /docs for the endpoints."}

    @app.get("/info")
    def info() -> dict:  # REQ-E-30
        m: LoadedModels = state["models"]
        return {"models": {"eta": {"name": "eta_pipeline", "version": m.versions["eta"]},
                           "cancel": {"name": "cancel_pipeline", "version": m.versions["cancel"]}},
                "threshold": m.threshold, "features": feature_lists(m)}

    @app.post("/predict/eta", response_model=EtaResponse)
    def predict_eta(order: OrderRequest) -> EtaResponse:  # REQ-E-30
        p = _predict([order])[0]
        return EtaResponse(eta_minutes=p.eta_min, model_version=p.model_versions["eta"])

    @app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
    def predict_cancel_risk(order: OrderRequest) -> CancelRiskResponse:  # REQ-E-30
        p = _predict([order])[0]
        return CancelRiskResponse(cancel_probability=p.cancel_probability, flag=int(p.cancel_flag),
                                  threshold=p.threshold, model_version=p.model_versions["cancel"])

    @app.post("/support/ask", response_model=SupportAskResponse)
    def support_ask(req: AssistRequest) -> SupportAskResponse:  # REQ-E-30
        out = _assistant().answer(req.question, session_id=uuid.uuid4().hex)
        return SupportAskResponse(answer=out["answer"], refused=out["refused"],
                                  sources=[out["doc_id"]] if out["doc_id"] else [],
                                  guardrails=guard_decisions(out["reason"]))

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
        out = _assistant().answer(req.question, session_id=uuid.uuid4().hex)
        return AssistResponse(answer=out["answer"], doc_id=out["doc_id"], refused=out["refused"])

    return app


app = create_app()
