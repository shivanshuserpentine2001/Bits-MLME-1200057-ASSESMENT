"""
app.py

FastAPI service for online fraud scoring.

    uvicorn serving.app:app --host 0.0.0.0 --port 8000
    # or:  python serving/app.py

Endpoints:
    GET  /health   liveness and the model's operating parameters
    POST /predict  score one transaction, with Pydantic validation
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))  # allow `python serving/app.py`

import logging

import pandas as pd
from fastapi import FastAPI, HTTPException

import scoring
from schemas import HealthResponse, PredictionResponse, PredictRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("app")

app = FastAPI(
    title="Credit-Card Fraud Detection Service",
    version="1.0.0",
    description="Online scoring for card transactions. Primary serving path of the mini production ML system.",
)

# Load the model once at import time, not per request.
BUNDLE = scoring.load_bundle()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_version=scoring.MODEL_VERSION,
        threshold=round(float(BUNDLE["threshold"]), 4),
        val_pr_auc=float(BUNDLE["metadata"]["val_pr_auc"]),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictRequest) -> PredictionResponse:
    features = req.model_dump(exclude={"record_id"})
    df = pd.DataFrame([features])
    try:
        probs, preds, degraded = scoring.score_frame(df, BUNDLE, allow_fallback=True)
    except Exception as exc:  # last-resort guard: never crash the worker
        logger.exception("prediction failed")
        raise HTTPException(status_code=503, detail=f"scoring unavailable: {exc}")
    return PredictionResponse(
        record_id=req.record_id,
        fraud_probability=round(float(probs[0]), 6),
        is_fraud=bool(preds[0]),
        threshold=round(float(BUNDLE["threshold"]), 4),
        degraded=bool(degraded),
        model_version=scoring.MODEL_VERSION,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, log_level="info")
