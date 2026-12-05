"""
scoring.py

The shared scoring core. Both the online API (app.py) and the batch CLI
(predict_batch.py) import this, so a transaction is scored by exactly the same
code whether it arrives over HTTP or in a file. It depends only on the artifact
bundle, never on the training package, which keeps serving decoupled.
"""
from __future__ import annotations

import functools
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger("scoring")

DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "artifacts" / "model.joblib"
MODEL_VERSION = "lightgbm-1.0.0"


@functools.lru_cache(maxsize=1)
def load_bundle(path: str = str(DEFAULT_BUNDLE)) -> dict:
    """Load and cache the artifact bundle. Loaded once per process, not per request."""
    bundle = joblib.load(path)
    logger.info("Loaded model bundle from %s (threshold=%.4f)", path, bundle["threshold"])
    return bundle


def _heuristic(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Degraded-mode score when the model cannot run.

    Conservative by design: flag only transactions whose Amount exceeds the
    training 99th percentile for human review, and assign everything else the
    base fraud prior. This keeps the service answering without a model.
    """
    fb = bundle["fallback"]
    amt = df["Amount"].to_numpy()
    return np.where(amt > fb["amount_p99"], 0.5, fb["prior"]).astype(float)


def score_frame(df: pd.DataFrame, bundle: dict | None = None, allow_fallback: bool = True):
    """Score a frame of transactions.

    Returns (probabilities, predictions, used_fallback). Raises ValueError if the
    required feature columns are absent (a contract violation the caller surfaces).
    """
    bundle = bundle or load_bundle()
    order = bundle["feature_order"]
    missing = [c for c in order if c not in df.columns]
    if missing:
        raise ValueError(f"missing required features: {missing}")

    X = df[order]
    try:
        Xt = bundle["preprocessor"].transform(X)
        probs = bundle["model"].predict_proba(Xt)[:, 1]
        used_fallback = False
    except Exception as exc:  # model or preprocessor failure at runtime
        if not allow_fallback:
            raise
        logger.error("model scoring failed (%s); serving heuristic fallback", exc)
        probs = _heuristic(df, bundle)
        used_fallback = True

    cut = bundle["threshold"] if not used_fallback else 0.5
    preds = (probs >= cut).astype(int)
    return probs, preds, used_fallback
