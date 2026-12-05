"""Inference-integrity tests for the shared scoring core."""
import os

import numpy as np
import pandas as pd
import pytest

import scoring

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "data", "unseen_sample.csv")


def sample_df(n: int = 5) -> pd.DataFrame:
    bundle = scoring.load_bundle()
    df = pd.read_csv(SAMPLE, nrows=n)
    return df[bundle["feature_order"]].copy()


def test_probabilities_are_valid():
    probs, preds, degraded = scoring.score_frame(sample_df(), scoring.load_bundle())
    assert probs.shape == (5,)
    assert np.all((probs >= 0) & (probs <= 1))
    assert set(np.unique(preds)).issubset({0, 1})
    assert degraded is False


def test_scoring_is_deterministic():
    df = sample_df()
    p1, _, _ = scoring.score_frame(df, scoring.load_bundle())
    p2, _, _ = scoring.score_frame(df, scoring.load_bundle())
    assert np.allclose(p1, p2)


def test_missing_feature_raises():
    df = sample_df().drop(columns=["V1"])
    with pytest.raises(ValueError):
        scoring.score_frame(df, scoring.load_bundle())


class _BoomModel:
    def predict_proba(self, X):
        raise RuntimeError("model unavailable")


def test_fallback_engages_on_model_failure():
    bundle = dict(scoring.load_bundle())  # shallow copy; do not mutate the cache
    bundle["model"] = _BoomModel()
    probs, preds, degraded = scoring.score_frame(sample_df(), bundle, allow_fallback=True)
    assert degraded is True
    assert np.all((probs >= 0) & (probs <= 1))


def test_fallback_can_be_disabled():
    bundle = dict(scoring.load_bundle())
    bundle["model"] = _BoomModel()
    with pytest.raises(RuntimeError):
        scoring.score_frame(sample_df(), bundle, allow_fallback=False)
