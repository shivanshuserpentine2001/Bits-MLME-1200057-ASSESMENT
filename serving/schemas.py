"""
schemas.py

Pydantic v2 contracts for the fraud service. These are the single source of
truth for what a valid request looks like. Anything that does not match (missing
field, wrong type, unknown key, negative Amount) is rejected by FastAPI with a
422 before it ever reaches the model.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Transaction(BaseModel):
    """One transaction to score. Field names match the training schema exactly."""

    # extra="forbid" rejects unknown keys, e.g. a client leaking the label `Class`.
    model_config = ConfigDict(extra="forbid")

    Time: float = Field(..., ge=0, description="Seconds since the first transaction in the stream")
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Amount: float = Field(..., ge=0, description="Transaction amount, non-negative")


class PredictRequest(Transaction):
    """A transaction plus an optional caller-supplied record id for traceability."""

    record_id: str | None = Field(default=None, description="Optional client reference id")


class PredictionResponse(BaseModel):
    record_id: str | None = None
    fraud_probability: float = Field(..., ge=0, le=1)
    is_fraud: bool
    threshold: float
    degraded: bool = Field(default=False, description="True if served by the fallback heuristic")
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    threshold: float
    val_pr_auc: float
