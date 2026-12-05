"""Unit tests for the Pydantic request contracts."""
import pytest
from pydantic import ValidationError

from schemas import PredictRequest, Transaction


def valid_payload() -> dict:
    return {"Time": 0.0, **{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 10.0}


def test_valid_payload_parses():
    t = Transaction(**valid_payload())
    assert t.Amount == 10.0
    assert t.V14 == 0.0


def test_missing_field_rejected():
    bad = valid_payload()
    del bad["V1"]
    with pytest.raises(ValidationError):
        Transaction(**bad)


def test_unknown_field_rejected():
    bad = valid_payload()
    bad["Class"] = 1  # label must never be an input
    with pytest.raises(ValidationError):
        Transaction(**bad)


def test_wrong_type_rejected():
    bad = valid_payload()
    bad["Amount"] = "not_a_number"
    with pytest.raises(ValidationError):
        Transaction(**bad)


def test_negative_amount_rejected():
    bad = valid_payload()
    bad["Amount"] = -5.0
    with pytest.raises(ValidationError):
        Transaction(**bad)


def test_optional_record_id_allowed():
    req = PredictRequest(record_id="txn_1", **valid_payload())
    assert req.record_id == "txn_1"
