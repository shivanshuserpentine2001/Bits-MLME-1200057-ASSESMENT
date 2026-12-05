"""
data_pipeline.py

Ingestion, schema validation, cleaning, and leak-free temporal splitting for
the credit-card fraud detection system.

Everything downstream (train.py, evaluate.py, the service) imports its splits
from here, so there is exactly one definition of what "train", "validation" and
"test" mean. Run this file directly to print the split audit:

    python src/data_pipeline.py
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("data_pipeline")

# --- schema contract ---------------------------------------------------------
V_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time"] + V_FEATURES + ["Amount"]
TARGET = "Class"
EXPECTED_COLUMNS = RAW_FEATURES + [TARGET]

# Only Time and Amount are on raw, unbounded scales, so only they are scaled.
# V1..V28 are already PCA components on comparable scales and are passed through.
SCALE_FEATURES = ["Time", "Amount"]
PASSTHROUGH_FEATURES = V_FEATURES

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"


@dataclass
class SplitBundle:
    """Immutable container for the three partitions and the Time cutoffs used."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    cutoffs: tuple[float, float]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and validate the schema. Fail loudly if the file is absent."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Fetch it first (see README):\n"
            "  kaggle datasets download -d mlg-ulb/creditcardfraud\n"
            "  unzip creditcardfraud.zip -d data/"
        )
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Schema mismatch, missing columns: {missing}")
    logger.info("Loaded %d rows, %d columns from %s", len(df), df.shape[1], path.name)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows.

    Identical rows are a leakage hazard: the same transaction landing in both the
    training and the test partition would let the model be scored on a record it
    effectively memorised. Removing them keeps the evaluation honest.
    """
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    logger.info("Dropped %d exact duplicate rows (%d -> %d)", removed, before, len(df))
    return df


def temporal_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> SplitBundle:
    """Split strictly by time: train on the past, validate and test on the future.

    Rows are ordered by Time, then cut at the train_frac and train_frac+val_frac
    quantiles of Time. A row is assigned by a strict inequality on its Time value,
    which guarantees the three windows never overlap in time.
    """
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    t = df["Time"].to_numpy()
    c1 = float(np.quantile(t, train_frac))
    c2 = float(np.quantile(t, train_frac + val_frac))

    train_mask = t < c1
    val_mask = (t >= c1) & (t < c2)
    test_mask = t >= c2

    # Leakage guarantee: the windows are disjoint and strictly ordered in time.
    assert df.loc[train_mask, "Time"].max() < df.loc[val_mask, "Time"].min()
    assert df.loc[val_mask, "Time"].max() < df.loc[test_mask, "Time"].min()

    def xy(mask: np.ndarray) -> tuple[pd.DataFrame, pd.Series]:
        part = df.loc[mask]
        return part[RAW_FEATURES].copy(), part[TARGET].copy()

    X_train, y_train = xy(train_mask)
    X_val, y_val = xy(val_mask)
    X_test, y_test = xy(test_mask)
    logger.info(
        "Temporal split at Time<%d (train), <%d (val), >= (test)", int(c1), int(c2)
    )
    return SplitBundle(X_train, y_train, X_val, y_val, X_test, y_test, (c1, c2))


def build_preprocessor() -> ColumnTransformer:
    """Return an UNFITTED preprocessor. It is fitted on the training partition
    only (in train.py), then applied unchanged to val, test and live inference.
    """
    pre = ColumnTransformer(
        transformers=[("scale", StandardScaler(), SCALE_FEATURES)],
        remainder="passthrough",  # V1..V28 untouched
        verbose_feature_names_out=False,
    )
    pre.set_output(transform="pandas")
    return pre


def split_report(b: SplitBundle) -> pd.DataFrame:
    """Human-readable audit of the three partitions."""
    rows = []
    for name, (X, y) in {
        "train": (b.X_train, b.y_train),
        "val": (b.X_val, b.y_val),
        "test": (b.X_test, b.y_test),
    }.items():
        rows.append(
            {
                "split": name,
                "rows": len(X),
                "frauds": int(y.sum()),
                "fraud_rate_%": round(100 * y.mean(), 4),
                "time_min": int(X["Time"].min()),
                "time_max": int(X["Time"].max()),
            }
        )
    return pd.DataFrame(rows)


def get_splits(path: Path = DATA_PATH) -> SplitBundle:
    """Convenience entrypoint used by train.py and evaluate.py."""
    return temporal_split(clean(load_raw(path)))


if __name__ == "__main__":
    bundle = get_splits()
    report = split_report(bundle)
    print("\n=== Leak-free temporal split audit ===")
    print(report.to_string(index=False))
    c1, c2 = bundle.cutoffs
    print(f"\nTime cutoffs (seconds): train < {int(c1)} <= val < {int(c2)} <= test")
    print("Leakage check: train.time_max < val.time_min < val.time_max < test.time_min  PASS")
