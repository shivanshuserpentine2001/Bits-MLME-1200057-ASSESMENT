"""
predict_batch.py

Production-style batch scoring CLI. Reads an unseen input file, runs vectorized
inference over the whole frame in one pass, and writes an output file with one
row per record carrying its id, fraud probability and decision.

    python serving/predict_batch.py --input data/unseen_sample.csv --output predictions.csv
    python serving/predict_batch.py --input data/unseen_sample.csv --output predictions.csv --id-col record_id
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd

import scoring

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("predict_batch")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch fraud scoring")
    p.add_argument("--input", required=True, help="Path to input CSV of transactions")
    p.add_argument("--output", required=True, help="Path to write scored CSV")
    p.add_argument("--id-col", default=None, help="Optional existing column to use as record_id")
    p.add_argument("--model", default=None, help="Optional path to a model bundle")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not os.path.exists(args.input):
        logger.error("input file not found: %s", args.input)
        return 2

    bundle = scoring.load_bundle(args.model) if args.model else scoring.load_bundle()
    df = pd.read_csv(args.input)
    logger.info("read %d rows from %s", len(df), args.input)

    # Assign record ids: use the named column if given, else the row index.
    if args.id_col and args.id_col in df.columns:
        record_ids = df[args.id_col].astype(str).tolist()
    else:
        record_ids = [str(i) for i in range(len(df))]

    t0 = time.perf_counter()
    try:
        probs, preds, degraded = scoring.score_frame(df, bundle, allow_fallback=True)
    except ValueError as exc:
        logger.error("input failed the feature contract: %s", exc)
        return 3
    elapsed = time.perf_counter() - t0

    out = pd.DataFrame(
        {
            "record_id": record_ids,
            "fraud_probability": probs.round(6),
            "is_fraud": preds.astype(int),
        }
    )
    out.to_csv(args.output, index=False)
    rps = len(df) / elapsed if elapsed > 0 else float("inf")
    logger.info(
        "scored %d rows in %.3fs (%.0f rows/sec)%s -> %s",
        len(df), elapsed, rps, "  [DEGRADED/fallback]" if degraded else "", args.output,
    )
    logger.info("flagged fraud: %d of %d", int(preds.sum()), len(df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
