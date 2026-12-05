"""
benchmark.py

Empirical performance profiling for the fraud service.

  * Online latency: fires N requests at POST /predict and reports p50/p95/p99.
  * Batch throughput: records processed per second via the shared scoring core.
  * Robustness: sends edge-case payloads and tabulates the HTTP responses.

    # with the service running:
    python serving/benchmark.py --url http://127.0.0.1:8000 --requests 300
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import httpx
import numpy as np
import pandas as pd

import scoring

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "data", "unseen_sample.csv")
FEATURES = scoring.load_bundle()["feature_order"]


def _one_payload() -> dict:
    row = pd.read_csv(SAMPLE, nrows=1).iloc[0]
    return {k: float(row[k]) for k in FEATURES}


def online_latency(url: str, n: int, warmup: int = 20) -> dict:
    payload = _one_payload()
    with httpx.Client(timeout=10.0) as client:
        for _ in range(warmup):
            client.post(f"{url}/predict", json=payload)
        lat = []
        for _ in range(n):
            t0 = time.perf_counter()
            r = client.post(f"{url}/predict", json=payload)
            lat.append((time.perf_counter() - t0) * 1000.0)
            r.raise_for_status()
    a = np.array(lat)
    return {
        "requests": n,
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "p99_ms": round(float(np.percentile(a, 99)), 2),
        "mean_ms": round(float(a.mean()), 2),
        "throughput_rps": round(n / (a.sum() / 1000.0), 1),
    }


def batch_throughput() -> dict:
    df = pd.read_csv(SAMPLE)
    bundle = scoring.load_bundle()
    t0 = time.perf_counter()
    scoring.score_frame(df, bundle)
    elapsed = time.perf_counter() - t0
    return {"rows": len(df), "seconds": round(elapsed, 4), "records_per_sec": round(len(df) / elapsed, 0)}


def robustness(url: str) -> list[dict]:
    good = _one_payload()
    cases = {
        "valid": good,
        "missing_field": {k: v for k, v in good.items() if k != "V1"},
        "wrong_type": {**good, "Amount": "abc"},
        "unknown_field": {**good, "Class": 1},
        "negative_amount": {**good, "Amount": -10.0},
        "extreme_outlier": {**good, "Amount": 1e9, "V14": -9999.0},
    }
    rows = []
    with httpx.Client(timeout=10.0) as client:
        for name, body in cases.items():
            r = client.post(f"{url}/predict", json=body)
            rows.append({"case": name, "http": r.status_code})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Profile the fraud service")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--requests", type=int, default=300)
    args = p.parse_args()

    print("=== Online latency (POST /predict) ===")
    lat = online_latency(args.url, args.requests)
    for k, v in lat.items():
        print(f"  {k:16s}: {v}")

    print("\n=== Batch throughput (shared scoring core) ===")
    bt = batch_throughput()
    for k, v in bt.items():
        print(f"  {k:16s}: {v}")

    print("\n=== Robustness (HTTP status per case) ===")
    for row in robustness(args.url):
        verdict = "accepted" if row["http"] == 200 else "rejected"
        print(f"  {row['case']:16s}: HTTP {row['http']}  ({verdict})")


if __name__ == "__main__":
    main()
