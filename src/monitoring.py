"""
monitoring.py

Concrete drift detection for the fraud system.

  * PSI (Population Stability Index): uses the training-time bins stored in
    artifacts/reference_stats.json, so it needs only the reference file plus the
    new data, exactly as a production monitor would.
  * KS test: two-sample Kolmogorov-Smirnov on raw feature values.

Run the demo to measure drift of the test window against the training reference:

    python src/monitoring.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "artifacts" / "reference_stats.json"

# Standard PSI alert bands.
PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def population_stability_index(train_props, new_props, eps: float = 1e-6) -> float:
    e = np.asarray(train_props, float) + eps
    a = np.asarray(new_props, float) + eps
    return float(np.sum((a - e) * np.log(a / e)))


def psi_for_feature(ref: dict, values: np.ndarray) -> float:
    edges = np.asarray(ref["bin_edges"], float)
    counts, _ = np.histogram(values, bins=edges)
    new_props = counts / max(counts.sum(), 1)
    return population_stability_index(ref["train_props"], new_props)


def classify(psi: float) -> str:
    if psi >= PSI_SIGNIFICANT:
        return "SIGNIFICANT"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "stable"


def drift_report(new_df, reference_path: Path = REFERENCE) -> list[dict]:
    reference = json.loads(Path(reference_path).read_text())
    rows = []
    for feature, ref in reference.items():
        if feature not in new_df.columns:
            continue
        psi = psi_for_feature(ref, new_df[feature].to_numpy())
        rows.append({"feature": feature, "psi": round(psi, 4), "status": classify(psi)})
    rows.sort(key=lambda r: r["psi"], reverse=True)
    return rows


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import data_pipeline as dp

    b = dp.get_splits()
    report = drift_report(b.X_test)

    print("=== Drift: test window vs training reference (top 12 by PSI) ===")
    print(f"{'feature':>8} {'PSI':>8}  {'KS p-value':>11}  status")
    for r in report[:12]:
        f = r["feature"]
        ks = ks_2samp(b.X_train[f].to_numpy(), b.X_test[f].to_numpy())
        print(f"{f:>8} {r['psi']:>8.4f}  {ks.pvalue:>11.2e}  {r['status']}")

    n_sig = sum(1 for r in report if r["status"] == "SIGNIFICANT")
    n_mod = sum(1 for r in report if r["status"] == "moderate")
    print(f"\nfeatures with SIGNIFICANT drift (PSI>={PSI_SIGNIFICANT}): {n_sig}")
    print(f"features with moderate drift (PSI>={PSI_MODERATE}): {n_mod}")
